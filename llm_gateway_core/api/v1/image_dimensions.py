import asyncio
import base64
import io
import urllib.parse

import httpx
from fastapi import HTTPException
from PIL import Image

from .image_adapters import SIZE_DIMENSIONS_RE, ImageDownstreamResponseError
from .web_safe_fetch import (
    WEB_FETCH_MAX_REDIRECTS,
    WEB_FETCH_OVERALL_TIMEOUT_SECONDS,
    _WEB_FETCH_REDIRECT_STATUS_CODES,
    _get_with_public_redirects,
    _read_bounded_response,
    _validated_fetch_url,
)

# Провайдеры округляют размер по-своему (1665x944 вместо 1920x1088): допускаем отклонение каждой стороны.
SIZE_TOLERANCE = 0.15
IMAGE_DIMENSIONS_CHECK_CONCURRENCY = 4


def requested_image_dimensions(payload: dict[str, object]) -> tuple[int, int] | None:
    size = payload.get("size")
    if size is None or size == "auto":
        return None
    match = SIZE_DIMENSIONS_RE.fullmatch(size) if isinstance(size, str) else None
    if match is None or any(int(value) <= 0 for value in match.groups()):
        raise HTTPException(status_code=400, detail="Field 'size' must use positive WIDTHxHEIGHT dimensions or 'auto'.")
    return int(match.group(1)), int(match.group(2))


def _inspect_image_dimensions(content: bytes) -> tuple[str | None, tuple[int, int]]:
    with Image.open(io.BytesIO(content)) as image:
        return image.format, image.size


def _decode_and_inspect_b64_image(raw_b64: str) -> tuple[str | None, tuple[int, int]]:
    content = base64.b64decode(raw_b64, validate=True)
    return _inspect_image_dimensions(content)


def _resize_b64_image_if_needed(
    raw_b64: str,
    expected: tuple[int, int],
    *,
    gif_requested: bool = False,
) -> tuple[str, tuple[int, int]] | None:
    content = base64.b64decode(raw_b64, validate=True)
    with Image.open(io.BytesIO(content)) as image:
        image_format = image.format or "PNG"
        original_size = image.size
        if gif_requested and image_format == "GIF":
            return None
        if original_size == expected:
            return None
        resized_image = image.resize(expected, Image.Resampling.LANCZOS)
        save_kwargs: dict[str, object] = {}
        if image_format == "JPEG":
            if resized_image.mode not in ("RGB", "L"):
                resized_image = resized_image.convert("RGB")
            save_kwargs["quality"] = 95
        elif image_format == "WEBP":
            save_kwargs["quality"] = 95
        output = io.BytesIO()
        resized_image.save(output, format=image_format, **save_kwargs)
    return base64.b64encode(output.getvalue()).decode("ascii"), original_size


async def _drain_tasks(
    *tasks: asyncio.Future[object],
    propagate_cancellation: bool,
) -> None:
    cancelled = False
    pending = {task for task in tasks if not task.done()}
    while pending:
        try:
            await asyncio.shield(asyncio.gather(*pending, return_exceptions=True))
        except asyncio.CancelledError:
            cancelled = True
        pending = {task for task in pending if not task.done()}
    if cancelled and propagate_cancellation:
        raise asyncio.CancelledError


async def _fetch_image_via_proxy_client(
    url: str,
    http_client: httpx.AsyncClient,
) -> httpx.Response:
    try:
        async with asyncio.timeout(WEB_FETCH_OVERALL_TIMEOUT_SECONDS):
            current_fetch_url = await _validated_fetch_url(url)
            for _ in range(WEB_FETCH_MAX_REDIRECTS + 1):
                request = http_client.build_request("GET", current_fetch_url.url)
                raw_response = await http_client.send(
                    request,
                    stream=True,
                    follow_redirects=False,
                )
                response = await _read_bounded_response(
                    raw_response,
                    request_url=current_fetch_url.url,
                )
                if response.status_code not in _WEB_FETCH_REDIRECT_STATUS_CODES:
                    return response
                location = response.headers.get("location")
                if not location:
                    return response
                current_fetch_url = await _validated_fetch_url(
                    urllib.parse.urljoin(str(response.url), location)
                )
            raise HTTPException(
                status_code=400,
                detail="Too many redirects while reading URL",
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Timed out while reading URL") from exc


async def image_dimensions_match(
    payload: dict,
    expected: tuple[int, int],
    http_client: httpx.AsyncClient,
    *,
    gif_requested: bool = False,
    use_proxy_client: bool = False,
    actual_sizes: list[tuple[int, int]] | None = None,
) -> bool:
    items = payload.get("data")
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=502, detail="Cannot check image size: response contains no images.")

    async def _check_item(item: object) -> tuple[bool, tuple[int, int]]:
        try:
            if not isinstance(item, dict):
                raise ValueError("Invalid image item")
            if item.get("b64_json"):
                image_format, image_size = await asyncio.to_thread(
                    _decode_and_inspect_b64_image,
                    item["b64_json"],
                )
            elif item.get("url"):
                url = item["url"]
                if not isinstance(url, str):
                    raise ValueError("Invalid image URL")
                if use_proxy_client:
                    response = await _fetch_image_via_proxy_client(url, http_client)
                else:
                    response, _final_url = await _get_with_public_redirects(url)
                response.raise_for_status()
                content = response.content
                del response
                image_format, image_size = await asyncio.to_thread(_inspect_image_dimensions, content)
                del content
            else:
                raise ValueError("Missing image content")
            if gif_requested and image_format == "GIF":
                # Анимацию провайдер режет из одного листа кадров: размер кадра меньше заказанного
                return True, image_size
            matches = all(
                abs(actual - wanted) <= wanted * SIZE_TOLERANCE
                for actual, wanted in zip(image_size, expected)
            )
            return matches, image_size
        except HTTPException as exc:
            if exc.status_code in {400, 413, 504}:
                raise HTTPException(
                    status_code=502,
                    detail="Cannot read returned image to check its size.",
                ) from exc
            raise
        except (ValueError, TypeError, OSError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail="Cannot read returned image to check its size.") from exc

    if len(items) == 1:
        matches, image_size = await _check_item(items[0])
        if actual_sizes is not None:
            actual_sizes.append(image_size)
        return matches

    semaphore = asyncio.Semaphore(IMAGE_DIMENSIONS_CHECK_CONCURRENCY)

    async def _bounded_check(item: object) -> tuple[bool, tuple[int, int]]:
        async with semaphore:
            return await _check_item(item)

    tasks = [asyncio.create_task(_bounded_check(item)) for item in items]
    try:
        pending: set[asyncio.Task[tuple[bool, tuple[int, int]]]] = set(tasks)
        while pending:
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_EXCEPTION,
            )
            for finished in done:
                finished.result()
    except BaseException as exc:
        for task in tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        await _drain_tasks(
            *tasks,
            propagate_cancellation=not isinstance(exc, asyncio.CancelledError),
        )
        raise
    results = [task.result() for task in tasks]
    if actual_sizes is not None:
        actual_sizes.extend(image_size for _, image_size in results)
    return all(matches for matches, _ in results)


async def inline_image_urls(
    payload: dict,
    http_client: httpx.AsyncClient,
    *,
    use_proxy_client: bool = False,
) -> dict:
    """Скачивает картинки, которые провайдер вернул ссылкой, в b64_json (контракт шлюза — b64_json).

    Возвращает копию ответа: исходный ответ провайдера нужен дальше без изменений.
    """
    items = payload.get("data")
    if not isinstance(items, list) or not any(_needs_inline(item) for item in items):
        return payload
    inlined_items = []
    for item in items:
        if not _needs_inline(item):
            inlined_items.append(item)
            continue
        url = item["url"]
        try:
            if use_proxy_client:
                response = await _fetch_image_via_proxy_client(url, http_client)
            else:
                response, _final_url = await _get_with_public_redirects(url)
            response.raise_for_status()
            content = response.content
        except (HTTPException, httpx.HTTPError) as exc:
            raise ImageDownstreamResponseError("Cannot download image returned by URL.") from exc
        if not content:
            raise ImageDownstreamResponseError("Image returned by URL is empty.")
        inlined_items.append({**item, "b64_json": base64.b64encode(content).decode("ascii")})
    return {**payload, "data": inlined_items}


def _needs_inline(item: object) -> bool:
    return isinstance(item, dict) and not item.get("b64_json") and isinstance(item.get("url"), str)


async def resize_images_to_dimensions(
    payload: dict,
    expected: tuple[int, int],
    *,
    gif_requested: bool = False,
    resized_from: list[tuple[int, int]] | None = None,
) -> dict:
    """Масштабирует картинки в b64_json до точного заказанного размера, если он отличается."""
    items = payload.get("data")
    if not isinstance(items, list) or not items:
        return payload

    updated_items: list[object] = []
    any_resized = False
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("b64_json"), str) or not item["b64_json"]:
            updated_items.append(item)
            continue
        result = await asyncio.to_thread(
            _resize_b64_image_if_needed,
            item["b64_json"],
            expected,
            gif_requested=gif_requested,
        )
        if result is None:
            updated_items.append(item)
            continue
        resized_b64, original_size = result
        any_resized = True
        if resized_from is not None:
            resized_from.append(original_size)
        updated_items.append({**item, "b64_json": resized_b64})

    if not any_resized:
        return payload
    updated_payload = {**payload, "data": updated_items}
    if isinstance(updated_payload.get("size"), str):
        updated_payload["size"] = f"{expected[0]}x{expected[1]}"
    return updated_payload
