import asyncio
import base64
import io
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

from llm_gateway_core.api.v1 import image_dimensions as image_dimensions_module
from llm_gateway_core.api.v1.image_adapters import ImageDownstreamResponseError, normalize_downstream_image_response
from llm_gateway_core.api.v1.image_dimensions import (
    image_dimensions_match,
    resize_images_to_dimensions,
)
from llm_gateway_core.config.loader import OperationRoute
from llm_gateway_core.api.v1.web_safe_fetch import _ValidatedFetchUrl
from tests import test_images_endpoint as endpoint_support


def encoded_image(width, height, image_format="PNG"):
    output = io.BytesIO()
    Image.new("RGB", (width, height)).save(output, format=image_format)
    return base64.b64encode(output.getvalue()).decode()


@pytest.fixture
def endpoint():
    instance = endpoint_support.ImagesEndpointTests()
    instance.setUp()
    try:
        yield instance
    finally:
        instance.tearDown()


@pytest.mark.parametrize("transport", ["generation", "json_edit", "multipart_edit"])
@pytest.mark.parametrize("failures", [0, 1, 2, 3, 6])
def test_image_size_retries(endpoint, transport, failures):
    wrong = {"data": [{"b64_json": encoded_image(64, 32)}]}
    correct = {"data": [{"b64_json": encoded_image(32, 64)}]}
    responses = [endpoint_support._FakeDownstreamResponse(wrong) for _ in range(failures)]
    if failures < 6:
        responses.append(endpoint_support._FakeDownstreamResponse(correct))
    with endpoint._client(responses) as (client, _, upstream):
        payload = {"model": "gateway/image-gen", "prompt": "Draw a tree", "size": "32x64"}
        kwargs = {"headers": {"Authorization": "Bearer test-gateway-key"}}
        path = "/v1/images/generations"
        if transport != "generation":
            path = "/v1/images/edits"
            payload["model"] = "gateway/image-edit"
        if transport == "json_edit":
            payload["images"] = [{"b64_json": encoded_image(32, 64)}]
        if transport == "multipart_edit":
            kwargs.update(data=payload, files={"image": ("input.png", endpoint_support.PNG_BYTES, "image/png")})
        else:
            kwargs["json"] = payload
        response = client.post(path, **kwargs)
    assert upstream.post.await_count == len(responses)
    upstream_models = [
        call.kwargs["data" if transport == "multipart_edit" else "json"]["model"]
        for call in upstream.post.await_args_list
    ]
    assert upstream_models == (
        ["gpt-image-1"] * min(len(responses), 3)
        + ["gpt-image-1-fallback"] * max(len(responses) - 3, 0)
    )
    assert response.status_code == (502 if failures == 6 else 200)
    if failures < 6:
        assert response.json() == correct
    else:
        assert "after 3 attempts" in response.json()["detail"]


@pytest.mark.parametrize("size", [None, "auto"])
def test_no_exact_size_does_not_inspect_response(endpoint, size):
    payload = {"model": "gateway/image-gen", "prompt": "Draw a tree"}
    if size is not None:
        payload["size"] = size
    result = {"data": [{"b64_json": encoded_image(32, 64)}]}
    with endpoint._client(endpoint_support._FakeDownstreamResponse(result)) as (client, _, upstream):
        upstream.get.reset_mock()
        response = client.post("/v1/images/generations", json=payload,
                               headers={"Authorization": "Bearer test-gateway-key"})
    assert response.status_code == 200
    upstream.post.assert_awaited_once()
    upstream.get.assert_not_called()


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
def test_checks_actual_image_bytes_and_every_image(image_format):
    payload = {"data": [{"b64_json": encoded_image(32, 64, image_format)},
                        {"b64_json": encoded_image(64, 32, image_format)}]}
    assert asyncio.run(image_dimensions_match(payload, (32, 64), AsyncMock())) is False


def test_reads_image_url_without_provider_auth():
    url = "https://example.com/image.png"
    response = httpx.Response(
        200,
        content=base64.b64decode(encoded_image(32, 64)),
        request=httpx.Request("GET", url),
    )
    with patch.object(
        image_dimensions_module,
        "_get_with_public_redirects",
        new=AsyncMock(return_value=(response, url)),
    ) as safe_get:
        assert asyncio.run(image_dimensions_match({"data": [{"url": url}]}, (32, 64), AsyncMock()))
    safe_get.assert_awaited_once_with(url)


def test_reads_image_url_via_proxy_client_with_stream_and_validation():
    url = "https://example.com/image.png"
    proxy_client = AsyncMock()
    proxy_client.build_request = lambda method, target_url: httpx.Request(method, target_url)
    proxy_client.send = AsyncMock(
        return_value=httpx.Response(
            200,
            content=base64.b64decode(encoded_image(32, 64)),
            request=httpx.Request("GET", url),
        )
    )
    validated = _ValidatedFetchUrl(
        url=url,
        host="example.com",
        port=443,
        addresses=("93.184.216.34",),
        connect_ip="93.184.216.34",
    )
    with patch.object(
        image_dimensions_module,
        "_validated_fetch_url",
        new=AsyncMock(return_value=validated),
    ) as validate_mock:
        assert asyncio.run(
            image_dimensions_match(
                {"data": [{"url": url}]},
                (32, 64),
                proxy_client,
                use_proxy_client=True,
            )
        )
    validate_mock.assert_awaited_once_with(url)
    proxy_client.send.assert_awaited_once()
    assert proxy_client.send.await_args.kwargs == {"stream": True, "follow_redirects": False}


@pytest.mark.parametrize("status_code", [400, 413, 504])
def test_safe_fetch_http_errors_map_to_502(status_code):
    url = "https://example.com/image.png"
    with patch.object(
        image_dimensions_module,
        "_get_with_public_redirects",
        new=AsyncMock(side_effect=HTTPException(status_code=status_code, detail="blocked")),
    ):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(image_dimensions_match({"data": [{"url": url}]}, (32, 64), AsyncMock()))
    assert exc.value.status_code == 502
    assert exc.value.detail == "Cannot read returned image to check its size."


@pytest.mark.parametrize(("width", "height", "expected", "fits"), [
    (1093, 1920, (1088, 1920), True),
    (1088, 1728, (1088, 1920), True),
    (1196, 2112, (1088, 1920), True),
    (1665, 944, (1920, 1088), True),
    (1254, 1254, (1920, 1088), False),
    (1260, 1920, (1088, 1920), False),
    (1088, 1600, (1088, 1920), False),
])
def test_size_within_fifteen_percent_is_accepted_without_mutation(width, height, expected, fits):
    payload = {"data": [{"b64_json": encoded_image(width, height)}]}
    original = payload["data"][0]["b64_json"]
    assert asyncio.run(image_dimensions_match(payload, expected, AsyncMock())) is fits
    assert payload["data"][0]["b64_json"] == original


@pytest.mark.parametrize("payload", [{"data": []}, {"data": [{"b64_json": "broken"}]}])
def test_unreadable_image_is_an_explicit_error(payload):
    with pytest.raises(HTTPException) as exc:
        asyncio.run(image_dimensions_match(payload, (32, 64), AsyncMock()))
    assert exc.value.status_code == 502


def test_image_url_is_downloaded_on_each_size_attempt(endpoint):
    url = "https://example.com/image.png"
    payload = {"data": [{"url": url}]}
    responses = [
        (
            httpx.Response(
                200,
                content=base64.b64decode(encoded_image(width, height)),
                request=httpx.Request("GET", url),
            ),
            url,
        )
        for width, height in [(64, 32), (32, 64)]
    ]
    with (
        patch.object(
            image_dimensions_module,
            "_get_with_public_redirects",
            new=AsyncMock(side_effect=responses),
        ) as safe_get,
        endpoint._client(endpoint_support._FakeDownstreamResponse(payload)) as (client, _, upstream),
    ):
        response = client.post(
            "/v1/images/generations",
            json={"model": "gateway/image-gen", "prompt": "Draw a tree", "size": "32x64"},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
        assert safe_get.await_count == 2
        assert upstream.post.await_count == 2
    assert response.status_code == 200
    assert response.json() == {"data": [{"url": url, "b64_json": encoded_image(32, 64)}]}


@pytest.mark.parametrize("size", ["bad", "0x64", 32])
def test_invalid_exact_size_fails_before_generation(endpoint, size):
    with endpoint._client(endpoint_support._FakeDownstreamResponse({})) as (client, _, upstream):
        response = client.post(
            "/v1/images/generations",
            json={"model": "gateway/image-gen", "prompt": "Draw a tree", "size": size},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
        upstream.post.assert_not_awaited()
    assert response.status_code == 400


@pytest.mark.parametrize(("gif_requested", "image_format", "fits"), [
    (True, "GIF", True), (False, "GIF", False), (True, "PNG", False),
])
def test_requested_gif_is_accepted_without_size_check(gif_requested, image_format, fits):
    payload = {"data": [{"b64_json": encoded_image(16, 16, image_format)}]}
    assert asyncio.run(image_dimensions_match(payload, (32, 64), AsyncMock(), gif_requested=gif_requested)) is fits


def test_gif_response_to_gif_request_is_returned_without_retry(endpoint):
    result = {"data": [{"b64_json": encoded_image(16, 16, "GIF")}]}
    with endpoint._client(endpoint_support._FakeDownstreamResponse(result)) as (client, _, upstream):
        response = client.post(
            "/v1/images/generations",
            json={"model": "gateway/image-gen", "prompt": "Draw a tree", "size": "32x64", "output_format": "gif"},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
    assert response.status_code == 200
    upstream.post.assert_awaited_once()
    assert response.json() == result


def _url_image_response(url, content):
    return httpx.Response(200, content=content, request=httpx.Request("GET", url))


@pytest.mark.parametrize("transport", ["generation", "multipart_edit"])
def test_image_url_response_is_returned_as_b64_json(endpoint, transport):
    url = "https://example.com/image.jpg"
    image_bytes = base64.b64decode(encoded_image(32, 64, "JPEG"))
    payload = {"data": [{"url": url, "revised_prompt": None}]}
    request = {"model": "gateway/image-gen", "prompt": "Draw a tree"}
    kwargs = {"headers": {"Authorization": "Bearer test-gateway-key"}}
    path = "/v1/images/generations"
    if transport == "multipart_edit":
        path = "/v1/images/edits"
        request["model"] = "gateway/image-edit"
        kwargs.update(data=request, files={"image": ("input.png", endpoint_support.PNG_BYTES, "image/png")})
    else:
        kwargs["json"] = request
    with (
        patch.object(
            image_dimensions_module,
            "_get_with_public_redirects",
            new=AsyncMock(return_value=(_url_image_response(url, image_bytes), url)),
        ) as safe_get,
        endpoint._client(endpoint_support._FakeDownstreamResponse(payload)) as (client, _, _upstream),
    ):
        response = client.post(path, **kwargs)
    assert response.status_code == 200
    safe_get.assert_awaited_once_with(url)
    assert response.json()["data"] == [
        {"url": url, "revised_prompt": None, "b64_json": base64.b64encode(image_bytes).decode()}
    ]


def test_image_url_is_kept_when_client_requests_url(endpoint):
    url = "https://example.com/image.jpg"
    payload = {"data": [{"url": url}]}
    with (
        patch.object(image_dimensions_module, "_get_with_public_redirects", new=AsyncMock()) as safe_get,
        endpoint._client(endpoint_support._FakeDownstreamResponse(payload)) as (client, _, _upstream),
    ):
        response = client.post(
            "/v1/images/generations",
            json={"model": "gateway/image-gen", "prompt": "Draw a tree", "response_format": "url"},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
    assert response.status_code == 200
    safe_get.assert_not_awaited()
    assert response.json() == payload


@pytest.mark.parametrize("failure", [HTTPException(status_code=400, detail="private"), httpx.ConnectError("down")])
def test_image_url_download_failure_is_explicit_downstream_error(failure):
    url = "https://example.com/image.jpg"
    with patch.object(image_dimensions_module, "_get_with_public_redirects", new=AsyncMock(side_effect=failure)):
        with pytest.raises(image_dimensions_module.ImageDownstreamResponseError):
            asyncio.run(image_dimensions_module.inline_image_urls({"data": [{"url": url}]}, AsyncMock()))


@pytest.mark.parametrize("transport", ["generation", "multipart_edit"])
def test_http_200_error_body_falls_back_to_next_route(endpoint, transport):
    error_body = {"error": {"message": "Provider rejected the prompt", "code": 400}}
    correct = {"data": [{"b64_json": encoded_image(32, 64)}]}
    request = {"model": "gateway/image-gen", "prompt": "Draw a tree"}
    kwargs = {"headers": {"Authorization": "Bearer test-gateway-key"}}
    path = "/v1/images/generations"
    if transport == "multipart_edit":
        path = "/v1/images/edits"
        request["model"] = "gateway/image-edit"
        kwargs.update(data=request, files={"image": ("input.png", endpoint_support.PNG_BYTES, "image/png")})
    else:
        kwargs["json"] = request
    responses = [endpoint_support._FakeDownstreamResponse(error_body), endpoint_support._FakeDownstreamResponse(correct)]
    with endpoint._client(responses) as (client, _, upstream):
        response = client.post(path, **kwargs)
    assert upstream.post.await_count == 2
    assert response.status_code == 200
    assert response.json() == correct


def test_error_body_detail_carries_provider_message():
    route = OperationRoute(provider="p", model="m", target_path="/images/generations")
    with pytest.raises(ImageDownstreamResponseError, match="provider error: Provider rejected the prompt"):
        normalize_downstream_image_response({"error": {"message": "Provider rejected the prompt", "code": 400}}, route, {})


def test_image_dimensions_match_records_actual_sizes_in_order():
    payload = {
        "data": [
            {"b64_json": encoded_image(32, 64)},
            {"b64_json": encoded_image(128, 96)},
        ]
    }
    actual_sizes: list[tuple[int, int]] = []
    assert asyncio.run(image_dimensions_match(payload, (32, 64), AsyncMock(), actual_sizes=actual_sizes)) is False
    assert actual_sizes == [(32, 64), (128, 96)]


def test_image_size_mismatch_reports_actual_dimensions_in_detail_and_log(endpoint, caplog):
    wrong = {"data": [{"b64_json": encoded_image(128, 96)}]}
    responses = [endpoint_support._FakeDownstreamResponse(wrong) for _ in range(6)]
    with caplog.at_level("WARNING"), endpoint._client(responses) as (client, _, _):
        response = client.post(
            "/v1/images/generations",
            json={"model": "gateway/image-gen", "prompt": "Draw a tree", "size": "32x64"},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
    assert response.status_code == 502
    assert response.json()["detail"] == "Returned image size (128x96) does not match 32x64 after 3 attempts."
    assert any("with size 128x96, different from 32x64" in record.message for record in caplog.records)


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "WEBP"])
def test_resize_images_to_dimensions_scales_to_exact_target_and_keeps_format(image_format):
    payload = {"size": "88x100", "data": [{"b64_json": encoded_image(88, 100, image_format)}]}
    original_b64 = payload["data"][0]["b64_json"]
    resized_from: list[tuple[int, int]] = []
    updated = asyncio.run(
        resize_images_to_dimensions(payload, (100, 100), resized_from=resized_from)
    )
    assert resized_from == [(88, 100)]
    assert updated["size"] == "100x100"
    assert payload["data"][0]["b64_json"] == original_b64
    with Image.open(io.BytesIO(base64.b64decode(updated["data"][0]["b64_json"]))) as img:
        assert img.size == (100, 100)
        assert img.format == image_format


def test_resize_images_to_dimensions_skips_exact_gif_and_url_items():
    exact_payload = {"data": [{"b64_json": encoded_image(32, 64)}]}
    assert asyncio.run(resize_images_to_dimensions(exact_payload, (32, 64))) is exact_payload

    gif_payload = {"data": [{"b64_json": encoded_image(16, 16, "GIF")}]}
    assert asyncio.run(resize_images_to_dimensions(gif_payload, (32, 64), gif_requested=True)) is gif_payload

    url_payload = {"data": [{"url": "https://example.com/image.png"}]}
    assert asyncio.run(resize_images_to_dimensions(url_payload, (32, 64))) is url_payload


def test_endpoint_accepts_within_tolerance_and_resizes_to_requested_size(endpoint, caplog):
    slightly_smaller = {"size": "1665x944", "data": [{"b64_json": encoded_image(1665, 944)}]}
    with (
        caplog.at_level("INFO"),
        endpoint._client(endpoint_support._FakeDownstreamResponse(slightly_smaller)) as (client, _, upstream),
    ):
        response = client.post(
            "/v1/images/edits",
            data={"model": "gateway/image-edit", "prompt": "Fix frame", "size": "1920x1088"},
            files={"image": ("input.png", endpoint_support.PNG_BYTES, "image/png")},
            headers={"Authorization": "Bearer test-gateway-key"},
        )
    assert response.status_code == 200
    upstream.post.assert_awaited_once()
    body = response.json()
    assert body["size"] == "1920x1088"
    with Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))) as img:
        assert img.size == (1920, 1088)
    assert any("resized images 1665x944 -> 1920x1088" in record.message for record in caplog.records)
