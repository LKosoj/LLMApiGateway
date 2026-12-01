"""Keyless readers for X posts and Reddit threads behind ``web_read``.

Each reader returns ``{"url", "title", "content"[, "images"]}`` like the other read
adapters, or ``None`` after a ``logger.warning`` so the web_read chain can continue
with its next route. Nothing here raises.

Ported from research-sources (https://github.com/SamuelZ12/research-sources), MIT, SamuelZ12:
the FxTwitter route from ``rsrc/channels/x/fx.py`` and the Arctic Shift route from
``rsrc/channels/reddit_archive.py``.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import SplitResult, urlsplit

import httpx

logger = logging.getLogger(__name__)

FXTWITTER_API = "https://api.fxtwitter.com/2"
ARCTIC_SHIFT_API = "https://arctic-shift.photon-reddit.com/api"
SOCIAL_READ_TIMEOUT_SECONDS = 15.0
REDDIT_COMMENT_LIMIT = 50
_API_HEADERS = {"User-Agent": "LLMApiGateway/web_social_read", "Accept": "application/json"}

# ``/{handle}/status/{id}`` (legacy ``/statuses/``) or ``/i/web/status/{id}``; anything after the id
# (``/photo/1``) still points at the post.
_X_STATUS_PATH_RE = re.compile(r"^/(?:[^/]+/status(?:es)?|i/web/status)/(?P<id>\d{1,20})(?:/.*)?$", re.ASCII)
_X_ARTICLE_PATH_RE = re.compile(r"^/(?!i/)[^/]+/article/(?P<id>\d{1,20})/?$", re.ASCII)
_REDDIT_THREAD_PATH_RE = re.compile(
    r"^/r/(?P<sub>[A-Za-z0-9_]+)/comments/(?P<id>[a-z0-9]+)"
    r"(?:/[^/]+/(?P<comment>[a-z0-9]+)(?=/|$))?(?:/.*)?$",
    re.ASCII,
)
_FX_DATE_FORMAT = "%a %b %d %H:%M:%S %z %Y"
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def x_status_id(url: str) -> str | None:
    return _x_post_id(url, _X_STATUS_PATH_RE)


def x_article_id(url: str) -> str | None:
    return _x_post_id(url, _X_ARTICLE_PATH_RE)


def _x_post_id(url: str, pattern: re.Pattern[str]) -> str | None:
    parsed = _split(url)
    if parsed is None or not _is_host(parsed, ("x.com", "twitter.com")):
        return None
    match = pattern.match(parsed.path)
    return match.group("id") if match else None


def reddit_post_id(url: str) -> tuple[str, str] | None:
    match = _reddit_match(url)
    return (match["sub"], match["id"]) if match else None


def reddit_comment_id(url: str) -> str | None:
    match = _reddit_match(url)
    return match["comment"] if match else None


def _reddit_match(url: str) -> re.Match[str] | None:
    parsed = _split(url)
    if parsed is None or not _is_host(parsed, ("reddit.com",)):
        return None
    return _REDDIT_THREAD_PATH_RE.match(parsed.path)


async def read_x_post(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    """Fetch one X post through FxTwitter; deleted, private and unknown posts give ``None``."""
    article_id = x_article_id(url)
    post_id = article_id or x_status_id(url)
    if post_id is None:
        logger.warning("fxtwitter: not an X post URL: %s", url)
        return None
    try:
        data = await _get_json(client, f"{FXTWITTER_API}/status/{post_id}", source="fxtwitter")
        if data is None:
            return None
        tweet = data.get("status")
        if not isinstance(tweet, dict):
            tweet = data.get("tweet")  # FxTwitter v1 payload
        code = data.get("code", 200)
        if code != 200 or not isinstance(tweet, dict) or tweet.get("type") == "tombstone":
            logger.warning("fxtwitter: post %s is unavailable (code=%s, type=%s)", post_id, code, _type_name(tweet))
            return None
        if tweet.get("id") != post_id:
            logger.warning("fxtwitter: post %s came back as %s", post_id, tweet.get("id"))
            return None
        article = _x_article_text(tweet.get("article"))
        if article_id and not article:
            logger.warning("fxtwitter: article text is unavailable for %s", url)
            return None
        return _x_result(url, tweet, article)
    except Exception as exc:
        logger.warning("fxtwitter: unexpected error reading %s: %s", url, exc)
        return None


async def read_reddit_thread(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    """Fetch a Reddit post and a page of its comments (ranked by score) from the Arctic Shift archive."""
    parsed = reddit_post_id(url)
    if parsed is None:
        logger.warning("arctic-shift: not a Reddit thread URL: %s", url)
        return None
    subreddit, post_id = parsed
    comment_id = reddit_comment_id(url)
    try:
        post = await _arctic_post(client, post_id)
        if post is None:
            return None
        if _text(post.get("subreddit")).casefold() != subreddit.casefold():
            logger.warning("arctic-shift: archived post %s belongs to a different subreddit", post_id)
            return None
        if comment_id:
            branch = await _arctic_comment_branch(client, post_id, comment_id)
            if branch is None:
                logger.warning("arctic-shift: archived comment %s is unavailable for post %s", comment_id, post_id)
                return None
            return _reddit_result(url, post, branch, linked_comment=True)
        # Comments are a bonus on top of the post body: a failure here must not cost the post.
        try:
            comments = await _arctic_comments(client, post_id)
        except Exception as exc:
            logger.warning("arctic-shift: comments for %s failed: %s", url, exc)
            comments = None
        return _reddit_result(url, post, comments)
    except Exception as exc:
        logger.warning("arctic-shift: unexpected error reading %s: %s", url, exc)
        return None


# --- HTTP -------------------------------------------------------------------------


async def _get_json(
    client: httpx.AsyncClient, url: str, *, source: str, params: dict[str, str] | None = None
) -> dict[str, Any] | None:
    try:
        response = await client.get(
            url,
            params=params,
            headers=_API_HEADERS,
            timeout=SOCIAL_READ_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        logger.warning("%s: request to %s failed: %s", source, url, exc)
        return None
    if response.status_code != 200:
        logger.warning("%s: HTTP %d from %s", source, response.status_code, url)
        return None
    try:
        data = response.json()
    except (ValueError, RecursionError):
        logger.warning("%s: invalid JSON from %s", source, url)
        return None
    if not isinstance(data, dict):
        logger.warning("%s: unexpected payload from %s", source, url)
        return None
    return data


def _split(url: str) -> SplitResult | None:
    cleaned = url.strip()
    try:
        parsed = urlsplit(cleaned if "://" in cleaned else f"https://{cleaned}")
    except ValueError:
        return None
    return parsed if parsed.scheme in ("http", "https") else None


def _is_host(parsed: SplitResult, domains: tuple[str, ...]) -> bool:
    host = parsed.hostname or ""
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


# --- X / FxTwitter ----------------------------------------------------------------


def _x_article_text(article: Any) -> str:
    content = _as_dict(_as_dict(article).get("content"))
    blocks = content.get("blocks")
    if not isinstance(blocks, list):
        return ""
    entities = content.get("entityMap")
    if isinstance(entities, list):
        entities = {str(entry.get("key")): entry.get("value") for entry in entities if isinstance(entry, dict)}
    entities = _as_dict(entities)
    prefixes = {
        "header-one": "# ", "header-two": "## ", "header-three": "### ",
        "unordered-list-item": "- ", "ordered-list-item": "1. ",
    }
    parts = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = _text(block.get("type"))
        body = _text(block.get("text"))
        if kind == "atomic" and isinstance(ranges := block.get("entityRanges"), list):
            for item in ranges:
                entity = _as_dict(entities.get(str(_as_dict(item).get("key"))))
                if entity.get("type") == "MARKDOWN" and (embedded := _text(_as_dict(entity.get("data")).get("markdown"))):
                    parts.append(embedded)
            continue
        if not body:
            continue
        if kind == "blockquote":
            body = "\n".join(_quote_lines(body))
        parts.append(prefixes.get(kind, "") + body)
    return "\n\n".join(parts)


def _x_result(url: str, tweet: dict[str, Any], article: str) -> dict[str, Any]:
    by = _by_line(tweet.get("author"))
    title = _line(_as_dict(tweet.get("article")).get("title")) if article else ""
    lines = [f"Posted by {by} at {_fx_date(tweet)}", "", article or _text(tweet.get("text"))]
    quote = _as_dict(tweet.get("quote"))
    if quote:
        lines += ["", f"Quoting {_by_line(quote.get('author'))}:", ""]
        lines += _quote_lines(quote.get("text"))
    result: dict[str, Any] = {"url": url, "title": title or f"{by} on X", "content": "\n".join(lines).strip()}
    images = _photo_urls(tweet.get("media"))
    if images:
        result["images"] = images
    return result


def _photo_urls(media: Any) -> list[str]:
    photos = _as_dict(media).get("photos")
    if not isinstance(photos, list):
        return []
    return [photo["url"] for photo in photos if isinstance(photo, dict) and isinstance(photo.get("url"), str)]


def _by_line(author: Any) -> str:
    author = _as_dict(author)
    screen_name = _line(author.get("screen_name"))
    name = _line(author.get("name")) or screen_name or "unknown"
    return f"{name} (@{screen_name})" if screen_name else name


def _fx_date(tweet: dict[str, Any]) -> str:
    created = tweet.get("created_at")
    if isinstance(created, str) and created:
        try:
            return datetime.strptime(created, _FX_DATE_FORMAT).astimezone(timezone.utc).strftime(_UTC_FORMAT)
        except ValueError:
            return _line(created)
    return _epoch_iso(tweet.get("created_timestamp"))


def _type_name(value: Any) -> str:
    return str(value.get("type")) if isinstance(value, dict) else type(value).__name__


# --- Reddit / Arctic Shift -------------------------------------------------------


async def _arctic_post(client: httpx.AsyncClient, post_id: str) -> dict[str, Any] | None:
    rows = await _arctic_rows(client, "posts/ids", {"ids": f"t3_{post_id}"})
    if rows is None:
        return None
    post = rows[0] if len(rows) == 1 else None
    if not isinstance(post, dict) or post.get("id") != post_id:
        logger.warning("arctic-shift: no archived post t3_%s (%d rows returned)", post_id, len(rows))
        return None
    return post


async def _arctic_comments(client: httpx.AsyncClient, post_id: str) -> list[dict[str, Any]] | None:
    params = {"link_id": f"t3_{post_id}", "limit": str(REDDIT_COMMENT_LIMIT)}
    rows = await _arctic_rows(client, "comments/search", params)
    if rows is None:
        return None
    comments = [row for row in rows if isinstance(row, dict) and isinstance(row.get("body"), str)]
    comments.sort(key=_comment_order)
    return comments[:REDDIT_COMMENT_LIMIT]


async def _arctic_comment_branch(
    client: httpx.AsyncClient, post_id: str, comment_id: str
) -> list[dict[str, Any]] | None:
    rows = await _arctic_rows(client, "comments/tree", {
        "link_id": post_id, "parent_id": f"t1_{comment_id}", "limit": str(REDDIT_COMMENT_LIMIT),
    })
    if rows is None or len(rows) > 1:
        return None
    if not rows:
        # An empty branch can still have its root in the archive's comment index.
        matches = await _arctic_rows(client, "comments/ids", {"ids": comment_id})
        if not matches or len(matches) != 1:
            return None
        rows = [{"kind": "t1", "data": matches[0]}]

    comments = []
    seen: set[str] = set()
    pending = [(rows[0], None)]
    while pending and len(comments) < REDDIT_COMMENT_LIMIT:
        node, parent = pending.pop()
        if not isinstance(node, dict) or node.get("kind") != "t1":
            continue
        row = _as_dict(node.get("data"))
        ident = _text(row.get("id"))
        if (
            not ident or ident in seen or row.get("link_id") != f"t3_{post_id}"
            or (ident != comment_id if parent is None else row.get("parent_id") != parent)
        ):
            continue
        if not comments and not isinstance(row.get("body"), str):
            return None
        seen.add(ident)
        if isinstance(row.get("body"), str):
            comments.append(row)
        listing = _as_dict(_as_dict(row.get("replies")).get("data")).get("children")
        if isinstance(listing, list):
            pending.extend((child, f"t1_{ident}") for child in reversed(listing))
    return comments or None


async def _arctic_rows(client: httpx.AsyncClient, path: str, params: dict[str, str]) -> list[Any] | None:
    data = await _get_json(client, f"{ARCTIC_SHIFT_API}/{path}", source="arctic-shift", params=params)
    if data is None:
        return None
    rows = data.get("data")
    if data.get("error") or not isinstance(rows, list):
        logger.warning("arctic-shift: unexpected payload from /%s: %s", path, str(data.get("error") or data)[:200])
        return None
    return rows


def _comment_order(comment: dict[str, Any]) -> tuple[bool, int, float]:
    score = _int(comment.get("score"))
    created = _number(comment.get("created_utc"))
    # Unknown scores last; ties go to the older comment.
    return score is None, -(score or 0), created if created is not None else float("inf")


def _reddit_result(
    url: str, post: dict[str, Any], comments: list[dict[str, Any]] | None, *, linked_comment: bool = False
) -> dict[str, Any]:
    title = _line(post.get("title")) or f"Reddit post t3_{_line(post.get('id'))}"
    subreddit = _line(post.get("subreddit"))
    header = f"Posted by u/{_line(post.get('author')) or '[unknown]'}"
    header += f" in r/{subreddit}" if subreddit else ""
    header += f" · score {_score_text(post.get('score'))}"
    count = _int(post.get("num_comments"))
    header += f" · {count} comments" if count is not None else ""
    header += f" · {_epoch_iso(post.get('created_utc'))}"
    parts = [f"# {title}", "", header, ""]
    body = _text(post.get("selftext"))
    if body:
        parts += [body, ""]
    parts.append(_snapshot_note(post))
    if comments:
        # The archive hands back a bounded page of comments, not the thread's top ones: this sorts
        # what was fetched, so the header does not claim to show the best comments of the thread.
        heading = "Linked comment and archived replies" if linked_comment else f"Comments ({len(comments)} shown, by score)"
        parts += ["", f"## {heading}", ""]
        for comment in comments:
            author = _line(comment.get("author")) or "[unknown]"
            parts.append(f"**u/{author}** (score {_score_text(comment.get('score'))})")
            parts.append("")
            parts += _quote_lines(comment["body"])
            parts.append("")
    elif comments is None:
        parts += ["", "Comments are unavailable from the archive."]
    return {"url": url, "title": title, "content": "\n".join(parts).strip()}


def _snapshot_note(post: dict[str, Any]) -> str:
    meta = _as_dict(post.get("_meta"))
    captured = [
        value
        for value in (_number(meta.get("retrieved_2nd_on")), _number(post.get("retrieved_on")))
        if value is not None
    ]
    detail = f"captured {_epoch_iso(max(captured))}" if captured else "capture time unknown"
    return f"Archived snapshot from Arctic Shift ({detail}). Scores and comment counts are as of capture."


# --- shared helpers --------------------------------------------------------------


def _quote_lines(text: Any) -> list[str]:
    return [f"> {line}" if line else ">" for line in (_text(text).splitlines() or [""])]


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _line(value: Any) -> str:
    """Single-line field (names, titles, handles): newlines must not forge markdown structure."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: Any) -> int | float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def _score_text(value: Any) -> str:
    score = _int(value)
    return str(score) if score is not None else "unknown"


def _epoch_iso(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "unknown date"
    try:
        return datetime.fromtimestamp(number, timezone.utc).strftime(_UTC_FORMAT)
    except (OverflowError, OSError, ValueError):
        return "unknown date"
