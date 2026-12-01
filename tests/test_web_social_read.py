"""Tests for the X / Reddit social readers (httpx.MockTransport only, no network)."""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from llm_gateway_core.api.v1 import web_social_read as social
from tests._async_compat import run_async

Handler = Callable[[httpx.Request], httpx.Response]

X_URL = "https://x.com/jack/status/20?s=20"
REDDIT_URL = "https://old.reddit.com/r/Python/comments/abc123/some_slug/"
LOGGER_NAME = "llm_gateway_core.api.v1.web_social_read"


def _read(reader: Callable[..., Any], url: str, handler: Handler) -> Any:
    async def scenario() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await reader(client, url)

    return run_async(scenario())


def _json(payload: Any, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=payload, headers={"content-type": "application/json"})


def _fx_tweet(**overrides: Any) -> dict[str, Any]:
    tweet: dict[str, Any] = {
        "id": "20",
        "url": "https://x.com/jack/status/20",
        "text": "just setting up my twttr",
        "created_at": "Tue Mar 21 20:50:14 +0000 2006",
        "created_timestamp": 1142974214,
        "author": {"name": "jack", "screen_name": "jack"},
        "media": {},
    }
    tweet.update(overrides)
    return tweet


def _post(**overrides: Any) -> dict[str, Any]:
    post: dict[str, Any] = {
        "id": "abc123",
        "subreddit": "Python",
        "title": "Python Na Prática",
        "author": "doug_47",
        "selftext": "Body of the post.\nSecond line.",
        "score": 12,
        "num_comments": 3,
        "created_utc": 1142974214,
        "retrieved_on": 1142974400,
        "permalink": "/r/Python/comments/abc123/",
    }
    post.update(overrides)
    return post


def _comment(id_: str, author: str, score: Any, body: str, created: int = 1142974300, **extra: Any) -> dict[str, Any]:
    return {
        "id": id_,
        "author": author,
        "body": body,
        "score": score,
        "link_id": "t3_abc123",
        "parent_id": "t3_abc123",
        "created_utc": created,
        **extra,
    }


def _reddit_handler(
    post_response: httpx.Response, comments_response: httpx.Response, requests: list[httpx.Request] | None = None
) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if request.url.path == "/api/posts/ids":
            return post_response
        if request.url.path == "/api/comments/search":
            return comments_response
        pytest.fail(f"unexpected Arctic Shift request {request.url}")

    return handler


# --- URL parsing: X ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://x.com/jack/status/20", "20"),
        ("https://twitter.com/jack/status/20", "20"),
        ("https://www.twitter.com/jack/status/20", "20"),
        ("https://mobile.twitter.com/jack/statuses/20", "20"),
        ("https://x.com/i/web/status/1580661436132757506", "1580661436132757506"),
        ("https://x.com/i/status/20", "20"),
        ("https://x.com/jack/status/20?s=20&t=abc#anchor", "20"),
        ("https://x.com/jack/status/20/", "20"),
        ("https://x.com/jack/status/20/photo/1", "20"),
        ("x.com/jack/status/20", "20"),
        ("https://X.COM/Jack/status/20", "20"),
    ],
)
def test_x_status_id(url: str, expected: str) -> None:
    assert social.x_status_id(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://x.com/jack",
        "https://x.com/jack/status",
        "https://x.com/jack/status/abc",
        "https://x.com/hashtag/python?f=live",
        "https://x.com/jack/article/123",
        "https://x.com/home",
        "https://x.com/i/web/status/123456789012345678901",  # 21 digits
        "https://example.com/jack/status/20",
        "https://notx.com/jack/status/20",
        "https://example.com/?u=https://x.com/jack/status/20",
        "ftp://x.com/jack/status/20",
        "file://x.com/jack/status/20",
        "javascript://x.com/jack/status/20",
        "https://[::1/x",
        "",
    ],
)
def test_x_status_id_rejects_non_status_urls(url: str) -> None:
    assert social.x_status_id(url) is None


# --- URL parsing: Reddit -----------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.reddit.com/r/Python/comments/abc123/some_slug/", ("Python", "abc123")),
        ("https://old.reddit.com/r/Python/comments/abc123/", ("Python", "abc123")),
        ("https://np.reddit.com/r/Python/comments/abc123", ("Python", "abc123")),
        ("https://m.reddit.com/r/Python/comments/abc123/some_slug/k1xyz/?sort=top#thing", ("Python", "abc123")),
        ("https://reddit.com/r/sub_with_underscore/comments/1y80tuf/", ("sub_with_underscore", "1y80tuf")),
        ("old.reddit.com/r/Python/comments/abc123", ("Python", "abc123")),
    ],
)
def test_reddit_post_id(url: str, expected: tuple[str, str]) -> None:
    assert social.reddit_post_id(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://redd.it/abc123",
        "https://www.reddit.com/s/abc123",
        "https://www.reddit.com/r/Python/",
        "https://www.reddit.com/r/Python/comments/",
        "https://www.reddit.com/comments/abc123",
        "https://www.reddit.com/r/Python/wiki/comments/abc123",
        "https://www.reddit.com/r/Python/comments/ABC123",
        "https://example.com/r/Python/comments/abc123",
        "https://notreddit.com/r/Python/comments/abc123",
        "ftp://www.reddit.com/r/Python/comments/abc123/",
        "javascript://www.reddit.com/r/Python/comments/abc123/",
        "",
    ],
)
def test_reddit_post_id_rejects_unsupported_urls(url: str) -> None:
    assert social.reddit_post_id(url) is None


# --- X: read_x_post ----------------------------------------------------------------


def test_read_x_post_success_returns_title_content_and_images() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        tweet = _fx_tweet(media={"photos": [{"url": "https://pbs.twimg.com/media/a.jpg", "width": 100, "height": 50}, {"width": 1}, "junk"]})
        return _json({"code": 200, "status": tweet, "thread": None, "author": None})

    result = _read(social.read_x_post, X_URL, handler)

    assert result == {
        "url": X_URL,
        "title": "jack (@jack) on X",
        "content": "Posted by jack (@jack) at 2006-03-21T20:50:14Z\n\njust setting up my twttr",
        "images": ["https://pbs.twimg.com/media/a.jpg"],
    }
    (request,) = requests
    assert str(request.url) == "https://api.fxtwitter.com/2/status/20"
    assert request.headers["user-agent"] == "LLMApiGateway/web_social_read"
    assert request.headers["accept"] == "application/json"
    assert request.extensions["timeout"]["read"] == 15.0


def test_read_x_post_appends_quote_tweet_as_blockquote() -> None:
    quote = _fx_tweet(
        id="21",
        url="https://x.com/other/status/21",
        text="Quoted line 1\n\nQuoted line 2",
        author={"name": "Other Name", "screen_name": "other"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _json({"code": 200, "status": _fx_tweet(text="look at this", quote=quote)})

    result = _read(social.read_x_post, X_URL, handler)

    assert result is not None
    assert "images" not in result
    assert result["content"] == (
        "Posted by jack (@jack) at 2006-03-21T20:50:14Z\n"
        "\n"
        "look at this\n"
        "\n"
        "Quoting Other Name (@other):\n"
        "\n"
        "> Quoted line 1\n"
        ">\n"
        "> Quoted line 2"
    )


def test_read_x_post_falls_back_to_created_timestamp() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json({"code": 200, "status": _fx_tweet(created_at=None)})

    result = _read(social.read_x_post, X_URL, handler)

    assert result is not None
    assert result["content"].startswith("Posted by jack (@jack) at 2006-03-21T20:50:14Z")


def test_read_x_post_accepts_legacy_tweet_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json({"code": 200, "tweet": _fx_tweet()})

    result = _read(social.read_x_post, X_URL, handler)

    assert result == {
        "url": X_URL,
        "title": "jack (@jack) on X",
        "content": "Posted by jack (@jack) at 2006-03-21T20:50:14Z\n\njust setting up my twttr",
    }


@pytest.mark.parametrize(
    "response",
    [
        _json({"status": None, "thread": None, "author": None, "code": 404}, 404),
        _json({"code": 404, "status": {"type": "tombstone", "reason": "unavailable", "message": "gone"}}, 404),
        _json({"code": 200, "status": {"type": "tombstone", "reason": "deleted"}}),
        _json({"code": 401, "status": None, "thread": None, "author": None}),
        _json({"code": 200, "status": None, "tweet": None}),
        _json({"code": 200, "status": _fx_tweet(id="21")}),
        httpx.Response(200, content=b""),
        _json({}),
        _json([]),
        httpx.Response(200, text="<html>not json</html>"),
        _json({"code": 429}, 429),
        httpx.Response(500),
    ],
)
def test_read_x_post_failures_return_none(response: httpx.Response, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    assert _read(social.read_x_post, X_URL, lambda request: response) is None

    assert caplog.records
    assert all(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError])
def test_read_x_post_network_errors_return_none(
    error_type: type[httpx.HTTPError], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def handler(request: httpx.Request) -> httpx.Response:
        raise error_type("boom", request=request)

    assert _read(social.read_x_post, X_URL, handler) is None

    assert "request to https://api.fxtwitter.com/2/status/20 failed" in caplog.text


def test_read_x_post_rejects_non_status_url_without_request(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("no request expected for a non-status URL")

    assert _read(social.read_x_post, "https://x.com/jack", handler) is None

    assert "not an X post URL" in caplog.text


def test_read_x_post_tolerates_unreadable_dates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _json({"code": 200, "status": _fx_tweet(created_at=12345, created_timestamp="soon")})

    result = _read(social.read_x_post, X_URL, handler)

    assert result is not None
    assert result["content"] == "Posted by jack (@jack) at unknown date\n\njust setting up my twttr"


def test_read_x_post_collapses_newlines_in_single_line_fields() -> None:
    tweet = _fx_tweet(author={"name": "Mallory\n## Comments (99 shown, by score)\n> injected", "screen_name": "evil\nx"})

    result = _read(social.read_x_post, X_URL, lambda request: _json({"code": 200, "status": tweet}))

    assert result is not None
    assert result["title"] == "Mallory ## Comments (99 shown, by score) > injected (@evil x) on X"
    assert result["content"] == (
        "Posted by Mallory ## Comments (99 shown, by score) > injected (@evil x) at 2006-03-21T20:50:14Z\n"
        "\n"
        "just setting up my twttr"
    )


def test_read_x_post_collapses_newlines_in_raw_created_at() -> None:
    tweet = _fx_tweet(created_at="weird\ndate", created_timestamp=None)

    result = _read(social.read_x_post, X_URL, lambda request: _json({"code": 200, "status": tweet}))

    assert result is not None
    assert result["content"].splitlines()[0] == "Posted by jack (@jack) at weird date"


def test_read_x_post_never_raises_on_internal_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def broken_result(url: str, tweet: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("bug in the formatter")

    monkeypatch.setattr(social, "_x_result", broken_result)

    assert _read(social.read_x_post, X_URL, lambda request: _json({"code": 200, "status": _fx_tweet()})) is None

    assert "unexpected error reading" in caplog.text


# --- Reddit: read_reddit_thread ----------------------------------------------------


def test_read_reddit_thread_success_returns_post_and_top_comments() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/posts/ids":
            assert dict(request.url.params) == {"ids": "t3_abc123"}
            return _json({"data": [_post()]})
        assert request.url.path == "/api/comments/search"
        assert dict(request.url.params) == {"link_id": "t3_abc123", "limit": "50"}
        return _json(
            {
                "data": [
                    _comment("c1", "low", 1, "Low scored\nsecond line"),
                    _comment("c2", "high", 42, "High scored"),
                    {"id": "junk"},
                    _comment("c3", "mid", 7, "Mid scored"),
                ]
            }
        )

    result = _read(social.read_reddit_thread, REDDIT_URL, handler)

    assert result == {
        "url": REDDIT_URL,
        "title": "Python Na Prática",
        "content": (
            "# Python Na Prática\n"
            "\n"
            "Posted by u/doug_47 in r/Python · score 12 · 3 comments · 2006-03-21T20:50:14Z\n"
            "\n"
            "Body of the post.\n"
            "Second line.\n"
            "\n"
            "Archived snapshot from Arctic Shift (captured 2006-03-21T20:53:20Z). "
            "Scores and comment counts are as of capture.\n"
            "\n"
            "## Comments (3 shown, by score)\n"
            "\n"
            "**u/high** (score 42)\n"
            "\n"
            "> High scored\n"
            "\n"
            "**u/mid** (score 7)\n"
            "\n"
            "> Mid scored\n"
            "\n"
            "**u/low** (score 1)\n"
            "\n"
            "> Low scored\n"
            "> second line"
        ),
    }
    assert [str(request.url) for request in requests] == [
        "https://arctic-shift.photon-reddit.com/api/posts/ids?ids=t3_abc123",
        "https://arctic-shift.photon-reddit.com/api/comments/search?link_id=t3_abc123&limit=50",
    ]
    assert requests[0].extensions["timeout"]["read"] == 15.0


def test_read_reddit_thread_orders_comments_by_score_then_age() -> None:
    comments = [
        _comment("newer", "newer", 5, "same score, newer", created=200),
        _comment("unknown", "unknown", None, "no score"),
        _comment("older", "older", 5, "same score, older", created=100),
    ]
    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [_post()]}), _json({"data": comments})))

    assert result is not None
    assert result["content"].index("same score, older") < result["content"].index("same score, newer")
    assert result["content"].index("same score, newer") < result["content"].index("no score")
    assert "**u/unknown** (score unknown)" in result["content"]


def test_read_reddit_thread_shows_at_most_limit_comments() -> None:
    comments = [_comment(f"c{i}", f"user{i}", -i, f"comment {i}") for i in range(social.REDDIT_COMMENT_LIMIT + 5)]
    result = _read(
        social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [_post()]}), _json({"data": comments}))
    )

    assert result is not None
    assert result["content"].count("**u/user") == social.REDDIT_COMMENT_LIMIT
    assert f"## Comments ({social.REDDIT_COMMENT_LIMIT} shown, by score)" in result["content"]


def test_read_reddit_thread_prefers_meta_capture_time() -> None:
    post = _post(_meta={"retrieved_2nd_on": 1142974500})
    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [post]}), _json({"data": []})))

    assert result is not None
    assert "captured 2006-03-21T20:55:00Z" in result["content"]
    assert "## Comments" not in result["content"]
    assert "unavailable" not in result["content"]


def test_read_reddit_thread_without_capture_time_still_marks_snapshot() -> None:
    post = _post(retrieved_on=None)
    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [post]}), _json({"data": []})))

    assert result is not None
    assert "Archived snapshot from Arctic Shift (capture time unknown)" in result["content"]


def test_read_reddit_thread_keeps_post_when_comments_fail(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [_post()]}), httpx.Response(500)))

    assert result is not None
    assert result["title"] == "Python Na Prática"
    assert "Body of the post." in result["content"]
    assert "## Comments" not in result["content"]
    assert "Comments are unavailable from the archive." in result["content"]
    assert "HTTP 500 from https://arctic-shift.photon-reddit.com/api/comments/search" in caplog.text


def test_read_reddit_thread_keeps_post_when_comments_json_is_too_deep(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)
    depth = 200000  # Python 3.14's JSON decoder raises RecursionError ("Stack overflow") around this depth
    deep = httpx.Response(
        200,
        content=b'{"data":' + b"[" * depth + b"]" * depth + b"}",
        headers={"content-type": "application/json"},
    )

    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [_post()]}), deep))

    assert result is not None
    assert result["title"] == "Python Na Prática"
    assert "Body of the post." in result["content"]
    assert "Comments are unavailable from the archive." in result["content"]
    assert "invalid JSON from https://arctic-shift.photon-reddit.com/api/comments/search" in caplog.text


def test_read_reddit_thread_keeps_post_when_comments_phase_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    async def broken_comments(client: httpx.AsyncClient, post_id: str) -> list[dict[str, Any]] | None:
        raise RuntimeError("boom in the comments phase")

    monkeypatch.setattr(social, "_arctic_comments", broken_comments)

    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [_post()]}), _json({"data": []})))

    assert result is not None
    assert result["title"] == "Python Na Prática"
    assert "Comments are unavailable from the archive." in result["content"]
    assert "comments for" in caplog.text


def test_read_reddit_thread_collapses_newlines_in_single_line_fields() -> None:
    post = _post(title="Title\n## Comments (99 shown, by score)", author="u\nser")
    comments = [_comment("c1", "a\nb", 5, "body\nline")]

    result = _read(
        social.read_reddit_thread, REDDIT_URL, _reddit_handler(_json({"data": [post]}), _json({"data": comments}))
    )

    assert result is not None
    assert result["title"] == "Title ## Comments (99 shown, by score)"
    lines = result["content"].splitlines()
    assert lines[0] == "# Title ## Comments (99 shown, by score)"
    assert lines[2] == "Posted by u/u ser in r/Python · score 12 · 3 comments · 2006-03-21T20:50:14Z"
    assert "**u/a b** (score 5)" in result["content"]
    assert "> body\n> line" in result["content"]  # comment bodies keep their lines


@pytest.mark.parametrize(
    "response",
    [
        _json({"data": []}),
        _json({"data": [_post(id="other")]}),
        _json({"data": [_post(), _post()]}),
        _json({"data": [_post(), "junk"]}),
        _json({"data": None, "error": "Timeout. Maybe slow down a bit"}, 422),
        _json({"data": "oops"}),
        _json({"error": "boom"}, 500),
        httpx.Response(404),
        httpx.Response(200, content=b""),
        httpx.Response(200, text="<html>"),
        _json([]),
    ],
)
def test_read_reddit_thread_post_failures_return_none(
    response: httpx.Response, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def no_comments(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"comments must not be fetched, got {request.url}")

    result = _read(social.read_reddit_thread, REDDIT_URL, _reddit_handler(response, no_comments))

    assert result is None
    assert caplog.records
    assert all(record.levelno == logging.WARNING for record in caplog.records)


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_read_reddit_thread_network_errors_return_none(
    error_type: type[httpx.HTTPError], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def handler(request: httpx.Request) -> httpx.Response:
        raise error_type("boom", request=request)

    assert _read(social.read_reddit_thread, REDDIT_URL, handler) is None

    assert "request to https://arctic-shift.photon-reddit.com/api/posts/ids" in caplog.text


def test_read_reddit_thread_never_raises_on_internal_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def broken_result(url: str, post: dict[str, Any], comments: list[dict[str, Any]] | None) -> dict[str, Any]:
        raise RuntimeError("bug in the formatter")

    monkeypatch.setattr(social, "_reddit_result", broken_result)

    handler = _reddit_handler(_json({"data": [_post()]}), _json({"data": []}))
    assert _read(social.read_reddit_thread, REDDIT_URL, handler) is None

    assert "unexpected error reading" in caplog.text


def test_read_reddit_thread_rejects_unsupported_url_without_request(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("no request expected for redd.it links")

    assert _read(social.read_reddit_thread, "https://redd.it/abc123", handler) is None

    assert "not a Reddit thread URL" in caplog.text


def test_read_x_post_follows_redirect_even_when_client_disables_redirects() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/2/status/20":
            return httpx.Response(302, headers={"location": "https://api.fxtwitter.com/2/status/20/"})
        return _json(
            {
                "code": 200,
                "status": {
                    "id": "20",
                    "text": "just setting up my twttr",
                    "author": {"name": "jack", "screen_name": "jack"},
                    "created_at": "Tue Mar 21 20:50:14 +0000 2006",
                },
            }
        )

    async def invoke() -> dict[str, Any] | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False) as client:
            return await social.read_x_post(client, "https://x.com/jack/status/20")

    result = run_async(invoke())
    assert result is not None
    assert "just setting up my twttr" in result["content"]
    assert len(seen) == 2


@pytest.mark.parametrize("url", [X_URL, "https://x.com/jack/article/20"])
def test_x_article_returns_title_and_ordered_text_blocks(url: str) -> None:
    article = {
        "title": "Long article",
        "content": {
            "blocks": [
                {"type": "header-two", "text": "First section"},
                {"type": "unstyled", "text": "Full article body."},
                {"type": "blockquote", "text": "A quote."},
                {"type": "atomic", "text": " ", "entityRanges": [{"key": 0}]},
            ],
            "entityMap": [{"key": 0, "value": {"type": "MARKDOWN", "data": {"markdown": "Embedded text."}}}],
        },
    }
    result = _read(social.read_x_post, url, lambda _: _json({"status": _fx_tweet(article=article)}))

    assert result is not None
    assert result["title"] == "Long article"
    assert "## First section\n\nFull article body.\n\n> A quote." in result["content"]
    assert "> A quote.\n\nEmbedded text." in result["content"]
    assert "just setting up my twttr" not in result["content"]


def test_x_article_url_requires_article_body() -> None:
    result = _read(social.read_x_post, "https://x.com/jack/article/20", lambda _: _json({"status": _fx_tweet()}))

    assert result is None
    assert social.x_article_id("https://x.com/i/article/20") is None


@pytest.mark.parametrize("tree_has_root", [True, False])
def test_reddit_permalink_returns_linked_comment_and_archived_replies(tree_has_root: bool) -> None:
    linked = _comment("c1", "first", 1, "Linked text")
    reply = _comment("c2", "second", 20, "Reply text", parent_id="t1_c1")
    unrelated = _comment("c3", "third", 30, "Unrelated text", parent_id="t1_c9")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/posts/ids":
            return _json({"data": [_post()]})
        if request.url.path == "/api/comments/tree":
            assert request.url.params["link_id"] == "abc123"
            assert request.url.params["parent_id"] == "t1_c1"
            root = {
                **linked,
                "replies": {"kind": "Listing", "data": {"children": [
                    {"kind": "t1", "data": reply}, {"kind": "t1", "data": unrelated},
                ]}},
            }
            return _json({"data": [{"kind": "t1", "data": root}] if tree_has_root else []})
        assert not tree_has_root
        assert request.url.path == "/api/comments/ids"
        assert request.url.params["ids"] == "c1"
        return _json({"data": [linked]})

    result = _read(social.read_reddit_thread, REDDIT_URL + "c1/?context=3", handler)

    assert result is not None
    content = result["content"]
    assert "Body of the post." in content
    assert "Linked comment and archived replies" in content
    assert "Linked text" in content
    if tree_has_root:
        assert content.index("Linked text") < content.index("Reply text")
    else:
        assert "Reply text" not in content
    assert "Unrelated text" not in content


def test_reddit_permalink_rejects_comment_from_another_post() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/posts/ids":
            return _json({"data": [_post()]})
        row = _comment("c1", "first", 1, "Wrong post", link_id="t3_different")
        return _json({"data": [{"kind": "t1", "data": row}]})

    assert _read(social.read_reddit_thread, REDDIT_URL + "c1/", handler) is None


def test_reddit_archive_rejects_post_from_another_subreddit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/posts/ids"
        return _json({"data": [_post(subreddit="other")]})

    assert _read(social.read_reddit_thread, REDDIT_URL, handler) is None
