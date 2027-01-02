"""R5.8 contracts for the Gateway Docs i18n migration."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def _leaf_keys(value: object, prefix: str = "") -> set[str]:
    if not isinstance(value, dict):
        return set()
    result: set[str] = set()
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, str):
            result.add(path)
        else:
            result.update(_leaf_keys(child, path))
    return result


def _function_body(source: str, signature: str) -> str:
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[opening + 1 : index]
    raise AssertionError(f"Unclosed JavaScript function: {signature}")


def test_docs_catalogs_and_html_cover_page_prose() -> None:
    english = json.loads(
        (ROOT / "static/locales/en/docs.json").read_text(encoding="utf-8")
    )
    russian = json.loads(
        (ROOT / "static/locales/ru/docs.json").read_text(encoding="utf-8")
    )
    required = {
        "page.documentTitle",
        "page.heading",
        "page.leadBeforeModel",
        "page.leadAfterModel",
        "tabs.api",
        "tabs.freeTier",
        "labels.required",
        "labels.optional",
        "labels.response",
        "sections.audio.llmEnhance",
        "catalog.loading",
        "catalog.ready",
        "catalog.unavailable",
        "catalog.errorHint",
        "catalog.empty",
        "catalog.groups.chat.title",
        "catalog.groups.chat.hint",
        "catalog.groups.vision.title",
        "catalog.groups.vision.hint",
        "catalog.groups.videoInput.title",
        "catalog.groups.videoInput.hint",
        "toc.onevision",
        "sections.onevision.heading",
        "sections.onevision.intro",
        "sections.onevision.chat",
        "sections.onevision.upload",
        "sections.onevision.limits",
        "sections.onevision.sampling",
        "catalog.groups.webDeepResearch.title",
        "catalog.groups.webDeepResearch.hint",
        "freeTier.loading",
        "freeTier.unavailable",
        "freeTier.errorHint",
    }

    assert _leaf_keys(english) == _leaf_keys(russian)
    assert required <= _leaf_keys(english)

    html = (ROOT / "static/gateway-docs.html").read_text(encoding="utf-8")
    assert html.count("data-docs-api-base") == 19
    assert html.count('data-i18n="docs:') >= 120
    assert 'data-i18n="docs:page.heading"' in html
    assert 'data-i18n-aria-label="docs:tabs.ariaLabel"' in html
    assert 'id="catalogStatusDetail"' in html
    assert 'id="freeTierStatusDetail"' in html
    assert html.count("data-i18n-raw-detail") == 2
    speech_section = html.split("<h3>POST /v1/audio/speech</h3>", 1)[1].split(
        "</article>", 1
    )[0]
    assert "<code>llm_enhance</code>" in speech_section
    assert 'data-i18n="docs:sections.audio.llmEnhance"' in speech_section

    for language, translations in (("ru", russian), ("en", english)):
        for key in ("guideRussian", "guideEnglish"):
            assert f'data-i18n="docs:sections.audio.sfx.{key}"' in html
            assert translations["sections"]["audio"]["sfx"][key], language


def test_docs_locale_rerender_uses_snapshot_without_refetching_or_rebuilding() -> None:
    source = (ROOT / "static/gateway-docs.js").read_text(encoding="utf-8")
    locale_body = _function_body(source, "function rerenderLocale()")
    catalog_locale_body = _function_body(source, "function renderCatalogLocale()")

    assert source.count('apiFetch("/v1/ui/docs/models")') == 1
    assert "const catalogState =" in source
    assert "i18n.subscribe(rerenderLocale)" in source
    assert "renderCatalogLocale()" in locale_body
    assert "renderTransportWarning()" in locale_body
    assert "loadFreeTierDoc(null, uiState)" in locale_body
    assert "dataset.catalogGroup" in source

    for forbidden in (
        "loadCatalog(",
        "apiFetch(",
        "renderCatalog(",
        "replaceChildren(",
        ".innerHTML",
    ):
        assert forbidden not in locale_body + catalog_locale_body


def test_docs_preserve_technical_examples_and_separate_raw_errors() -> None:
    html = (ROOT / "static/gateway-docs.html").read_text(encoding="utf-8")
    source = (ROOT / "static/gateway-docs.js").read_text(encoding="utf-8")
    # Keep the original examples unchanged; new sections have their own tests.
    html = re.sub(r'<section id="decisions".*?</section>', "", html, flags=re.DOTALL)
    html = re.sub(r'<article class="service-card" id="neuraldeep-music-docs".*?</article>', "", html, flags=re.DOTALL)
    voice = re.search(r'<article class="service-card" id="miocodec-v2".*?</article>', html, re.DOTALL)
    assert voice
    for token in ("/v1/audio/voice-conversions", "model=llmgateway/miocodec-v2", "source=@speech.mp3", "reference=@voice.wav", "audio/mpeg", "converted.mp3"):
        assert token in voice.group()
    html = html.replace(voice.group(), "")
    onevision = re.search(r'<section id="onevision".*?</section>', html, re.DOTALL)
    assert onevision
    for token in ('/chat/completions', '"stream": False', 'data:image/jpeg;base64,', 'data:video/mp4;base64,',
                  '/v1/video/analyze', 'model=llmgateway/onevision', 'file=@clip.mp4', 'max_tokens=256'):
        assert token in onevision.group()
    assert 'key: "vision"' in source and 'key: "video_input"' in source
    html = html.replace(onevision.group(), "")
    blocks = re.findall(
        r'<pre tabindex="0"><code>(.*?)</code></pre>',
        html,
        re.DOTALL,
    )

    jina_blocks = [block for block in blocks if "/jina/" in block]
    assert len(jina_blocks) == 2
    assert 'Accept: application/json' in jina_blocks[0]
    blocks = [block for block in blocks if "/jina/" not in block]
    assert html.count('<pre tabindex="0"><code>') == len(blocks) + len(jina_blocks)
    upscaler, = [block for block in blocks if 'llmgateway/ai-upscaler' in block]
    for token in ('data-docs-api-base></span>/videos', '"video_url"', '"resolution": "4k"'):
        assert token in upscaler
    blocks.remove(upscaler)
    assert len(blocks) == 8
    assert (
        sha256("\n\0\n".join(blocks).encode()).hexdigest()
        == "d5502763ab60f44bd5824950b9f72b1dbb0d3911d3c2dd814af74552e121a561"
    )
    assert "rawDetailElement: catalogStatusDetail" in source
    assert "rawDetailElement: freeTierStatusDetail" in source
    assert 'i18n.t("docs:freeTier.unavailable")' in source
    assert 'i18n.t("docs:freeTier.unavailable", { error:' not in source


def test_docs_optional_parameter_labels_use_accessible_text_color() -> None:
    css = (ROOT / "static/gateway-docs.css").read_text(encoding="utf-8")

    assert ".param-label {" in css
    assert "color: var(--text);" in css
    assert "body.dark-mode .param-label {\n    color: var(--text);\n}" in css


def test_music_docs_cover_parameters_and_playground_limits_in_both_locales() -> None:
    html = (ROOT / "static/gateway-docs.html").read_text(encoding="utf-8")
    music_section = html.split('id="neuraldeep-music-docs"', 1)[1].split("</article>", 1)[0]
    parameters = {
        "input", "lyrics", "vocal_language", "audio_duration", "bpm", "key_scale",
        "time_signature", "seed", "response_format", "batch_size",
    }
    assert "llmgateway/music" in music_section
    assert "/v1/audio/speech" in music_section
    assert "--output music.mp3" in music_section
    for parameter in parameters:
        assert f"<code>{parameter}</code>" in music_section
        assert f'data-i18n="docs:sections.audio.music.{parameter}"' in music_section
    for locale in ("ru", "en"):
        catalog = json.loads((ROOT / f"static/locales/{locale}/docs.json").read_text(encoding="utf-8"))
        music = catalog["sections"]["audio"]["music"]
        assert parameters <= music.keys()
        assert "360" in music["intro"]
        assert "504" in music["intro"]
        assert "Playground" in music["playground"]
        assert "API" in music["playground"]
        assert "lyrics" in music["playground"]


def test_api_key_rate_limit_labels_explain_units():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "static" / "locales"
    for locale, rpm, tpm in (("ru", "запросов в минуту", "токенов в минуту"),
                             ("en", "requests per minute", "tokens per minute")):
        fields = json.loads((root / locale / "api_keys.json").read_text())["modal"]["fields"]
        assert rpm in fields["rpm"]
        assert tpm in fields["tpm"]
