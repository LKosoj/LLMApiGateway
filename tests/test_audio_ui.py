import os

import pytest
from playwright.sync_api import Page, expect

from tests.ui_server_helpers import (
    create_authenticated_session,
    get_free_port,
    isolated_gateway_process,
    wait_for_gateway,
)


pytestmark = pytest.mark.browser
FALLBACK_ETAG = f'"fallback_rules:sha256:{"a" * 64}"'


@pytest.fixture(scope="function")
def server():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        providers_path = temp_path / "providers.json"
        fallback_rules_path = temp_path / "models_fallback_rules.json"
        operation_rules_path = temp_path / "models_operation_rules.json"
        fusion_rules_path = temp_path / "models_fusion_rules.json"

        providers_path.write_text(
            (
                '[{"openai": {"baseUrl": "http://api.openai.com", "apikey": "key"}}, '
                '{"nvidia": {"baseUrl": "https://integrate.api.nvidia.com/v1", "apikey": "nvidia-key"}}]'
            ),
            encoding="utf-8",
        )
        fallback_rules_path.write_text("[]", encoding="utf-8")
        operation_rules_path.write_text(
            '{"embeddings": [], "rerank": [], "images_generations": [], "images_edits": []}',
            encoding="utf-8",
        )
        fusion_rules_path.write_text("[]", encoding="utf-8")

        env = os.environ.copy()
        env["GATEWAY_API_KEY"] = "test-key"
        env["FALLBACK_PROVIDER"] = "openai"
        env["PROVIDERS_FILENAME"] = str(providers_path)
        env["FALLBACK_RULES_FILENAME"] = str(fallback_rules_path)
        env["OPERATION_RULES_FILENAME"] = str(operation_rules_path)
        env["FUSION_RULES_FILENAME"] = str(fusion_rules_path)
        port = get_free_port()
        env["GATEWAY_PORT"] = str(port)
        env["LOG_LEVEL"] = "DEBUG"
        base_url = f"http://localhost:{port}"

        with isolated_gateway_process(env=env, temp_path=temp_path) as proc:
            wait_for_gateway(base_url, proc)
            yield base_url


def expand_first_card(page: Page, container_selector: str) -> None:
    card = page.locator(f"{container_selector} .rule-card").first
    card_classes = card.get_attribute("class") or ""
    if "collapsed" in card_classes.split():
        card.locator(".accordion-toggle").click()


def test_audio_tab_is_visible(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])

    page.goto(f"{server}/v1/ui/rules-editor")

    audio_tab = page.locator('[data-entity-target="audio"]')
    expect(audio_tab).to_be_visible()
    expect(audio_tab).to_have_text("Audio")


def test_create_and_save_audio_speech_route(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])

    page.route(
        "**/v1/config/models-rules/structured",
        lambda route: route.fulfill(
            json={"rules": [], "providers": ["openai"]},
            headers={"ETag": FALLBACK_ETAG},
        ),
    )
    page.route(
        "**/v1/config/providers/openai/models",
        lambda route: route.fulfill(json={"provider": "openai", "models": [{"id": "tts-1"}]}),
    )

    page.goto(f"{server}/v1/ui/rules-editor")
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    page.click("#addAudioSpeechButton")
    expect(page.locator("#audioSpeechList .add-fallback-button")).to_have_text("Add Route")
    expect(page.locator("#audioSpeechList .fallback-row-actions .danger-button")).to_have_text("Remove Route")
    page.fill("#audioSpeechList .gateway-model-input", "my-tts-model")
    page.select_option("#audioSpeechList .provider-select", "openai")
    page.fill("#audioSpeechList .model-input", "tts-1")
    page.fill("#audioSpeechList .target-path-input", "/audio/speech")
    page.locator("#audioSpeechList details.advanced-options summary").click()
    page.fill("#audioSpeechList .voices-target-path-input", "/voices")
    page.select_option("#audioSpeechList .voice-input-select", "manual")
    page.fill("#audioSpeechList .retry-delay-input", "0.5")
    page.fill("#audioSpeechList .retry-count-input", "1")
    page.fill("#audioSpeechList .custom-body-params-input", '{"voice": "alloy"}')

    page.click("#saveButton")
    expect(page.locator("#messageArea")).to_contain_text("updated successfully")

    page.reload()
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    assert "collapsed" in (page.locator("#audioSpeechList .rule-card").first.get_attribute("class") or "")
    expand_first_card(page, "#audioSpeechList")
    expect(page.locator("#audioSpeechList .gateway-model-input")).to_have_value("my-tts-model")
    expect(page.locator("#audioSpeechList .target-path-input")).to_have_value("/audio/speech")
    page.locator("#audioSpeechList details.advanced-options summary").click()
    expect(page.locator("#audioSpeechList .voices-target-path-input")).to_have_value("/voices")
    expect(page.locator("#audioSpeechList .voice-input-select")).to_have_value("manual")
    expect(page.locator("#audioSpeechList .retry-delay-input")).to_have_value("0.5")
    expect(page.locator("#audioSpeechList .retry-count-input")).to_have_value("1")
    expect(page.locator("#audioSpeechList .custom-body-params-input")).to_have_value('{\n  "voice": "alloy"\n}')


def test_create_and_save_audio_transcription_route(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])

    page.route(
        "**/v1/config/models-rules/structured",
        lambda route: route.fulfill(
            json={"rules": [], "providers": ["openai"]},
            headers={"ETag": FALLBACK_ETAG},
        ),
    )
    page.route(
        "**/v1/config/providers/openai/models",
        lambda route: route.fulfill(
            json={"provider": "openai", "models": [{"id": "gpt-4o-mini-transcribe"}]}
        ),
    )

    page.goto(f"{server}/v1/ui/rules-editor")
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    page.click("#addAudioTranscriptionButton")
    expect(page.locator("#audioTranscriptionsList .add-fallback-button")).to_have_text("Add Fallback Route")
    expect(page.locator("#audioTranscriptionsList .fallback-row-actions .danger-button")).to_have_text(
        "Remove Route"
    )
    page.fill("#audioTranscriptionsList .gateway-model-input", "my-audio-model")
    page.select_option("#audioTranscriptionsList .provider-select", "openai")
    page.fill("#audioTranscriptionsList .model-input", "gpt-4o-mini-transcribe")
    page.fill("#audioTranscriptionsList .target-path-input", "/audio/transcriptions")
    page.locator("#audioTranscriptionsList details.advanced-options summary").click()
    page.fill("#audioTranscriptionsList .retry-delay-input", "2")
    page.fill("#audioTranscriptionsList .retry-count-input", "1")
    page.fill("#audioTranscriptionsList .custom-body-params-input", '{"language": "en", "response_format": "json"}')

    page.click("#saveButton")
    expect(page.locator("#messageArea")).to_contain_text("updated successfully")

    page.reload()
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    assert "collapsed" in (page.locator("#audioTranscriptionsList .rule-card").first.get_attribute("class") or "")
    expand_first_card(page, "#audioTranscriptionsList")
    expect(page.locator("#audioTranscriptionsList .gateway-model-input")).to_have_value("my-audio-model")
    expect(page.locator("#audioTranscriptionsList .target-path-input")).to_have_value("/audio/transcriptions")
    page.locator("#audioTranscriptionsList details.advanced-options summary").click()
    expect(page.locator("#audioTranscriptionsList .retry-delay-input")).to_have_value("2")
    expect(page.locator("#audioTranscriptionsList .retry-count-input")).to_have_value("1")
    expect(page.locator("#audioTranscriptionsList .custom-body-params-input")).to_have_value(
        '{\n  "language": "en",\n  "response_format": "json"\n}'
    )


def test_create_and_save_nvidia_audio_transcription_route(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])

    page.route(
        "**/v1/config/models-rules/structured",
        lambda route: route.fulfill(
            json={"rules": [], "providers": ["openai", "nvidia"]},
            headers={"ETag": FALLBACK_ETAG},
        ),
    )
    page.route(
        "**/v1/config/providers/nvidia/models",
        lambda route: route.fulfill(
            json={
                "provider": "nvidia",
                "models": [{"id": "nvidia/parakeet-1_1b-rnnt-multilingual-asr"}],
            }
        ),
    )

    page.goto(f"{server}/v1/ui/rules-editor")
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    page.click("#addAudioTranscriptionButton")
    page.fill("#audioTranscriptionsList .gateway-model-input", "my-nvidia-audio-model")
    page.select_option("#audioTranscriptionsList .provider-select", "nvidia")
    page.fill("#audioTranscriptionsList .model-input", "nvidia/parakeet-1_1b-rnnt-multilingual-asr")
    page.locator("#audioTranscriptionsList details.advanced-options summary").click()
    page.select_option("#audioTranscriptionsList .request-format-select", "nvidia_riva_grpc")
    page.fill("#audioTranscriptionsList .custom-headers-input", '{"function-id": "func-123"}')
    page.fill("#audioTranscriptionsList .custom-body-params-input", '{"language": "multi"}')

    page.click("#saveButton")
    expect(page.locator("#messageArea")).to_contain_text("updated successfully")

    page.reload()
    page.click('[data-entity-target="audio"]')
    expect(page.locator("#messageArea")).to_have_attribute("data-loaded", "Audio Routes")

    expand_first_card(page, "#audioTranscriptionsList")
    page.locator("#audioTranscriptionsList details.advanced-options summary").click()
    expect(page.locator("#audioTranscriptionsList .provider-select")).to_have_value("nvidia")
    expect(page.locator("#audioTranscriptionsList .request-format-select")).to_have_value("nvidia_riva_grpc")
    expect(page.locator("#audioTranscriptionsList .custom-headers-input")).to_have_value(
        '{\n  "function-id": "func-123"\n}'
    )


def test_playground_manual_voice_skips_catalog_and_requires_id(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])
    page.route(
        "**/v1/ui/playground/models",
        lambda route: route.fulfill(json={
            "audio_speech": ["manual-tts", "catalog-tts"],
            "audio_speech_manual_voice": ["manual-tts"],
        }),
    )
    voice_requests = []
    speech_requests = []

    def voices(route):
        voice_requests.append(route.request.url)
        route.fulfill(json={"data": [
            {"id": "catalog-voice", "name": "Спокойная Женщина"},
            {"id": "catalog-two", "name": "Рассказчик"},
            {"id": "third", "name": "Спокойная речь"},
        ]})

    def speech(route):
        speech_requests.append(route.request.post_data_json)
        route.fulfill(status=400, json={"detail": "Test response"})

    page.route("**/v1/audio/voices?*", voices)
    page.route("**/v1/audio/speech", speech)
    page.goto(f"{server}/v1/ui/playground")
    expect(page.locator("#audioSpeechModel")).to_have_value("manual-tts")
    page.locator('[data-playground-section-tab="audio-speech"]').click()
    voice_id = page.locator("#audioSpeechVoiceId")
    expect(voice_id).to_be_visible()
    expect(voice_id).to_have_attribute("required", "")
    expect(page.locator("#audioSpeechVoice")).to_be_hidden()
    page.fill("#audioSpeechInput", "Test speech")
    page.locator("#audioSpeechForm .run-button").click()
    assert speech_requests == []
    voice_id.fill("   ")
    page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator('[data-playground-section-panel="audio-speech"]')).to_contain_text("Enter a voice ID.")
    assert speech_requests == []
    assert voice_requests == []

    voice_id.fill("fish-voice-id")
    page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator("#audioSpeechForm .run-button")).to_be_enabled()
    assert speech_requests[-1]["voice"] == "fish-voice-id"

    page.select_option("#audioSpeechModel", "catalog-tts")
    expect(page.locator("#audioSpeechVoice")).to_be_enabled()
    expect(voice_id).to_be_hidden()
    search = page.locator("#audioSpeechVoiceSearch")
    options = page.locator("#audioSpeechVoice option:not([value=''])")
    search.fill(" ")
    expect(page.locator("#audioSpeechVoice")).to_have_value("")
    search.fill("TALOG")
    expect(options).to_have_count(2)
    expect(page.locator("#audioSpeechVoice")).to_have_value("catalog-voice")
    search.fill("окойная")
    expect(options).to_have_count(2)
    search.fill("TALOG  ОКОЙНАЯ")
    expect(options).to_have_count(1)
    expect(options).to_have_attribute("value", "catalog-voice")
    search.fill("missing")
    expect(options).to_have_count(0)
    page.locator("#audioSpeechForm .run-button").click()
    assert len(speech_requests) == 1
    search.fill("TALOG  ОКОЙНАЯ")
    page.select_option("#audioSpeechVoice", "catalog-voice")
    search.fill("")
    expect(options).to_have_count(3)
    expect(page.locator("#audioSpeechVoice")).to_have_value("catalog-voice")
    page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator("#audioSpeechForm .run-button")).to_be_enabled()
    assert speech_requests[-1]["voice"] == "catalog-voice"
    assert len(voice_requests) == 1

    page.select_option("#audioSpeechModel", "manual-tts")
    expect(search).to_be_hidden()
    expect(voice_id).to_be_visible()
    page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator("#audioSpeechForm .run-button")).to_be_enabled()
    assert speech_requests[-1]["voice"] == "fish-voice-id"
    assert len(voice_requests) == 1


def test_playground_speech_dialogue_sends_turns_with_voices(page: Page, server):
    session = create_authenticated_session(server, "test-key")
    page.context.add_cookies([{"name": "llmgateway_session", "value": session, "url": server}])
    page.route(
        "**/v1/ui/playground/models",
        lambda route: route.fulfill(json={
            "audio_speech": ["manual-tts"],
            "audio_speech_manual_voice": ["manual-tts"],
        }),
    )
    speech_requests = []

    def speech(route):
        speech_requests.append(route.request.post_data_json)
        route.fulfill(status=400, json={"detail": "Test response"})

    page.route("**/v1/audio/speech", speech)
    page.goto(f"{server}/v1/ui/playground")
    expect(page.locator("#audioSpeechModel")).to_have_value("manual-tts")
    page.locator('[data-playground-section-tab="audio-speech"]').click()
    page.fill("#audioSpeechVoiceId", "voice-a")
    page.check("#audioSpeechDialogue")

    page.fill("#audioSpeechInput", "voice-a: Добрый вечер!\nбез голоса")
    page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator('[data-playground-section-panel="audio-speech"]')).to_contain_text(
        "Line 2: use the format voice_id: line of dialogue."
    )
    assert speech_requests == []

    page.fill("#audioSpeechInput", "voice-a: Добрый вечер!\n\nvoice-b: Время: девять.")
    with page.expect_request("**/v1/audio/speech"):
        page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator("#audioSpeechForm .run-button")).to_be_enabled()
    assert speech_requests[-1]["voice"] == "voice-a"
    assert speech_requests[-1]["input"] == [
        {"text": "Добрый вечер!", "voice": "voice-a"},
        {"text": "Время: девять.", "voice": "voice-b"},
    ]

    page.uncheck("#audioSpeechDialogue")
    page.fill("#audioSpeechInput", "voice-a: просто текст")
    with page.expect_request("**/v1/audio/speech"):
        page.locator("#audioSpeechForm .run-button").click()
    expect(page.locator("#audioSpeechForm .run-button")).to_be_enabled()
    assert speech_requests[-1]["input"] == "voice-a: просто текст"
