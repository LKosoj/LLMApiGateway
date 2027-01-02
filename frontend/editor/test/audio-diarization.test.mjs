import assert from 'node:assert/strict';
import test from 'node:test';

import { registerOperations } from '../src/operations.mjs';

function buildCtx() {
    globalThis.Theme = { attachToggle() {} };
    const ctx = {
        gatewayI18n: {},
        ConfigUiError: Error,
        parseObjectTextarea(value) {
            const trimmedValue = value.trim();
            return trimmedValue ? JSON.parse(trimmedValue) : {};
        },
        applyOperationCostCalculator(payload) {
            return payload;
        },
        applyRetrySettingsToPayload() {},
        state: {
            embeddingRules: [],
            decisionsRules: [],
            rerankRules: [],
            imageGenerationRules: [],
            imageEditRules: [],
            audioTranscriptionRules: [],
            audioSpeechRules: [],
            audioDiarizationRules: [],
            audioSpeakerTranscriptionRules: [],
            pdfConversionRules: [],
            gatewayModelCatalog: { audio_transcriptions: [], audio_diarizations: [] },
            editorMutationVersion: 0,
        },
    };
    registerOperations(ctx);
    return ctx;
}

function fakeNode(queries) {
    return {
        querySelector(selector) {
            return queries[selector] ?? null;
        },
        querySelectorAll(selector) {
            return queries[selector] ?? [];
        },
    };
}

test('payload round trip keeps audio_diarizations and audio_speaker_transcriptions', () => {
    const ctx = buildCtx();
    const audio_diarizations = [{
        gateway_model_name: 'llmgateway/diarizations',
        routes: [{provider: 'neuraldeep', model: 'nemotron-3-diarization', target_path: '/audio/diarize'}],
    }];
    const audio_speaker_transcriptions = [{
        gateway_model_name: 'llmgateway/stt-speakers',
        transcription_model: 'llmgateway/whisper-large-v3',
        diarization_model: 'llmgateway/diarizations',
    }];
    const basePayload = {
        embeddings: [],
        decisions: [],
        rerank: [],
        images_generations: [],
        images_edits: [],
        audio_diarizations,
        audio_speaker_transcriptions,
    };

    const payload = ctx.buildOperationRoutesPayload({embeddings: []}, basePayload);
    assert.deepEqual(payload.audio_diarizations, audio_diarizations);
    assert.deepEqual(payload.audio_speaker_transcriptions, audio_speaker_transcriptions);

    ctx.applyOperationRulesPayload(basePayload);
    assert.deepEqual(ctx.state.audioDiarizationRules, audio_diarizations);
    assert.deepEqual(ctx.state.audioSpeakerTranscriptionRules, audio_speaker_transcriptions);
});

test('Audio saves the MioCodec card and preserves unrelated video routes', () => {
    const ctx = buildCtx();
    const route = fakeNode({
        '.provider-select': {value: 'studio'},
        '.model-input': {value: 'miocodec-v2'},
        '.target-path-input': {value: ''},
        '.custom-body-params-input': {value: ''},
        '.custom-headers-input': {value: ''},
    });
    const card = fakeNode({
        '.gateway-model-input': {value: 'llmgateway/miocodec-v2'},
        '.fallback-list > .fallback-row': [route],
    });
    ctx.elements = {
        audioSpeechList: fakeNode({}), audioTranscriptionsList: fakeNode({}),
        audioDiarizationsList: fakeNode({}), audioSpeakerTranscriptionsList: fakeNode({}),
        voiceConversionsList: fakeNode({'.rule-card': [card]}),
    };
    const videos_generations = [{gateway_model_name: 'llmgateway/ai-minimax-h3'}];
    const saved = ctx.getAudioPayloadForSave({videos_generations});
    assert.deepEqual(saved.videos_generations, videos_generations);
    assert.equal(saved.audio_voice_conversions[0].gateway_model_name, 'llmgateway/miocodec-v2');
    assert.equal(saved.audio_voice_conversions[0].routes[0].target_path, '/audio/voice-conversions');
    ctx.elements.voiceConversionsList = fakeNode({});
    assert.deepEqual(ctx.getAudioPayloadForSave(saved).audio_voice_conversions, []);
});

test('speaker transcription card saves only gateway, transcription and diarization models', () => {
    const ctx = buildCtx();
    const card = fakeNode({
        '.gateway-model-input': {value: ' llmgateway/stt-speakers '},
        '.transcription-model-input': {value: 'llmgateway/whisper-large-v3'},
        '.diarization-model-input': {value: 'llmgateway/diarizations'},
    });

    assert.deepEqual(ctx.normalizeAudioSpeakerTranscriptionCardForSave(card), {
        gateway_model_name: 'llmgateway/stt-speakers',
        transcription_model: 'llmgateway/whisper-large-v3',
        diarization_model: 'llmgateway/diarizations',
    });
});

test('audio route payload_transforms is preserved on save', () => {
    const ctx = buildCtx();
    const payload_transforms = {value_maps: {language: {ru: 'Russian'}}};
    const routeRow = fakeNode({
        '.provider-select': {value: 'neuraldeep'},
        '.model-input': {value: 'nemotron-3-diarization'},
        '.target-path-input': {value: ''},
        '.custom-body-params-input': {value: ''},
        '.custom-headers-input': {value: ''},
        '.payload-transforms-input': {value: JSON.stringify(payload_transforms)},
        '.retry-delay-input': {value: ''},
        '.retry-count-input': {value: ''},
    });
    const emptyTransformsRow = fakeNode({
        '.provider-select': {value: 'neuraldeep'},
        '.model-input': {value: 'nemotron-3-diarization'},
        '.target-path-input': {value: ''},
        '.custom-body-params-input': {value: ''},
        '.custom-headers-input': {value: ''},
        '.payload-transforms-input': {value: '  '},
        '.retry-delay-input': {value: ''},
        '.retry-count-input': {value: ''},
    });

    const saved = ctx.normalizeAudioDiarizationRouteForSave(routeRow);
    assert.equal(saved.target_path, '/audio/diarize');
    assert.deepEqual(saved.payload_transforms, payload_transforms);
    assert.equal('payload_transforms' in ctx.normalizeAudioDiarizationRouteForSave(emptyTransformsRow), false);
    assert.deepEqual(ctx.normalizeAudioSpeechRouteForSave(routeRow).payload_transforms, payload_transforms);
});

test('rerank and image routes retain their own payload transforms', () => {
    const ctx = buildCtx();
    const makeRow = transforms => Object.assign(fakeNode({
        '.provider-select': {value: 'provider'}, '.model-input': {value: 'model'},
        '.target-path-input': {value: '/route'}, '.custom-body-params-input': {value: ''},
        '.custom-headers-input': {value: ''}, '.request-mapping-input': {value: ''},
        '.response-mapping-input': {value: ''}, '.response-output-format-select': {value: ''},
    }), {_payloadTransforms: transforms});
    const first = {defaults: {size: 'small'}};
    const second = {overrides: {quality: 'high'}};
    assert.deepEqual(ctx.normalizeRerankRouteForSave(makeRow(first)).payload_transforms, first);
    assert.deepEqual(ctx.normalizeRerankRouteForSave(makeRow(second)).payload_transforms, second);
    assert.deepEqual(ctx.normalizeImageRouteForSave(makeRow(first), '/images/generations', 'image').payload_transforms, first);
    assert.deepEqual(ctx.normalizeImageRouteForSave(makeRow(second), '/images/edits', 'image').payload_transforms, second);
});

test('embedding and decisions routes keep their own transformations after editing and reordering', () => {
    const ctx = {parseObjectTextarea: value => value ? JSON.parse(value) : {}, applyRetrySettingsToPayload: (payload, delay, count) => { if (count.value) payload.retry_count = Number(count.value); }};
    registerOperations(ctx);
    const make = (model, transforms) => ({_payloadTransforms: transforms, querySelector: key => ({
        '.provider-select': {value: 'p'}, '.model-input': {value: model},
        '.custom-body-params-input': {value: ''}, '.custom-headers-input': {value: ''},
        '.target-path-input': {value: ''}, '.retry-delay-input': {value: ''}, '.retry-count-input': {value: '2'},
    })[key]});
    const a = make('a', {rename: {a: 'b'}}), b = make('b', {rename: {c: 'd'}}), c = make('c', undefined);
    for (const path of ['/embeddings', '/decisions']) {
        const saved = [b, c, a].map(row => ctx.normalizeEmbeddingRouteForSave(row, path));
        assert.deepEqual(saved.map(item => item.payload_transforms), [b._payloadTransforms, undefined, a._payloadTransforms]);
        assert.equal(saved[0].retry_count, 2);
    }
});
