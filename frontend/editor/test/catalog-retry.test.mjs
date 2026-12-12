import assert from 'node:assert/strict';
import test from 'node:test';
import {registerProviders} from '../src/providers.mjs';

function element(value = '') {
    return {value, dataset: {}, isConnected: true, disabled: false, children: [], events: {},
        appendChild(child) { this.children.push(child); }, setAttribute() {},
        addEventListener(name, fn) { this.events[name] = fn; }};
}

test('failed catalog load re-enables the model and retry succeeds', async () => {
    globalThis.document = {createElement: () => element()};
    globalThis.window = {gatewayI18n: {t: key => key}};
    let fail = true;
    const ctx = {state: {providerModelsCache: new Map(), providerModelsRequests: new Map(),
        providerModelsCacheEpoch: 0, providerCatalogGeneration: 0, providerCatalogControllers: new Set(),
        providerCatalogControllerByRow: new WeakMap()}, constants: {MODELS_CACHE_TTL_MS: 10000},
        apiFetch: async () => {if (fail) throw Error('unavailable'); return {ok: true, json: async () => ({models: [{id: 'm'}]})};},
        clearUnavailableFallbackModelMetadata() {}, boundedSafeText: x => x, safeClientError: e => e.message,
        sortProviderModelIds: x => x, setSelectOptions(control, models, placeholder) {control.models = models; control.placeholder = placeholder;}};
    registerProviders(ctx);
    const provider = element('p'), model = element(), row = element(), status = element();
    model.disabled = true;
    const controller = ctx.createLazyProviderCatalogRowController({row, providerSelect: provider, modelControl: model, modelStatus: status});
    await controller.load();
    assert.equal(status.dataset.state, 'error');
    assert.equal(model.disabled, false);
    assert.equal(model.placeholder, 'Choose a model');
    assert.equal(status.children[1].hidden, false);
    fail = false;
    provider.events.change();
    assert.equal(model.disabled, true);
    assert.equal(model.placeholder, 'Loading models...');
    ctx.invalidateProviderCatalogRows();
    assert.equal(status.dataset.state, 'idle');
    assert.equal(model.disabled, false);
    assert.equal(model.placeholder, 'Choose a model');
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(status.dataset.state, 'idle');
    await controller.load();
    assert.equal(status.dataset.state, 'ready');
    assert.deepEqual(model.models, ['m']);
});

test('changing provider ignores a delayed catalog response', async () => {
    globalThis.document = {createElement: () => element()};
    globalThis.window = {gatewayI18n: {t: key => key}};
    let release;
    const delayed = new Promise(resolve => { release = resolve; });
    const ctx = {state: {providerModelsCache: new Map(), providerModelsRequests: new Map(),
        providerModelsCacheEpoch: 0, providerCatalogGeneration: 0, providerCatalogControllers: new Set(),
        providerCatalogControllerByRow: new WeakMap()}, constants: {MODELS_CACHE_TTL_MS: 10000},
        apiFetch: async url => url.includes('/old/') ? delayed : {ok: true, json: async () => ({models: [{id: 'new-model'}]})},
        clearUnavailableFallbackModelMetadata() {}, boundedSafeText: x => x, safeClientError: e => e.message,
        sortProviderModelIds: x => x, setSelectOptions(control, models) {control.models = models;}};
    registerProviders(ctx);
    const provider = element('old'), model = element(), row = element(), status = element();
    const controller = ctx.createLazyProviderCatalogRowController({row, providerSelect: provider, modelControl: model, modelStatus: status});
    const first = controller.load();
    provider.value = 'new';
    provider.events.change();
    await new Promise(resolve => setImmediate(resolve));
    release({ok: true, json: async () => ({models: [{id: 'old-model'}]})});
    await first;
    assert.deepEqual(model.models, ['new-model']);
    assert.equal(status.dataset.state, 'ready');
});
