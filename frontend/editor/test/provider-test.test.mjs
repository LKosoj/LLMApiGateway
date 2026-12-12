import assert from 'node:assert/strict';
import test from 'node:test';

import { buildProviderTestBody, describeProviderTestResult } from '../src/provider-test.mjs';

test('models mode never sends a model', () => {
    const body = buildProviderTestBody({ provider: 'p', mode: 'models', model: 'm', draft: { baseUrl: 'https://x' } });
    assert.deepEqual(body, { provider: 'p', model: null, mode: 'models', draft: { baseUrl: 'https://x' } });
});

test('chat mode sends the model and the draft', () => {
    const body = buildProviderTestBody({ provider: 'p', mode: 'chat', model: 'm', draft: { baseUrl: 'https://x' } });
    assert.equal(body.model, 'm');
    assert.equal(body.mode, 'chat');
    assert.deepEqual(body.draft, { baseUrl: 'https://x' });
});

test('success result lists status, latency and reply', () => {
    const keys = describeProviderTestResult({
        ok: true, status_code: 200, latency_ms: 120, error: null, models: null, reply_preview: 'OK',
    }).map(line => line.key);
    assert.deepEqual(keys, ['editor:providerTest.statusOk', 'editor:providerTest.httpStatus', 'editor:providerTest.latency', 'editor:providerTest.reply']);
});

test('models result shows the count', () => {
    const lines = describeProviderTestResult({
        ok: true, status_code: 200, latency_ms: 5, error: null, models: ['a', 'b'], reply_preview: null,
    });
    assert.deepEqual(lines.find(line => line.key === 'editor:providerTest.models').values, { count: 2 });
});

test('failed result shows the error and no status when missing', () => {
    const lines = describeProviderTestResult({
        ok: false, status_code: null, latency_ms: 7, error: 'boom', models: null, reply_preview: null,
    });
    assert.deepEqual(lines.map(line => line.key), ['editor:providerTest.statusFail', 'editor:providerTest.latency', 'editor:providerTest.error']);
});
