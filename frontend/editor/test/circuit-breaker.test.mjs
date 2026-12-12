import assert from 'node:assert/strict';
import test from 'node:test';

import { registerProviders } from '../src/providers.mjs';

const ctx = {};
registerProviders(ctx);

test('circuit breaker is omitted while the checkbox is off', () => {
    assert.equal(ctx.parseCircuitBreaker({ enabled: false, failure_threshold: '3' }, 'test'), undefined);
});

test('circuit breaker empty fields take the schema defaults', () => {
    assert.deepEqual(
        ctx.parseCircuitBreaker({ enabled: true, failure_threshold: '', window_seconds: '', open_seconds: '' }, 'test'),
        { failure_threshold: 5, window_seconds: 60, open_seconds: 30 },
    );
});

test('circuit breaker keeps explicit values', () => {
    assert.deepEqual(
        ctx.parseCircuitBreaker({ enabled: true, failure_threshold: '3', window_seconds: '20', open_seconds: '7.5' }, 'test'),
        { failure_threshold: 3, window_seconds: 20, open_seconds: 7.5 },
    );
});

test('circuit breaker rejects invalid values', () => {
    for (const bad of ['0', '-1', '1.5', 'abc', 'Infinity', '1001']) {
        assert.throws(
            () => ctx.parseCircuitBreaker({ enabled: true, failure_threshold: bad }, 'test'),
            /failure_threshold/,
            bad,
        );
    }
    for (const field of ['window_seconds', 'open_seconds']) {
        for (const bad of ['0', '-1', 'abc', 'Infinity', '86401']) {
            assert.throws(
                () => ctx.parseCircuitBreaker({ enabled: true, [field]: bad }, 'test'),
                new RegExp(field),
                `${field}=${bad}`,
            );
        }
    }
});
