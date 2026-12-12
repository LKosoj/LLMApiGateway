import assert from 'node:assert/strict';
import test from 'node:test';
import { registerProviders } from '../src/providers.mjs';
import { registerFallback } from '../src/fallback.mjs';

const node = fields => ({dataset: {}, querySelector: key => fields[key] ?? null, querySelectorAll: key => fields[key] ?? []});

test('provider retains subscription quota when other fields change', () => {
    const ctx = {parseObjectTextarea: value => value ? JSON.parse(value) : {}};
    registerProviders(ctx);
    const fields = {
        '.provider-name-input': {value: 'provider'}, '.provider-base-url-input': {value: 'https://changed.example'},
        '.provider-api-key-input': {value: 'key'}, '.provider-type-select': {value: 'openai'},
        '.provider-usage-cost-currency-input': {value: 'USD'}, '.provider-usage-cost-exchange-input': {value: ''},
        '.provider-proxy-input': {value: ''}, '.provider-models-input': {value: ''},
    };
    for (const key of ['rpm', 'rpd', 'tpm', 'tpd', 'max_concurrency']) fields[`.provider-shared-limit-${key}`] = {value: ''};
    const card = Object.assign(node(fields), {_subscriptionQuota: {kind: 'test', token_env: 'TOKEN'}});
    assert.deepEqual(ctx.normalizeProviderCardForSave(card).subscription_quota, card._subscriptionQuota);
});

test('fallback attempts are parsed as complete nonnegative integers', () => {
    const ctx = {ConfigUiError: Error, LocalizedUiError: Error, parseObjectTextarea: () => ({}), parseProvidersOrder: () => null, applyRetrySettingsToPayload() {}, applyCapabilityFieldsToPayload() {}};
    registerFallback(ctx);
    const row = node({'.provider-select': {value: 'p'}, '.model-select': {value: 'm'}, '.model-status': {textContent: ''}, '.use-provider-order-checkbox': {checked: false}, '.providers-order-input': {value: ''}, '.custom-body-params-input': {value: ''}, '.custom-headers-input': {value: ''}});
    const attempts = {value: ''};
    const card = node({'.gateway-model-input': {value: 'gateway'}, '.rotate-models-checkbox': {checked: false}, '.max-total-attempts-input': attempts, '.fallback-list > .fallback-row': [row]});
    ctx.elements = {rulesList: node({'.rule-card': [card]})};
    for (const [value, expected] of [['0', 0], ['2', 2], ['1e5', 100000]]) {
        attempts.value = value;
        assert.equal(ctx.normalizeRuleCardForSave(card).max_total_attempts, expected);
        assert.equal(ctx.getRulesSnapshotPayload().rules[0].max_total_attempts, expected);
    }
    for (const value of ['0.5', '-1', 'Infinity', '1abc']) {
        attempts.value = value;
        assert.throws(() => ctx.normalizeRuleCardForSave(card), /editor:errors.invalidTotalAttempts/);
        assert.equal(ctx.getRulesSnapshotPayload().rules[0].max_total_attempts, value);
    }
});

test('operation cost rejects unfinished numbers and accepts clear, zero and fractions', async () => {
    const {registerCore} = await import('../src/core.mjs');
    const ctx = {};
    registerCore(ctx);
    const input = {value: '', validity: {badInput: true}};
    const card = node({'.cost-calculator-rate-input': input});
    assert.throws(() => ctx.applyOperationCostCalculator({}, card), /editor:errors.costRate/);
    input.validity.badInput = false;
    assert.deepEqual(ctx.applyOperationCostCalculator({}, card), {});
    for (const [value, expected] of [['0', 0], ['0.25', 0.25]]) {
        input.value = value;
        assert.equal(ctx.applyOperationCostCalculator({}, card).cost_calculator.rate_usd, expected);
    }
});
