import assert from 'node:assert/strict';
import test from 'node:test';
import { summarizeChanges } from '../src/core.mjs';

test('reports changed, added and removed fields without values or arbitrary keys', () => {
    const before = {providers: [{name: 'old secret', apikey: 'old key', custom_headers: {'secret-header': 'old'}, proxy: 'x'}]};
    const after = {providers: [{name: 'new secret', apikey: 'new key', custom_headers: {'secret-header': 'new'}, type: 'openai'}]};
    const changes = summarizeChanges(before, after);
    assert.deepEqual(changes, {added: ['providers[1].type'], changed: ['providers[1].name', 'providers[1].apikey', 'providers[1].custom_headers'], removed: ['providers[1].proxy']});
    assert.doesNotMatch(JSON.stringify(changes), /secret|old key|new key/);
});

test('does not expose unknown object keys', () => {
    assert.deepEqual(summarizeChanges({rules: [{'secret-name': 1}]}, {rules: [{'secret-name': 2}]}).changed, ['rules[1]']);
});

test('Russian section names are clear and consistent', async () => {
    const {readFile} = await import('node:fs/promises');
    const ru = JSON.parse(await readFile(new URL('../../../static/locales/ru/editor.json', import.meta.url), 'utf8'));
    assert.equal(ru.tabs.decisions, 'Принятие решений');
    assert.equal(ru.tabs.rerank, 'Повторная сортировка');
    assert.equal(ru.tabs.fusion, 'Объединение ответов');
    assert.equal(ru.tabs.router, 'Маршрутизация');
});

test('model rules show standard fields while keeping arbitrary model names private', () => {
    const changes = summarizeChanges({aliases: {'secret-model': 'a'}}, {aliases: {'secret-model': 'b'}, prefixes: []});
    assert.deepEqual(changes, {added: ['prefixes'], changed: ['aliases'], removed: []});
    assert.doesNotMatch(JSON.stringify(changes), /secret-model/);
});

test('unchanged unknown fields do not create spurious changes', () => {
    assert.deepEqual(summarizeChanges({unknown: 1, name: 'a'}, {unknown: 1, name: 'b'}).changed, ['name']);
});

test('shows router and fusion field paths without model identifiers', () => {
    const changes = summarizeChanges({rules: [{targets: [{model: 'old'}], panel: []}]},
        {rules: [{targets: [{model: 'new'}], panel: [{model: 'private'}]}]});
    assert.deepEqual(changes.changed, ['rules[1].targets[1].model']);
    assert.deepEqual(changes.added, ['rules[1].panel[1]']);
});

test('fallback changes include strategy, retries, order and deletion without secret values', () => {
    const before = {rules: [{strategy: 'ordered', fallback_models: [
        {provider: 'p', model: 'a', retry_count: 1, custom_headers: {key: 'old-secret'}},
        {provider: 'p', model: 'b'},
    ]}]};
    const after = {rules: [{strategy: 'fastest', fallback_models: [
        {provider: 'p', model: 'b', retry_count: 2, custom_headers: {key: 'new-secret'}},
    ]}]};
    const result = summarizeChanges(before, after);
    assert.ok(result.changed.includes('rules[1].strategy'));
    assert.ok(result.changed.includes('rules[1].fallback_models[1].retry_count'));
    assert.ok(result.changed.includes('rules[1].fallback_models[1].model'));
    assert.ok(result.removed.includes('rules[1].fallback_models[2]'));
    assert.doesNotMatch(JSON.stringify(result), /secret/);
    assert.deepEqual(summarizeChanges(before, before), {added: [], changed: [], removed: []});
});
