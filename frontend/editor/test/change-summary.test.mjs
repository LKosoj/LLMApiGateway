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

test('affected model names and routes show additions, removals and renames without secrets', async () => {
    const {summarizeAffectedModels} = await import('../src/core.mjs');
    const before = {rules: [{gateway_model_name: 'old', fallback_models: [{provider: 'p', model: 'one', apikey: 'secret'}]},
        {gateway_model_name: 'same', fallback_models: [{provider: 'p', model: 'two'}]}]};
    const after = {rules: [{gateway_model_name: 'new', fallback_models: [{provider: 'p', model: 'one'}]},
        {gateway_model_name: 'same', fallback_models: [{provider: 'q', model: 'three', apikey: 'secret'}]}]};
    const result = summarizeAffectedModels(before, after);
    assert.deepEqual(result, {added: ['same (q/three)', 'new (p/one)'], changed: ['same (p/two, q/three)'], removed: ['old (p/one)', 'same (p/two)']});
    assert.doesNotMatch(JSON.stringify(result), /secret/);
    assert.deepEqual(summarizeAffectedModels(before, before), {added: [], changed: [], removed: []});
});

test('affected routes include reordering, router fallback entries and fusion members', async () => {
    const {summarizeAffectedModels} = await import('../src/core.mjs');
    const before = {rules: [{gateway_model_name: 'r', targets: [{gateway_model: 'g', index: 0}]},
        {gateway_model_name: 'f', panel: [{provider: 'p', model: 'a'}], main_model: {provider: 'p', model: 'b'}, reserve: [{provider: 'p', model: 'c'}]},
        {gateway_model_name: 's', fallback_models: [{provider: 'p', model: 'a'}, {provider: 'p', model: 'b'}]}]};
    const after = structuredClone(before);
    after.rules[0].targets[0].index = 1;
    after.rules[1].panel[0].model = 'd';
    after.rules[1].main_model.model = 'e';
    after.rules[1].reserve[0].model = 'f';
    after.rules[2].fallback_models.reverse();
    assert.deepEqual(summarizeAffectedModels(before, after).changed, [
        'r (g[0], g[1])', 'f (p/a, p/d, p/c, p/f, p/b, p/e)', 's (p/a, p/b)',
    ]);
});


test('route additions and removals are grouped separately', async () => {
    const {summarizeAffectedModels} = await import('../src/core.mjs');
    const before = {rules: [{gateway_model_name: 'm', fallback_models: [{provider: 'p', model: 'one'}]}]};
    const after = {rules: [{gateway_model_name: 'm', fallback_models: [{provider: 'p', model: 'two'}]}]};
    const changes = summarizeAffectedModels(before, after);
    assert.deepEqual(changes.added, ['m (p/two)']);
    assert.deepEqual(changes.removed, ['m (p/one)']);
});

test('affected models include router selector and fusion web tools', async () => {
    const {summarizeAffectedModels} = await import('../src/core.mjs');
    const before = {rules: [{gateway_model_name: 'm', selector_model: 's1', web_tools: {search_model: 'search1', read_model: 'read1'}}]};
    const after = {rules: [{gateway_model_name: 'm', selector_model: 's2', web_tools: {search_model: 'search2', read_model: 'read2'}}]};
    const result = summarizeAffectedModels(before, after);
    assert.deepEqual(result.changed, ['m (s1, s2, search1, search2, read1, read2)']);
    assert.deepEqual(result.added, ['m (s2, search2, read2)']);
    assert.deepEqual(result.removed, ['m (s1, search1, read1)']);
});

test('safe value details identify models, prices and retries without secrets', async () => {
    const {summarizeSafeValues} = await import('../src/core.mjs');
    const before = {web_search: [{gateway_model_name: 'web', query_model: 'old', cost_calculator: {rate_usd: 0.1}, routes: [{retry_count: 1, custom_headers: {key: 'secret'}}]}]};
    const after = structuredClone(before);
    after.web_search[0].query_model = 'new';
    after.web_search[0].cost_calculator.rate_usd = 0;
    after.web_search[0].routes[0].retry_count = 2;
    after.web_search[0].routes[0].custom_headers.key = 'other-secret';
    const result = summarizeSafeValues(before, after, key => key);
    assert.ok(result.some(item => item.includes('web: editor:summaryFields.query_model: old → new')));
    assert.ok(result.some(item => item.includes('editor:summaryFields.rate_usd: 0.1 → 0')));
    assert.ok(result.some(item => item.includes('editor:summaryFields.retry_count: 1 → 2')));
    assert.doesNotMatch(JSON.stringify(result), /secret/);
});

test('removing the first model does not report shifted values and clearing price is explicit', async () => {
    const {summarizeSafeValues} = await import('../src/core.mjs');
    const before = {embeddings: [{gateway_model_name: 'first', retry_count: 1}, {gateway_model_name: 'second', retry_count: 2, cost_calculator: {rate_usd: 0.1}}]};
    const after = {embeddings: [{gateway_model_name: 'second', retry_count: 2}]};
    const values = summarizeSafeValues(before, after, key => key);
    assert.deepEqual(values, ['second: editor:summaryFields.rate_usd: 0.1 → —']);
    assert.deepEqual(summarizeChanges(before, after), {added: [], changed: [], removed: ['embeddings[1]', 'embeddings[1].cost_calculator']});
});

test('model reordering is reported without mistaking deletion for reordering', async () => {
    const {summarizeSafeValues} = await import('../src/core.mjs');
    const before = {embeddings: [{gateway_model_name: 'a'}, {gateway_model_name: 'b'}]};
    const reordered = {embeddings: [before.embeddings[1], before.embeddings[0]]};
    assert.deepEqual(summarizeChanges(before, reordered).changed, ['embeddings']);
    assert.deepEqual(summarizeSafeValues(before, reordered, key => key), ['editor:summaryFields.modelOrder: a, b → b, a']);
    assert.deepEqual(summarizeSafeValues(before, {embeddings: [before.embeddings[1]]}, key => key), []);
});
