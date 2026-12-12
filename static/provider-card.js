document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const CARD_ENDPOINT = '/v1/admin/providers';
    const TEST_ENDPOINT = '/v1/admin/provider-test';
    const CLEAR_ENDPOINT = '/v1/admin/upstream-cooldowns/clear';
    const i18n = window.gatewayI18n;
    const { bootstrapRoleUI } = window.gatewayAuth;
    const { el, cell, headCell, badge, numberValue } = window.gatewayReport;

    Theme.attachToggle('darkModeToggle');

    const providerName = new URLSearchParams(window.location.search).get('name') || '';
    const els = {
        title: document.getElementById('cardTitle'),
        updatedAt: document.getElementById('updatedAt'),
        range: document.getElementById('rangeSelect'),
        refresh: document.getElementById('refreshBtn'),
        links: document.getElementById('cardLinks'),
        configFacts: document.getElementById('configFacts'),
        keysBody: document.getElementById('keysBody'),
        keysEmpty: document.getElementById('keysEmpty'),
        circuitPanel: document.getElementById('circuitPanel'),
        circuitFacts: document.getElementById('circuitFacts'),
        circuitReset: document.getElementById('circuitResetBtn'),
        modelsBody: document.getElementById('modelsBody'),
        modelsEmpty: document.getElementById('modelsEmpty'),
        usedInBody: document.getElementById('usedInBody'),
        usedInEmpty: document.getElementById('usedInEmpty'),
        upstreamBody: document.getElementById('upstreamBody'),
        upstreamEmpty: document.getElementById('upstreamEmpty'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
        confirmOverlay: document.getElementById('confirmOverlay'),
        confirmTitle: document.getElementById('confirmTitle'),
        confirmText: document.getElementById('confirmText'),
        confirmOk: document.getElementById('confirmOk'),
    };
    const card = window.gatewayEntityCard.create('provider_card', els);
    const { t, fmt } = card;

    let data = null;
    let requestGeneration = 0;
    let loadAbort = null;
    let unsubscribeLocale = null;
    // Test results live outside the table so a redraw does not erase them.
    const testResults = new Map();
    const busyModels = new Set();

    function fact(label, value) {
        const box = el('div');
        box.append(label, el('b', null, value));
        return box;
    }

    function yesNo(value) {
        return t(value ? 'values.yes' : 'values.no');
    }

    function renderLinks() {
        els.links.replaceChildren(
            card.link('links.activity', card.activityUrl({ provider: providerName })),
            card.link('links.failures', '/v1/ui/failures'),
            card.link('links.usageStats', '/v1/ui/usage-stats'),
            card.link('links.editor', '/v1/ui/rules-editor'),
        );
    }

    function renderConfig() {
        const config = data.config;
        const routing = config.routing || {};
        const limits = config.upstream_limits;
        const pools = Object.entries(config.key_pools || {}).map(
            ([name, pool]) => t('config.pool', { name, strategy: pool.strategy || t('values.none'), count: pool.keys }),
        );
        els.configFacts.replaceChildren(
            fact(t('config.baseUrl'), config.base_url || t('values.none')),
            fact(t('config.type'), config.type || t('values.none')),
            fact(t('config.proxy'), yesNo(config.proxy_configured)),
            fact(t('config.currency'), config.cost_currency || t('values.none')),
            fact(t('config.routing'), routing.strategy || t('values.none')),
            fact(t('config.limits'), card.limitsText(limits)),
            fact(t('config.pools'), pools.length ? pools.join('; ') : t('values.none')),
            fact(t('config.headers'), (config.custom_header_names || []).join(', ') || t('values.none')),
            fact(t('config.subscription'), config.subscription_quota_kind || t('values.none')),
        );
    }

    function renderKeys() {
        els.keysBody.replaceChildren(...data.keys.map((key) => {
            const row = el('tr');
            row.append(
                cell(t('keys.columns.fingerprint'), el('code', 'rp-mono', key.fingerprint)),
                cell(t('keys.columns.pool'), key.pool ? `${key.pool}${key.id ? ` · ${key.id}` : ''}` : t('values.none')),
                cell(t('keys.columns.enabled'), badge(yesNo(key.enabled), key.enabled ? 'ok' : 'warn')),
            );
            return row;
        }));
        els.keysEmpty.hidden = data.keys.length > 0;
    }

    function renderCircuit() {
        const breaker = data.circuit_breaker;
        els.circuitPanel.hidden = !breaker;
        if (!breaker) return;
        const tone = breaker.state === 'open' ? 'bad' : breaker.state === 'half_open' ? 'warn' : 'ok';
        els.circuitFacts.replaceChildren(
            fact(t('circuit.state'), badge(t(`circuit.states.${breaker.state}`), tone)),
            fact(t('circuit.remaining'), breaker.state === 'open' ? fmt.seconds(breaker.open_remaining_seconds) : t('values.none')),
            fact(t('circuit.failures'), `${fmt.number(breaker.recent_failures)} / ${fmt.number(breaker.failure_threshold)}`),
            fact(t('circuit.opened'), fmt.number(breaker.opened_count)),
            fact(t('circuit.lastFailure'), breaker.last_failure || t('values.none')),
        );
        els.circuitReset.disabled = breaker.state === 'closed' && numberValue(breaker.recent_failures) === 0;
    }

    function speedText(latency) {
        if (!latency) return t('values.none');
        const parts = [];
        if (latency.ttft_ready) parts.push(t('speed.ttft', { value: fmt.ms(latency.ttft_ms) }));
        if (latency.ms_per_token_ready) parts.push(t('speed.perToken', { value: fmt.ms(latency.ms_per_token) }));
        if (latency.success_rate_ready) parts.push(t('speed.success', { value: fmt.share(latency.success_rate) }));
        return parts.length ? parts.join(' · ') : t('speed.notEnough');
    }

    function modelActions(model) {
        const box = el('div', 'ec-actions-cell');
        const test = el('button', 'rp-btn rp-btn-sm', t('actions.test'));
        test.type = 'button';
        test.disabled = busyModels.has(model.model);
        test.addEventListener('click', () => runTest(model.model));
        box.append(test);
        const cooling = model.keys.filter((key) => key.cooldown_remaining_seconds > 0);
        if (cooling.length) {
            const clear = el('button', 'rp-btn rp-btn-sm', t('actions.clearCooldown'));
            clear.type = 'button';
            clear.addEventListener('click', () => clearCooldown(model.model, cooling));
            box.append(clear);
        }
        const result = testResults.get(model.model);
        if (result) {
            const line = el('span', 'ec-test-result', result.text);
            line.setAttribute('data-state', result.ok ? 'ok' : 'fail');
            box.append(line);
        }
        return box;
    }

    function renderModels() {
        els.modelsBody.replaceChildren(...data.models.map((model) => {
            const row = el('tr');
            const state = el('div');
            state.append(card.keyStates(model.keys));
            const limits = el('div');
            limits.append(
                el('div', null, t('models.configured', { value: card.limitsText(model.configured_limits) })),
            );
            const observed = model.keys.find((key) => Object.keys(key.observed_limits || {}).length);
            if (observed) limits.append(el('div', 'rp-hint', t('models.observed', { value: card.observedText(observed.observed_limits) })));
            if (model.learned_output_token_cap) {
                limits.append(el('div', 'rp-hint', t('models.outputCap', { value: fmt.number(model.learned_output_token_cap) })));
            }
            if (model.forced_tool_choice_unsupported) {
                limits.append(el('div', 'rp-hint', t('models.noForcedTool')));
            }
            row.append(
                headCell(el('span', 'rp-target', model.model)),
                cell(t('models.columns.price'), card.priceText(model.price, model.runtime_cost_free)),
                cell(t('models.columns.limits'), limits),
                cell(t('models.columns.speed'), speedText(model.latency)),
                cell(t('models.columns.state'), state),
                cell(t('models.columns.actions'), modelActions(model)),
            );
            return row;
        }));
        els.modelsEmpty.hidden = data.models.length > 0;
    }

    function renderUsedIn() {
        const rows = data.used_in.map((item) => {
            const row = el('tr');
            const gateway = el('a', null, item.gateway_model);
            gateway.href = `/v1/ui/model?name=${encodeURIComponent(item.gateway_model)}`;
            row.append(
                headCell(gateway),
                cell(t('usedIn.columns.kind'), t(`usedIn.kinds.${item.kind}`)),
                cell(t('usedIn.columns.role'), t(`usedIn.roles.${item.role}`)),
                cell(t('usedIn.columns.position'), item.position),
                cell(t('usedIn.columns.model'), item.model || t('values.none')),
            );
            return row;
        });
        els.usedInBody.replaceChildren(...rows);
        els.usedInEmpty.hidden = rows.length > 0;
    }

    function renderUpstream() {
        const rows = data.period.upstream.map((item) => {
            const row = el('tr');
            row.append(
                headCell(el('span', 'rp-target', item.model)),
                cell(t('upstream.columns.key'), el('code', 'rp-mono', item.upstream_key_fingerprint)),
                cell(t('upstream.columns.attempts'), fmt.number(item.attempts), 'rp-num'),
                cell(t('upstream.columns.errors'), fmt.number(item.errors), 'rp-num'),
                cell(t('upstream.columns.success'), fmt.percent(item.success_rate)),
                cell(t('upstream.columns.topError'), item.top_error_type || t('values.none')),
                cell(t('upstream.columns.duration'), t('upstream.durationValue', {
                    avg: fmt.ms(item.avg_duration_ms), max: fmt.ms(item.max_duration_ms),
                })),
            );
            return row;
        });
        els.upstreamBody.replaceChildren(...rows);
        els.upstreamEmpty.hidden = rows.length > 0;
    }

    function renderKpis() {
        const kpis = card.periodKpis(data.period);
        card.setKpi(document.getElementById('kpiRequests'), kpis.requests, '');
        card.setKpi(document.getElementById('kpiErrors'), kpis.errors, kpis.errorsNote);
        card.setKpi(document.getElementById('kpiCost'), kpis.cost, '');
        card.setKpi(document.getElementById('kpiDuration'), kpis.duration, kpis.durationNote);
    }

    function render() {
        els.title.textContent = i18n.t('provider_card:title', { name: providerName });
        document.title = i18n.t('provider_card:documentTitle', { name: providerName });
        renderLinks();
        if (!data) return;
        renderKpis();
        renderConfig();
        renderKeys();
        renderCircuit();
        renderModels();
        renderUsedIn();
        renderUpstream();
        const time = i18n.formatDate(new Date(data.generated_at), { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        els.updatedAt.textContent = i18n.t('provider_card:updated', { time });
    }

    async function load() {
        const generation = ++requestGeneration;
        loadAbort?.abort();
        const controller = new AbortController();
        loadAbort = controller;
        try {
            const url = `${CARD_ENDPOINT}/${encodeURIComponent(providerName)}/card?range=${encodeURIComponent(els.range.value)}`;
            const result = await card.fetchJson(url, { signal: controller.signal });
            if (generation !== requestGeneration) return;
            data = result;
            card.clearError();
            render();
        } catch (error) {
            if (generation !== requestGeneration) return;
            card.reportFailure(error);
        }
    }

    async function runTest(model) {
        const ok = await card.confirm(i18n.t('provider_card:confirm.testTitle'), t('confirm.testText', { provider: providerName, model }));
        if (!ok) return;
        busyModels.add(model);
        testResults.set(model, { ok: true, text: t('test.running') });
        render();
        try {
            const result = await card.postJson(TEST_ENDPOINT, { provider: providerName, model, mode: 'chat' });
            const parts = [t(result.ok ? 'test.ok' : 'test.fail')];
            if (result.status_code !== null && result.status_code !== undefined) parts.push(t('test.status', { value: result.status_code }));
            if (result.latency_ms !== null && result.latency_ms !== undefined) parts.push(fmt.ms(result.latency_ms));
            if (result.error) parts.push(result.error);
            if (result.reply_preview) parts.push(t('test.reply', { value: result.reply_preview }));
            testResults.set(model, { ok: result.ok === true, text: parts.join(' · ') });
        } catch (error) {
            testResults.set(model, { ok: false, text: t('test.error', { value: error.message }) });
            card.reportFailure(error);
        } finally {
            busyModels.delete(model);
            render();
        }
    }

    async function clearCooldown(model, keys) {
        const ok = await card.confirm(i18n.t('provider_card:confirm.cooldownTitle'), t('confirm.cooldownText', { provider: providerName, model }));
        if (!ok) return;
        try {
            for (const key of keys) {
                await card.postJson(CLEAR_ENDPOINT, { provider: providerName, key_fingerprint: key.fingerprint, model });
            }
            await load();
        } catch (error) {
            card.reportFailure(error);
        }
    }

    async function resetCircuit() {
        const ok = await card.confirm(i18n.t('provider_card:confirm.circuitTitle'), t('confirm.circuitText', { provider: providerName }));
        if (!ok) return;
        try {
            await card.postJson(`${CARD_ENDPOINT}/${encodeURIComponent(providerName)}/circuit/reset`, {});
            await load();
        } catch (error) {
            card.reportFailure(error);
        }
    }

    els.range.addEventListener('change', () => void load());
    els.refresh.addEventListener('click', () => void load());
    els.circuitReset.addEventListener('click', () => void resetCircuit());
    window.addEventListener('pagehide', () => {
        loadAbort?.abort();
        unsubscribeLocale?.();
    });

    Promise.all([bootstrapRoleUI(), i18n.ready]).then(() => {
        unsubscribeLocale = i18n.subscribe(() => {
            card.pageStatus.rerender();
            render();
        });
        render();
        if (!providerName) {
            card.showError({ key: 'provider_card:missingName', values: {} });
            return;
        }
        void load();
    }).catch((error) => { console.error(error); card.reportFailure(error); });
});
