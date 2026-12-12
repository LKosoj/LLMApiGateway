document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const CARD_ENDPOINT = '/v1/admin/models';
    const TOPOLOGY_ENDPOINT = '/v1/topology';
    const CLEAR_ENDPOINT = '/v1/admin/upstream-cooldowns/clear';
    const i18n = window.gatewayI18n;
    const { bootstrapRoleUI } = window.gatewayAuth;
    const { el, cell, headCell, badge, numberValue } = window.gatewayReport;

    Theme.attachToggle('darkModeToggle');

    const modelName = new URLSearchParams(window.location.search).get('name') || '';
    const els = {
        title: document.getElementById('cardTitle'),
        updatedAt: document.getElementById('updatedAt'),
        range: document.getElementById('rangeSelect'),
        refresh: document.getElementById('refreshBtn'),
        links: document.getElementById('cardLinks'),
        targetsBody: document.getElementById('targetsBody'),
        targetsEmpty: document.getElementById('targetsEmpty'),
        previewPanel: document.getElementById('previewPanel'),
        previewBody: document.getElementById('previewBody'),
        settingsFacts: document.getElementById('settingsFacts'),
        graphPanel: document.getElementById('graphPanel'),
        graphMount: document.getElementById('graphMount'),
        upstreamBody: document.getElementById('upstreamBody'),
        upstreamEmpty: document.getElementById('upstreamEmpty'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
        confirmOverlay: document.getElementById('confirmOverlay'),
        confirmTitle: document.getElementById('confirmTitle'),
        confirmText: document.getElementById('confirmText'),
        confirmOk: document.getElementById('confirmOk'),
    };
    const card = window.gatewayEntityCard.create('model_card', els);
    const { t, fmt } = card;

    let data = null;
    let requestGeneration = 0;
    let loadAbort = null;
    let unsubscribeLocale = null;
    let graphRoot = null;
    let graphBundle = null;

    function fact(label, value) {
        const box = el('div');
        box.append(label, el('b', null, value));
        return box;
    }

    function targetByPosition(position) {
        return data.targets.find((item) => item.position === Number(position));
    }

    function renderLinks() {
        els.links.replaceChildren(
            card.link('links.editor', '/v1/ui/rules-editor'),
            card.link('links.failures', '/v1/ui/failures'),
            card.link('links.usageStats', '/v1/ui/usage-stats'),
        );
    }

    function stateCell(target) {
        const box = el('div');
        if (target.available) {
            box.append(badge(t('state.available'), 'ok'));
        } else {
            target.unavailable_reasons.forEach((reason) => box.append(badge(card.reasonLabel(reason), 'bad'), ' '));
        }
        const breaker = target.circuit_breaker;
        if (breaker && breaker.state !== 'closed') {
            box.append(' ', badge(t(`circuit.states.${breaker.state}`), breaker.state === 'open' ? 'bad' : 'warn'));
        }
        if (target.keys.length) box.append(card.keyStates(target.keys));
        return box;
    }

    function speedText(latency) {
        if (!latency) return t('values.none');
        const parts = [];
        if (latency.ttft_ready) parts.push(t('speed.ttft', { value: fmt.ms(latency.ttft_ms) }));
        if (latency.ms_per_token_ready) parts.push(t('speed.perToken', { value: fmt.ms(latency.ms_per_token) }));
        if (latency.success_rate_ready) parts.push(t('speed.success', { value: fmt.share(latency.success_rate) }));
        return parts.length ? parts.join(' · ') : t('speed.notEnough');
    }

    function targetActions(target) {
        const box = el('div', 'ec-actions-cell');
        box.append(
            card.link('actions.provider', `/v1/ui/provider?name=${encodeURIComponent(target.provider)}`),
            card.link('actions.activity', card.activityUrl({ provider: target.provider, model: target.model })),
        );
        const cooling = target.keys.filter((key) => key.cooldown_remaining_seconds > 0);
        if (cooling.length) {
            const clear = el('button', 'rp-btn rp-btn-sm', t('actions.clearCooldown'));
            clear.type = 'button';
            clear.addEventListener('click', () => clearCooldown(target, cooling));
            box.append(clear);
        }
        if (target.circuit_breaker && target.circuit_breaker.state !== 'closed') {
            const reset = el('button', 'rp-btn rp-btn-sm', t('actions.resetCircuit'));
            reset.type = 'button';
            reset.addEventListener('click', () => resetCircuit(target));
            box.append(reset);
        }
        return box;
    }

    function renderTargets() {
        const rows = data.targets.map((target) => {
            const row = el('tr');
            const name = el('div');
            name.append(window.gatewayReport.target(target.model, target.provider));
            name.append(' ', badge(t(`roles.${target.role}`)));
            if (target.upstream_key_pool) name.append(el('div', 'rp-hint', t('targets.pool', { name: target.upstream_key_pool })));
            row.append(
                cell(t('targets.columns.position'), target.position),
                headCell(name),
                cell(t('targets.columns.state'), stateCell(target)),
                cell(t('targets.columns.speed'), speedText(target.latency)),
                cell(t('targets.columns.price'), card.priceText(target.price, target.runtime_cost_free)),
                cell(t('targets.columns.requests'), fmt.number(target.requests_last_hour), 'rp-num'),
                cell(t('targets.columns.actions'), targetActions(target)),
            );
            return row;
        });
        els.targetsBody.replaceChildren(...rows);
        els.targetsEmpty.hidden = rows.length > 0;
    }

    function orderList(order) {
        const list = el('ol', 'ec-order');
        order.positions.forEach((position) => {
            const target = targetByPosition(position);
            const item = el('li');
            item.append(window.gatewayReport.target(target.model, target.provider));
            if (position === order.first_available) {
                item.setAttribute('data-first', '');
                item.append(' ', badge(t('preview.firstNow'), 'ok'));
            } else if (!target.available) {
                item.append(' ', badge(t('preview.skipped', {
                    reasons: target.unavailable_reasons.map(card.reasonLabel).join(', '),
                }), 'bad'));
            }
            list.append(item);
        });
        return list;
    }

    function p2cBlock(preview) {
        const box = el('div');
        ['streaming', 'non_streaming'].forEach((kind) => {
            const probabilities = preview.first_probabilities[kind];
            const scores = preview.p2c_scores[kind];
            box.append(el('h3', null, t(`preview.kinds.${kind}`)));
            const list = el('ul', 'ec-order');
            scores.forEach((score) => {
                const target = targetByPosition(score.position);
                const item = el('li');
                item.append(window.gatewayReport.target(target.model, target.provider));
                const estimate = score.score === null ? t('values.none') : fmt.number(score.score);
                item.append(' · ', t('preview.p2cLine', {
                    chance: fmt.share(probabilities[String(score.position)] || 0),
                    score: estimate,
                }));
                list.append(item);
            });
            box.append(list);
        });
        return box;
    }

    function renderPreview() {
        const preview = data.route_preview;
        els.previewPanel.hidden = !preview;
        if (!preview) return;
        const nodes = [el('p', null, t(`preview.strategies.${preview.strategy}`))];
        if (preview.assumed_prompt_tokens) {
            nodes.push(el('p', 'rp-hint', t('preview.assumption', { tokens: fmt.number(preview.assumed_prompt_tokens) })));
        }
        if (preview.dynamic_penalty) nodes.push(el('p', 'rp-hint', t('preview.penaltyNote')));
        if (preview.rotate_models) nodes.push(el('p', 'rp-hint', t('preview.rotateNote')));
        nodes.push(el('p', 'rp-hint', t('preview.limitsNote')));
        if (preview.error) {
            const callout = el('div', 'rp-callout');
            callout.setAttribute('data-tone', 'bad');
            callout.append(el('b', null, t(`preview.errors.${preview.error.code}`)), el('p', null, preview.error.detail));
            nodes.push(callout);
        }
        if (preview.first_probabilities) nodes.push(p2cBlock(preview));
        preview.orders.forEach((order) => {
            if (preview.orders.length > 1) nodes.push(el('h3', null, t(`preview.kinds.${order.kind}`)));
            nodes.push(orderList(order));
            if (order.first_available === null) nodes.push(el('p', 'rp-hint', t('preview.noneAvailable')));
        });
        els.previewBody.replaceChildren(...nodes);
    }

    function renderSettings() {
        const settings = data.settings || {};
        const entries = Object.entries(settings).filter(([, value]) => value !== null && value !== undefined);
        const facts = [fact(t('settings.kind'), t(`kinds.${data.kind}`))];
        entries.forEach(([key, value]) => {
            const text = typeof value === 'boolean'
                ? t(value ? 'values.yes' : 'values.no')
                : (typeof value === 'object' ? JSON.stringify(value) : String(value));
            facts.push(fact(t(`settings.fields.${key}`), text));
        });
        els.settingsFacts.replaceChildren(...facts);
    }

    function renderUpstream() {
        const rows = data.period.upstream.map((item) => {
            const row = el('tr');
            row.append(
                headCell(window.gatewayReport.target(item.model, item.provider)),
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
        els.title.textContent = i18n.t('model_card:title', { name: modelName });
        document.title = i18n.t('model_card:documentTitle', { name: modelName });
        renderLinks();
        if (!data) return;
        renderKpis();
        renderTargets();
        renderPreview();
        renderSettings();
        renderUpstream();
        const time = i18n.formatDate(new Date(data.generated_at), { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        els.updatedAt.textContent = i18n.t('model_card:updated', { time });
    }

    // The graph shows only this model: gateway -> model -> its providers.
    function graphElements(topology) {
        const modelId = `model:${modelName}`;
        const modelNode = topology.nodes.find((node) => node.id === modelId);
        if (!modelNode) return null;
        const edges = topology.edges.filter((edge) => edge.source === modelId);
        const providerIds = new Set(edges.map((edge) => edge.target));
        const colors = { ok: 'var(--success)', error: 'var(--error)', invalid: 'var(--warning)' };
        const nodes = [
            { id: 'gateway', position: { x: 0, y: 0 }, data: { label: 'LLM Gateway' }, type: 'input' },
            { id: modelId, position: { x: 240, y: 0 }, data: { label: modelName } },
        ];
        let index = 0;
        topology.nodes.filter((node) => providerIds.has(node.id)).forEach((node) => {
            nodes.push({
                id: node.id,
                position: { x: 520, y: (index++) * 70 - 35 * (providerIds.size - 1) },
                data: { label: node.label },
                type: 'output',
                style: { borderColor: colors[node.data.health] || 'var(--border)', borderWidth: 2 },
            });
        });
        const flowEdges = [{ id: 'gateway-model', source: 'gateway', target: modelId, animated: modelNode.data.active > 0 }];
        edges.forEach((edge) => flowEdges.push({
            id: edge.id,
            source: edge.source,
            target: edge.target,
            animated: !!edge.animated,
            label: edge.type === 'context_overflow' ? t('graph.overflow') : String(edge.data.priority),
        }));
        return { nodes, edges: flowEdges };
    }

    async function renderGraph(generation) {
        if (!document.querySelector('link[data-topology-styles]')) {
            const link = document.createElement('link');
            link.rel = 'stylesheet';
            link.href = '/static/vendor/topology.bundle.css';
            link.setAttribute('data-topology-styles', '1');
            document.head.appendChild(link);
        }
        const topology = await card.fetchJson(TOPOLOGY_ENDPOINT);
        if (generation !== requestGeneration) return;
        const flow = graphElements(topology);
        els.graphPanel.hidden = !flow;
        if (!flow) return;
        graphBundle = graphBundle || await import('/static/vendor/topology.bundle.mjs');
        if (generation !== requestGeneration) return;
        const { React, createRoot, ReactFlow, Background, Controls } = graphBundle;
        graphRoot = graphRoot || createRoot(els.graphMount);
        graphRoot.render(React.createElement(
            ReactFlow,
            {
                nodes: flow.nodes,
                edges: flow.edges,
                fitView: true,
                nodesDraggable: false,
                nodesConnectable: false,
                proOptions: { hideAttribution: true },
            },
            React.createElement(Background, null),
            React.createElement(Controls, { showInteractive: false }),
        ));
    }

    async function load() {
        const generation = ++requestGeneration;
        loadAbort?.abort();
        const controller = new AbortController();
        loadAbort = controller;
        try {
            const url = `${CARD_ENDPOINT}/${encodeURIComponent(modelName).replace(/%2F/g, '/')}/card?range=${encodeURIComponent(els.range.value)}`;
            const result = await card.fetchJson(url, { signal: controller.signal });
            if (generation !== requestGeneration) return;
            data = result;
            card.clearError();
            render();
            await renderGraph(generation);
        } catch (error) {
            if (generation !== requestGeneration) return;
            card.reportFailure(error);
        }
    }

    async function clearCooldown(target, keys) {
        const ok = await card.confirm(i18n.t('model_card:confirm.cooldownTitle'), t('confirm.cooldownText', {
            provider: target.provider, model: target.model,
        }));
        if (!ok) return;
        try {
            for (const key of keys) {
                await card.postJson(CLEAR_ENDPOINT, {
                    provider: target.provider, key_fingerprint: key.fingerprint, model: target.model,
                });
            }
            await load();
        } catch (error) {
            card.reportFailure(error);
        }
    }

    async function resetCircuit(target) {
        const ok = await card.confirm(i18n.t('model_card:confirm.circuitTitle'), t('confirm.circuitText', { provider: target.provider }));
        if (!ok) return;
        try {
            await card.postJson(`/v1/admin/providers/${encodeURIComponent(target.provider)}/circuit/reset`, {});
            await load();
        } catch (error) {
            card.reportFailure(error);
        }
    }

    els.range.addEventListener('change', () => void load());
    els.refresh.addEventListener('click', () => void load());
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
        if (!modelName) {
            card.showError({ key: 'model_card:missingName', values: {} });
            return;
        }
        void load();
    }).catch((error) => { console.error(error); card.reportFailure(error); });
});
