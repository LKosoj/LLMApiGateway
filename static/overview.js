document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const DASHBOARD_ENDPOINT = '/v1/api/analytics-dashboard';
    const { apiFetch, bootstrapRoleUI } = window.gatewayAuth;
    const i18n = window.gatewayI18n;

    Theme.attachToggle('darkModeToggle');

    const els = {
        range: document.getElementById('rangeSelect'),
        bucket: document.getElementById('bucketSelect'),
        filtersPanel: document.getElementById('filtersPanel'),
        filtersCount: document.getElementById('filtersCount'),
        filterChips: document.getElementById('filterChips'),
        filterChipsList: document.getElementById('filterChipsList'),
        resetFilters: document.getElementById('resetFiltersBtn'),
        emptyReason: document.getElementById('overviewEmptyReason'),
        providerCost: document.getElementById('providerCost'),
        providerCostMeta: document.getElementById('providerCostMeta'),
        breakdownsHint: document.getElementById('breakdownsHint'),
        breakdownsToggle: document.getElementById('breakdownsToggle'),
        refresh: document.getElementById('refreshBtn'),
        healthBanner: document.getElementById('healthBanner'),
        healthStatus: document.getElementById('healthStatus'),
        healthVersion: document.getElementById('healthVersion'),
        empty: document.getElementById('overviewEmpty'),
        content: document.getElementById('overviewContent'),
        kpiRequests: document.getElementById('kpiRequests'),
        kpiRequestsDelta: document.getElementById('kpiRequestsDelta'),
        kpiTokens: document.getElementById('kpiTokens'),
        kpiTokensDelta: document.getElementById('kpiTokensDelta'),
        kpiCost: document.getElementById('kpiCost'),
        kpiCostDelta: document.getElementById('kpiCostDelta'),
        kpiCostSaved: document.getElementById('kpiCostSaved'),
        kpiCostSavedDelta: document.getElementById('kpiCostSavedDelta'),
        kpiThroughput: document.getElementById('kpiThroughput'),
        kpiThroughputDelta: document.getElementById('kpiThroughputDelta'),
        kpiTtft: document.getElementById('kpiTtft'),
        kpiLatency: document.getElementById('kpiLatency'),
        kpiLatencyDelta: document.getElementById('kpiLatencyDelta'),
        kpiActive: document.getElementById('kpiActive'),
        kpiErrors: document.getElementById('kpiErrors'),
        kpiErrorsNote: document.getElementById('kpiErrorsNote'),
        kpiErrorsDelta: document.getElementById('kpiErrorsDelta'),
        kpiRejections: document.getElementById('kpiRejections'),
        kpiRejectionsNote: document.getElementById('kpiRejectionsNote'),
        lifetime: document.getElementById('overviewLifetime'),
        trendMetric: document.getElementById('trendMetric'),
        trendMeta: document.getElementById('trendMeta'),
        trendChart: document.getElementById('trendChart'),
        breakdownTabs: document.getElementById('breakdownTabs'),
        breakdownsHead: document.getElementById('breakdownsHead'),
        topModelsBody: document.getElementById('topModelsBody'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
        banners: document.getElementById('ovBanners'),
        providerStatus: document.getElementById('providerStatus'),
        providerStatusBody: document.getElementById('providerStatusBody'),
    };
    const drillCards = Array.from(document.querySelectorAll('[data-drill-card]'));
    const filterSelects = Array.from(document.querySelectorAll('select[data-filter]'));
    const tabButtons = Array.from(els.breakdownTabs.querySelectorAll('[role="tab"]'));

    const pageStatus = window.gatewayUi.createStatus(els.messageArea, {
        rawDetailElement: els.messageDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });

    let currentRole = null;
    let activeTab = 'resolved_targets';
    let lastPayload = null;
    let lastHealth = null;
    let lastHealthFailed = false;
    let requestGeneration = 0;
    let dashboardAbortController = null;
    let healthAbortController = null;
    let unsubscribeLocale = null;
    let stopped = false;
    // Предупреждения и состояние провайдеров грузятся отдельно от дашборда: у каждого источника
    // своё значение {data} или {error}, null - ещё не загружено.
    const alerts = { quota: null, status: null, models: null };
    let gatewayModels = null;
    let alertsGeneration = 0;
    let alertsAbortController = null;
    const links = window.gatewayLinks;
    const QUOTA_WARN_RATIO = 0.9;
    const LIMIT_WARN_RATIO = 0.1;
    const BANNER_LIST_LIMIT = 3;

    // Фильтры отчёта: значение select = параметр запроса /v1/api/analytics-dashboard.
    // Списки значений приходят в filter_options ответа (то, что встречалось за период).
    const FILTER_OPTION_SOURCES = {
        operation: 'operations',
        gateway_model: 'gateway_models',
        provider: 'providers',
        model: 'models',
        x_title: 'x_titles',
        upstream_key_fingerprint: 'upstream_keys',
    };
    const FILTER_FIXED_OPTIONS = {
        cost_source: ['upstream', 'token_registry', 'other', 'mixed', 'unknown'],
        api_key_scope: ['unattributed'],
    };
    const MASTER_FILTERS = new Set(['api_key_scope', 'upstream_key_fingerprint']);
    // Отказы хранятся без полей маршрута: сервер скрывает их, когда активен любой из этих фильтров.
    const ROUTING_FILTERS = new Set(['operation', 'gateway_model', 'provider', 'model', 'x_title', 'cost_source', 'upstream_key_fingerprint']);
    // Попытки у провайдеров не знают клиента и источник стоимости.
    const ATTEMPT_IGNORED_FILTERS = new Set(['x_title', 'cost_source']);
    // Почасовой шаг на длинном периоде даёт тысячи точек.
    const HOUR_BUCKET_RANGES = new Set(['24h', '7d']);
    const BREAKDOWN_PAGE_SIZE = 10;
    // Сервер отдаёт в каждой разбивке не больше 20 строк (самые частые по запросам).
    const SERVER_BREAKDOWN_LIMIT = 20;
    const PROVIDER_COST_BARS = 8;
    let showAllRows = false;

    function isMaster() {
        return currentRole === 'master';
    }

    function applyMasterRoleUI() {
        const master = isMaster();
        drillCards.forEach((card) => {
            card.classList.toggle('ov-kpi-linkable', master);
            const link = card.querySelector('.ov-kpi-drill');
            if (link) link.hidden = !master;
        });
        els.providerStatus.hidden = !master;
        ['api_keys', 'upstream'].forEach((tab) => {
            const button = els.breakdownTabs.querySelector(`[data-tab="${tab}"]`);
            if (button) button.hidden = !master;
        });
        document.querySelectorAll('.ov-filters-grid [data-master-only]').forEach((field) => {
            field.hidden = !master;
        });
        if (!master) {
            filterSelects.forEach((select) => {
                if (MASTER_FILTERS.has(select.dataset.filter)) select.value = '';
            });
        }
        if (!master && (activeTab === 'api_keys' || activeTab === 'upstream')) {
            setActiveTab('resolved_targets');
        }
    }

    function activeFilters() {
        return filterSelects
            .filter((select) => select.value && (isMaster() || !MASTER_FILTERS.has(select.dataset.filter)))
            .map((select) => ({ name: select.dataset.filter, value: select.value, select }));
    }

    // Данные о попытках (fallback) сервер не фильтрует по клиенту и источнику стоимости.
    function attemptFiltersIgnored() {
        return activeFilters().some((filter) => ATTEMPT_IGNORED_FILTERS.has(filter.name));
    }

    function filterLabel(select) {
        const label = document.querySelector(`label[for="${select.id}"]`);
        return label ? label.textContent.trim() : select.dataset.filter;
    }

    function filterValueText(name, value) {
        if (name === 'cost_source') return i18n.t(`overview:filters.costSourceOptions.${value}`);
        if (name === 'api_key_scope') return i18n.t('overview:filters.keyScopeOptions.unattributed');
        return value;
    }

    function setSelectOptions(select, values) {
        const current = select.value;
        const list = values.slice();
        // Выбранное значение остаётся в списке, даже если за новый период его нет.
        if (current && !list.includes(current)) list.unshift(current);
        const allOption = document.createElement('option');
        allOption.value = '';
        allOption.textContent = i18n.t('overview:filters.all');
        const options = list.map((value) => {
            const option = document.createElement('option');
            option.value = value;
            option.textContent = filterValueText(select.dataset.filter, value);
            if (FILTER_OPTION_SOURCES[select.dataset.filter]) {
                option.lang = 'und';
                option.dir = 'auto';
            }
            return option;
        });
        select.replaceChildren(allOption, ...options);
        select.value = current;
    }

    function renderFilterOptions(payload) {
        const options = (payload && payload.filter_options) || {};
        filterSelects.forEach((select) => {
            const name = select.dataset.filter;
            const fixed = FILTER_FIXED_OPTIONS[name];
            const values = fixed || (Array.isArray(options[FILTER_OPTION_SOURCES[name]]) ? options[FILTER_OPTION_SOURCES[name]] : []);
            setSelectOptions(select, values.map(String));
        });
    }

    function renderFilterState() {
        const filters = activeFilters();
        els.filtersCount.hidden = filters.length === 0;
        els.filtersCount.textContent = String(filters.length);
        els.filterChips.hidden = filters.length === 0;
        els.filterChipsList.replaceChildren(...filters.map((filter) => {
            const chip = document.createElement('span');
            chip.className = 'ov-filter-chip';
            const label = filterLabel(filter.select);
            const text = document.createElement('span');
            text.textContent = `${label}: `;
            const value = document.createElement('strong');
            value.textContent = filterValueText(filter.name, filter.value);
            value.lang = FILTER_OPTION_SOURCES[filter.name] ? 'und' : '';
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'ov-filter-chip-remove';
            remove.textContent = '×';
            remove.setAttribute('aria-label', i18n.t('overview:filters.removeAria', { name: label }));
            remove.addEventListener('click', () => {
                filter.select.value = '';
                onFiltersChanged();
            });
            chip.append(text, value, remove);
            return chip;
        }));
        const hourOption = els.bucket.querySelector('option[value="hour"]');
        const hourAllowed = HOUR_BUCKET_RANGES.has(els.range.value);
        if (hourOption) hourOption.disabled = !hourAllowed;
        if (!hourAllowed && els.bucket.value === 'hour') els.bucket.value = '';
    }

    function readUrlState() {
        const params = new URLSearchParams(window.location.search);
        const range = params.get('range');
        if (range && Array.from(els.range.options).some((option) => option.value === range)) els.range.value = range;
        const bucket = params.get('bucket');
        if (bucket && Array.from(els.bucket.options).some((option) => option.value === bucket)) els.bucket.value = bucket;
        let any = false;
        filterSelects.forEach((select) => {
            const value = params.get(select.dataset.filter);
            if (!value) return;
            const fixed = FILTER_FIXED_OPTIONS[select.dataset.filter];
            // Ручная ссылка с неизвестным значением не должна давать 400 и неверный чип.
            if (fixed && !fixed.includes(value)) return;
            // Значения из адреса добавляются в список до прихода filter_options.
            setSelectOptions(select, [value]);
            select.value = value;
            any = true;
        });
        if (any) els.filtersPanel.open = true;
    }

    function writeUrlState() {
        const params = new URLSearchParams();
        if (els.range.value !== '7d') params.set('range', els.range.value);
        if (els.bucket.value) params.set('bucket', els.bucket.value);
        activeFilters().forEach((filter) => params.set(filter.name, filter.value));
        const query = params.toString();
        window.history.replaceState(null, '', `${window.location.pathname}${query ? `?${query}` : ''}${window.location.hash}`);
    }

    function onFiltersChanged() {
        renderFilterState();
        writeUrlState();
        void loadDashboard();
    }

    function numberValue(value) {
        const parsed = Number(value);
        return Number.isFinite(parsed) ? parsed : 0;
    }

    function formatNumber(value) {
        return i18n.formatNumber(numberValue(value));
    }

    function formatMoney(value) {
        return i18n.formatCurrency(numberValue(value), 'USD', {
            minimumFractionDigits: 4,
            maximumFractionDigits: 4,
        });
    }

    function formatDuration(value) {
        if (value == null) return i18n.t('overview:values.notAvailable');
        const ms = numberValue(value);
        if (!ms) return i18n.t('overview:values.notAvailable');
        if (ms < 1000) return i18n.t('overview:format.milliseconds', { value: formatNumber(ms) });
        return i18n.t('overview:format.seconds', {
            value: i18n.formatNumber(ms / 1000, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
        });
    }

    function formatThroughput(value) {
        if (value == null) return i18n.t('overview:values.notAvailable');
        const num = Number(value);
        if (!Number.isFinite(num) || num <= 0) return i18n.t('overview:values.notAvailable');
        return i18n.t('overview:format.tokensPerSecond', {
            value: i18n.formatNumber(num, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
        });
    }

    function formatPercent(value) {
        if (value == null) return i18n.t('overview:values.notAvailable');
        const num = Number(value);
        if (!Number.isFinite(num)) return i18n.t('overview:values.notAvailable');
        return i18n.t('overview:format.percent', {
            value: i18n.formatNumber(num, { maximumFractionDigits: 1 }),
        });
    }

    function formatTtftPair(p50, p95) {
        const hasP50 = p50 != null && numberValue(p50) > 0;
        const hasP95 = p95 != null && numberValue(p95) > 0;
        if (!hasP50 && !hasP95) return i18n.t('overview:values.notAvailable');
        return i18n.t('overview:format.pair', {
            first: formatDuration(p50),
            second: formatDuration(p95),
        });
    }

    function formatDateShort(isoString) {
        if (!isoString) return '';
        const parsed = new Date(isoString);
        if (Number.isNaN(parsed.getTime())) return String(isoString);
        return i18n.formatDate(parsed, {
            year: 'numeric',
            month: 'short',
            day: 'numeric',
        });
    }

    function renderDelta(el, current, previous, { upIsBad = null } = {}) {
        if (!el) return;
        if (previous == null || current == null) {
            el.hidden = true;
            el.textContent = '';
            return;
        }
        const cur = Number(current);
        const prev = Number(previous);
        if (!Number.isFinite(cur) || !Number.isFinite(prev)) {
            el.hidden = true;
            el.textContent = '';
            return;
        }

        let text = '';
        let tone = 'neutral';
        if (prev === 0) {
            if (cur === 0) {
                text = i18n.t('overview:delta.flat');
            } else if (cur > 0) {
                text = i18n.t('overview:delta.new');
                tone = upIsBad === true ? 'bad' : upIsBad === false ? 'ok' : 'neutral';
            } else {
                text = i18n.t('overview:delta.flat');
            }
        } else {
            const pct = ((cur - prev) / Math.abs(prev)) * 100;
            const rounded = Math.round(pct * 10) / 10;
            if (rounded === 0) {
                text = i18n.t('overview:delta.flat');
            } else {
                const value = i18n.formatNumber(Math.abs(rounded), { maximumFractionDigits: 1 });
                text = i18n.t(rounded > 0 ? 'overview:delta.up' : 'overview:delta.down', { value });
                if (upIsBad === true) {
                    tone = rounded > 0 ? 'bad' : 'ok';
                } else if (upIsBad === false) {
                    tone = rounded > 0 ? 'ok' : 'bad';
                }
            }
        }

        el.dataset.tone = tone;
        el.textContent = text;
        el.hidden = false;
    }

    function svgEl(tagName, attrs = {}) {
        const el = document.createElementNS(SVG_NS, tagName);
        Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, String(value)));
        return el;
    }

    function svgText(text, attrs = {}) {
        const el = svgEl('text', attrs);
        el.textContent = text;
        return el;
    }

    function renderEmptyChart(container, message) {
        const empty = document.createElement('div');
        empty.className = 'ov-chart-empty';
        empty.textContent = message;
        container.replaceChildren(empty);
    }

    function buildDashboardUrl() {
        const params = new URLSearchParams();
        params.set('range', els.range.value);
        if (els.bucket.value) params.set('bucket', els.bucket.value);
        activeFilters().forEach((filter) => params.set(filter.name, filter.value));
        params.set('compare', 'previous');
        return `${DASHBOARD_ENDPOINT}?${params.toString()}`;
    }

    function showError(message, rawDetail = null) {
        els.messageArea.hidden = false;
        els.messageDetail.hidden = rawDetail === null;
        pageStatus.error(message, { rawDetail });
    }

    function clearError() {
        pageStatus.clear();
        els.messageArea.hidden = true;
        els.messageDetail.hidden = true;
    }

    function renderHealth(health, failed) {
        if (failed || !health) {
            els.healthBanner.dataset.healthState = 'error';
            els.healthStatus.textContent = i18n.t('overview:health.unavailable');
            els.healthVersion.textContent = '';
            return;
        }
        const status = health.status === 'ok' ? 'ok' : 'error';
        els.healthBanner.dataset.healthState = status;
        const phaseKey = ['starting', 'ready', 'stopping', 'failed'].includes(health.phase)
            ? health.phase
            : 'unknown';
        els.healthStatus.textContent = i18n.t(`overview:health.status.${status}`, {
            phase: i18n.t(`overview:health.phase.${phaseKey}`),
        });
        els.healthVersion.textContent = health.version
            ? i18n.t('overview:health.version', { version: health.version })
            : '';
    }

    function renderKpis(payload) {
        const totals = payload.totals || {};
        const prevTotals = payload.previous && payload.previous.totals ? payload.previous.totals : null;
        const prevFallbackSummary =
            payload.previous && payload.previous.fallback && payload.previous.fallback.summary
                ? payload.previous.fallback.summary
                : null;

        els.kpiRequests.textContent = formatNumber(totals.requests);
        renderDelta(els.kpiRequestsDelta, totals.requests, prevTotals ? prevTotals.requests : null, {
            upIsBad: null,
        });

        els.kpiTokens.textContent = formatNumber(totals.total_tokens);
        renderDelta(els.kpiTokensDelta, totals.total_tokens, prevTotals ? prevTotals.total_tokens : null, {
            upIsBad: null,
        });

        els.kpiCost.textContent = formatMoney(totals.cost);
        renderDelta(els.kpiCostDelta, totals.cost, prevTotals ? prevTotals.cost : null, {
            upIsBad: true,
        });

        els.kpiCostSaved.textContent = formatMoney(totals.cost_saved);
        renderDelta(els.kpiCostSavedDelta, totals.cost_saved, prevTotals ? prevTotals.cost_saved : null, {
            upIsBad: false,
        });

        els.kpiThroughput.textContent = formatThroughput(totals.tokens_per_second);
        const throughputCurrent =
            totals.tokens_per_second != null && numberValue(totals.tokens_per_second) > 0
                ? totals.tokens_per_second
                : null;
        renderDelta(
            els.kpiThroughputDelta,
            throughputCurrent,
            prevTotals ? prevTotals.tokens_per_second : null,
            { upIsBad: false }
        );

        els.kpiTtft.textContent = formatTtftPair(totals.ttft_p50_ms, totals.ttft_p95_ms);

        els.kpiLatency.textContent = formatDuration(totals.duration_p95_ms);
        const latencyCurrent =
            totals.duration_p95_ms != null && numberValue(totals.duration_p95_ms) > 0
                ? totals.duration_p95_ms
                : null;
        renderDelta(
            els.kpiLatencyDelta,
            latencyCurrent,
            prevTotals ? prevTotals.duration_p95_ms : null,
            { upIsBad: true }
        );

        els.kpiActive.textContent = formatNumber(totals.active_requests);

        els.kpiErrors.textContent = formatNumber(totals.fallback_errors);
        renderDelta(
            els.kpiErrorsDelta,
            totals.fallback_errors,
            prevFallbackSummary ? prevFallbackSummary.errors : null,
            { upIsBad: true }
        );

        // При фильтрах по маршруту сервер не считает отказы: показываем прочерк, а не ложный ноль.
        const rejectionsHidden = activeFilters().some((filter) => ROUTING_FILTERS.has(filter.name));
        els.kpiRejections.textContent = rejectionsHidden ? i18n.t('overview:values.notAvailable') : formatNumber(totals.rejections);
        els.kpiRejections.title = rejectionsHidden ? i18n.t('overview:filters.rejectionsHidden') : '';
        els.kpiRejectionsNote.hidden = !rejectionsHidden;
        els.kpiRejectionsNote.title = els.kpiRejections.title;
        els.kpiErrorsNote.hidden = !attemptFiltersIgnored();
    }

    function renderLifetime(lifetime) {
        if (!lifetime || typeof lifetime !== 'object') {
            els.lifetime.hidden = true;
            els.lifetime.replaceChildren();
            return;
        }
        const items = [];
        const label = document.createElement('span');
        label.className = 'ov-lifetime-label';
        label.textContent = i18n.t('overview:lifetime.label');
        items.push(label);

        const metrics = [
            i18n.t('overview:lifetime.requests', { value: formatNumber(lifetime.requests) }),
            i18n.t('overview:lifetime.tokens', { value: formatNumber(lifetime.total_tokens) }),
            i18n.t('overview:lifetime.cost', { value: formatMoney(lifetime.cost) }),
            i18n.t('overview:lifetime.costSaved', { value: formatMoney(lifetime.cost_saved) }),
        ];
        metrics.forEach((text) => {
            const span = document.createElement('span');
            span.className = 'ov-lifetime-item';
            span.textContent = text;
            items.push(span);
        });

        if (lifetime.first_event_at) {
            const since = document.createElement('span');
            since.className = 'ov-lifetime-since';
            since.textContent = i18n.t('overview:lifetime.since', {
                date: formatDateShort(lifetime.first_event_at),
            });
            items.push(since);
        }

        els.lifetime.replaceChildren(...items);
        els.lifetime.hidden = false;
    }

    function formatTrendMetric(metric, value) {
        if (metric === 'cost') return formatMoney(value);
        return formatNumber(value);
    }

    function pickXLabelIndices(count) {
        if (count <= 0) return [];
        if (count <= 6) {
            return Array.from({ length: count }, (_, idx) => idx);
        }
        const indices = new Set([0, count - 1]);
        const slots = 5;
        for (let i = 1; i < slots; i += 1) {
            indices.add(Math.round((i * (count - 1)) / slots));
        }
        return Array.from(indices).sort((a, b) => a - b);
    }

    function renderTrend(payload) {
        const rawMetric = els.trendMetric.value;
        const metric = rawMetric === 'cost' || rawMetric === 'total_tokens' ? rawMetric : 'requests';
        const points = ((payload.series && payload.series.usage) || []).slice();
        els.trendMeta.textContent = i18n.t('overview:trend.meta', { count: points.length });
        if (points.length === 0) {
            renderEmptyChart(els.trendChart, i18n.t('overview:trend.empty'));
            return;
        }

        const width = 720;
        const height = 240;
        const pad = { top: 16, right: 18, bottom: 34, left: 64 };
        const chartW = width - pad.left - pad.right;
        const chartH = height - pad.top - pad.bottom;
        const maxY = Math.max(...points.map((point) => numberValue(point[metric])), metric === 'cost' ? 0.0001 : 1);
        const xFor = (idx) => pad.left + (points.length === 1 ? chartW / 2 : (idx / (points.length - 1)) * chartW);
        const yFor = (value) => pad.top + chartH - (numberValue(value) / maxY) * chartH;
        const linePoints = points.map((point, idx) => `${xFor(idx)},${yFor(point[metric])}`).join(' ');
        const areaPoints = `${pad.left},${pad.top + chartH} ${linePoints} ${pad.left + chartW},${pad.top + chartH}`;

        const svg = svgEl('svg', {
            viewBox: `0 0 ${width} ${height}`,
            role: 'img',
            'aria-label': i18n.t('overview:trend.aria'),
        });
        for (let i = 0; i <= 4; i += 1) {
            const y = pad.top + (chartH / 4) * i;
            svg.appendChild(svgEl('line', { x1: pad.left, y1: y, x2: pad.left + chartW, y2: y, class: 'ov-grid-line' }));
        }
        svg.appendChild(svgEl('line', { x1: pad.left, y1: pad.top + chartH, x2: pad.left + chartW, y2: pad.top + chartH, class: 'ov-axis' }));
        svg.appendChild(svgEl('line', { x1: pad.left, y1: pad.top, x2: pad.left, y2: pad.top + chartH, class: 'ov-axis' }));
        if (points.length > 1) {
            svg.appendChild(svgEl('polygon', { points: areaPoints, class: 'ov-area' }));
            svg.appendChild(svgEl('polyline', { points: linePoints, class: 'ov-line' }));
        }

        const crosshair = svgEl('line', {
            x1: pad.left,
            y1: pad.top,
            x2: pad.left,
            y2: pad.top + chartH,
            class: 'ov-crosshair',
            visibility: 'hidden',
        });
        svg.appendChild(crosshair);

        const activePoint = svgEl('circle', {
            cx: pad.left,
            cy: pad.top + chartH,
            r: 5.5,
            class: 'ov-point-active',
            visibility: 'hidden',
        });
        svg.appendChild(activePoint);

        const tooltip = document.createElement('div');
        tooltip.className = 'ov-chart-tooltip';
        tooltip.hidden = true;
        const tooltipTime = document.createElement('div');
        tooltipTime.className = 'ov-chart-tooltip-time';
        const tooltipVal = document.createElement('div');
        tooltipVal.className = 'ov-chart-tooltip-val';
        tooltip.append(tooltipTime, tooltipVal);

        const showPointTooltip = (point, idx) => {
            const cx = xFor(idx);
            const cy = yFor(point[metric]);
            crosshair.setAttribute('x1', String(cx));
            crosshair.setAttribute('x2', String(cx));
            crosshair.setAttribute('visibility', 'visible');
            activePoint.setAttribute('cx', String(cx));
            activePoint.setAttribute('cy', String(cy));
            activePoint.setAttribute('visibility', 'visible');

            tooltipTime.textContent = String(point.time_period || '');
            tooltipVal.textContent = formatTrendMetric(metric, point[metric]);
            tooltip.hidden = false;

            const chartRect = els.trendChart.getBoundingClientRect();
            const svgRect = svg.getBoundingClientRect();
            const pointX = (svgRect.left - chartRect.left) + (cx / width) * svgRect.width;
            const pointY = (svgRect.top - chartRect.top) + (cy / height) * svgRect.height;
            const halfW = tooltip.offsetWidth / 2;
            const minLeft = halfW + 8;
            const maxLeft = Math.max(minLeft, els.trendChart.clientWidth - halfW - 8);
            const clampedLeft = Math.min(maxLeft, Math.max(minLeft, pointX));
            const flipBelow = pointY - tooltip.offsetHeight - 12 < 0;
            tooltip.classList.toggle('is-below', flipBelow);
            tooltip.style.left = `${clampedLeft}px`;
            tooltip.style.top = `${pointY}px`;
        };

        const hidePointTooltip = () => {
            crosshair.setAttribute('visibility', 'hidden');
            activePoint.setAttribute('visibility', 'hidden');
            tooltip.hidden = true;
        };

        points.forEach((point, idx) => {
            const cx = xFor(idx);
            const cy = yFor(point[metric]);
            svg.appendChild(svgEl('circle', { cx, cy, r: 3.5, class: 'ov-point' }));

            const labelText = i18n.t('overview:trend.pointLabel', {
                period: String(point.time_period || ''),
                value: formatTrendMetric(metric, point[metric]),
            });
            const hit = svgEl('circle', {
                cx,
                cy,
                r: 14,
                class: 'ov-hit',
                tabindex: '0',
                role: 'button',
                'aria-label': labelText,
            });
            const title = svgEl('title');
            title.textContent = labelText;
            hit.appendChild(title);
            hit.addEventListener('mouseenter', () => showPointTooltip(point, idx));
            hit.addEventListener('focus', () => showPointTooltip(point, idx));
            hit.addEventListener('mouseleave', hidePointTooltip);
            hit.addEventListener('blur', hidePointTooltip);
            svg.appendChild(hit);
        });

        const labelIndices = pickXLabelIndices(points.length);
        labelIndices.forEach((idx) => {
            const anchor =
                points.length === 1 ? 'middle' : idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle';
            svg.appendChild(
                svgText(String(points[idx].time_period || ''), {
                    x: xFor(idx),
                    y: height - 9,
                    class: 'ov-chart-label',
                    'text-anchor': anchor,
                })
            );
        });

        svg.appendChild(
            svgText(formatTrendMetric(metric, maxY), {
                x: 6,
                y: yFor(maxY) + 4,
                class: 'ov-chart-label',
            })
        );

        els.trendChart.replaceChildren(svg, tooltip);
    }

    const BREAKDOWN_CONFIG = {
        resolved_targets: {
            columns: [
                { key: 'overview:breakdowns.columns.model', numeric: false, render: (item) => item.label },
                { key: 'overview:breakdowns.columns.requests', numeric: true, render: (item) => formatNumber(item.requests) },
                { key: 'overview:breakdowns.columns.tokens', numeric: true, render: (item) => formatNumber(item.total_tokens) },
                { key: 'overview:breakdowns.columns.cost', numeric: true, render: (item) => formatMoney(item.cost) },
                { key: 'overview:breakdowns.columns.costSaved', numeric: true, render: (item) => formatMoney(item.cost_saved) },
                { key: 'overview:breakdowns.columns.throughput', numeric: true, render: (item) => formatThroughput(item.tokens_per_second) },
                { key: 'overview:breakdowns.columns.successRate', numeric: true, render: (item) => formatPercent(item.fallback_success_rate) },
            ],
        },
        providers: {
            columns: [
                { key: 'overview:breakdowns.columns.provider', numeric: false, render: (item) => item.label },
                { key: 'overview:breakdowns.columns.requests', numeric: true, render: (item) => formatNumber(item.requests) },
                { key: 'overview:breakdowns.columns.tokens', numeric: true, render: (item) => formatNumber(item.total_tokens) },
                { key: 'overview:breakdowns.columns.cost', numeric: true, render: (item) => formatMoney(item.cost) },
                { key: 'overview:breakdowns.columns.costSaved', numeric: true, render: (item) => formatMoney(item.cost_saved) },
                { key: 'overview:breakdowns.columns.throughput', numeric: true, render: (item) => formatThroughput(item.tokens_per_second) },
                { key: 'overview:breakdowns.columns.ttft', numeric: true, render: (item) => formatDuration(item.ttft_avg_ms) },
                { key: 'overview:breakdowns.columns.p95', numeric: true, render: (item) => formatDuration(item.duration_p95_ms) },
                { key: 'overview:breakdowns.columns.successRate', numeric: true, render: (item) => formatPercent(item.fallback_success_rate) },
            ],
        },
        operations: {
            columns: [
                { key: 'overview:breakdowns.columns.operation', numeric: false, render: (item) => item.label },
                { key: 'overview:breakdowns.columns.requests', numeric: true, render: (item) => formatNumber(item.requests) },
                { key: 'overview:breakdowns.columns.tokens', numeric: true, render: (item) => formatNumber(item.total_tokens) },
                { key: 'overview:breakdowns.columns.cost', numeric: true, render: (item) => formatMoney(item.cost) },
                { key: 'overview:breakdowns.columns.costSaved', numeric: true, render: (item) => formatMoney(item.cost_saved) },
                { key: 'overview:breakdowns.columns.throughput', numeric: true, render: (item) => formatThroughput(item.tokens_per_second) },
                { key: 'overview:breakdowns.columns.avgDuration', numeric: true, render: (item) => formatDuration(item.avg_duration_ms) },
            ],
        },
        api_keys: {
            columns: [
                { key: 'overview:breakdowns.columns.key', numeric: false, render: (item) => item.api_key_name || item.label },
                { key: 'overview:breakdowns.columns.requests', numeric: true, render: (item) => formatNumber(item.requests) },
                { key: 'overview:breakdowns.columns.tokens', numeric: true, render: (item) => formatNumber(item.total_tokens) },
                { key: 'overview:breakdowns.columns.cost', numeric: true, render: (item) => formatMoney(item.cost) },
                { key: 'overview:breakdowns.columns.costSaved', numeric: true, render: (item) => formatMoney(item.cost_saved) },
                { key: 'overview:breakdowns.columns.throughput', numeric: true, render: (item) => formatThroughput(item.tokens_per_second) },
            ],
        },
        x_titles: {
            columns: [
                { key: 'overview:breakdowns.columns.client', numeric: false, render: (item) => item.label },
                { key: 'overview:breakdowns.columns.requests', numeric: true, render: (item) => formatNumber(item.requests) },
                { key: 'overview:breakdowns.columns.tokens', numeric: true, render: (item) => formatNumber(item.total_tokens) },
                { key: 'overview:breakdowns.columns.cost', numeric: true, render: (item) => formatMoney(item.cost) },
                { key: 'overview:breakdowns.columns.costSaved', numeric: true, render: (item) => formatMoney(item.cost_saved) },
                { key: 'overview:breakdowns.columns.throughput', numeric: true, render: (item) => formatThroughput(item.tokens_per_second) },
            ],
        },
    };

    BREAKDOWN_CONFIG.upstream = {
        rows: (payload) => (payload.reliability && payload.reliability.fallback && payload.reliability.fallback.upstream) || [],
        columns: [
            { key: 'overview:breakdowns.columns.target', numeric: false, render: (item) => `${item.provider || '?'} / ${item.model || '?'}` },
            { key: 'overview:breakdowns.columns.operation', numeric: false, render: (item) => item.operation || '' },
            { key: 'overview:breakdowns.columns.upstreamKey', numeric: false, technical: true, render: (item) => item.upstream_key_fingerprint || i18n.t('overview:values.notAvailable') },
            { key: 'overview:breakdowns.columns.attempts', numeric: true, render: (item) => formatNumber(item.attempts) },
            { key: 'overview:breakdowns.columns.successRate', numeric: true, render: (item) => formatPercent(item.success_rate) },
            { key: 'overview:breakdowns.columns.errors', numeric: true, render: (item) => formatNumber(item.errors) },
            { key: 'overview:breakdowns.columns.avgDuration', numeric: true, render: (item) => formatDuration(item.avg_duration_ms) },
            { key: 'overview:breakdowns.columns.maxDuration', numeric: true, render: (item) => formatDuration(item.max_duration_ms) },
            { key: 'overview:breakdowns.columns.topError', numeric: false, technical: true, render: (item) => item.top_error_type || i18n.t('overview:values.notAvailable') },
        ],
    };
    const MASTER_TABS = new Set(['api_keys', 'upstream']);

    function setActiveTab(tabName, { focus = false } = {}) {
        if (!BREAKDOWN_CONFIG[tabName]) return;
        if (MASTER_TABS.has(tabName) && !isMaster()) return;
        if (tabName !== activeTab) showAllRows = false;
        activeTab = tabName;
        let activeBtn = null;
        tabButtons.forEach((btn) => {
            const selected = btn.dataset.tab === activeTab;
            btn.setAttribute('aria-selected', selected ? 'true' : 'false');
            btn.tabIndex = selected ? 0 : -1;
            if (selected) activeBtn = btn;
        });
        if (focus && activeBtn) activeBtn.focus();
        if (lastPayload) renderBreakdowns(lastPayload);
    }

    function isKnownName(value) {
        return Boolean(value) && value !== 'unknown';
    }

    function modelNode(item) {
        if (gatewayModels && gatewayModels.has(item.model)) {
            return links.link(item.model, links.modelUrl(item.model), 'ov-cell-link');
        }
        return links.link(
            item.model,
            links.activityUrl({ provider: item.provider, model: item.model }),
            'ov-cell-link',
        );
    }

    // Ссылки в первой ячейке строки разбивки (только master): карточки и Активность.
    // Текст ячейки остаётся прежним, меняется только его разметка.
    function firstCellNodes(tab, item, text) {
        if ((tab === 'resolved_targets' || tab === 'upstream') && isKnownName(item.provider) && isKnownName(item.model)) {
            return [
                links.link(item.provider, links.providerUrl(item.provider), 'ov-cell-link'),
                document.createTextNode(' / '),
                modelNode(item),
            ];
        }
        if (tab === 'providers' && isKnownName(item.label)) {
            return [links.link(text, links.providerUrl(item.label), 'ov-cell-link')];
        }
        if (tab === 'api_keys' && item.api_key_id !== null && item.api_key_id !== undefined) {
            const row = document.createElement('span');
            row.className = 'ov-row-links';
            row.append(
                links.link(i18n.t('overview:links.activity'), links.activityUrl({ key_id: item.api_key_id })),
                links.link(i18n.t('overview:links.quota'), '/v1/ui/quota'),
            );
            return [document.createTextNode(text), row];
        }
        return null;
    }

    function renderBreakdowns(payload) {
        const effectiveTab = MASTER_TABS.has(activeTab) && !isMaster() ? 'resolved_targets' : activeTab;
        const config = BREAKDOWN_CONFIG[effectiveTab] || BREAKDOWN_CONFIG.resolved_targets;
        const columns = config.columns;

        const headRow = document.createElement('tr');
        columns.forEach((col) => {
            const th = document.createElement('th');
            th.textContent = i18n.t(col.key);
            if (col.numeric) th.className = 'ov-num';
            headRow.appendChild(th);
        });
        els.breakdownsHead.replaceChildren(headRow);

        const allRows = config.rows ? config.rows(payload) : ((payload.breakdowns && payload.breakdowns[effectiveTab]) || []);
        const rows = showAllRows ? allRows : allRows.slice(0, BREAKDOWN_PAGE_SIZE);
        renderBreakdownsFoot(effectiveTab, allRows.length);
        if (rows.length === 0) {
            const row = document.createElement('tr');
            const cell = document.createElement('td');
            cell.colSpan = columns.length;
            cell.className = 'ov-table-empty';
            cell.textContent = i18n.t('overview:breakdowns.empty');
            row.appendChild(cell);
            els.topModelsBody.replaceChildren(row);
            return;
        }

        const nodes = rows.map((item) => {
            const row = document.createElement('tr');
            columns.forEach((col, colIdx) => {
                const cell = document.createElement('td');
                if (colIdx === 0) {
                    const text = String(col.render(item) || i18n.t('overview:values.unknownLabel'));
                    cell.lang = 'und';
                    cell.dir = 'auto';
                    const linked = isMaster() ? firstCellNodes(effectiveTab, item, text) : null;
                    if (linked) cell.append(...linked);
                    else cell.textContent = text;
                } else {
                    cell.textContent = col.render(item);
                    if (col.numeric) cell.className = 'ov-num';
                    if (col.technical) cell.lang = 'und';
                }
                row.appendChild(cell);
            });
            return row;
        });
        els.topModelsBody.replaceChildren(...nodes);
    }

    function renderBreakdownsFoot(tab, total) {
        const hints = [];
        if (tab === 'upstream') {
            hints.push(i18n.t('overview:breakdowns.upstreamHint'));
            if (attemptFiltersIgnored()) hints.push(i18n.t('overview:breakdowns.upstreamIgnoredFilters'));
        } else {
            if (tab === 'providers') hints.push(i18n.t('overview:breakdowns.providerCostAttribution'));
            if (total >= SERVER_BREAKDOWN_LIMIT) hints.push(i18n.t('overview:breakdowns.serverLimit', { limit: SERVER_BREAKDOWN_LIMIT }));
            const hasAttemptColumn = BREAKDOWN_CONFIG[tab].columns.some((col) => col.key === 'overview:breakdowns.columns.successRate');
            if (hasAttemptColumn && attemptFiltersIgnored()) hints.push(i18n.t('overview:breakdowns.successRateIgnoredFilters'));
        }
        const collapsible = total > BREAKDOWN_PAGE_SIZE;
        if (collapsible && !showAllRows) {
            hints.unshift(i18n.t('overview:breakdowns.shownOf', { shown: BREAKDOWN_PAGE_SIZE, total }));
        }
        els.breakdownsHint.textContent = hints.join(' ');
        els.breakdownsToggle.hidden = !collapsible;
        els.breakdownsToggle.textContent = showAllRows
            ? i18n.t('overview:breakdowns.showLess')
            : i18n.t('overview:breakdowns.showAll', { total });
        els.breakdownsToggle.setAttribute('aria-expanded', showAllRows ? 'true' : 'false');
    }

    function renderProviderCost(payload) {
        const rows = ((payload.breakdowns && payload.breakdowns.provider_costs) || [])
            .filter((row) => numberValue(row.cost) > 0)
            .sort((a, b) => numberValue(b.cost) - numberValue(a.cost));
        // Разбивка по провайдерам ограничена 20 строками, поэтому доля считается от общих расходов периода.
        const rowsTotal = rows.reduce((sum, row) => sum + numberValue(row.cost), 0);
        const total = Math.max(numberValue((payload.totals || {}).cost), rowsTotal);
        if (rows.length === 0) {
            els.providerCostMeta.textContent = '';
            const empty = document.createElement('div');
            empty.className = 'ov-table-empty';
            empty.textContent = i18n.t('overview:providerCost.empty');
            els.providerCost.replaceChildren(empty);
            return;
        }
        els.providerCostMeta.textContent = i18n.t('overview:providerCost.meta', { total: formatMoney(total) });
        const shown = rows.slice(0, PROVIDER_COST_BARS);
        const bars = shown.map((row) => ({ label: row.label, cost: numberValue(row.cost), provider: row.label }));
        const othersCost = total - bars.reduce((sum, bar) => sum + bar.cost, 0);
        // Порог отсекает погрешность сложения дробей.
        if (othersCost > 0.00005) {
            bars.push({ label: i18n.t('overview:providerCost.others'), cost: othersCost, provider: null });
        }
        const maxCost = Math.max(...bars.map((bar) => bar.cost));
        els.providerCost.replaceChildren(...bars.map((bar) => {
            const row = document.createElement('div');
            row.className = 'ov-cost-row';
            const name = document.createElement('div');
            name.className = 'ov-cost-name';
            if (bar.provider) {
                name.lang = 'und';
                name.dir = 'auto';
            }
            if (bar.provider && isMaster() && isKnownName(bar.provider)) {
                name.append(links.link(bar.label, links.providerUrl(bar.provider), 'ov-cell-link'));
            } else {
                name.textContent = isKnownName(bar.label) ? bar.label : i18n.t('overview:values.unknownLabel');
            }
            const track = document.createElement('div');
            track.className = 'ov-cost-track';
            const fill = document.createElement('div');
            fill.className = 'ov-cost-fill';
            fill.style.width = `${Math.max(1, (bar.cost / maxCost) * 100)}%`;
            track.append(fill);
            const value = document.createElement('div');
            value.className = 'ov-cost-value';
            value.textContent = i18n.t('overview:providerCost.value', {
                cost: formatMoney(bar.cost),
                share: formatPercent((bar.cost / total) * 100),
            });
            row.append(name, track, value);
            return row;
        }));
    }

    function bannerNode(kind, tone, ...children) {
        const banner = document.createElement('div');
        banner.className = 'ov-banner';
        banner.dataset.banner = kind;
        banner.dataset.tone = tone;
        banner.append(...children);
        return banner;
    }

    function textSpan(text) {
        const span = document.createElement('span');
        span.textContent = text;
        return span;
    }

    // «a, b, c и ещё N»: ссылки (или текст) через запятую, лишнее сворачивается.
    function listNodes(nodes) {
        const out = [];
        nodes.slice(0, BANNER_LIST_LIMIT).forEach((node, index) => {
            if (index > 0) out.push(document.createTextNode(', '));
            out.push(node);
        });
        if (nodes.length > BANNER_LIST_LIMIT) {
            out.push(document.createTextNode(
                ` ${i18n.t('overview:alerts.more', { count: formatNumber(nodes.length - BANNER_LIST_LIMIT) })}`
            ));
        }
        return out;
    }

    function costBanner(payload) {
        const totals = (payload && payload.totals) || {};
        const count = numberValue(totals.cost_unavailable_requests);
        if (count <= 0) return null;
        const models = (totals.cost_unavailable_models || []).map((item) => textSpan(
            i18n.t('overview:alerts.costModel', {
                provider: item.provider,
                model: item.model,
                count: formatNumber(item.requests),
            })
        ));
        const text = document.createElement('span');
        text.append(
            i18n.t('overview:alerts.cost', { count: formatNumber(count) }),
            ' ',
            ...listNodes(models),
            '. ',
            i18n.t('overview:alerts.costHint'),
        );
        return bannerNode(
            'cost',
            'warn',
            text,
            links.link(i18n.t('overview:alerts.openPricing'), '/v1/ui/pricing'),
        );
    }

    function budgetRatio(card) {
        const budget = card.budget || {};
        const limit = Number(budget.limit_usd);
        if (!Number.isFinite(limit) || limit <= 0) return null;
        return (numberValue(budget.spent_usd) + numberValue(budget.reserved_usd)) / limit;
    }

    function percentText(ratio) {
        return i18n.formatNumber(Math.min(ratio, 1) * 100, { maximumFractionDigits: 0 });
    }

    function budgetBanner() {
        const quota = alerts.quota;
        if (!quota || !quota.data) return null;
        const hot = quota.data
            .filter((card) => !card.disabled)
            .map((card) => ({ card, ratio: budgetRatio(card) }))
            .filter((item) => item.ratio !== null && item.ratio >= QUOTA_WARN_RATIO)
            .sort((a, b) => b.ratio - a.ratio);
        if (hot.length === 0) return null;
        if (!isMaster()) {
            const { ratio } = hot[0];
            const text = ratio >= 1
                ? i18n.t('overview:alerts.budgetUserExhausted')
                : i18n.t('overview:alerts.budgetUser', { percent: percentText(ratio) });
            return bannerNode('budget', 'warn', textSpan(text), links.link(i18n.t('overview:alerts.openMyKey'), '/v1/ui/my-key'));
        }
        const items = hot.map(({ card, ratio }) => textSpan(
            ratio >= 1
                ? i18n.t('overview:alerts.budgetKeyExhausted', { name: card.name })
                : i18n.t('overview:alerts.budgetKey', { name: card.name, percent: percentText(ratio) })
        ));
        const text = document.createElement('span');
        text.append(i18n.t('overview:alerts.budgetMaster'), ' ', ...listNodes(items), '.');
        return bannerNode('budget', 'warn', text, links.link(i18n.t('overview:alerts.openQuota'), '/v1/ui/quota'));
    }

    // Худшая ось лимита, о которой сообщил провайдер, для каждого провайдера.
    function nearLimitProviders(rows) {
        const worst = new Map();
        rows.forEach((row) => {
            Object.entries(row.observed_limits || {}).forEach(([axis, info]) => {
                const limit = Number(info && info.limit);
                const remaining = info && info.remaining;
                if (remaining === null || remaining === undefined || !Number.isFinite(limit) || limit <= 0) return;
                // The provider's window already rolled over: the stored remaining is stale.
                const resetIn = info.reset_in_seconds;
                if (resetIn !== null && resetIn !== undefined && Number(resetIn) <= 0) return;
                const ratio = numberValue(remaining) / limit;
                if (ratio > LIMIT_WARN_RATIO) return;
                const known = worst.get(row.provider);
                if (!known || ratio < known.ratio) {
                    worst.set(row.provider, { provider: row.provider, axis, limit, remaining: numberValue(remaining), ratio });
                }
            });
        });
        return Array.from(worst.values()).sort((a, b) => a.ratio - b.ratio);
    }

    function limitBanner() {
        const status = alerts.status;
        if (!isMaster() || !status || !status.data) return null;
        const near = nearLimitProviders(status.data.rows);
        if (near.length === 0) return null;
        const items = near.map((item) => links.link(
            i18n.t('overview:alerts.limitItem', {
                provider: item.provider,
                axis: item.axis,
                remaining: formatNumber(item.remaining),
                limit: formatNumber(item.limit),
            }),
            links.providerUrl(item.provider),
        ));
        const text = document.createElement('span');
        text.append(i18n.t('overview:alerts.limit'), ' ', ...listNodes(items), '.');
        return bannerNode('limit', 'warn', text);
    }

    function errorBanners() {
        const sources = isMaster() ? ['quota', 'models'] : ['quota'];
        return sources
            .filter((name) => alerts[name] && alerts[name].error)
            .map((name) => bannerNode(
                `error-${name}`,
                'error',
                textSpan(i18n.t('overview:alerts.loadFailed', {
                    source: i18n.t(`overview:alerts.sources.${name}`),
                    detail: alerts[name].error,
                })),
            ));
    }

    function reliabilityBanners() {
        if (!isMaster()) return [];
        const nodes = [];
        const status = alerts.status?.data;
        const unavailable = status ? unavailableModelCount(status.rows, status.pauses) : 0;
        if (unavailable) {
            nodes.push(bannerNode('unavailable', 'warn',
                textSpan(i18n.t('overview:alerts.unavailable', { count: formatNumber(unavailable) })),
                links.link(i18n.t('overview:providers.openFailures'), '/v1/ui/failures')));
        }
        const errors = lastPayload?.reliability?.fallback?.error_providers || [];
        const repeated = errors.filter((row) => numberValue(row.errors) >= 2);
        if (repeated.length) {
            const names = repeated.map((row) => `${row.label} (${formatNumber(row.errors)})`).join(', ');
            nodes.push(bannerNode('repeated-errors', 'warn',
                textSpan(i18n.t('overview:alerts.repeatedErrors', { names })),
                links.link(i18n.t('overview:providers.openFailures'), '/v1/ui/failures')));
        }
        return nodes;
    }

    function renderBanners() {
        const master = isMaster();
        const nodes = [
            master ? costBanner(lastPayload) : null,
            master && lastPayload?.totals?.historical_boundary_inexact
                ? bannerNode('history', 'warn', textSpan(i18n.t('overview:historicalBoundary')))
                : null,
            master && lastPayload?.totals?.recovered_requests
                ? bannerNode('recovered', 'warn', textSpan(i18n.t('overview:recovered', {
                    count: formatNumber(lastPayload.totals.recovered_requests),
                })))
                : null,
            budgetBanner(),
            limitBanner(),
            ...reliabilityBanners(),
            ...errorBanners(),
        ].filter(Boolean);
        els.banners.replaceChildren(...nodes);
    }

    function pausedKey(item) {
        return `${item.provider}|${item.upstream_key_fingerprint}|${item.model}`;
    }

    // Те же правила, что на «Сбоях моделей»: остывание, ошибка, ключ отклонён, ручная пауза.
    function providerStateSummary(rows, pauses) {
        const counts = { cooldown: 0, error: 0, invalid: 0, paused: 0 };
        const byProvider = new Map();
        const bump = (provider) => byProvider.set(provider, (byProvider.get(provider) || 0) + 1);
        rows.forEach((row) => {
            let kind = null;
            if (numberValue(row.cooldown_remaining_seconds) > 0) kind = 'cooldown';
            else if (row.health_status === 'invalid') kind = 'invalid';
            else if (row.health_status === 'error') kind = 'error';
            if (kind) {
                counts[kind] += 1;
                bump(row.provider);
            }
        });
        pauses.forEach((pause) => {
            counts.paused += 1;
            bump(pause.provider);
        });
        const known = new Set(rows.map(pausedKey));
        const extra = pauses.filter((pause) => !pause.model || !known.has(pausedKey(pause))).length;
        const circuits = new Map();
        rows.forEach((row) => {
            if (row.circuit_state !== 'open' && row.circuit_state !== 'half_open') return;
            const seen = circuits.get(row.provider);
            const remaining = numberValue(row.circuit_open_remaining_seconds);
            if (!seen || remaining > seen.remaining) {
                circuits.set(row.provider, { provider: row.provider, state: row.circuit_state, remaining });
            }
        });
        return {
            counts,
            down: counts.cooldown + counts.error + counts.invalid + counts.paused,
            total: known.size + extra,
            byProvider,
            circuits: Array.from(circuits.values()),
        };
    }

    function statusParagraph(...children) {
        const p = document.createElement('p');
        p.append(...children);
        return p;
    }

    function unavailableModelCount(rows, pauses) {
        const unavailable = new Map();
        for (const row of rows) {
            const key = JSON.stringify([row.provider, row.model]);
            const paused = pauses.some((pause) => pause.provider === row.provider
                && pause.upstream_key_fingerprint === row.upstream_key_fingerprint
                && (!pause.model || pause.model === row.model));
            const down = paused || row.circuit_state === 'open' || row.cooldown_remaining_seconds > 0
                || row.health_status === 'invalid';
            unavailable.set(key, down && unavailable.get(key) !== false);
        }
        return [...unavailable.values()].filter(Boolean).length;
    }

    function renderSwitchSummary(payload) {
        const panel = document.getElementById('switchSummary');
        const fallback = payload.reliability?.fallback;
        panel.hidden = !isMaster() || !fallback?.switches;
        if (panel.hidden) return;
        const { requests, models } = fallback.switches;
        const nodes = [statusParagraph(i18n.t('overview:switches.requests', { value: formatNumber(requests) }))];
        if (models.length) {
            const names = models.map((row) => `${row.provider} / ${row.model} (${formatNumber(row.replacements)})`);
            nodes.push(statusParagraph(i18n.t('overview:switches.models', { names: names.join(', ') })));
        }
        if (fallback.error_providers.length) {
            const names = fallback.error_providers.map((row) => `${row.label} (${formatNumber(row.errors)})`);
            nodes.push(statusParagraph(i18n.t('overview:switches.errors', { names: names.join(', ') })));
            const cost = fallback.failed_cost;
            nodes.push(statusParagraph(cost?.known
                ? i18n.t('overview:switches.failedCost', {
                    amount: i18n.formatCurrency(cost.usd, 'USD', { maximumFractionDigits: 10 }),
                    known: formatNumber(cost.known),
                    total: formatNumber(cost.total),
                })
                : i18n.t('overview:switches.noCost')));
        }
        if (attemptFiltersIgnored()) nodes.push(statusParagraph(i18n.t('overview:filters.fallbackIgnoresShort')));
        panel.replaceChildren(...nodes);
    }

    function renderProviderStatus() {
        if (!isMaster()) return;
        const status = alerts.status;
        if (!status) {
            els.providerStatusBody.replaceChildren(statusParagraph(i18n.t('overview:providers.loading')));
            return;
        }
        if (status.error) {
            const failed = statusParagraph(i18n.t('overview:providers.error', { detail: status.error }));
            failed.dataset.providerState = 'error';
            els.providerStatusBody.replaceChildren(failed);
            return;
        }
        const { rows, pauses } = status.data;
        if (rows.length === 0 && pauses.length === 0) {
            const empty = statusParagraph(i18n.t('overview:providers.empty'));
            empty.dataset.providerState = 'empty';
            els.providerStatusBody.replaceChildren(empty);
            return;
        }
        const summary = providerStateSummary(rows, pauses);
        const nodes = [];
        const head = statusParagraph(
            i18n.t(summary.down > 0 ? 'overview:providers.down' : 'overview:providers.allUp', {
                down: formatNumber(summary.down),
                total: formatNumber(summary.total),
            })
        );
        head.dataset.providerState = summary.down > 0 ? 'down' : 'ok';
        nodes.push(head);
        if (rows.length) {
            nodes.push(statusParagraph(i18n.t('overview:switches.unavailable', {
                value: formatNumber(unavailableModelCount(rows, pauses)),
            })));
        }
        if (summary.down > 0) {
            nodes.push(statusParagraph(i18n.t('overview:providers.breakdown', {
                cooldown: formatNumber(summary.counts.cooldown),
                error: formatNumber(summary.counts.error),
                paused: formatNumber(summary.counts.paused),
                invalid: formatNumber(summary.counts.invalid),
            })));
            const affected = document.createElement('div');
            affected.className = 'ov-provider-links';
            affected.dataset.providerLinks = 'down';
            affected.append(textSpan(i18n.t('overview:providers.affected')));
            Array.from(summary.byProvider.entries()).forEach(([provider, count]) => {
                affected.append(links.link(
                    i18n.t('overview:providers.affectedItem', { provider, count: formatNumber(count) }),
                    links.providerUrl(provider),
                ));
            });
            nodes.push(affected);
        }
        if (summary.circuits.length === 0) {
            nodes.push(statusParagraph(i18n.t('overview:providers.circuitNone')));
        } else {
            const circuits = document.createElement('div');
            circuits.className = 'ov-provider-links';
            circuits.dataset.providerLinks = 'circuit';
            circuits.append(textSpan(i18n.t('overview:providers.circuitHeading')));
            summary.circuits.forEach((item) => {
                const text = item.state === 'open'
                    ? i18n.t('overview:providers.circuitOpen', {
                        provider: item.provider,
                        time: formatDuration(item.remaining * 1000),
                    })
                    : i18n.t('overview:providers.circuitHalfOpen', { provider: item.provider });
                circuits.append(links.link(text, links.providerUrl(item.provider)));
            });
            nodes.push(circuits);
        }
        els.providerStatusBody.replaceChildren(...nodes);
    }

    function renderAlerts() {
        renderBanners();
        renderProviderStatus();
    }

    async function fetchAlertJson(url, signal) {
        const response = await apiFetch(url, { signal });
        const body = await response.json().catch(() => null);
        if (!response.ok) {
            const descriptor = window.gatewayUi.describeApiError(body, { status: response.status });
            throw new Error(descriptor.rawDetail || `HTTP ${response.status}`);
        }
        return body;
    }

    async function settle(name, task) {
        try {
            alerts[name] = { data: await task };
        } catch (error) {
            if (error?.name === 'AbortError') throw error;
            alerts[name] = { error: error.message || String(error) };
        }
    }

    async function loadAlerts() {
        const generation = ++alertsGeneration;
        alertsAbortController?.abort();
        const controller = new AbortController();
        alertsAbortController = controller;
        const { signal } = controller;
        const master = isMaster();
        const tasks = [settle('quota', fetchAlertJson('/v1/api/quota/keys', signal))];
        if (master) {
            tasks.push(settle('status', Promise.all([
                fetchAlertJson('/v1/api/upstream-status', signal),
                fetchAlertJson('/v1/admin/upstream-pauses', signal),
            ]).then(([status, pauses]) => ({ rows: status.rows || [], pauses: pauses.pauses || [] }))));
            tasks.push(settle('models', links.loadGatewayModels(apiFetch).then((models) => {
                gatewayModels = models;
                return true;
            })));
        }
        try {
            await Promise.all(tasks);
        } catch (error) {
            if (error?.name === 'AbortError') return;
            throw error;
        }
        if (stopped || generation !== alertsGeneration) return;
        renderAlerts();
        if (master && lastPayload) renderBreakdowns(lastPayload);
    }

    function renderDashboard(payload) {
        if (!currentRole && payload.scope && payload.scope.role) {
            currentRole = payload.scope.role;
            applyMasterRoleUI();
        }
        const totals = payload.totals || {};
        renderBanners();
        renderFilterOptions(payload);
        renderFilterState();
        renderSwitchSummary(payload);
        const archive = document.getElementById('retainedUsage');
        archive.hidden = !totals.retained_requests;
        archive.textContent = archive.hidden ? '' : i18n.t('overview:retained', {
            count: formatNumber(totals.retained_requests),
        });
        const isEmpty = numberValue(totals.requests) === 0;
        els.empty.hidden = !isEmpty;
        els.content.hidden = isEmpty;
        els.emptyReason.textContent = i18n.t(activeFilters().length ? 'overview:empty.filteredReason' : 'overview:empty.reason');
        if (isEmpty) return;
        renderKpis(payload);
        renderLifetime(payload.lifetime);
        renderTrend(payload);
        renderProviderCost(payload);
        renderBreakdowns(payload);
    }

    async function loadHealth() {
        healthAbortController?.abort();
        const controller = new AbortController();
        healthAbortController = controller;
        try {
            const response = await apiFetch('/health', { signal: controller.signal });
            if (stopped) return;
            const body = await response.json().catch(() => null);
            if (stopped) return;
            lastHealth = body;
            lastHealthFailed = false;
            renderHealth(lastHealth, lastHealthFailed);
        } catch (error) {
            if (stopped || error?.name === 'AbortError') return;
            if (error.message === 'Authentication required') return;
            lastHealth = null;
            lastHealthFailed = true;
            renderHealth(lastHealth, lastHealthFailed);
        } finally {
            if (healthAbortController === controller) healthAbortController = null;
        }
    }

    async function loadDashboard() {
        const generation = ++requestGeneration;
        dashboardAbortController?.abort();
        const controller = new AbortController();
        dashboardAbortController = controller;
        try {
            const response = await apiFetch(buildDashboardUrl(), { signal: controller.signal });
            if (stopped || generation !== requestGeneration) return;

            if (!response.ok) {
                const body = await response.json().catch(() => ({}));
                if (stopped || generation !== requestGeneration) return;
                const descriptor = window.gatewayUi.describeApiError(body, { status: response.status });
                lastPayload = null;
                renderBanners();
                els.content.hidden = true;
                els.empty.hidden = true;
                showError({ key: descriptor.summaryKey, values: descriptor.summaryValues }, descriptor.rawDetail);
                return;
            }

            const data = await response.json();
            if (stopped || generation !== requestGeneration) return;
            lastPayload = data;
            clearError();
            renderDashboard(data);
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== requestGeneration) return;
            if (error.message === 'Authentication required') return;
            const descriptor = window.gatewayUi.describeApiError(null);
            lastPayload = null;
            renderBanners();
            els.content.hidden = true;
            els.empty.hidden = true;
            showError({ key: descriptor.summaryKey, values: descriptor.summaryValues }, error.message);
        } finally {
            if (dashboardAbortController === controller) dashboardAbortController = null;
        }
    }

    els.range.addEventListener('change', onFiltersChanged);
    els.bucket.addEventListener('change', onFiltersChanged);
    filterSelects.forEach((select) => select.addEventListener('change', onFiltersChanged));
    els.resetFilters.addEventListener('click', () => {
        filterSelects.forEach((select) => { select.value = ''; });
        onFiltersChanged();
    });
    els.breakdownsToggle.addEventListener('click', () => {
        showAllRows = !showAllRows;
        if (lastPayload) renderBreakdowns(lastPayload);
    });
    els.refresh.addEventListener('click', () => {
        void loadDashboard();
        void loadHealth();
        void loadAlerts();
    });
    els.trendMetric.addEventListener('change', () => {
        if (lastPayload) renderTrend(lastPayload);
    });
    tabButtons.forEach((btn) => {
        btn.addEventListener('click', () => {
            setActiveTab(btn.dataset.tab);
        });
    });
    els.breakdownTabs.addEventListener('keydown', (event) => {
        const visibleTabs = tabButtons.filter((btn) => !btn.hidden);
        if (visibleTabs.length === 0) return;
        const currentIndex = visibleTabs.indexOf(document.activeElement);
        if (currentIndex === -1) return;
        let nextIndex = null;
        if (event.key === 'ArrowRight') {
            nextIndex = (currentIndex + 1) % visibleTabs.length;
        } else if (event.key === 'ArrowLeft') {
            nextIndex = (currentIndex - 1 + visibleTabs.length) % visibleTabs.length;
        } else if (event.key === 'Home') {
            nextIndex = 0;
        } else if (event.key === 'End') {
            nextIndex = visibleTabs.length - 1;
        }
        if (nextIndex !== null) {
            event.preventDefault();
            setActiveTab(visibleTabs[nextIndex].dataset.tab, { focus: true });
        }
    });

    window.addEventListener('beforeunload', () => {
        stopped = true;
        requestGeneration += 1;
        dashboardAbortController?.abort();
        healthAbortController?.abort();
        alertsAbortController?.abort();
        unsubscribeLocale?.();
    });

    Promise.all([bootstrapRoleUI(), i18n.ready]).then(([identity]) => {
        if (stopped) return;
        currentRole = identity && identity.role ? identity.role : null;
        readUrlState();
        applyMasterRoleUI();
        renderFilterOptions(null);
        renderFilterState();
        unsubscribeLocale = i18n.subscribe(() => {
            pageStatus.rerender();
            if (lastPayload) {
                renderDashboard(lastPayload);
            } else {
                renderFilterOptions(null);
                renderFilterState();
            }
            if (lastHealth !== null || lastHealthFailed) renderHealth(lastHealth, lastHealthFailed);
            renderAlerts();
        });
        renderProviderStatus();
        void loadDashboard();
        void loadHealth();
        void loadAlerts();
    }).catch(() => undefined);
});
