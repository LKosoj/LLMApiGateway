document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const DASHBOARD_ENDPOINT = '/v1/api/analytics-dashboard?range=24h';
    const COMPARE_QUERY = '&compare=previous';
    const RECORDS_ENDPOINT = '/v1/api/usage-records?limit=50';
    const STATUS_ENDPOINT = '/v1/api/upstream-status';
    const REFRESH_INTERVAL_MS = 15000;
    const LONG_REQUEST_MS = 30000;
    const RUNNING_LIMIT = 20;
    const TARGETS_LIMIT = 15;
    const WHO_LIMIT = 6;
    const { apiFetch, bootstrapRoleUI } = window.gatewayAuth;
    const i18n = window.gatewayI18n;
    const report = window.gatewayReport;
    const { el, cell, headCell, target, badge, numberValue } = report;

    Theme.attachToggle('darkModeToggle');

    const els = {
        updatedAt: document.getElementById('updatedAt'),
        pause: document.getElementById('pauseBtn'),
        refresh: document.getElementById('refreshBtn'),
        kpiRunning: document.getElementById('kpiRunning'),
        kpiRpm: document.getElementById('kpiRpm'),
        kpiTpm: document.getElementById('kpiTpm'),
        kpiCost: document.getElementById('kpiCost'),
        loadMetric: document.getElementById('loadMetric'),
        loadChart: document.getElementById('loadChart'),
        whoHint: document.getElementById('whoHint'),
        whoGroup: document.getElementById('whoGroup'),
        whoMetric: document.getElementById('whoMetric'),
        whoList: document.getElementById('whoList'),
        runningBody: document.getElementById('runningBody'),
        runningEmpty: document.getElementById('runningEmpty'),
        targetsBody: document.getElementById('targetsBody'),
        targetsEmpty: document.getElementById('targetsEmpty'),
        modelDetail: document.getElementById('modelDetail'),
        modelDetailTitle: document.getElementById('modelDetailTitle'),
        modelDetailChart: document.getElementById('modelDetailChart'),
        modelDetailClose: document.getElementById('modelDetailClose'),
        requestDrawerMount: document.getElementById('requestDrawerMount'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
    };
    const pageStatus = window.gatewayUi.createStatus(els.messageArea, {
        rawDetailElement: els.messageDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });
    const WHO_HINT_KEYS = {
        requests: 'live:who.hintRequests',
        total_tokens: 'live:who.hintTokens',
        cost: 'live:who.hintCost',
    };
    let requestDrawer = null;

    let lastData = null;
    let detailTarget = null;
    let detailData = null;
    let detailGeneration = 0;
    let loadMetric = 'requests';
    let whoGroup = 'keys';
    let whoMetric = 'requests';
    let openRunningRow = null;
    let paused = false;
    let timer = null;
    let loadInFlight = false;
    let loadAbortController = null;
    let detailAbortController = null;
    let requestGeneration = 0;
    let unsubscribeLocale = null;
    let stopped = false;
    // Имена gateway-моделей для ссылок на карточку модели; null, пока не загружены.
    let gatewayModels = null;
    let gatewayModelsFailed = false;

    function formatNumber(value) {
        return i18n.formatNumber(numberValue(value));
    }

    function formatCompact(value) {
        return i18n.formatNumber(numberValue(value), { notation: 'compact', maximumFractionDigits: 1 });
    }

    function formatMoney(value) {
        const amount = numberValue(value);
        const digits = amount !== 0 && Math.abs(amount) < 1 ? 4 : 2;
        return i18n.formatCurrency(amount, 'USD', { minimumFractionDigits: 2, maximumFractionDigits: digits });
    }

    function formatDuration(ms) {
        const seconds = numberValue(ms) / 1000;
        if (seconds < 60) {
            return i18n.t('live:values.seconds', { value: i18n.formatNumber(Math.round(seconds)) });
        }
        return i18n.t('live:values.minutes', {
            value: i18n.formatNumber(seconds / 60, { maximumFractionDigits: 1 }),
        });
    }

    function formatCountdown(seconds) {
        const total = Math.max(0, Math.round(numberValue(seconds)));
        return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
    }

    function formatHour(date) {
        return i18n.formatDate(date, { hour: '2-digit', minute: '2-digit' });
    }

    function formatTimestamp(iso, timeZone) {
        const date = iso ? new Date(iso) : null;
        if (!date || Number.isNaN(date.getTime())) return i18n.t('live:values.notAvailable');
        const options = {
            year: 'numeric',
            month: 'short',
            day: 'numeric',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
        };
        if (timeZone) options.timeZone = timeZone;
        return i18n.formatDate(date, options);
    }

    function updateDrawerChrome() {
        requestDrawer.setChrome(
            i18n.t('live:drawer.heading'),
            i18n.t('live:drawer.close'),
        );
    }

    function formatMetric(metric, value) {
        if (metric === 'cost') return formatMoney(value);
        if (metric === 'total_tokens') return formatCompact(value);
        return formatNumber(value);
    }

    function setKpi(card, value, note, tone) {
        card.querySelector('[data-kpi-value]').textContent = value;
        card.querySelector('[data-kpi-note]').textContent = note;
        if (tone) card.setAttribute('data-tone', tone);
        else card.removeAttribute('data-tone');
    }

    // "▲ 12% vs the previous 24 hours"; empty when there is nothing to compare.
    function deltaText(current, previous) {
        const change = report.changeOf(current, previous);
        if (!change) return '';
        const percent = i18n.formatNumber(change.ratio || 0, { style: 'percent', maximumFractionDigits: 0 });
        return i18n.t(`live:delta.${change.direction}`, { percent });
    }

    function keyNames(data) {
        const names = new Map();
        (data.dashboard.breakdowns?.api_keys || []).forEach((row) => {
            if (row.api_key_id !== null && row.api_key_id !== undefined) names.set(row.api_key_id, row.api_key_name);
        });
        return names;
    }

    function keyLabel(apiKeyId, names) {
        if (apiKeyId === null || apiKeyId === undefined) return i18n.t('live:who.masterKey');
        return names.get(apiKeyId) || `#${apiKeyId}`;
    }

    function runningRecords(data) {
        return (data.records || [])
            .filter((row) => row.status === 'running')
            .sort((a, b) => numberValue(b.duration_ms) - numberValue(a.duration_ms));
    }

    function renderKpis(data) {
        const totals = data.dashboard.totals || {};
        const running = runningRecords(data);
        const longest = running[0];
        setKpi(
            els.kpiRunning,
            formatNumber(running.length),
            longest
                ? i18n.t('live:kpis.runningNote', {
                    duration: formatDuration(longest.duration_ms),
                    model: longest.model || longest.gateway_model || i18n.t('live:values.notAvailable'),
                })
                : i18n.t('live:kpis.runningNone'),
            longest && numberValue(longest.duration_ms) >= LONG_REQUEST_MS ? 'warn' : null,
        );

        const rows = data.status || [];
        const rpm = rows.reduce((sum, row) => sum + numberValue(row.requests_last_minute), 0);
        const tpm = rows.reduce((sum, row) => sum + numberValue(row.tokens_last_minute), 0);
        const slots = report.timeSlots(24, 'hour');
        const hourly = report.seriesValues(slots, data.dashboard.series?.usage, 'requests');
        const peak = Math.max(0, ...hourly);
        const peakIndex = hourly.indexOf(peak);
        setKpi(
            els.kpiRpm,
            formatNumber(rpm),
            peak > 0
                ? i18n.t('live:kpis.rpmNote', {
                    requests: formatNumber(totals.requests),
                    peak: formatNumber(peak),
                    hour: formatHour(slots[peakIndex].date),
                })
                : i18n.t('live:kpis.rpmNoteNoPeak', { requests: formatNumber(totals.requests) }),
        );
        setKpi(
            els.kpiTpm,
            formatCompact(tpm),
            i18n.t('live:kpis.tpmNote', { tokens: formatCompact(totals.total_tokens) }),
        );

        const topCost = [...(data.dashboard.breakdowns?.resolved_targets || [])]
            .sort((a, b) => numberValue(b.cost) - numberValue(a.cost))[0];
        setKpi(
            els.kpiCost,
            formatMoney(totals.cost),
            topCost && numberValue(topCost.cost) > 0
                ? i18n.t('live:kpis.costNote', { model: topCost.model, cost: formatMoney(topCost.cost) })
                : i18n.t('live:kpis.costNone'),
        );

        const previous = data.dashboard.previous?.totals;
        report.setKpiDelta(els.kpiRpm, previous ? deltaText(totals.requests, previous.requests) : '');
        report.setKpiDelta(els.kpiTpm, previous ? deltaText(totals.total_tokens, previous.total_tokens) : '');
        report.setKpiDelta(els.kpiCost, previous ? deltaText(totals.cost, previous.cost) : '');
    }

    function renderLoad(data) {
        const slots = report.timeSlots(24, 'hour');
        const values = report.seriesValues(slots, data.dashboard.series?.usage, loadMetric);
        const labels = slots.map((slot) => formatHour(slot.date));
        report.barChart(els.loadChart, {
            values,
            labels,
            highlight: values.length - 1,
            ariaLabel: i18n.t('live:load.aria'),
            formatTick: (value) => formatMetric(loadMetric === 'requests' ? 'total_tokens' : loadMetric, value),
            formatTooltip: (index, value) => i18n.t('live:load.tooltip', {
                hour: labels[index],
                value: formatMetric(loadMetric, value),
            }),
        });
    }

    function renderWho(data) {
        els.whoHint.textContent = i18n.t(WHO_HINT_KEYS[whoMetric] || 'live:who.hintRequests');
        const breakdowns = data.dashboard.breakdowns || {};
        const source = whoGroup === 'keys' ? breakdowns.api_keys : breakdowns.x_titles;
        const rows = [...(source || [])]
            .sort((a, b) => numberValue(b[whoMetric]) - numberValue(a[whoMetric]))
            .slice(0, WHO_LIMIT)
            .map((row) => {
                let label = row.label;
                if (whoGroup === 'keys') label = keyLabel(row.api_key_id, new Map([[row.api_key_id, row.api_key_name]]));
                else if (row.label === 'unknown') label = i18n.t('live:who.unknownClient');
                const value = numberValue(row[whoMetric]);
                return { label, value, display: formatMetric(whoMetric, value) };
            });
        if (rows.length === 0) {
            els.whoList.replaceChildren(el('div', 'rp-muted', i18n.t('live:who.empty')));
            return;
        }
        report.rankList(els.whoList, rows);
    }

    function buildRunningDrawerBody(row, names) {
        const RD = window.RequestDrawer;
        const na = () => i18n.t('live:values.notAvailable');
        const section = RD.createSection(null);
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.requestId'),
            row.request_id
                ? RD.createCopyableValue(String(row.request_id), i18n.t('common:actions.copy'), i18n.t('common:actions.copied'))
                : na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.status'),
            RD.createStatusPill(i18n.t('live:drawer.statusRunning'), 'running'),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.duration'),
            formatDuration(row.duration_ms),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.startedUtc'),
            formatTimestamp(row.timestamp, 'UTC'),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.startedLocal'),
            formatTimestamp(row.timestamp),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.operation'),
            row.operation || na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.requestedModel'),
            row.gateway_model || na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.provider'),
            row.provider || na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.resolvedModel'),
            row.model || i18n.t('live:running.notChosen'),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.key'),
            keyLabel(row.api_key_id, names),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.client'),
            row.x_title || na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.promptTokens'),
            row.prompt_tokens != null ? formatNumber(row.prompt_tokens) : na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('live:drawer.fields.completionTokens'),
            row.completion_tokens != null ? formatNumber(row.completion_tokens) : na(),
        ));
        const frag = document.createDocumentFragment();
        frag.appendChild(section);
        frag.appendChild(window.RequestAttempts.createSection({ apiFetch, requestId: row.request_id, i18n }));
        return frag;
    }

    function openRunningDrawer(row, names) {
        openRunningRow = row;
        updateDrawerChrome();
        requestDrawer.open(buildRunningDrawerBody(row, names));
    }

    function renderRunning(data) {
        const names = keyNames(data);
        const rows = runningRecords(data).slice(0, RUNNING_LIMIT);
        els.runningEmpty.hidden = rows.length > 0;
        els.runningBody.replaceChildren(...rows.map((row) => {
            const long = numberValue(row.duration_ms) >= LONG_REQUEST_MS;
            const tr = document.createElement('tr');
            tr.dataset.clickable = 'true';
            tr.tabIndex = 0;
            tr.setAttribute('role', 'button');
            tr.setAttribute('aria-label', i18n.t('live:running.openDetails', {
                model: row.gateway_model || row.model || i18n.t('live:values.notAvailable'),
            }));
            const open = () => openRunningDrawer(row, names);
            tr.addEventListener('click', open);
            tr.addEventListener('keydown', (event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    open();
                }
            });
            tr.append(
                headCell(badge(formatDuration(row.duration_ms), long ? 'warn' : null)),
                cell(i18n.t('live:running.columns.requested'), row.gateway_model || i18n.t('live:values.notAvailable')),
                cell(
                    i18n.t('live:running.columns.executes'),
                    row.model
                        ? target(row.model, row.provider)
                        : el('span', 'rp-muted', i18n.t('live:running.notChosen')),
                ),
                cell(i18n.t('live:running.columns.key'), keyLabel(row.api_key_id, names)),
                cell(i18n.t('live:running.columns.client'), row.x_title || i18n.t('live:values.notAvailable')),
                cell(i18n.t('live:running.columns.operation'), row.operation || i18n.t('live:values.notAvailable')),
            );
            return tr;
        }));
    }

    function targetStatus(row) {
        if (numberValue(row.cooldown_remaining_seconds) > 0) {
            return badge(
                i18n.t('live:targets.status.cooldown', { time: formatCountdown(row.cooldown_remaining_seconds) }),
                'warn',
            );
        }
        if (row.health_status === 'invalid') return badge(i18n.t('live:targets.status.invalid'), 'bad');
        if (row.health_status === 'error') return badge(i18n.t('live:targets.status.error'), 'bad');
        if (row.health_status === 'healthy') return badge(i18n.t('live:targets.status.ok'), 'ok');
        return badge(i18n.t('live:targets.status.unknown'));
    }

    function rpmCell(row) {
        const current = numberValue(row.requests_last_minute);
        const limit = numberValue(row.observed_limits?.rpm?.limit);
        if (!limit) return el('span', null, formatNumber(current));
        const share = current / limit;
        const wrap = el('div', 'rp-meter-cell');
        wrap.append(
            report.meter(share, share >= 0.9 ? 'bad' : share >= 0.7 ? 'warn' : null),
            el('span', null, i18n.t('live:targets.rpmOf', { current: formatNumber(current), limit: formatNumber(limit) })),
        );
        return wrap;
    }

    // Ссылки рядом с кнопкой цели (кнопка по-прежнему открывает почасовой график):
    // карточка провайдера и, если имя модели совпадает с моделью шлюза, карточка модели.
    function targetLinks(row) {
        const box = el('div', 'rp-muted');
        box.setAttribute('data-target-links', '');
        const { link, providerUrl, modelUrl } = window.gatewayLinks;
        box.appendChild(link(i18n.t('live:targets.openProvider'), providerUrl(row.provider)));
        if (gatewayModels && gatewayModels.has(row.model)) {
            box.append(' · ', link(i18n.t('live:targets.openModel'), modelUrl(row.model)));
        }
        return box;
    }

    function ensureGatewayModels() {
        // A failed load is reported once and not retried on every poll.
        if (gatewayModels || gatewayModelsFailed) return;
        window.gatewayLinks.loadGatewayModels(apiFetch).then((models) => {
            if (stopped) return;
            gatewayModels = models;
            if (lastData) renderTargets(lastData);
        }).catch((error) => {
            if (stopped) return;
            gatewayModelsFailed = true;
            showError({ key: 'live:targets.modelsFailed' }, error.message);
        });
    }

    function renderTargets(data) {
        const rows = (data.status || [])
            .filter((row) => numberValue(row.requests_last_day) > 0)
            .sort((a, b) => (
                numberValue(b.requests_last_minute) - numberValue(a.requests_last_minute)
                || numberValue(b.requests_last_day) - numberValue(a.requests_last_day)
            ))
            .slice(0, TARGETS_LIMIT);
        els.targetsEmpty.hidden = rows.length > 0;
        els.targetsBody.replaceChildren(...rows.map((row) => {
            const tr = document.createElement('tr');
            const open = report.targetButton(row.model, row.provider);
            open.addEventListener('click', () => openDetail(row));
            const head = el('div');
            head.appendChild(open);
            head.appendChild(targetLinks(row));
            tr.append(
                headCell(head),
                cell(
                    i18n.t('live:targets.columns.key'),
                    el('span', 'rp-mono', i18n.t('live:targets.keyFingerprint', {
                        fingerprint: String(row.upstream_key_fingerprint || '').slice(-4),
                    })),
                ),
                cell(i18n.t('live:targets.columns.rpm'), rpmCell(row)),
                cell(i18n.t('live:targets.columns.tpm'), formatCompact(row.tokens_last_minute), 'rp-num'),
                cell(i18n.t('live:targets.columns.day'), formatNumber(row.requests_last_day), 'rp-num'),
                cell(i18n.t('live:targets.columns.status'), targetStatus(row)),
            );
            return tr;
        }));
    }

    function detailQuery(row) {
        const params = new URLSearchParams({
            provider: row.provider || '',
            model: row.model || '',
            upstream_key_fingerprint: row.upstream_key_fingerprint || '',
        });
        return `${DASHBOARD_ENDPOINT}&${params}`;
    }

    function renderDetail() {
        if (!detailTarget) return;
        els.modelDetailTitle.textContent = i18n.t('live:detail.heading', {
            model: detailTarget.model,
            provider: detailTarget.provider,
        });
        if (!detailData) return;
        const slots = report.timeSlots(24, 'hour');
        const values = report.seriesValues(slots, detailData.series?.usage, 'requests');
        const labels = slots.map((slot) => formatHour(slot.date));
        report.barChart(els.modelDetailChart, {
            values,
            labels,
            highlight: values.length - 1,
            ariaLabel: i18n.t('live:detail.aria', { model: detailTarget.model }),
            formatTick: (value) => formatCompact(value),
            formatTooltip: (index, value) => i18n.t('live:load.tooltip', {
                hour: labels[index],
                value: formatNumber(value),
            }),
        });
    }

    async function loadDetail() {
        if (!detailTarget) return;
        const generation = ++detailGeneration;
        detailAbortController?.abort();
        const controller = new AbortController();
        detailAbortController = controller;
        try {
            const dashboard = await fetchJson(detailQuery(detailTarget), { signal: controller.signal });
            if (stopped || generation !== detailGeneration) return;
            detailData = dashboard;
            renderDetail();
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== detailGeneration) return;
            if (error.message === 'Authentication required') return;
            const descriptor = error.descriptor || window.gatewayUi.describeApiError(null);
            showError(
                { key: descriptor.summaryKey, values: descriptor.summaryValues },
                descriptor.rawDetail || error.message,
            );
        } finally {
            if (detailAbortController === controller) detailAbortController = null;
        }
    }

    function openDetail(row) {
        detailTarget = {
            provider: row.provider,
            model: row.model,
            upstream_key_fingerprint: row.upstream_key_fingerprint,
        };
        detailData = null;
        report.clearChart(els.modelDetailChart, el('div', 'rp-muted', i18n.t('live:detail.loading')));
        els.modelDetail.hidden = false;
        renderDetail();
        els.modelDetailTitle.focus();
        void loadDetail();
    }

    function closeDetail() {
        detailTarget = null;
        detailData = null;
        detailGeneration += 1;
        detailAbortController?.abort();
        detailAbortController = null;
        els.modelDetail.hidden = true;
    }

    function renderUpdated() {
        if (!lastData) {
            els.updatedAt.textContent = '';
            return;
        }
        const time = i18n.formatDate(lastData.loadedAt, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        els.updatedAt.textContent = i18n.t(paused ? 'live:updatedPaused' : 'live:updated', { time });
        els.updatedAt.dataset.state = paused ? 'paused' : 'live';
        els.pause.textContent = i18n.t(paused ? 'live:actions.resume' : 'live:actions.pause');
        els.pause.setAttribute('aria-pressed', String(paused));
    }

    function render() {
        if (!lastData) return;
        renderKpis(lastData);
        renderLoad(lastData);
        renderWho(lastData);
        renderRunning(lastData);
        renderTargets(lastData);
        renderDetail();
        renderUpdated();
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

    async function fetchJson(url, options) {
        const response = await apiFetch(url, options);
        const body = await response.json().catch(() => null);
        if (!response.ok) {
            const descriptor = window.gatewayUi.describeApiError(body, { status: response.status });
            const error = new Error(descriptor.rawDetail || `HTTP ${response.status}`);
            error.descriptor = descriptor;
            throw error;
        }
        return body;
    }

    async function load() {
        if (loadInFlight || stopped) return;
        loadInFlight = true;
        const generation = ++requestGeneration;
        loadAbortController?.abort();
        const controller = new AbortController();
        loadAbortController = controller;
        void loadDetail();
        try {
            const options = { signal: controller.signal };
            const [dashboard, records, status] = await Promise.all([
                fetchJson(DASHBOARD_ENDPOINT + COMPARE_QUERY, options),
                fetchJson(RECORDS_ENDPOINT, options),
                fetchJson(STATUS_ENDPOINT, options),
            ]);
            if (stopped || generation !== requestGeneration) return;
            lastData = {
                dashboard,
                records: records.records || [],
                status: status.rows || [],
                loadedAt: new Date(),
            };
            clearError();
            render();
            ensureGatewayModels();
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== requestGeneration) return;
            if (error.message === 'Authentication required') return;
            const descriptor = error.descriptor || window.gatewayUi.describeApiError(null);
            showError(
                { key: descriptor.summaryKey, values: descriptor.summaryValues },
                descriptor.rawDetail || error.message,
            );
        } finally {
            if (loadAbortController === controller) loadAbortController = null;
            loadInFlight = false;
        }
    }

    function schedule() {
        clearInterval(timer);
        timer = null;
        if (paused || stopped || document.hidden) return;
        timer = setInterval(() => {
            if (!document.hidden && !loadInFlight) void load();
        }, REFRESH_INTERVAL_MS);
    }

    function handleVisibilityChange() {
        if (stopped) return;
        if (document.hidden) {
            clearInterval(timer);
            timer = null;
            return;
        }
        if (!paused) {
            void load();
            schedule();
        }
    }

    els.refresh.addEventListener('click', () => void load());
    els.modelDetailClose.addEventListener('click', closeDetail);
    els.pause.addEventListener('click', () => {
        paused = !paused;
        schedule();
        renderUpdated();
    });
    els.loadMetric.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-value]');
        if (!button) return;
        loadMetric = button.dataset.value;
        report.setPressed(els.loadMetric, loadMetric);
        if (lastData) renderLoad(lastData);
    });
    els.whoGroup.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-value]');
        if (!button) return;
        whoGroup = button.dataset.value;
        report.setPressed(els.whoGroup, whoGroup);
        if (lastData) renderWho(lastData);
    });
    els.whoMetric.addEventListener('click', (event) => {
        const button = event.target.closest('button[data-value]');
        if (!button) return;
        whoMetric = button.dataset.value;
        report.setPressed(els.whoMetric, whoMetric);
        if (lastData) renderWho(lastData);
    });

    window.addEventListener('beforeunload', () => {
        stopped = true;
        requestGeneration += 1;
        detailGeneration += 1;
        loadAbortController?.abort();
        detailAbortController?.abort();
        clearInterval(timer);
        document.removeEventListener('visibilitychange', handleVisibilityChange);
        unsubscribeLocale?.();
    });

    Promise.all([bootstrapRoleUI(), i18n.ready, window.gatewayNav?.ready].filter(Boolean)).then(() => {
        if (stopped) return;
        document.addEventListener('visibilitychange', handleVisibilityChange);
        requestDrawer = window.RequestDrawer.create({
            mount: els.requestDrawerMount,
            titleId: 'liveRequestDrawerTitle',
            heading: i18n.t('live:drawer.heading'),
            closeLabel: i18n.t('live:drawer.close'),
            inertRoots: Array.from(document.querySelectorAll('.top-nav, .rp-page, [data-gateway-nav-overlay]')),
            restoreFocusFallback: () => els.refresh,
        });
        unsubscribeLocale = i18n.subscribe(() => {
            pageStatus.rerender();
            updateDrawerChrome();
            if (requestDrawer?.state === 'open' && openRunningRow && lastData) {
                requestDrawer.open(buildRunningDrawerBody(openRunningRow, keyNames(lastData)));
            }
            render();
        });
        void load();
        schedule();
    }).catch(() => undefined);
});
