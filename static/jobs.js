document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const JOBS_ENDPOINT = '/v1/admin/jobs';
    const REFRESH_INTERVAL_MS = 15000;
    const KNOWN_TYPES = new Set(['video', 'pdf']);
    const STATUS_TONES = { running: null, completed: 'ok', failed: 'bad', unknown: null };
    const { apiFetch, bootstrapRoleUI } = window.gatewayAuth;
    const i18n = window.gatewayI18n;
    const report = window.gatewayReport;
    const { el, cell, headCell, badge, numberValue } = report;

    Theme.attachToggle('darkModeToggle');

    const els = {
        updatedAt: document.getElementById('updatedAt'),
        refresh: document.getElementById('refreshBtn'),
        kpiDeepResearch: document.getElementById('kpiDeepResearch'),
        typeFilter: document.getElementById('typeFilter'),
        statusFilter: document.getElementById('statusFilter'),
        listHint: document.getElementById('listHint'),
        jobsBody: document.getElementById('jobsBody'),
        jobsEmpty: document.getElementById('jobsEmpty'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
    };
    const pageStatus = window.gatewayUi.createStatus(els.messageArea, {
        rawDetailElement: els.messageDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });

    let lastData = null;
    let requestGeneration = 0;
    let loadAbortController = null;
    let loadInFlight = false;
    let stopped = false;
    let timer = null;
    let unsubscribeLocale = null;

    function formatTime(value) {
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return i18n.t('jobs:values.notAvailable');
        return i18n.formatDate(date, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }

    function statusTime(value) {
        if (!value || Number.isNaN(new Date(value).getTime())) return i18n.t('jobs:values.noPollData');
        const minutes = Math.max(0, Math.round((Date.now() - new Date(value).getTime()) / 60000));
        const relative = minutes < 60
            ? i18n.formatRelativeTime(-minutes, 'minute')
            : minutes < 2880
                ? i18n.formatRelativeTime(-Math.round(minutes / 60), 'hour')
                : i18n.formatRelativeTime(-Math.round(minutes / 1440), 'day');
        return `${formatTime(value)} (${relative})`;
    }

    function ownerLabel(job) {
        if (job.owner === 'master') return i18n.t('jobs:owner.master');
        if (job.owner_name) return `${job.owner_name} (${job.owner})`;
        return job.owner;
    }

    function renderDeepResearch(data) {
        const state = data.deep_research || {};
        const card = els.kpiDeepResearch;
        const active = numberValue(state.active);
        const capacity = numberValue(state.capacity);
        card.querySelector('[data-kpi-value]').textContent = i18n.t('jobs:deepResearch.value', { active, capacity });
        card.querySelector('[data-kpi-note]').textContent = i18n.t('jobs:deepResearch.note');
        if (capacity > 0 && active >= capacity) card.setAttribute('data-tone', 'warn');
        else card.removeAttribute('data-tone');
    }

    function statusContent(job, statusKey) {
        const status = badge(i18n.t(`jobs:statuses.${statusKey}`), STATUS_TONES[statusKey]);
        if (!job.status_error) return status;
        const error = el('div', 'rp-muted', job.status_error);
        error.lang = 'und';
        const wrap = document.createElement('div');
        wrap.append(status, error);
        return wrap;
    }

    function renderJobs(data) {
        const jobs = data.jobs || [];
        els.jobsEmpty.hidden = jobs.length > 0;
        els.listHint.textContent = data.truncated
            ? i18n.t('jobs:list.hintTruncated', { count: jobs.length })
            : i18n.t('jobs:list.hint', { count: jobs.length });
        els.jobsBody.replaceChildren(...jobs.map((job) => {
            const tr = document.createElement('tr');
            const id = el('span', 'rp-target', job.id);
            id.lang = 'und';
            id.title = job.id;
            const type = KNOWN_TYPES.has(job.type) ? i18n.t(`jobs:types.${job.type}`) : job.type;
            const statusKey = Object.prototype.hasOwnProperty.call(STATUS_TONES, job.status) ? job.status : 'unknown';
            tr.append(
                headCell(id),
                cell(i18n.t('jobs:columns.type'), `${type} · ${job.provider}`),
                cell(i18n.t('jobs:columns.model'), job.gateway_model),
                cell(i18n.t('jobs:columns.owner'), ownerLabel(job)),
                cell(i18n.t('jobs:columns.status'), statusContent(job, statusKey)),
                cell(i18n.t('jobs:columns.created'), formatTime(job.created_at)),
                cell(
                    i18n.t('jobs:columns.updated'),
                    statusTime(job.status_updated_at),
                ),
            );
            return tr;
        }));
    }

    function renderUpdated() {
        if (!lastData) {
            els.updatedAt.textContent = '';
            return;
        }
        const time = i18n.formatDate(lastData.loadedAt, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        els.updatedAt.textContent = i18n.t('jobs:updated', { time });
    }

    function render() {
        if (!lastData) return;
        renderDeepResearch(lastData);
        renderJobs(lastData);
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

    function jobsUrl() {
        const params = new URLSearchParams();
        if (els.typeFilter.value) params.set('type', els.typeFilter.value);
        if (els.statusFilter.value) params.set('status', els.statusFilter.value);
        const query = params.toString();
        return query ? `${JOBS_ENDPOINT}?${query}` : JOBS_ENDPOINT;
    }

    async function load() {
        const generation = ++requestGeneration;
        loadAbortController?.abort();
        const controller = new AbortController();
        loadAbortController = controller;
        loadInFlight = true;
        try {
            const response = await apiFetch(jobsUrl(), { signal: controller.signal });
            const body = await response.json().catch(() => null);
            if (!response.ok) {
                const descriptor = window.gatewayUi.describeApiError(body, { status: response.status });
                const error = new Error(descriptor.rawDetail || `HTTP ${response.status}`);
                error.descriptor = descriptor;
                throw error;
            }
            if (stopped || generation !== requestGeneration) return;
            lastData = { ...body, loadedAt: new Date() };
            clearError();
            render();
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
            if (generation === requestGeneration) loadInFlight = false;
        }
    }

    function schedule() {
        clearInterval(timer);
        timer = null;
        if (stopped || document.hidden) return;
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
        void load();
        schedule();
    }

    els.refresh.addEventListener('click', () => void load());
    els.typeFilter.addEventListener('change', () => void load());
    els.statusFilter.addEventListener('change', () => void load());

    window.addEventListener('beforeunload', () => {
        stopped = true;
        requestGeneration += 1;
        loadAbortController?.abort();
        clearInterval(timer);
        document.removeEventListener('visibilitychange', handleVisibilityChange);
        unsubscribeLocale?.();
    });

    Promise.all([bootstrapRoleUI(), i18n.ready, window.gatewayNav?.ready].filter(Boolean)).then(() => {
        if (stopped) return;
        document.addEventListener('visibilitychange', handleVisibilityChange);
        unsubscribeLocale = i18n.subscribe(() => {
            pageStatus.rerender();
            render();
        });
        void load();
        schedule();
    }).catch(() => undefined);
});
