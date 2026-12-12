(function initGatewayEntityCard(global) {
    'use strict';

    // Shared parts of the provider and model card pages: API calls with error
    // reporting, the confirm dialog, number formatting and the state of one
    // upstream key. Every visible string comes from the page's own namespace
    // (`ns`), so this file owns no copy.

    function create(ns, els) {
        const i18n = global.gatewayI18n;
        const ui = global.gatewayUi;
        const { apiFetch } = global.gatewayAuth;
        const { el, badge, numberValue } = global.gatewayReport;

        const t = (key, values) => i18n.t(`${ns}:${key}`, values || {});
        const pageStatus = ui.createStatus(els.messageArea, {
            rawDetailElement: els.messageDetail,
            renderMessage: (message) => i18n.t(message.key, message.values || {}),
        });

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

        function reportFailure(error) {
            if (error.name === 'AbortError' || error.message === 'Authentication required') return;
            const descriptor = error.descriptor || ui.describeApiError(null);
            showError({ key: descriptor.summaryKey, values: descriptor.summaryValues }, descriptor.rawDetail || error.message);
        }

        async function fetchJson(url, options) {
            const response = await apiFetch(url, options);
            const body = await response.json().catch(() => null);
            if (!response.ok) {
                const descriptor = ui.describeApiError(body, { status: response.status });
                const error = new Error(descriptor.rawDetail || `HTTP ${response.status}`);
                error.descriptor = descriptor;
                throw error;
            }
            return body;
        }

        function postJson(url, payload) {
            return fetchJson(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
        }

        // Asks "are you sure" in a modal; resolves true only on the confirm button.
        const confirmDialog = (() => {
            let resolveAnswer = null;
            let confirmed = false;
            let origin = null;
            const dialog = ui.createDialog({
                overlay: els.confirmOverlay,
                dialog: els.confirmOverlay.querySelector('.ec-modal'),
                inertRoots: Array.from(document.querySelectorAll('.top-nav, .rp-page, [data-gateway-nav-overlay]')),
                labelledBy: 'confirmTitle',
                openClass: 'visible',
                restoreFocus: () => origin,
                onClose: () => {
                    const answer = resolveAnswer;
                    resolveAnswer = null;
                    if (answer) answer(confirmed);
                },
            });
            els.confirmOk.addEventListener('click', () => {
                confirmed = true;
                dialog.close('submit');
            });
            return (title, text) => {
                confirmed = false;
                origin = document.activeElement;
                els.confirmTitle.textContent = title;
                els.confirmText.textContent = text;
                return new Promise((resolve) => {
                    resolveAnswer = resolve;
                    dialog.open();
                });
            };
        })();

        const fmt = {
            number: (value) => i18n.formatNumber(numberValue(value)),
            percent: (value) => t('values.percent', {
                value: i18n.formatNumber(numberValue(value), { maximumFractionDigits: 1 }),
            }),
            // Share 0..1 as a percentage.
            share: (value) => fmt.percent(numberValue(value) * 100),
            ms: (value) => (value === null || value === undefined
                ? t('values.none')
                : t('values.ms', { value: i18n.formatNumber(numberValue(value), { maximumFractionDigits: 0 }) })),
            seconds: (value) => t('values.seconds', {
                value: i18n.formatNumber(numberValue(value), { maximumFractionDigits: 0 }),
            }),
            money: (value) => t('values.money', {
                value: i18n.formatNumber(numberValue(value), { minimumFractionDigits: 2, maximumFractionDigits: 4 }),
            }),
            // USD per 1M tokens.
            rate: (value) => t('values.rate', {
                value: i18n.formatNumber(numberValue(value), { maximumFractionDigits: 4 }),
            }),
        };

        function priceText(price, freeRuntime) {
            if (!price) return t('values.none');
            const text = t('values.price', { input: fmt.rate(price.input_rate), output: fmt.rate(price.output_rate) });
            return freeRuntime ? `${text} · ${t('values.free')}` : text;
        }

        function limitsText(limits) {
            const parts = Object.entries(limits || {}).map(([name, value]) => `${name} ${i18n.formatNumber(numberValue(value))}`);
            return parts.length ? parts.join(' · ') : t('values.none');
        }

        function observedText(observed) {
            const parts = Object.entries(observed || {}).map(([name, info]) => {
                const remaining = info && info.remaining !== null && info.remaining !== undefined ? info.remaining : '?';
                const limit = info && info.limit !== null && info.limit !== undefined ? info.limit : '?';
                return `${name} ${remaining}/${limit}`;
            });
            return parts.length ? parts.join(' · ') : t('values.none');
        }

        function reasonLabel(code) {
            return t(`reasons.${code}`);
        }

        // One badge row per upstream key: fingerprint, plus why the key is skipped now.
        function keyStates(keys) {
            const list = el('div', 'ec-keys');
            keys.forEach((key) => {
                const row = el('div', 'ec-key');
                row.append(el('code', 'rp-mono', key.fingerprint));
                if (!key.blocked_reasons.length) {
                    row.append(badge(t('keyState.ready'), 'ok'));
                }
                key.blocked_reasons.forEach((reason) => {
                    const tone = reason === 'cooldown' && key.cooldown_remaining_seconds > 0 ? 'warn' : 'bad';
                    const text = reason === 'cooldown'
                        ? t('keyState.cooldown', { time: fmt.seconds(key.cooldown_remaining_seconds) })
                        : reasonLabel(reason);
                    row.append(badge(text, tone));
                });
                if (key.paused) row.append(el('span', 'rp-hint', key.paused.reason));
                if (key.last_error && key.blocked_reasons.length) {
                    row.append(el('span', 'rp-hint rp-mono', String(key.last_error).slice(0, 120)));
                }
                list.append(row);
            });
            return list;
        }

        function link(key, href, values) {
            const anchor = el('a', 'rp-btn rp-btn-sm', t(key, values));
            anchor.href = href;
            return anchor;
        }

        function activityUrl(params) {
            const query = new URLSearchParams(params);
            return `/v1/ui/activity?${query.toString()}`;
        }

        function periodKpis(period) {
            const usage = period.usage || {};
            const attempts = period.attempts || {};
            return {
                requests: fmt.number(usage.requests),
                errors: fmt.number(attempts.errors),
                errorsNote: t('kpis.errorsNote', {
                    attempts: fmt.number(attempts.attempts),
                    rate: fmt.percent(attempts.attempts ? (100 * numberValue(attempts.errors)) / attempts.attempts : 0),
                }),
                cost: fmt.money(usage.cost),
                duration: fmt.ms(usage.avg_duration_ms),
                durationNote: t('kpis.durationNote', { max: fmt.ms(attempts.max_duration_ms) }),
            };
        }

        function setKpi(element, value, note) {
            element.querySelector('[data-kpi-value]').textContent = value;
            element.querySelector('[data-kpi-note]').textContent = note || '';
        }

        return {
            t, fmt, fetchJson, postJson, showError, clearError, reportFailure, pageStatus,
            confirm: confirmDialog, priceText, limitsText, observedText, reasonLabel,
            keyStates, link, activityUrl, periodKpis, setKpi,
        };
    }

    global.gatewayEntityCard = { create };
})(window);
