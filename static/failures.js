document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const STATUS_ENDPOINT = '/v1/api/upstream-status';
    const PAUSES_ENDPOINT = '/v1/admin/upstream-pauses';
    const RESUME_ENDPOINT = '/v1/admin/upstream-pauses/resume';
    const HEALTH_RUN_ENDPOINT = '/v1/api/upstream-health/run';
    const COOLDOWN_CLEAR_ENDPOINT = '/v1/admin/upstream-cooldowns/clear';
    const CHAINS_LIMIT = 10;
    const CHAINS_DEBOUNCE_MS = 250;
    const RANGE_SLOTS = {
        '24h': { count: 24, unit: 'hour' },
        '7d': { count: 7, unit: 'day' },
        '30d': { count: 30, unit: 'day' },
    };
    const RELIABILITY_LIMIT = 15;
    const WHY_LIMIT = 8;
    // Error codes with their own wording in failures:reasons; other http_5xx
    // codes share one label, everything else falls back to "unknown".
    const KNOWN_REASONS = new Set([
        'http_429', 'http_400', 'http_401', 'http_403', 'http_404',
        'read_timeout', 'connect_timeout', 'connect_error', 'context_overflow',
        'empty_completion', 'format_ignored', 'unparsed_tool_call_dialect',
        'upstream_provider_error', 'leading_ideograph', 'mixed_script_word',
        'stream_probe_overflow', 'schema_mismatch', 'circuit_open',
    ]);
    const OPERATION_LABEL_KEYS = {
        chat: 'common:operations.chat',
        embeddings: 'common:operations.embeddings',
        rerank: 'common:operations.rerank',
        images_generation: 'common:operations.imagesGeneration',
        images_edit: 'common:operations.imagesEdit',
        audio_speech: 'common:operations.audioSpeech',
        audio_transcription: 'common:operations.audioTranscription',
        audio_diarization: 'common:operations.audioDiarization',
    };
    const { apiFetch, bootstrapRoleUI } = window.gatewayAuth;
    const i18n = window.gatewayI18n;
    const report = window.gatewayReport;
    const { el, cell, headCell, target, badge, numberValue } = report;

    Theme.attachToggle('darkModeToggle');

    const els = {
        updatedAt: document.getElementById('updatedAt'),
        range: document.getElementById('rangeSelect'),
        checkAll: document.getElementById('checkAllBtn'),
        kpiUnavailable: document.getElementById('kpiUnavailable'),
        kpiNotRescued: document.getElementById('kpiNotRescued'),
        kpiRescued: document.getElementById('kpiRescued'),
        kpiFailedAttempts: document.getElementById('kpiFailedAttempts'),
        downList: document.getElementById('downList'),
        downEmpty: document.getElementById('downEmpty'),
        errorsHint: document.getElementById('errorsHint'),
        errorsChart: document.getElementById('errorsChart'),
        whyList: document.getElementById('whyList'),
        reliabilityBody: document.getElementById('reliabilityBody'),
        reliabilityEmpty: document.getElementById('reliabilityEmpty'),
        chainsBody: document.getElementById('chainsBody'),
        chainsEmpty: document.getElementById('chainsEmpty'),
        chainsModelFilter: document.getElementById('chainsModelFilter'),
        chainsProviderFilter: document.getElementById('chainsProviderFilter'),
        chainsPagination: document.getElementById('chainsPagination'),
        chainsPrevBtn: document.getElementById('chainsPrevBtn'),
        chainsPageInfo: document.getElementById('chainsPageInfo'),
        chainsNextBtn: document.getElementById('chainsNextBtn'),
        pauseDetails: document.getElementById('pauseDetails'),
        pauseForm: document.getElementById('pauseForm'),
        pauseKey: document.getElementById('pauseKey'),
        pauseModel: document.getElementById('pauseModel'),
        pauseModels: document.getElementById('pauseModels'),
        pauseMinutes: document.getElementById('pauseMinutes'),
        pauseReason: document.getElementById('pauseReason'),
        pauseSubmit: document.getElementById('pauseSubmit'),
        modelDetail: document.getElementById('modelDetail'),
        modelDetailTitle: document.getElementById('modelDetailTitle'),
        modelDetailHint: document.getElementById('modelDetailHint'),
        modelDetailChart: document.getElementById('modelDetailChart'),
        modelDetailWhy: document.getElementById('modelDetailWhy'),
        modelDetailClose: document.getElementById('modelDetailClose'),
        messageArea: document.getElementById('messageArea'),
        messageDetail: document.getElementById('messageDetail'),
        drawerMount: document.getElementById('requestDrawerMount'),
        confirmOverlay: document.getElementById('confirmOverlay'),
        confirmTitle: document.getElementById('confirmTitle'),
        confirmText: document.getElementById('confirmText'),
        confirmOk: document.getElementById('confirmOk'),
    };
    const pageStatus = window.gatewayUi.createStatus(els.messageArea, {
        rawDetailElement: els.messageDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });

    let lastData = null;
    let checking = false;
    let checkedCount = null;
    // The card whose Pause button was clicked. The form fields are only a view
    // of it: a later redraw must not send the previous key and model instead.
    let pinnedPause = null;
    let applyingPauseFields = false;
    let detailTarget = null;
    let detailData = null;
    let detailGeneration = 0;
    let requestGeneration = 0;
    let chainsOffset = 0;
    let chainsGeneration = 0;
    let loadAbortController = null;
    let chainsAbortController = null;
    let detailAbortController = null;
    let chainsDebounceTimer = null;
    let unsubscribeLocale = null;
    let stopped = false;
    let requestDrawer = null;

    function formatNumber(value) {
        return i18n.formatNumber(numberValue(value));
    }

    function formatPercent(value) {
        return i18n.t('failures:values.percent', {
            value: i18n.formatNumber(numberValue(value), { maximumFractionDigits: 1 }),
        });
    }

    function formatSeconds(ms) {
        return i18n.t('failures:values.seconds', {
            value: i18n.formatNumber(numberValue(ms) / 1000, { maximumFractionDigits: 1 }),
        });
    }

    function formatCountdown(seconds) {
        const total = Math.max(0, Math.round(numberValue(seconds)));
        return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
    }

    function formatRelative(iso) {
        const date = iso ? new Date(iso) : null;
        if (!date || Number.isNaN(date.getTime())) return i18n.t('failures:values.never');
        const minutes = Math.round((Date.now() - date.getTime()) / 60000);
        if (minutes < 60) return i18n.formatRelativeTime(-Math.max(0, minutes), 'minute');
        if (minutes < 48 * 60) return i18n.formatRelativeTime(-Math.round(minutes / 60), 'hour');
        return i18n.formatRelativeTime(-Math.round(minutes / 1440), 'day');
    }

    function operationLabel(operation) {
        const key = OPERATION_LABEL_KEYS[operation];
        return key ? i18n.t(key) : (operation || i18n.t('common:operations.chat'));
    }

    function reasonLabel(code) {
        if (KNOWN_REASONS.has(code)) return i18n.t(`failures:reasons.${code}`);
        if (/^http_5\d\d$/.test(code || '')) return i18n.t('failures:reasons.http_5xx');
        return i18n.t('failures:reasons.unknown');
    }

    function fingerprintLabel(fingerprint) {
        return i18n.t('failures:down.keyFingerprint', { fingerprint: String(fingerprint || '').slice(-4) });
    }

    function setKpi(card, value, note, tone) {
        card.querySelector('[data-kpi-value]').textContent = value;
        card.querySelector('[data-kpi-note]').textContent = note;
        if (tone) card.setAttribute('data-tone', tone);
        else card.removeAttribute('data-tone');
    }

    // "▲ 12% vs the previous period"; `upIsBad` colours growth red and a drop green.
    // `previous` is null when the dashboard came without a comparison.
    function setDelta(card, current, previous, upIsBad) {
        const change = previous === null ? null : report.changeOf(current, previous);
        if (!change) {
            report.setKpiDelta(card, '');
            return;
        }
        const percent = i18n.formatNumber(change.ratio || 0, { style: 'percent', maximumFractionDigits: 0 });
        let tone = null;
        if (upIsBad && (change.direction === 'up' || change.direction === 'new')) tone = 'bad';
        if (upIsBad && change.direction === 'down') tone = 'ok';
        report.setKpiDelta(card, i18n.t(`failures:delta.${change.direction}`, { percent }), tone);
    }

    // One card per target the router skips right now: cooling down, failing,
    // key rejected, or paused manually (a pause may cover all models of a key).
    function downCards(data) {
        const cards = [];
        data.status.forEach((row) => {
            let kind = null;
            if (numberValue(row.cooldown_remaining_seconds) > 0) kind = 'cooldown';
            else if (row.health_status === 'invalid') kind = 'invalid';
            else if (row.health_status === 'error') kind = 'error';
            if (kind) cards.push({ kind, row });
        });
        cards.sort((a, b) => String(b.row.last_checked_at || '').localeCompare(String(a.row.last_checked_at || '')));
        data.pauses.forEach((pause) => cards.push({ kind: 'paused', row: pause }));
        return cards;
    }

    // Targets known to the router plus manual pauses on targets it has not
    // seen yet, so a paused model is never missing from the "of N".
    function targetCount(data) {
        const known = new Set(data.status.map((row) => `${row.provider}|${row.upstream_key_fingerprint}|${row.model}`));
        const extra = data.pauses.filter((pause) => (
            !pause.model || !known.has(`${pause.provider}|${pause.upstream_key_fingerprint}|${pause.model}`)
        ));
        return known.size + extra.length;
    }

    function renderKpis(data, cards) {
        const counts = { cooldown: 0, error: 0, paused: 0 };
        cards.forEach((card) => {
            counts[card.kind === 'invalid' ? 'error' : card.kind] += 1;
        });
        setKpi(
            els.kpiUnavailable,
            i18n.t('failures:kpis.unavailableValue', {
                count: formatNumber(cards.length),
                total: formatNumber(targetCount(data)),
            }),
            i18n.t('failures:kpis.unavailableNote', {
                cooldown: formatNumber(counts.cooldown),
                error: formatNumber(counts.error),
                paused: formatNumber(counts.paused),
            }),
            cards.length > 0 ? 'bad' : null,
        );

        const fallback = data.dashboard.reliability?.fallback || {};
        const requests = fallback.requests || {};
        const summary = fallback.summary || {};
        setKpi(
            els.kpiNotRescued,
            formatNumber(requests.failed),
            i18n.t('failures:kpis.notRescuedNote'),
            numberValue(requests.failed) > 0 ? 'bad' : null,
        );
        setKpi(
            els.kpiRescued,
            formatNumber(requests.rescued),
            i18n.t('failures:kpis.rescuedNote', {
                total: numberValue(requests.rescued) + numberValue(requests.failed),
            }),
        );
        const totals = data.dashboard.totals || {};
        const tracked = numberValue(totals.fallback_tracked_requests);
        const existingExtra = els.kpiRescued.querySelector('[data-kpi-extra]');
        if (tracked > 0) {
            const first = numberValue(totals.first_attempt_requests);
            let extra = existingExtra;
            if (!extra) {
                extra = el('div', 'rp-kpi-note');
                extra.setAttribute('data-kpi-extra', '');
                const noteEl = els.kpiRescued.querySelector('[data-kpi-note]');
                if (noteEl && noteEl.nextSibling) els.kpiRescued.insertBefore(extra, noteEl.nextSibling);
                else els.kpiRescued.appendChild(extra);
            }
            extra.textContent = i18n.t('failures:kpis.firstAttemptNote', {
                rate: formatPercent((100 * first) / tracked),
                first: formatNumber(first),
                tracked: formatNumber(tracked),
            });
        } else {
            existingExtra?.remove();
        }
        const attempts = numberValue(summary.attempts);
        setKpi(
            els.kpiFailedAttempts,
            formatNumber(summary.errors),
            i18n.t('failures:kpis.failedAttemptsNote', {
                share: formatPercent(attempts ? (100 * numberValue(summary.errors)) / attempts : 0),
            }),
            numberValue(summary.errors) > 0 ? 'warn' : null,
        );

        const previous = data.dashboard.previous?.fallback;
        const previousRequests = previous?.requests || {};
        const previousSummary = previous?.summary || {};
        setDelta(els.kpiNotRescued, requests.failed, previous ? numberValue(previousRequests.failed) : null, true);
        setDelta(els.kpiRescued, requests.rescued, previous ? numberValue(previousRequests.rescued) : null, false);
        setDelta(els.kpiFailedAttempts, summary.errors, previous ? numberValue(previousSummary.errors) : null, true);
    }

    function providerLink(provider) {
        return window.gatewayLinks.link(
            i18n.t('failures:links.provider'),
            window.gatewayLinks.providerUrl(provider),
            'rp-btn rp-btn-sm',
        );
    }

    function hasOpenCircuit(row) {
        return row.circuit_state === 'open' || row.circuit_state === 'half_open';
    }

    // Подтверждение действия в модальном окне: true только по кнопке «Подтвердить».
    const confirmAction = (() => {
        let resolveAnswer = null;
        let confirmed = false;
        let origin = null;
        const dialog = window.gatewayUi.createDialog({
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

    async function clearCooldown(row, button) {
        const ok = await confirmAction(
            i18n.t('failures:confirm.cooldownTitle'),
            i18n.t('failures:confirm.cooldownText', { provider: row.provider, model: row.model }),
        );
        if (!ok) return;
        button.disabled = true;
        try {
            await postJson(COOLDOWN_CLEAR_ENDPOINT, {
                provider: row.provider,
                key_fingerprint: row.upstream_key_fingerprint,
                model: row.model || null,
            });
            await load();
        } catch (error) {
            button.disabled = false;
            reportFailure(error);
        }
    }

    async function resetCircuit(provider, button) {
        const ok = await confirmAction(
            i18n.t('failures:confirm.circuitTitle'),
            i18n.t('failures:confirm.circuitText', { provider }),
        );
        if (!ok) return;
        button.disabled = true;
        try {
            await postJson(`/v1/admin/providers/${encodeURIComponent(provider)}/circuit/reset`, {});
            await load();
        } catch (error) {
            button.disabled = false;
            reportFailure(error);
        }
    }

    function resumeButton(pause) {
        const button = el('button', 'rp-btn rp-btn-sm', i18n.t('failures:actions.resume'));
        button.type = 'button';
        button.addEventListener('click', () => void resumePause(pause, button));
        return button;
    }

    function cardButton(label, onClick) {
        const button = el('button', 'rp-btn rp-btn-sm', label);
        button.type = 'button';
        button.addEventListener('click', () => onClick(button));
        return button;
    }

    function renderDown(cards) {
        els.downEmpty.hidden = cards.length > 0;
        els.downList.hidden = cards.length === 0;
        els.downList.replaceChildren(...cards.map(({ kind, row }) => {
            const card = el('article', 'rp-down-card');
            if (kind === 'cooldown') card.setAttribute('data-tone', 'warn');
            if (kind === 'paused') card.setAttribute('data-tone', 'paused');

            const head = el('div', 'rp-down-card-head');
            const time = formatCountdown(kind === 'paused' ? row.remaining_seconds : row.cooldown_remaining_seconds);
            head.append(
                row.model ? target(row.model, row.provider) : target(i18n.t('failures:down.allModels'), row.provider),
                badge(
                    i18n.t(`failures:down.badge.${kind}`, { time }),
                    kind === 'paused' ? null : kind === 'cooldown' ? 'warn' : 'bad',
                ),
            );
            card.append(head, el('div', 'rp-down-why', i18n.t(`failures:down.why.${kind}`, { reason: row.reason || '' })));
            if (kind !== 'paused' && row.last_error) {
                const raw = el('div', 'rp-down-raw rp-mono', row.last_error);
                raw.setAttribute('title', row.last_error);
                card.appendChild(raw);
            }

            const meta = el('div', 'rp-down-meta');
            meta.appendChild(el('span', null, fingerprintLabel(row.upstream_key_fingerprint)));
            if (kind !== 'paused') {
                if (numberValue(row.cooldown_escalation_level) > 0) {
                    meta.appendChild(el('span', null, i18n.t('failures:down.escalation', {
                        level: formatNumber(row.cooldown_escalation_level),
                    })));
                }
                meta.appendChild(el('span', null, i18n.t('failures:down.checked', {
                    time: formatRelative(row.last_checked_at),
                })));
            }
            card.appendChild(meta);
            const actions = card.appendChild(el('div', 'rp-down-actions'));
            if (kind === 'paused') {
                actions.appendChild(resumeButton(row));
            } else {
                actions.append(
                    cardButton(i18n.t('failures:actions.checkNow'), (button) => void checkTarget(row, button)),
                    cardButton(i18n.t('failures:actions.pause'), () => openPauseForm(row)),
                );
                if (kind === 'cooldown') {
                    actions.appendChild(cardButton(
                        i18n.t('failures:actions.clearCooldown'),
                        (button) => void clearCooldown(row, button),
                    ));
                }
                if (hasOpenCircuit(row)) {
                    meta.appendChild(badge(i18n.t('failures:down.circuitOpen'), 'bad'));
                    actions.appendChild(cardButton(
                        i18n.t('failures:actions.resetCircuit'),
                        (button) => void resetCircuit(row.provider, button),
                    ));
                }
            }
            actions.appendChild(providerLink(row.provider));
            return card;
        }));
    }

    function errorsHint(range) {
        return i18n.t(RANGE_SLOTS[range].unit === 'hour' ? 'failures:errors.hintHour' : 'failures:errors.hintDay');
    }

    function errorsChart(container, range, dashboard, ariaLabel) {
        const slotsConfig = RANGE_SLOTS[range];
        const slots = report.timeSlots(slotsConfig.count, slotsConfig.unit);
        const values = report.seriesValues(slots, dashboard.reliability?.fallback?.series, 'errors');
        const dateOptions = slotsConfig.unit === 'hour'
            ? { hour: '2-digit', minute: '2-digit' }
            : { day: 'numeric', month: 'short' };
        const labels = slots.map((slot) => i18n.formatDate(slot.date, dateOptions));
        if (values.every((value) => value === 0)) {
            report.clearChart(container, el('div', 'rp-muted', i18n.t('failures:why.empty')));
            return;
        }
        report.barChart(container, {
            values,
            labels,
            highlight: values.length - 1,
            tone: 'bad',
            ariaLabel,
            formatTick: formatNumber,
            formatTooltip: (index, value) => i18n.t('failures:errors.tooltip', {
                period: labels[index],
                value: formatNumber(value),
            }),
        });
    }

    function renderErrors(data) {
        els.errorsHint.textContent = errorsHint(data.range);
        errorsChart(els.errorsChart, data.range, data.dashboard, i18n.t('failures:errors.aria'));
    }

    function whyList(container, dashboard) {
        const rows = (dashboard.reliability?.fallback?.error_types || []).slice(0, WHY_LIMIT);
        if (rows.length === 0) {
            container.replaceChildren(el('div', 'rp-muted', i18n.t('failures:why.empty')));
            return;
        }
        report.rankList(container, rows.map((row) => ({
            label: `${reasonLabel(row.label)} · ${row.label}`,
            value: row.errors,
            display: formatNumber(row.errors),
            tone: 'bad',
        })));
    }

    function renderWhy(data) {
        whyList(els.whyList, data.dashboard);
    }

    function renderDetail() {
        if (!detailTarget) return;
        els.modelDetailTitle.textContent = i18n.t('failures:detail.heading', {
            model: detailTarget.model,
            provider: detailTarget.provider,
            fingerprint: String(detailTarget.upstream_key_fingerprint || '').slice(-4),
        });
        if (!detailData) return;
        els.modelDetailHint.textContent = errorsHint(detailData.range);
        errorsChart(
            els.modelDetailChart,
            detailData.range,
            detailData.dashboard,
            i18n.t('failures:detail.aria', { model: detailTarget.model }),
        );
        whyList(els.modelDetailWhy, detailData.dashboard);
    }

    // Pause form: key choices come from the configured provider keys, model
    // suggestions from what the router has seen on the chosen key.
    function pauseTargetValue(item) {
        return `${item.provider}|${item.upstream_key_fingerprint}`;
    }

    function setPauseModel(model) {
        // A datalist can ignore a new value while it is attached. Drop it, write, put it back.
        const input = els.pauseModel;
        input.removeAttribute('list');
        input.value = model;
        input.setAttribute('list', 'pauseModels');
    }

    function renderPauseModels() {
        const chosen = els.pauseKey.value;
        const models = new Set((lastData?.status || [])
            .filter((row) => pauseTargetValue(row) === chosen && row.model)
            .map((row) => row.model));
        els.pauseModels.replaceChildren(...[...models].sort().map((model) => {
            const option = document.createElement('option');
            option.value = model;
            return option;
        }));
    }

    function renderPauseForm(data) {
        const chosen = pinnedPause ? pauseTargetValue(pinnedPause) : els.pauseKey.value;
        applyingPauseFields = true;
        try {
            els.pauseKey.replaceChildren(...data.pauseTargets.map((item) => {
                const option = document.createElement('option');
                option.value = pauseTargetValue(item);
                option.textContent = `${item.provider} · ${fingerprintLabel(item.upstream_key_fingerprint)}`;
                return option;
            }));
            if (data.pauseTargets.some((item) => pauseTargetValue(item) === chosen)) els.pauseKey.value = chosen;
            renderPauseModels();
            if (pinnedPause) setPauseModel(pinnedPause.model || '');
        } finally {
            applyingPauseFields = false;
        }
    }

    function renderReliability(data) {
        const rows = [...(data.dashboard.reliability?.fallback?.upstream || [])]
            .sort((a, b) => numberValue(a.success_rate) - numberValue(b.success_rate)
                || numberValue(b.errors) - numberValue(a.errors))
            .slice(0, RELIABILITY_LIMIT);
        els.reliabilityEmpty.hidden = rows.length > 0;
        els.reliabilityBody.replaceChildren(...rows.map((row) => {
            const rate = numberValue(row.success_rate);
            const tone = rate < 90 ? 'bad' : rate < 99 ? 'warn' : 'ok';
            const success = el('div', 'rp-meter-cell');
            success.append(report.meter(rate / 100, tone), el('span', null, formatPercent(rate)));
            const open = report.targetButton(row.model, row.provider);
            open.addEventListener('click', () => openDetail(row));
            const targetCell = el('div');
            targetCell.appendChild(open);
            if (row.operation) targetCell.appendChild(el('div', 'rp-muted', operationLabel(row.operation)));
            const rowActions = el('div', 'rp-muted');
            rowActions.setAttribute('data-row-actions', '');
            rowActions.appendChild(window.gatewayLinks.link(
                i18n.t('failures:links.provider'),
                window.gatewayLinks.providerUrl(row.provider),
            ));
            if (row.top_error_type === 'circuit_open') {
                rowActions.appendChild(cardButton(
                    i18n.t('failures:actions.resetCircuit'),
                    (button) => void resetCircuit(row.provider, button),
                ));
            }
            targetCell.appendChild(rowActions);
            const tr = document.createElement('tr');
            tr.append(
                headCell(targetCell),
                cell(
                    i18n.t('failures:reliability.columns.key'),
                    el('span', 'rp-mono', fingerprintLabel(row.upstream_key_fingerprint)),
                ),
                cell(i18n.t('failures:reliability.columns.success'), success),
                cell(i18n.t('failures:reliability.columns.errors'), formatNumber(row.errors), 'rp-num'),
                cell(i18n.t('failures:reliability.columns.attempts'), formatNumber(row.attempts), 'rp-num'),
                cell(
                    i18n.t('failures:reliability.columns.topError'),
                    row.top_error_type ? reasonLabel(row.top_error_type) : i18n.t('failures:values.notAvailable'),
                ),
                cell(
                    i18n.t('failures:reliability.columns.duration'),
                    row.avg_duration_ms === null || row.avg_duration_ms === undefined
                        ? i18n.t('failures:values.notAvailable')
                        : formatSeconds(row.avg_duration_ms),
                    'rp-num',
                ),
            );
            return tr;
        }));
    }

    function chainHops(attempts) {
        const chain = el('div', 'rp-chain');
        attempts.forEach((attempt, index) => {
            if (index > 0) chain.appendChild(el('span', 'rp-arrow', '→'));
            const hop = el('span', 'rp-hop', `${attempt.success ? '✓' : '✕'} ${attempt.model || attempt.provider || ''}`);
            if (attempt.success) hop.setAttribute('data-tone', 'ok');
            const detail = attempt.success
                ? formatSeconds(attempt.duration_ms)
                : `${reasonLabel(attempt.error_type)} · ${formatSeconds(attempt.duration_ms)}`;
            hop.appendChild(el('em', null, detail));
            if (attempt.error_message) hop.setAttribute('title', attempt.error_message);
            chain.appendChild(hop);
        });
        return chain;
    }

    function buildChainDrawerBody(record) {
        const RD = window.RequestDrawer;
        const na = () => i18n.t('failures:values.notAvailable');
        const section = RD.createSection(null);
        section.appendChild(RD.createField(
            i18n.t('failures:drawer.fields.requestId'),
            record.request_id
                ? RD.createCopyableValue(String(record.request_id), i18n.t('common:actions.copy'), i18n.t('common:actions.copied'))
                : na(),
        ));
        section.appendChild(RD.createField(
            i18n.t('failures:drawer.fields.outcome'),
            RD.createStatusPill(
                i18n.t(record.success ? 'failures:chains.rescuedBadge' : 'failures:chains.notRescuedBadge'),
                record.success ? 'success' : 'rejected',
            ),
        ));
        section.appendChild(RD.createField(
            i18n.t('failures:drawer.fields.time'),
            i18n.formatDate(new Date(record.timestamp), { dateStyle: 'medium', timeStyle: 'medium' }),
        ));
        section.appendChild(RD.createField(i18n.t('failures:drawer.fields.requestedModel'), record.gateway_model || na()));
        section.appendChild(RD.createField(i18n.t('failures:drawer.fields.operation'), operationLabel(record.operation || 'chat')));
        section.appendChild(RD.createField(i18n.t('failures:drawer.fields.client'), record.x_title || na()));
        section.appendChild(RD.createField(i18n.t('failures:drawer.fields.duration'), formatSeconds(record.total_duration_ms)));
        const frag = document.createDocumentFragment();
        frag.appendChild(section);
        frag.appendChild(window.RequestAttempts.createSection({ apiFetch, requestId: record.request_id, i18n }));
        return frag;
    }

    function chainsUrl() {
        const params = new URLSearchParams({
            limit: String(CHAINS_LIMIT),
            offset: String(chainsOffset),
        });
        const model = els.chainsModelFilter.value.trim();
        const provider = els.chainsProviderFilter.value.trim();
        if (model) params.set('model', model);
        if (provider) params.set('provider', provider);
        return `/v1/api/fallback-records?${params}`;
    }

    function renderChains(data) {
        els.chainsEmpty.hidden = data.chains.length > 0;
        els.chainsBody.replaceChildren(...data.chains.map((record) => {
            const time = el('span', null, i18n.formatDate(new Date(record.timestamp), {
                day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit',
            }));
            const timeCell = el('span');
            timeCell.append(
                time,
                ' ',
                badge(
                    i18n.t(record.success ? 'failures:chains.rescuedBadge' : 'failures:chains.notRescuedBadge'),
                    record.success ? 'ok' : 'bad',
                ),
            );
            const requested = el('div', null, record.gateway_model || i18n.t('failures:values.notAvailable'));
            requested.appendChild(el('div', 'rp-muted', operationLabel(record.operation || 'chat')));
            requested.appendChild(el('div', 'rp-muted', i18n.t('failures:chains.total', {
                client: record.x_title || i18n.t('failures:values.notAvailable'),
                duration: formatSeconds(record.total_duration_ms),
            })));
            const tr = document.createElement('tr');
            tr.append(
                headCell(timeCell),
                cell(i18n.t('failures:chains.columns.requested'), requested),
                cell(i18n.t('failures:chains.columns.chain'), chainHops(record.attempts || [])),
            );
            tr.dataset.clickable = 'true';
            tr.dataset.requestId = String(record.request_id || '');
            tr.tabIndex = 0;
            tr.setAttribute('role', 'button');
            tr.setAttribute('aria-label', i18n.t('failures:chains.openRequest', { requestId: record.request_id }));
            const open = () => requestDrawer.open(buildChainDrawerBody(record));
            tr.addEventListener('click', open);
            tr.addEventListener('keydown', (event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    open();
                }
            });
            return tr;
        }));
        const total = numberValue(data.chainsTotal);
        const showPagination = total > CHAINS_LIMIT || chainsOffset > 0;
        els.chainsPagination.hidden = !showPagination;
        if (showPagination) {
            const start = total === 0 ? 0 : Math.min(total, chainsOffset + 1);
            const end = Math.min(total, chainsOffset + data.chains.length);
            els.chainsPageInfo.textContent = i18n.t('failures:chains.pageInfo', {
                start: formatNumber(start),
                end: formatNumber(end),
                total: formatNumber(total),
            });
            els.chainsPrevBtn.disabled = chainsOffset <= 0;
            els.chainsNextBtn.disabled = chainsOffset + CHAINS_LIMIT >= total;
        }
    }

    function renderUpdated() {
        if (!lastData) return;
        const time = i18n.formatDate(lastData.loadedAt, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const updated = i18n.t('failures:updated', { time });
        els.updatedAt.textContent = checkedCount === null
            ? updated
            : `${updated} · ${i18n.t('failures:checkDone', { count: checkedCount })}`;
    }

    function renderCheckButton() {
        els.checkAll.disabled = checking;
        els.checkAll.textContent = i18n.t(checking ? 'failures:actions.checking' : 'failures:actions.checkAll');
    }

    function render() {
        renderCheckButton();
        if (!lastData) return;
        const cards = downCards(lastData);
        renderKpis(lastData, cards);
        renderDown(cards);
        renderErrors(lastData);
        renderWhy(lastData);
        renderReliability(lastData);
        renderChains(lastData);
        renderPauseForm(lastData);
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

    function reportFailure(error) {
        if (error.message === 'Authentication required') return;
        const descriptor = error.descriptor || window.gatewayUi.describeApiError(null);
        showError({ key: descriptor.summaryKey, values: descriptor.summaryValues }, descriptor.rawDetail || error.message);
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

    function postJson(url, payload) {
        return fetchJson(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });
    }

    async function load() {
        const generation = ++requestGeneration;
        const cGen = ++chainsGeneration;
        const range = els.range.value;
        loadAbortController?.abort();
        const controller = new AbortController();
        loadAbortController = controller;
        void loadDetail();
        try {
            const options = { signal: controller.signal };
            const [status, pauses, dashboard, chains] = await Promise.all([
                fetchJson(STATUS_ENDPOINT, options),
                fetchJson(PAUSES_ENDPOINT, options),
                fetchJson(`/v1/api/analytics-dashboard?range=${encodeURIComponent(range)}&compare=previous`, options),
                fetchJson(chainsUrl(), options),
            ]);
            if (stopped || generation !== requestGeneration) return;
            const useLoadedChains = cGen === chainsGeneration || !lastData;
            lastData = {
                range,
                status: status.rows || [],
                pauses: pauses.pauses || [],
                pauseTargets: pauses.targets || [],
                dashboard,
                chains: useLoadedChains ? (chains.records || []) : lastData.chains,
                chainsTotal: useLoadedChains
                    ? numberValue(chains.total_records ?? chains.total)
                    : lastData.chainsTotal,
                loadedAt: new Date(),
            };
            clearError();
            render();
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== requestGeneration) return;
            reportFailure(error);
        } finally {
            if (loadAbortController === controller) loadAbortController = null;
        }
    }

    async function loadChains() {
        const generation = ++chainsGeneration;
        chainsAbortController?.abort();
        const controller = new AbortController();
        chainsAbortController = controller;
        try {
            const chains = await fetchJson(chainsUrl(), { signal: controller.signal });
            if (stopped || generation !== chainsGeneration) return;
            if (!lastData) return;
            lastData.chains = chains.records || [];
            lastData.chainsTotal = numberValue(chains.total_records ?? chains.total);
            clearError();
            renderChains(lastData);
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== chainsGeneration) return;
            reportFailure(error);
        } finally {
            if (chainsAbortController === controller) chainsAbortController = null;
        }
    }

    function scheduleChainsFilter(immediate = false) {
        clearTimeout(chainsDebounceTimer);
        chainsOffset = 0;
        if (immediate) {
            void loadChains();
            return;
        }
        chainsDebounceTimer = setTimeout(() => {
            void loadChains();
        }, CHAINS_DEBOUNCE_MS);
    }

    async function checkAll() {
        if (checking) return;
        checking = true;
        renderCheckButton();
        try {
            const result = await postJson(HEALTH_RUN_ENDPOINT, {});
            checkedCount = numberValue(result.checked);
            await load();
        } catch (error) {
            reportFailure(error);
        } finally {
            checking = false;
            renderCheckButton();
        }
    }

    async function checkTarget(row, button) {
        button.disabled = true;
        button.textContent = i18n.t('failures:actions.checking');
        try {
            const result = await postJson(HEALTH_RUN_ENDPOINT, {
                provider: row.provider,
                model: row.model,
                upstream_key_fingerprint: row.upstream_key_fingerprint,
            });
            checkedCount = numberValue(result.checked);
            await load();
        } catch (error) {
            button.disabled = false;
            button.textContent = i18n.t('failures:actions.checkNow');
            reportFailure(error);
        }
    }

    function openPauseForm(row) {
        pinnedPause = {
            provider: row.provider,
            upstream_key_fingerprint: row.upstream_key_fingerprint,
            model: row.model || '',
        };
        els.pauseDetails.open = true;
        if (lastData) renderPauseForm(lastData);
        els.pauseReason.focus();
    }

    async function submitPause(event) {
        event.preventDefault();
        const pinned = pinnedPause;
        const chosen = lastData?.pauseTargets.find((item) => (
            pauseTargetValue(item) === (pinned ? pauseTargetValue(pinned) : els.pauseKey.value)
        ));
        if (!chosen) {
            showError({ key: 'failures:pause.missingKey' });
            return;
        }
        const model = pinned ? pinned.model : els.pauseModel.value;
        els.pauseSubmit.disabled = true;
        try {
            await postJson(PAUSES_ENDPOINT, {
                provider: chosen.provider,
                upstream_key_fingerprint: chosen.upstream_key_fingerprint,
                model: String(model || '').trim() || null,
                duration_seconds: Math.round(Number(els.pauseMinutes.value) * 60),
                reason: els.pauseReason.value.trim(),
            });
            pinnedPause = null;
            els.pauseReason.value = '';
            setPauseModel('');
            els.pauseDetails.open = false;
            await load();
        } catch (error) {
            reportFailure(error);
        } finally {
            els.pauseSubmit.disabled = false;
        }
    }

    async function loadDetail() {
        if (!detailTarget) return;
        const generation = ++detailGeneration;
        detailAbortController?.abort();
        const controller = new AbortController();
        detailAbortController = controller;
        const range = els.range.value;
        const params = new URLSearchParams({
            range,
            provider: detailTarget.provider || '',
            model: detailTarget.model || '',
            upstream_key_fingerprint: detailTarget.upstream_key_fingerprint || '',
        });
        if (detailTarget.operation) params.set('operation', detailTarget.operation);
        try {
            const dashboard = await fetchJson(`/v1/api/analytics-dashboard?${params}`, { signal: controller.signal });
            if (stopped || generation !== detailGeneration) return;
            detailData = { range, dashboard };
            renderDetail();
        } catch (error) {
            if (stopped || error?.name === 'AbortError' || generation !== detailGeneration) return;
            reportFailure(error);
        } finally {
            if (detailAbortController === controller) detailAbortController = null;
        }
    }

    function openDetail(row) {
        detailTarget = {
            provider: row.provider,
            model: row.model,
            upstream_key_fingerprint: row.upstream_key_fingerprint,
            operation: row.operation || null,
        };
        detailData = null;
        report.clearChart(els.modelDetailChart, el('div', 'rp-muted', i18n.t('failures:detail.loading')));
        els.modelDetailWhy.replaceChildren();
        els.modelDetailHint.textContent = '';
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

    async function resumePause(pause, button) {
        button.disabled = true;
        try {
            await postJson(RESUME_ENDPOINT, {
                provider: pause.provider,
                upstream_key_fingerprint: pause.upstream_key_fingerprint,
                model: pause.model,
            });
            await load();
        } catch (error) {
            button.disabled = false;
            reportFailure(error);
        }
    }

    els.range.addEventListener('change', () => void load());
    els.checkAll.addEventListener('click', () => void checkAll());
    els.pauseKey.addEventListener('change', () => {
        if (applyingPauseFields) return;
        pinnedPause = null;
        renderPauseModels();
    });
    els.pauseModel.addEventListener('input', () => {
        if (applyingPauseFields) return;
        pinnedPause = null;
    });
    els.pauseForm.addEventListener('submit', (event) => void submitPause(event));
    els.modelDetailClose.addEventListener('click', closeDetail);
    [els.chainsModelFilter, els.chainsProviderFilter].forEach((input) => {
        input.addEventListener('input', () => scheduleChainsFilter(false));
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter') {
                event.preventDefault();
                scheduleChainsFilter(true);
            }
        });
    });
    els.chainsPrevBtn.addEventListener('click', () => {
        if (chainsOffset <= 0) return;
        chainsOffset = Math.max(0, chainsOffset - CHAINS_LIMIT);
        void loadChains();
    });
    els.chainsNextBtn.addEventListener('click', () => {
        if (!lastData || chainsOffset + CHAINS_LIMIT >= numberValue(lastData.chainsTotal)) return;
        chainsOffset += CHAINS_LIMIT;
        void loadChains();
    });

    window.addEventListener('beforeunload', () => {
        stopped = true;
        requestGeneration += 1;
        chainsGeneration += 1;
        detailGeneration += 1;
        loadAbortController?.abort();
        chainsAbortController?.abort();
        detailAbortController?.abort();
        clearTimeout(chainsDebounceTimer);
        unsubscribeLocale?.();
    });

    Promise.all([bootstrapRoleUI(), i18n.ready]).then(() => {
        if (stopped) return;
        requestDrawer = window.RequestDrawer.create({
            mount: els.drawerMount,
            titleId: 'failuresRequestDrawerTitle',
            heading: i18n.t('failures:drawer.heading'),
            closeLabel: i18n.t('failures:drawer.close'),
            inertRoots: Array.from(document.querySelectorAll('.top-nav, .rp-page, [data-gateway-nav-overlay]')),
        });
        unsubscribeLocale = i18n.subscribe(() => {
            pageStatus.rerender();
            requestDrawer.setChrome(i18n.t('failures:drawer.heading'), i18n.t('failures:drawer.close'));
            render();
        });
        renderCheckButton();
        void load();
    }).catch(() => undefined);
});
