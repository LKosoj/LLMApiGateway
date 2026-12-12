/* Секция «Попытки запроса» для drawer: грузит /v1/api/requests/{id}/attempts
 * и рисует список. Общая для Активности, «Сейчас на сервере» и «Сбоев моделей».
 * Все тексты берутся из i18n-ключей common:attempts.*. */
(function () {
    'use strict';

    function formatDuration(i18n, value) {
        const ms = Number(value);
        if (!Number.isFinite(ms)) return i18n.t('common:attempts.notAvailable');
        if (ms < 1000) return i18n.t('common:attempts.milliseconds', { value: i18n.formatNumber(ms) });
        return i18n.t('common:attempts.seconds', {
            value: i18n.formatNumber(ms / 1000, { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
        });
    }

    function renderAttempt(i18n, attempt) {
        const item = document.createElement('li');
        item.className = 'req-attempt';
        item.dataset.success = attempt.success ? 'true' : 'false';

        const head = document.createElement('div');
        head.className = 'req-attempt-head';
        const number = document.createElement('strong');
        number.textContent = i18n.t('common:attempts.number', { value: attempt.attempt_number });
        const pill = document.createElement('span');
        pill.className = `req-drawer-status-pill req-drawer-status-${attempt.success ? 'success' : 'rejected'}`;
        pill.textContent = i18n.t(attempt.success ? 'common:attempts.success' : 'common:attempts.failed');
        const duration = document.createElement('span');
        duration.className = 'req-attempt-duration';
        duration.textContent = formatDuration(i18n, attempt.duration_ms);
        head.append(number, pill, duration);
        item.appendChild(head);

        const target = document.createElement('div');
        target.className = 'req-attempt-target';
        target.lang = 'und';
        target.dir = 'auto';
        target.textContent = `${attempt.provider} / ${attempt.model}`;
        item.appendChild(target);

        if (!attempt.success) {
            const cost = document.createElement('div');
            cost.className = 'req-attempt-meta';
            cost.textContent = i18n.t('common:attempts.cost', {
                value: attempt.cost_usd == null
                    ? i18n.t('common:attempts.notAvailable')
                    : i18n.formatCurrency(attempt.cost_usd, 'USD', { maximumFractionDigits: 10 }),
            });
            item.appendChild(cost);
        }
        if (attempt.upstream_key_fingerprint) {
            const key = document.createElement('div');
            key.className = 'req-attempt-meta';
            key.textContent = i18n.t('common:attempts.key', { value: attempt.upstream_key_fingerprint });
            item.appendChild(key);
        }
        if (!attempt.success && (attempt.error_type || attempt.error_message)) {
            const error = document.createElement('div');
            error.className = 'req-attempt-error';
            error.textContent = [attempt.error_type, attempt.error_message].filter(Boolean).join(': ');
            item.appendChild(error);
        }
        return item;
    }

    // Попытки пишутся в БД пакетом (~0.5 с), поэтому у только что завершённого запроса
    // /attempts может ответить 404. Повторяем только при 404, ограниченное число раз.
    const RETRIES = 3;
    const RETRY_DELAY_MS = 700;

    async function fetchAttempts(apiFetch, url) {
        let response = await apiFetch(url);
        for (let retry = 0; retry < RETRIES && response.status === 404; retry += 1) {
            await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS));
            response = await apiFetch(url);
        }
        return response;
    }

    function createSection({ apiFetch, requestId, i18n }) {
        const { createSection: makeSection, createNote } = window.RequestDrawer;
        const section = makeSection(i18n.t('common:attempts.heading'));
        section.dataset.requestAttempts = '';
        const loading = createNote(i18n.t('common:attempts.loading'));
        section.appendChild(loading);
        const showNote = (text) => {
            section.replaceChildren(...Array.from(section.children).slice(0, 1), createNote(text));
        };
        if (!requestId) {
            showNote(i18n.t('common:attempts.empty'));
            return section;
        }
        fetchAttempts(apiFetch, `/v1/api/requests/${encodeURIComponent(requestId)}/attempts`)
            .then(async (response) => {
                if (response.status === 404) {
                    showNote(i18n.t('common:attempts.empty'));
                    return;
                }
                if (!response.ok) {
                    showNote(i18n.t('common:attempts.loadFailed', { status: response.status }));
                    return;
                }
                const data = await response.json();
                if (!data.attempts || data.attempts.length === 0) {
                    showNote(i18n.t('common:attempts.empty'));
                    return;
                }
                const list = document.createElement('ol');
                list.className = 'req-attempt-list';
                (data.attempts || []).forEach((attempt) => list.appendChild(renderAttempt(i18n, attempt)));
                section.replaceChildren(...Array.from(section.children).slice(0, 1), list);
            })
            .catch(() => showNote(i18n.t('common:attempts.loadFailed', { status: 0 })));
        return section;
    }

    window.RequestAttempts = { createSection, formatDuration };
})();
