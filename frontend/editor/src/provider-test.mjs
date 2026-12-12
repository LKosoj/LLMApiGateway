// Проверка провайдера из карточки редактора: POST /v1/admin/provider-test по текущему черновику формы.

export function buildProviderTestBody({ provider, mode, model, draft }) {
    return {
        provider,
        model: mode === 'chat' ? (model || null) : null,
        mode,
        draft: draft || null,
    };
}

// Результат ответа в виде набора строк {key, values}: ключи локали editor:providerTest.*
export function describeProviderTestResult(result) {
    const lines = [];
    lines.push({ key: result.ok ? 'editor:providerTest.statusOk' : 'editor:providerTest.statusFail', values: {} });
    if (result.status_code !== null && result.status_code !== undefined) {
        lines.push({ key: 'editor:providerTest.httpStatus', values: { status: result.status_code } });
    }
    if (result.latency_ms !== null && result.latency_ms !== undefined) {
        lines.push({ key: 'editor:providerTest.latency', values: { ms: result.latency_ms } });
    }
    if (result.error) {
        lines.push({ key: 'editor:providerTest.error', values: { error: result.error } });
    }
    if (Array.isArray(result.models)) {
        lines.push({ key: 'editor:providerTest.models', values: { count: result.models.length } });
    }
    if (typeof result.reply_preview === 'string' && result.reply_preview) {
        lines.push({ key: 'editor:providerTest.reply', values: { reply: result.reply_preview } });
    }
    return lines;
}

export function registerProviderTest(ctx) {
    let confirmDialog = null;

    function getConfirmDialog() {
        if (confirmDialog) {
            return confirmDialog;
        }
        const overlay = document.getElementById('providerTestConfirmOverlay');
        const confirmButton = document.getElementById('providerTestConfirmButton');
        let resolver = null;
        let confirmed = false;
        const controller = window.gatewayUi.createDialog({
            overlay,
            dialog: overlay.querySelector('.modal'),
            inertRoots: Array.from(document.querySelectorAll('.top-nav, .container')),
            labelledBy: 'providerTestConfirmTitle',
            openClass: 'visible',
            onClose: () => {
                const resolve = resolver;
                resolver = null;
                if (resolve) {
                    resolve(confirmed);
                }
            },
        });
        confirmButton.addEventListener('click', () => {
            confirmed = true;
            controller.close('submit');
        });
        confirmDialog = {
            ask() {
                confirmed = false;
                return new Promise(resolve => {
                    resolver = resolve;
                    controller.open();
                });
            },
        };
        return confirmDialog;
    }

    function buildProviderTestPanel(card) {
        const translate = (key, values) => window.gatewayI18n.t(key, values);
        const panel = document.createElement('div');
        panel.className = 'provider-test-panel';

        const title = document.createElement('div');
        title.className = 'field-label';
        ctx.bindLocalizedText(title, 'editor:providerTest.title');
        panel.appendChild(title);
        const hint = document.createElement('div');
        hint.className = 'field-hint';
        ctx.bindLocalizedText(hint, 'editor:providerTest.hint');
        panel.appendChild(hint);

        const row = document.createElement('div');
        row.className = 'provider-test-row';
        const checkButton = document.createElement('button');
        checkButton.type = 'button';
        checkButton.className = 'secondary-button provider-test-connection-button';
        ctx.bindLocalizedText(checkButton, 'editor:providerTest.check');

        const modelInput = ctx.createTextInput('provider-test-model-input', '');
        modelInput.setAttribute('list', `provider-test-models-${Math.random().toString(36).slice(2)}`);
        const modelList = document.createElement('datalist');
        modelList.id = modelInput.getAttribute('list');
        ctx.bindLocalizedAttribute(modelInput, 'placeholder', 'editor:providerTest.modelPlaceholder');
        ctx.bindLocalizedAttribute(modelInput, 'aria-label', 'editor:providerTest.modelLabel');

        const chatButton = document.createElement('button');
        chatButton.type = 'button';
        chatButton.className = 'secondary-button provider-test-chat-button';
        ctx.bindLocalizedText(chatButton, 'editor:providerTest.chat');

        row.appendChild(checkButton);
        row.appendChild(modelInput);
        row.appendChild(modelList);
        row.appendChild(chatButton);
        panel.appendChild(row);

        const resultBox = document.createElement('div');
        resultBox.className = 'provider-test-result';
        resultBox.setAttribute('role', 'status');
        resultBox.setAttribute('aria-live', 'polite');
        panel.appendChild(resultBox);

        function showLines(lines, ok) {
            resultBox.textContent = '';
            resultBox.dataset.state = ok ? 'ok' : 'fail';
            lines.forEach(line => {
                const item = document.createElement('div');
                item.className = `provider-test-line provider-test-line-${line.key}`;
                // Текст ответа провайдера выводим только как текст, не как разметку.
                item.textContent = translate(line.key, line.values);
                resultBox.appendChild(item);
            });
        }

        function showError(message) {
            resultBox.textContent = '';
            resultBox.dataset.state = 'fail';
            const item = document.createElement('div');
            item.className = 'provider-test-line provider-test-line-error';
            item.textContent = window.gatewayI18n.t('editor:providerTest.error', { error: message });
            resultBox.appendChild(item);
        }

        function fillModelList(models) {
            modelList.textContent = '';
            models.forEach(model => {
                const option = document.createElement('option');
                option.value = model;
                modelList.appendChild(option);
            });
        }

        async function run(mode) {
            let draft;
            try {
                draft = ctx.normalizeProviderCardForSave(card);
            } catch (error) {
                showError(error && error.message ? error.message : String(error));
                return;
            }
            const model = modelInput.value.trim();
            if (mode === 'chat' && !model) {
                showError(window.gatewayI18n.t('editor:providerTest.modelRequired'));
                return;
            }
            if (mode === 'chat' && !(await getConfirmDialog().ask())) {
                return;
            }
            checkButton.disabled = true;
            chatButton.disabled = true;
            resultBox.dataset.state = 'loading';
            resultBox.textContent = window.gatewayI18n.t('editor:providerTest.running');
            try {
                const response = await ctx.apiFetch('/v1/admin/provider-test', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(buildProviderTestBody({ provider: draft.name, mode, model, draft })),
                });
                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    showError(typeof payload.detail === 'string' ? payload.detail : `HTTP ${response.status}`);
                    return;
                }
                if (Array.isArray(payload.models)) {
                    fillModelList(ctx.sortProviderModelIds(payload.models));
                }
                showLines(describeProviderTestResult(payload), payload.ok === true);
            } catch (error) {
                showError(error && error.message ? error.message : String(error));
            } finally {
                checkButton.disabled = false;
                chatButton.disabled = false;
            }
        }

        checkButton.addEventListener('click', () => run('models'));
        chatButton.addEventListener('click', () => run('chat'));
        return panel;
    }

    Object.assign(ctx, { buildProviderTestPanel });
}
