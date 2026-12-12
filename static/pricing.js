/* Pricing UI — editor + calculator */
(function () {
    'use strict';

    // State: array of {provider, model, input_rate, output_rate, source,
    // default_cost_per_request, _dirty, _manual}
    let state = [];
    let baseEtag = null;
    let dirty = false;
    let editVersion = 0;
    let loading = true;
    let saving = false;
    let calculationSnapshot = null;
    let calculationVersion = 0;
    let deletedRows = 0;
    let unsubscribeLocale = null;
    let detailIdx = null;
    let conflictMode = 'revision';

    // ---------- DOM references ----------
    const searchInput = document.getElementById('pricingSearch');
    const unpricedFilter = document.getElementById('pricingUnpriced');
    const changedCount = document.getElementById('pricingChanged');
    const tableBody = document.getElementById('pricingTableBody');
    const emptyState = document.getElementById('pricingEmptyState');
    const addRowBtn = document.getElementById('addRowBtn');
    const saveBtn = document.getElementById('saveBtn');
    const calcModelSel = document.getElementById('calcModel');
    const calcPromptInput = document.getElementById('calcPromptTokens');
    const calcCompletionInput = document.getElementById('calcCompletionTokens');
    const calcBtn = document.getElementById('calcBtn');
    const calcResult = document.getElementById('calcResult');
    const calcCostValue = document.getElementById('calcCostValue');
    const calcModelValue = document.getElementById('calcModelValue');
    const calcInputRateValue = document.getElementById('calcInputRateValue');
    const calcOutputRateValue = document.getElementById('calcOutputRateValue');
    const toast = document.getElementById('toast');
    const rawDetail = document.getElementById('pricingRawDetail');
    const conflictState = document.getElementById('pricingConflictState');
    const conflictTitle = document.getElementById('pricingConflictTitle');
    const conflictMessage = document.getElementById('pricingConflictMessage');
    const reloadPricingBtn = document.getElementById('reloadPricingBtn');
    const detailSheet = document.getElementById('pricingDetailSheet');
    const detailBackdrop = document.getElementById('pricingDetailBackdrop');
    const detailClose = document.getElementById('pricingDetailClose');
    const detailProvider = document.getElementById('pricingDetailProvider');
    const detailModel = document.getElementById('pricingDetailModel');
    const detailInputRate = document.getElementById('pricingDetailInputRate');
    const detailOutputRate = document.getElementById('pricingDetailOutputRate');
    const detailOldInput = document.getElementById('pricingDetailOldInput');
    const detailOldOutput = document.getElementById('pricingDetailOldOutput');
    const { apiFetch } = window.gatewayAuth;
    const i18n = window.gatewayI18n;

    // ---------- Theme ----------
    Theme.attachToggle('darkModeToggle');

    // ---------- Toast ----------
    const toastStatus = window.gatewayUi.createStatus(toast, {
        defaultTimeoutMs: 3000,
        rawDetailElement: rawDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });

    function publishStatus(message, isError, publishOptions = {}) {
        if (isError) {
            toastStatus.error(message, publishOptions);
        } else {
            toastStatus.polite(message, publishOptions);
        }
    }

    function showApiError(payload, response) {
        const descriptor = window.gatewayUi.describeApiError(payload, {
            status: response.status,
            requestId: response.headers.get('X-Request-ID'),
        });
        publishStatus(
            {key: descriptor.summaryKey, values: descriptor.summaryValues},
            true,
            {rawDetail: descriptor.rawDetail},
        );
    }

    async function showResponseError(response) {
        const payload = await response.json().catch(() => null);
        showApiError(payload, response);
    }

    function showNetworkError(error) {
        const descriptor = window.gatewayUi.describeApiError(null);
        publishStatus(
            {key: descriptor.summaryKey, values: descriptor.summaryValues},
            true,
            {rawDetail: error.message},
        );
    }

    class PricingContractError extends Error {
        constructor(key) {
            super(key);
            this.key = key;
        }
    }

    function markDirty(item) {
        if (item) {
            item._dirty = !item._original || item._manual ||
                ['provider', 'model', 'input_rate', 'output_rate'].some(key => item[key] !== item._original[key]);
        }
        editVersion += 1;
        updateChangedCount();
    }

    function updateChangedCount() {
        const count = state.filter(item => item._dirty).length + deletedRows;
        dirty = count > 0;
        changedCount.textContent = i18n.t('pricing:editor.changed', {count});
    }

    function showPreviousRate(node, item, field) {
        const previous = item._original?.[field];
        node.hidden = previous == null || item[field] === previous;
        if (!node.hidden) {
            node.dataset.rate = String(previous);
            node.textContent = i18n.t('pricing:editor.previousRate', {rate: node.dataset.rate});
        }
    }

    function invalidateCalculation() {
        calculationVersion += 1;
        calculationSnapshot = null;
        renderCalculationResult();
    }

    function syncEditorDisabled() {
        const disabled = loading || saving || baseEtag === null;
        addRowBtn.disabled = disabled;
        saveBtn.disabled = disabled;
        tableBody.querySelectorAll('input, button').forEach((control) => {
            control.disabled = disabled || control.dataset.forceDisabled === 'true';
        });
        reloadPricingBtn.disabled = loading || saving;
    }

    // A row is editable once it carries (or has been given) a real rate:
    // an operator-configured rate, an OpenRouter-autofilled rate, or a rate
    // the user just chose to set manually (see makeSetManualPriceCell). Rows
    // still reporting one of the other statuses stay text-only until then.
    function isEditableRow(item) {
        return (
            item._manual === true
            || !item.source
            || item.source === 'configured'
            || item.source === 'openrouter_autofill'
        );
    }

    function formatOperationDefaultNote(amount) {
        return i18n.t('pricing:editor.status.operationDefault', {
            amount: i18n.formatCurrency(Number(amount), 'USD', {
                minimumFractionDigits: 2,
                maximumFractionDigits: 6,
            }),
        });
    }

    // Two different 409s land in the same block. A revision conflict means
    // providers.json moved on and a plain reload fixes it; sources out of sync
    // means the running process no longer matches the files on disk, and only
    // a resync clears it — reloading would re-read the same stale snapshot.
    const CONFLICT_COPY = {
        revision: {
            title: 'pricing:conflict.title',
            message: 'pricing:conflict.message',
            action: 'pricing:conflict.reload',
        },
        outOfSync: {
            title: 'pricing:conflict.outOfSyncTitle',
            message: 'pricing:conflict.outOfSyncMessage',
            action: 'pricing:conflict.resync',
        },
    };

    function applyConflictCopy(element, key) {
        element.setAttribute('data-i18n', key);
        element.textContent = i18n.t(key);
    }

    function showConflict(mode) {
        conflictMode = CONFLICT_COPY[mode] ? mode : 'revision';
        const copy = CONFLICT_COPY[conflictMode];
        applyConflictCopy(conflictTitle, copy.title);
        applyConflictCopy(conflictMessage, copy.message);
        applyConflictCopy(reloadPricingBtn, copy.action);
        conflictState.hidden = false;
        conflictState.focus();
    }

    function clearConflict() {
        conflictState.hidden = true;
    }

    function conflictModeFor(payload) {
        const code = payload && payload.detail ? payload.detail.code : null;
        return code === 'config_sources_out_of_sync' ? 'outOfSync' : 'revision';
    }

    async function resyncConfig() {
        try {
            const resp = await apiFetch('/v1/config/resync', { method: 'POST' });
            if (!resp.ok) {
                await showResponseError(resp);
                return false;
            }
            publishStatus({key: 'pricing:status.resynced'});
            return true;
        } catch (err) {
            showNetworkError(err);
            return false;
        }
    }

    async function parsePricingResponse(response) {
        const etag = response.headers.get('ETag');
        if (!etag) {
            throw new PricingContractError('pricing:contract.missingEtag');
        }
        const data = await response.json();
        if (!data || !Array.isArray(data.items)) {
            throw new PricingContractError('pricing:contract.invalidShape');
        }
        return { etag, items: data.items };
    }

    // ---------- Render table ----------
    // Ссылка на карточку провайдера для строки, уже сохранённой в providers.json.
    function appendProviderLink(td, item) {
        if (item._dirty || !String(item.provider || '').trim()) return;
        const anchor = window.gatewayLinks.link(
            i18n.t('pricing:links.provider'),
            window.gatewayLinks.providerUrl(item.provider),
            'pricing-provider-link',
        );
        anchor.setAttribute('data-i18n', 'pricing:links.provider');
        td.appendChild(anchor);
    }

    function appendOperationNotes(container, item) {
        container.replaceChildren();
        item.operations.forEach(op => {
            const line = document.createElement('div');
            if (op.rate_usd === null) {
                line.textContent = i18n.t('pricing:editor.status.videoPrice', {model: op.gateway_model, section: op.section});
                container.appendChild(line);
                return;
            }
            line.textContent = i18n.t('pricing:editor.status.operationPrice', {
                model: op.gateway_model, section: op.section,
                amount: i18n.formatCurrency(Number(op.rate_usd), 'USD', {
                    minimumFractionDigits: 2, maximumFractionDigits: 6,
                }),
                source: i18n.t(op.configured ? 'pricing:editor.status.configuredSource' : 'pricing:editor.status.defaultSource'),
            });
            container.appendChild(line);
        });
        if (item.token_usage && !item._manual && item.default_cost_per_request !== null && item.default_cost_per_request !== undefined) {
            const tokenNote = document.createElement('div');
            tokenNote.textContent = formatOperationDefaultNote(item.default_cost_per_request);
            container.appendChild(tokenNote);
        }
        if (item.source === 'awaiting_openrouter_catalog') {
            const status = document.createElement('div');
            status.textContent = i18n.t('pricing:editor.status.awaitingCatalog');
            container.appendChild(status);
        }
        if (item.operations.some(op => op.editable)) {
            const link = document.createElement('a');
            link.href = '/v1/ui/rules-editor';
            link.textContent = i18n.t('pricing:editor.status.editOperation');
            container.appendChild(link);
        }
    }

    function renderTable() {
        const fragment = document.createDocumentFragment();
        const hasRows = state.length > 0;
        emptyState.classList.toggle('visible', !hasRows);

        updateChangedCount();
        const query = searchInput.value.trim().toLowerCase();
        state.forEach((item, idx) => {
            if (query && !`${item.provider} ${item.model}`.toLowerCase().includes(query)) return;
            if (unpricedFilter.checked && (isEditableRow(item) || item.default_cost_per_request != null || item.operations?.some(op => op.rate_usd != null))) return;
            const tr = document.createElement('tr');
            if (item._dirty) { tr.classList.add('dirty'); }

            if (!isEditableRow(item) || (item.operations?.length && !item.token_usage)) {
                tr.classList.add('pricing-row-readonly');

                const providerTd = document.createElement('td');
                providerTd.textContent = item.provider || '';
                appendProviderLink(providerTd, item);
                tr.appendChild(providerTd);

                const modelTd = document.createElement('td');
                modelTd.textContent = item.model || '';
                tr.appendChild(modelTd);

                const noteTd = document.createElement('td');
                noteTd.colSpan = 2;
                noteTd.className = 'pricing-source-note';
                if (item.operations?.length) {
                    noteTd.dataset.operationIndex = String(idx);
                    appendOperationNotes(noteTd, item);
                } else if (item.source === 'operation_default') {
                    noteTd.setAttribute('data-pricing-default-cost', String(item.default_cost_per_request));
                    noteTd.textContent = formatOperationDefaultNote(item.default_cost_per_request);
                } else if (item.source === 'awaiting_openrouter_catalog') {
                    const status = document.createElement('span');
                    status.setAttribute('data-i18n', 'pricing:editor.status.awaitingCatalog');
                    status.textContent = i18n.t('pricing:editor.status.awaitingCatalog');
                    noteTd.appendChild(status);
                    if (item.default_cost_per_request !== null && item.default_cost_per_request !== undefined) {
                        const note = document.createElement('div');
                        note.dataset.pricingDefaultCost = String(item.default_cost_per_request);
                        note.textContent = formatOperationDefaultNote(item.default_cost_per_request);
                        noteTd.appendChild(note);
                    }
                } else {
                    noteTd.setAttribute('data-i18n', 'pricing:editor.status.upstreamOnly');
                    noteTd.textContent = i18n.t('pricing:editor.status.upstreamOnly');
                }
                tr.appendChild(noteTd);

                const actionTd = document.createElement('td');
                const manualBtn = document.createElement('button');
                manualBtn.type = 'button';
                manualBtn.className = 'secondary-button pricing-set-manual';
                manualBtn.setAttribute('data-i18n', 'pricing:editor.setManualPrice');
                manualBtn.textContent = i18n.t('pricing:editor.setManualPrice');
                if (item.source === 'awaiting_openrouter_catalog') {
                    manualBtn.dataset.forceDisabled = 'true';
                    manualBtn.disabled = true;
                }
                manualBtn.addEventListener('click', () => {
                    unpricedFilter.checked = false;
                    state[idx]._manual = true;
                    state[idx].input_rate = 0;
                    state[idx].output_rate = 0;
                    markDirty(item);
                    renderTable();
                    rebuildCalcSelect();
                });
                if (!item.operations?.length || item.token_usage) { actionTd.appendChild(manualBtn); }
                tr.appendChild(actionTd);

                fragment.appendChild(tr);
                return;
            }

            const makeCell = (field, labelKey, type = 'text') => {
                const td = document.createElement('td');
                const label = document.createElement('span');
                label.className = 'pricing-mobile-label';
                label.setAttribute('data-i18n', labelKey);
                label.textContent = i18n.t(labelKey);
                td.appendChild(label);
                const input = document.createElement('input');
                input.type = type;
                input.setAttribute('data-i18n-aria-label', labelKey);
                input.setAttribute('aria-label', i18n.t(labelKey));
                input.value = item[field] !== undefined ? item[field] : '';
                if (type === 'number') {
                    input.min = '0';
                    input.step = 'any';
                }
                td.appendChild(input);
                const previousRate = type === 'number' ? document.createElement('span') : null;
                if (previousRate) {
                    previousRate.className = 'pricing-old-rate';
                    td.appendChild(previousRate);
                    showPreviousRate(previousRate, item, field);
                }
                input.addEventListener('input', () => {
                    item[field] = type === 'number' ? input.valueAsNumber : input.value;
                    markDirty(item);
                    tr.classList.toggle('dirty', item._dirty);
                    if (previousRate) showPreviousRate(previousRate, item, field);
                });
                return td;
            };

            const providerCell = makeCell('provider', 'pricing:editor.table.provider');
            appendProviderLink(providerCell, item);
            tr.appendChild(providerCell);
            const modelTd = makeCell('model', 'pricing:editor.table.model');
            if (item.operations?.length) {
                const notes = document.createElement('div');
                notes.dataset.operationIndex = String(idx);
                appendOperationNotes(notes, item);
                modelTd.appendChild(notes);
            }
            if (item.source === 'openrouter_autofill') {
                const badge = document.createElement('span');
                badge.className = 'pricing-badge';
                badge.setAttribute('data-i18n', 'pricing:editor.autofillBadge');
                badge.textContent = i18n.t('pricing:editor.autofillBadge');
                modelTd.appendChild(badge);
            }
            tr.appendChild(modelTd);
            tr.appendChild(makeCell(
                'input_rate',
                'pricing:editor.table.inputRate',
                'number',
            ));
            tr.appendChild(makeCell(
                'output_rate',
                'pricing:editor.table.outputRate',
                'number',
            ));

            const tdDel = document.createElement('td');
            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'btn-delete';
            delBtn.setAttribute('data-i18n', 'pricing:editor.table.delete');
            delBtn.textContent = i18n.t('pricing:editor.table.delete');
            delBtn.addEventListener('click', () => {
                if (item._original) deletedRows += 1;
                state.splice(idx, 1);
                markDirty();
                renderTable();
                rebuildCalcSelect();
            });
            tdDel.appendChild(delBtn);

            const expandBtn = document.createElement('button');
            expandBtn.type = 'button';
            expandBtn.className = 'btn-expand';
            expandBtn.setAttribute('data-i18n-aria-label', 'pricing:detail.open');
            expandBtn.setAttribute('aria-label', i18n.t('pricing:detail.open'));
            expandBtn.addEventListener('click', () => openDetailSheet(idx));
            tdDel.appendChild(expandBtn);

            tr.appendChild(tdDel);

            fragment.appendChild(tr);
        });
        tableBody.replaceChildren(fragment);
        syncEditorDisabled();
    }

    // ---------- Rebuild calculator model select ----------
    function rebuildCalcSelect() {
        const prev = calcModelSel.value;
        calcModelSel.replaceChildren();
        const placeholder = document.createElement('option');
        placeholder.value = '';
        placeholder.setAttribute('data-i18n', 'pricing:calculator.selectModel');
        placeholder.textContent = i18n.t('pricing:calculator.selectModel');
        calcModelSel.appendChild(placeholder);
        state.filter(item => isEditableRow(item) && (!item.operations?.length || item.token_usage)).forEach((item) => {
            const opt = document.createElement('option');
            const key = `${item.provider}::${item.model}`;
            opt.value = key;
            opt.textContent = `${item.provider} / ${item.model}`;
            calcModelSel.appendChild(opt);
        });
        if (prev) { calcModelSel.value = prev; }
        if (prev !== calcModelSel.value) invalidateCalculation();
    }

    // ---------- Load pricing ----------
    async function loadPricing() {
        invalidateCalculation();
        const requestEditVersion = editVersion;
        loading = true;
        syncEditorDisabled();
        try {
            const resp = await apiFetch('/v1/admin/pricing');
            if (!resp.ok) {
                await showResponseError(resp);
                return;
            }
            const loaded = await parsePricingResponse(resp);
            if (editVersion !== requestEditVersion) {
                return;
            }
            invalidateCalculation();
            state = loaded.items.map(item => Object.assign({}, item, { _dirty: false, _original: {...item} }));
            deletedRows = 0;
            baseEtag = loaded.etag;
            dirty = false;
            editVersion += 1;
            clearConflict();
            renderTable();
            rebuildCalcSelect();
        } catch (err) {
            if (err instanceof PricingContractError) {
                publishStatus({key: err.key}, true);
            } else {
                showNetworkError(err);
            }
        } finally {
            loading = false;
            syncEditorDisabled();
        }
    }

    // ---------- Save pricing ----------
    saveBtn.addEventListener('click', async () => {
        if (!baseEtag) {
            publishStatus({key: 'pricing:status.mustLoad'}, true);
            return;
        }

        // Validate (rows the gateway reports as used-but-unpriced are read-only
        // until the operator explicitly opts in via "Set manual price", so they
        // never block Save and are never sent below).
        for (let i = 0; i < state.length; i++) {
            const item = state[i];
            if (!isEditableRow(item)) { continue; }
            if (!item.provider || !String(item.provider).trim()) {
                publishStatus({
                    key: 'pricing:validation.providerRequired',
                    values: {row: i + 1},
                }, true);
                return;
            }
            if (!item.model || !String(item.model).trim()) {
                publishStatus({
                    key: 'pricing:validation.modelRequired',
                    values: {row: i + 1},
                }, true);
                return;
            }
            if (!Number.isFinite(Number(item.input_rate)) || Number(item.input_rate) < 0) {
                publishStatus({
                    key: 'pricing:validation.inputRateInvalid',
                    values: {row: i + 1},
                }, true);
                return;
            }
            if (!Number.isFinite(Number(item.output_rate)) || Number(item.output_rate) < 0) {
                publishStatus({
                    key: 'pricing:validation.outputRateInvalid',
                    values: {row: i + 1},
                }, true);
                return;
            }
        }

        const payload = {
            items: state.filter(isEditableRow).map(item => ({
                provider: String(item.provider).trim(),
                model: String(item.model).trim(),
                input_rate: Number(item.input_rate),
                output_rate: Number(item.output_rate),
            })),
        };

        try {
            invalidateCalculation();
            saving = true;
            syncEditorDisabled();
            const submittedVersion = editVersion;
            const resp = await apiFetch('/v1/admin/pricing', {
                method: 'PUT',
                headers: {
                    'Content-Type': 'application/json',
                    'If-Match': baseEtag,
                },
                body: JSON.stringify(payload),
            });
            if (resp.status === 409) {
                const payload = await resp.json().catch(() => null);
                if (payload?.detail?.code === 'config_generation_busy') {
                    publishStatus({key: 'pricing:status.busy'}, true);
                } else {
                    showConflict(conflictModeFor(payload));
                }
                return;
            }
            if (!resp.ok) {
                await showResponseError(resp);
                return;
            }
            const saved = await parsePricingResponse(resp);
            invalidateCalculation();
            baseEtag = saved.etag;
            clearConflict();
            if (editVersion === submittedVersion) {
                state = saved.items.map(item => Object.assign({}, item, { _dirty: false, _original: {...item} }));
                deletedRows = 0;
                dirty = false;
                editVersion += 1;
                renderTable();
                rebuildCalcSelect();
            }
            publishStatus({key: 'pricing:status.saved'});
        } catch (err) {
            if (err instanceof PricingContractError) {
                publishStatus({key: err.key}, true);
            } else {
                showNetworkError(err);
            }
        } finally {
            saving = false;
            syncEditorDisabled();
        }
    });

    // ---------- Add row ----------
    addRowBtn.addEventListener('click', () => {
        searchInput.value = '';
        unpricedFilter.checked = false;
        state.push({ provider: '', model: '', input_rate: 0, output_rate: 0, _dirty: true });
        markDirty();
        renderTable();
        rebuildCalcSelect();
        // Focus on first input of new row
        const rows = tableBody.querySelectorAll('tr');
        if (rows.length > 0) {
            const lastRow = rows[rows.length - 1];
            const firstInput = lastRow.querySelector('input');
            if (firstInput) { firstInput.focus(); }
        }
    });

    reloadPricingBtn.addEventListener('click', async () => {
        if (conflictMode === 'outOfSync' && !(await resyncConfig())) {
            return;
        }
        await loadPricing();
    });

    window.addEventListener('beforeunload', (event) => {
        if (!dirty) { return; }
        event.preventDefault();
        event.returnValue = '';
    });

    window.addEventListener('pagehide', () => {
        if (unsubscribeLocale) {
            unsubscribeLocale();
            unsubscribeLocale = null;
        }
    });

    // ---------- Calculator ----------
    function formatRate(rate) {
        return i18n.t('pricing:calculator.result.ratePerMillion', {
            amount: i18n.formatNumber(Number(rate), {
                minimumFractionDigits: 0,
                maximumFractionDigits: 6,
            }),
        });
    }

    function renderCalculationResult() {
        if (calculationSnapshot === null) {
            calcResult.hidden = true;
            return;
        }
        calcCostValue.textContent = i18n.formatCurrency(
            Number(calculationSnapshot.costUsd),
            'USD',
            {minimumFractionDigits: 6, maximumFractionDigits: 6},
        );
        calcModelValue.textContent = (
            `${calculationSnapshot.provider} / ${calculationSnapshot.model}`
        );
        calcInputRateValue.textContent = formatRate(calculationSnapshot.inputRate);
        calcOutputRateValue.textContent = formatRate(calculationSnapshot.outputRate);
        calcResult.hidden = false;
    }

    function renderLocalizedState() {
        const windowX = window.scrollX;
        const windowY = window.scrollY;
        toastStatus.rerender();
        updateChangedCount();
        document.querySelectorAll('.pricing-old-rate[data-rate]').forEach(node => {
            node.textContent = i18n.t('pricing:editor.previousRate', {rate: node.dataset.rate});
        });
        renderCalculationResult();
        tableBody.querySelectorAll('[data-operation-index]').forEach((node) => {
            appendOperationNotes(node, state[Number(node.dataset.operationIndex)]);
        });
        tableBody.querySelectorAll('[data-pricing-default-cost]').forEach((node) => {
            node.textContent = formatOperationDefaultNote(node.dataset.pricingDefaultCost);
        });
        window.requestAnimationFrame(() => window.scrollTo(windowX, windowY));
    }

    [calcModelSel, calcPromptInput, calcCompletionInput].forEach(input => input.addEventListener('input', invalidateCalculation));
    searchInput.addEventListener('input', renderTable);
    unpricedFilter.addEventListener('change', renderTable);

    calcBtn.addEventListener('click', async () => {
        invalidateCalculation();
        const requestVersion = calculationVersion;
        const key = calcModelSel.value;
        if (!key) {
            publishStatus({key: 'pricing:status.selectModel'}, true);
            return;
        }
        const [provider, model] = key.split('::');
        const promptTokens = calcPromptInput.valueAsNumber;
        const completionTokens = calcCompletionInput.valueAsNumber;
        if (![promptTokens, completionTokens].every(value => Number.isSafeInteger(value) && value >= 0)) {
            calculationSnapshot = null;
            renderCalculationResult();
            publishStatus({key: 'pricing:validation.tokensInvalid'}, true);
            return;
        }

        try {
            calcBtn.disabled = true;
            const resp = await apiFetch('/v1/admin/pricing/calculate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    provider,
                    model,
                    prompt_tokens: promptTokens,
                    completion_tokens: completionTokens,
                }),
            });
            if (requestVersion !== calculationVersion) return;
            if (!resp.ok) {
                await showResponseError(resp);
                calculationSnapshot = null;
                renderCalculationResult();
                return;
            }
            const data = await resp.json();
            if (requestVersion !== calculationVersion) return;
            calculationSnapshot = {
                provider,
                model,
                costUsd: data.cost_usd,
                inputRate: data.input_rate,
                outputRate: data.output_rate,
            };
            renderCalculationResult();
        } catch (err) {
            if (requestVersion !== calculationVersion) return;
            showNetworkError(err);
            calculationSnapshot = null;
            renderCalculationResult();
        } finally {
            calcBtn.disabled = false;
        }
    });

    // ---------- Row detail sheet (mobile) ----------
    function syncDetailFields() {
        if (detailIdx === null) { return; }
        const item = state[detailIdx];
        detailProvider.textContent = item.provider || '—';
        detailModel.textContent = item.model || '—';
        detailInputRate.value = item.input_rate !== undefined ? item.input_rate : '';
        detailOutputRate.value = item.output_rate !== undefined ? item.output_rate : '';
        updateDetailOldRates(item);
    }

    function updateDetailOldRates(item) {
        showPreviousRate(detailOldInput, item, 'input_rate');
        showPreviousRate(detailOldOutput, item, 'output_rate');
    }

    function openDetailSheet(idx) {
        detailIdx = idx;
        syncDetailFields();
        detailSheet.hidden = false;
        detailClose.focus();
    }

    function closeDetailSheet() {
        detailSheet.hidden = true;
        detailIdx = null;
    }

    function applyDetailRate(field, input) {
        const item = state[detailIdx];
        item[field] = input.valueAsNumber;
        markDirty(item);
        updateDetailOldRates(item);
        renderTable();
    }

    detailInputRate.addEventListener('input', () => applyDetailRate('input_rate', detailInputRate));
    detailOutputRate.addEventListener('input', () => applyDetailRate('output_rate', detailOutputRate));
    detailClose.addEventListener('click', closeDetailSheet);
    detailBackdrop.addEventListener('click', closeDetailSheet);
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && !detailSheet.hidden) { closeDetailSheet(); }
    });

    // ---------- Init ----------
    async function init() {
        await i18n.ready;
        i18n.bind(document);
        unsubscribeLocale = i18n.subscribe(renderLocalizedState);
        await loadPricing();
    }

    syncEditorDisabled();
    init().catch(() => undefined);
})();
