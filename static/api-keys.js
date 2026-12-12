(function () {
    const apiFetch = window.gatewayAuth.apiFetch;
    const i18n = window.gatewayI18n;

    const keysArea = document.getElementById("keysArea");
    const messageArea = document.getElementById("messageArea");
    const messageDetail = document.getElementById("messageDetail");

    const modalOverlay = document.getElementById("keyModal");
    const modalTitle = document.getElementById("modalTitle");
    const modalError = document.getElementById("modalError");
    const modalErrorDetail = document.getElementById("modalErrorDetail");
    const fieldName = document.getElementById("fieldName");
    const fieldNameError = document.getElementById("fieldNameError");
    const fieldBudget = document.getElementById("fieldBudget");
    const fieldBudgetError = document.getElementById("fieldBudgetError");
    const fieldBudgetPeriod = document.getElementById("fieldBudgetPeriod");
    const fieldRpm = document.getElementById("fieldRpm");
    const fieldRpmError = document.getElementById("fieldRpmError");
    const fieldTpm = document.getElementById("fieldTpm");
    const fieldTpmError = document.getElementById("fieldTpmError");
    const fieldMetadata = document.getElementById("fieldMetadata");
    const fieldMetadataError = document.getElementById("fieldMetadataError");
    const fieldDisabled = document.getElementById("fieldDisabled");
    const fieldResetSpent = document.getElementById("fieldResetSpent");
    const editOnlyFields = document.getElementById("editOnlyFields");
    const allowedModelsList = document.getElementById("allowedModelsList");
    const allowedModelsModeAll = document.getElementById("allowedModelsModeAll");
    const allowedModelsModeSubset = document.getElementById("allowedModelsModeSubset");
    const fieldAllowedModelsError = document.getElementById("fieldAllowedModelsError");
    const newKeyNotice = document.getElementById("newKeyNotice");
    const newKeyValue = document.getElementById("newKeyValue");

    const createKeyBtn = document.getElementById("createKeyBtn");
    const refreshKeysBtn = document.getElementById("refreshKeysBtn");
    const saveKeyBtn = document.getElementById("saveKeyBtn");
    const cancelKeyBtn = document.getElementById("cancelKeyBtn");
    const keysSearchInput = document.getElementById("keysSearchInput");
    const sortButtons = Array.from(document.querySelectorAll(".keys-sort-btn"));
    const sortSelect = document.getElementById("keysSortSelect");
    const keyFields = document.getElementById("keyFields");

    let editingKeyId = null;
    let availableModels = [];
    let modelCatalogState = "idle";
    let modelCatalogPromise = null;
    let selectedAllowedModels = new Set();
    let allowedModelsMode = "all";
    let currentRecordEtag = null;
    let originalRecord = null;
    let modalGeneration = 0;
    let searchQuery = "";
    let searchDebounceTimer = null;
    let sortField = "name";
    let sortDirection = "asc";
    let modalFocusOrigin = {kind: "create", keyId: null};
    let modalTitleName = null;
    let unsubscribeLocale = null;
    let destroyed = false;

    const messageStatus = window.gatewayUi.createStatus(messageArea, {
        defaultTimeoutMs: 5000,
        rawDetailElement: messageDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });
    // Form errors (field validation, save failures) render inside the dialog
    // instead of messageStatus: the page container is inert while the modal
    // is open, so a global message would be invisible to the user.
    const modalErrorStatus = window.gatewayUi.createStatus(modalError, {
        defaultTimeoutMs: 5000,
        rawDetailElement: modalErrorDetail,
        renderMessage: (message) => i18n.t(message.key, message.values || {}),
    });
    const modalErrorTarget = {status: modalErrorStatus, detail: modalErrorDetail};
    const FIELD_ERROR_TARGETS = {
        name: {input: fieldName, error: fieldNameError},
        budget: {input: fieldBudget, error: fieldBudgetError},
        rpm: {input: fieldRpm, error: fieldRpmError},
        tpm: {input: fieldTpm, error: fieldTpmError},
        metadata: {input: fieldMetadata, error: fieldMetadataError},
        allowedModels: {input: allowedModelsModeSubset, error: fieldAllowedModelsError},
    };
    let activeFieldError = null;
    const dialogController = window.gatewayUi.createDialog({
        overlay: modalOverlay,
        dialog: modalOverlay.querySelector(".modal"),
        inertRoots: Array.from(document.querySelectorAll(".top-nav, .container")),
        labelledBy: "modalTitle",
        initialFocus: () => fieldName,
        openClass: "visible",
        onClose: () => { modalGeneration++; },
        restoreFocus: () => {
            if (modalFocusOrigin.kind === "edit" && modalFocusOrigin.keyId !== null) {
                return keysArea.querySelector(
                    `tr[data-key-id="${modalFocusOrigin.keyId}"] button[data-action="edit"]`
                );
            }
            return createKeyBtn;
        },
        restoreFocusFallback: () => createKeyBtn,
    });

    function translate(key, values = {}) {
        return i18n.t(`api_keys:${key}`, values);
    }

    function publishStatus(message, isError = false, options = {}, target = {status: messageStatus, detail: messageDetail}) {
        target.detail.hidden = !Object.hasOwn(options, "rawDetail") || options.rawDetail === null;
        if (isError) {
            target.status.error(message, options);
        } else {
            target.status.polite(message, options);
        }
    }

    function showApiError(payload, response, target) {
        const descriptor = window.gatewayUi.describeApiError(payload, {
            status: response.status,
            requestId: response.headers.get("X-Request-ID"),
        });
        publishStatus(
            {key: descriptor.summaryKey, values: descriptor.summaryValues},
            true,
            {rawDetail: descriptor.rawDetail},
            target,
        );
    }

    async function showResponseError(response, target, generation = null) {
        const payload = await response.json().catch(() => null);
        if (generation !== null && generation !== modalGeneration) return;
        showApiError(payload, response, target);
    }

    // 412 (If-Match mismatch) means another tab/admin saved this key first.
    // Show a distinct, actionable message instead of the generic HTTP-status
    // error, and leave the form untouched: the draft must not be lost.
    async function showConflictError(response, draft, keyId, generation) {
        publishStatus({key: "api_keys:conflict.body"}, true, {timeoutMs: 0}, modalErrorTarget);
        const payload = await response.json();
        const record = payload.current;
        if (!record) return;
        if (generation !== modalGeneration || editingKeyId !== keyId) return;
        const fields = ["name", "budget_usd", "budget_period", "rpm", "tpm", "allowed_models", "disabled"];
        const lines = [];
        for (const field of fields) {
            const entered = Object.hasOwn(draft, field) ? draft[field] : originalRecord[field] ?? null;
            const current = record[field] ?? null;
            if (JSON.stringify(entered) !== JSON.stringify(current)) {
                lines.push(`${field}: ${JSON.stringify(entered)} → ${JSON.stringify(current)}`);
            }
        }
        if (Object.hasOwn(draft, "metadata") || JSON.stringify(originalRecord.metadata) !== JSON.stringify(record.metadata)) {
            lines.push(i18n.t("api_keys:conflict.metadata"));
        }
        if (draft.reset_spent) lines.push(i18n.t("api_keys:conflict.resetSpent"));
        if (!lines.length) return;
        modalErrorDetail.textContent = `${i18n.t("api_keys:conflict.comparison")}\n${lines.join("\n")}`;
        modalErrorDetail.hidden = false;
        modalErrorDetail.style.whiteSpace = "pre-wrap";
    }

    function showNetworkError(error, target) {
        const descriptor = window.gatewayUi.describeApiError(null);
        publishStatus(
            {key: descriptor.summaryKey, values: descriptor.summaryValues},
            true,
            {rawDetail: error.message},
            target,
        );
    }

    function formatFieldErrorText(error) {
        const message = i18n.t(error.key);
        return error.rawDetail === null || error.rawDetail === undefined
            ? message
            : `${message} (${error.rawDetail})`;
    }

    function showFieldError(error) {
        clearFieldError();
        const target = FIELD_ERROR_TARGETS[error.field];
        activeFieldError = error;
        target.error.textContent = formatFieldErrorText(error);
        target.error.hidden = false;
        target.input.setAttribute("aria-invalid", "true");
        target.input.setAttribute("aria-describedby", target.error.id);
        target.input.focus();
    }

    function clearFieldError() {
        if (activeFieldError === null) return;
        const target = FIELD_ERROR_TARGETS[activeFieldError.field];
        target.input.removeAttribute("aria-invalid");
        target.input.removeAttribute("aria-describedby");
        target.error.textContent = "";
        target.error.hidden = true;
        activeFieldError = null;
    }

    function rerenderFieldError() {
        if (activeFieldError === null) return;
        FIELD_ERROR_TARGETS[activeFieldError.field].error.textContent = formatFieldErrorText(activeFieldError);
    }

    class ApiKeysValidationError extends Error {
        constructor(key, field, rawDetail = null) {
            super(key);
            this.key = key;
            this.field = field;
            this.rawDetail = rawDetail;
        }
    }

    function formatCurrency(value) {
        if (value === null || value === undefined) return translate("table.values.notAvailable");
        const number = Number(value);
        if (!Number.isFinite(number)) return translate("table.values.notAvailable");
        return i18n.formatCurrency(number, "USD", {
            minimumFractionDigits: 4,
            maximumFractionDigits: 4,
        });
    }

    function formatInteger(value) {
        if (value === null || value === undefined) return translate("table.values.notAvailable");
        const number = Number(value);
        if (!Number.isFinite(number)) return translate("table.values.notAvailable");
        return i18n.formatNumber(number, {maximumFractionDigits: 0});
    }

    function formatDate(value) {
        if (!value) return translate("table.values.notAvailable");
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) return translate("table.values.notAvailable");
        return i18n.formatDate(date, {dateStyle: "medium", timeStyle: "medium"});
    }

    function maskSecret(value) {
        const text = String(value || "");
        if (!text) return "—";
        if (text.length <= 8) return "••••";
        return `${text.slice(0, 4)}…${text.slice(-4)}`;
    }

    function resetPeriodLabel(value) {
        const keys = {
            none: "table.values.resetNone",
            daily: "table.values.resetDaily",
            monthly: "table.values.resetMonthly",
        };
        return translate(keys[value || "none"] || "table.values.resetUnknown");
    }

    function localizedRowValues(record) {
        const budget = record.budget_usd === null || record.budget_usd === undefined
            ? translate("table.values.notAvailable")
            : Number(record.budget_usd) < 0
                ? translate("table.values.unlimited")
                : formatCurrency(record.budget_usd);
        const allowedModels = record.allowed_models || [];
        return {
            status: translate(record.disabled ? "table.status.disabled" : "table.status.active"),
            spentBudget: `${formatCurrency(record.spent_usd)} / ${budget}`,
            reset: resetPeriodLabel(record.budget_period),
            rates: `${formatInteger(record.rpm)} / ${formatInteger(record.tpm)}`,
            allowed: allowedModels.length
                ? allowedModels.join(", ")
                : translate("table.values.allModels"),
            lastUsed: formatDate(record.last_used_at),
        };
    }

    const keyColumns = ["name", "key", "status", "spentBudget", "reset", "rateLimits", "allowedModels", "lastUsed"];

    function updateRowLocale(row, record) {
        const values = localizedRowValues(record);
        row.querySelector('[data-key-field="id"]').textContent = i18n.t("api_keys:table.values.keyId", {
            id: i18n.formatNumber(record.id),
        });
        const keyCode = row.querySelector('[data-key-field="key"]');
        keyCode.title = i18n.t("api_keys:table.fullKeyTitle");
        for (const [field, value] of Object.entries(values)) {
            row.querySelector(`[data-key-field="${field}"]`).textContent = value;
        }
        keyColumns.forEach((column, index) => {
            row.cells[index].dataset.label = i18n.t(`api_keys:table.columns.${column}`);
        });
        row.querySelector('[data-action="edit"]').textContent = i18n.t("api_keys:table.actions.edit");
        row.querySelector('[data-action="delete"]').textContent = i18n.t("api_keys:table.actions.delete");
    }

    function updateKeysTableLocale() {
        const emptyState = keysArea.querySelector(".api-keys-empty");
        if (emptyState) emptyState.textContent = i18n.t("api_keys:table.empty");

        keysArea.querySelectorAll("[data-key-column]").forEach((heading) => {
            heading.textContent = i18n.t(`api_keys:table.columns.${heading.dataset.keyColumn}`);
        });
        keysArea.querySelectorAll("tr[data-key-id]").forEach((row) => {
            const keyId = Number(row.dataset.keyId);
            const record = currentKeys.find((item) => item.id === keyId);
            if (record) updateRowLocale(row, record);
        });
    }

    function renderKeysTable(keys) {
        if (!keys.length) {
            const emptyState = document.createElement("p");
            emptyState.className = "api-keys-empty";
            emptyState.textContent = i18n.t("api_keys:table.empty");
            keysArea.replaceChildren(emptyState);
            return;
        }

        const tableWrap = document.createElement("div");
        tableWrap.className = "keys-table-wrap";
        const table = document.createElement("table");
        table.className = "keys-table";
        const head = document.createElement("thead");
        const headingRow = document.createElement("tr");
        for (const column of keyColumns) {
            const heading = document.createElement("th");
            heading.dataset.keyColumn = column;
            heading.textContent = i18n.t(`api_keys:table.columns.${column}`);
            headingRow.appendChild(heading);
        }
        headingRow.appendChild(document.createElement("th"));
        head.appendChild(headingRow);

        const body = document.createElement("tbody");
        for (const record of keys) {
            const row = document.createElement("tr");
            row.dataset.keyId = String(record.id);

            const nameCell = document.createElement("td");
            const name = document.createElement("strong");
            name.setAttribute("lang", "und");
            name.setAttribute("dir", "auto");
            name.textContent = record.name;
            const id = document.createElement("small");
            id.dataset.keyField = "id";
            nameCell.append(name, document.createElement("br"), id);
            const rowLinks = document.createElement("div");
            rowLinks.className = "key-links";
            const activityLink = window.gatewayLinks.link(
                i18n.t("api_keys:links.activity"),
                window.gatewayLinks.activityUrl({key_id: record.id}),
            );
            activityLink.setAttribute("data-i18n", "api_keys:links.activity");
            const quotaLink = window.gatewayLinks.link(i18n.t("api_keys:links.quota"), "/v1/ui/quota");
            quotaLink.setAttribute("data-i18n", "api_keys:links.quota");
            rowLinks.append(activityLink, quotaLink);
            nameCell.appendChild(rowLinks);
            row.appendChild(nameCell);

            const keyCell = document.createElement("td");
            const keyCode = document.createElement("code");
            keyCode.className = "masked-secret";
            keyCode.dataset.keyField = "key";
            keyCode.setAttribute("lang", "und");
            keyCode.setAttribute("dir", "auto");
            keyCode.textContent = maskSecret(record.api_key);
            keyCell.appendChild(keyCode);
            row.appendChild(keyCell);

            const statusCell = document.createElement("td");
            const status = document.createElement("span");
            status.className = record.disabled ? "badge-disabled" : "badge-active";
            status.dataset.keyField = "status";
            statusCell.appendChild(status);
            row.appendChild(statusCell);

            for (const [field, className] of [
                ["spentBudget", ""],
                ["reset", "muted-inline"],
                ["rates", ""],
                ["allowed", ""],
                ["lastUsed", ""],
            ]) {
                const cell = document.createElement("td");
                cell.dataset.keyField = field;
                cell.className = className;
                if (field === "allowed" && (record.allowed_models || []).length) {
                    cell.setAttribute("lang", "und");
                    cell.setAttribute("dir", "auto");
                }
                row.appendChild(cell);
            }

            const actions = document.createElement("td");
            actions.className = "key-actions";
            for (const action of ["edit", "delete"]) {
                const button = document.createElement("button");
                button.dataset.action = action;
                actions.appendChild(button);
            }
            row.appendChild(actions);
            updateRowLocale(row, record);
            body.appendChild(row);
        }
        table.append(head, body);
        tableWrap.appendChild(table);
        keysArea.replaceChildren(tableWrap);
    }

    let currentKeys = [];

    function matchesSearch(record, query) {
        if (!query) return true;
        if ((record.name || "").toLowerCase().includes(query)) return true;
        return String(record.id).includes(query);
    }

    function compareKeys(a, b, field, direction) {
        const sortKey = {name: "name", created: "created_at", lastUsed: "last_used_at"}[field];
        const av = a[sortKey] || "";
        const bv = b[sortKey] || "";
        const cmp = field === "name"
            ? av.localeCompare(bv, undefined, {sensitivity: "base"})
            : (av < bv ? -1 : av > bv ? 1 : 0);
        return direction === "asc" ? cmp : -cmp;
    }

    function getDisplayedKeys() {
        const query = searchQuery.trim().toLowerCase();
        const filtered = query ? currentKeys.filter((record) => matchesSearch(record, query)) : currentKeys.slice();
        filtered.sort((a, b) => compareKeys(a, b, sortField, sortDirection));
        return filtered;
    }

    function updateSortButtonsUI() {
        sortSelect.value = `${sortField}:${sortDirection}`;
        for (const button of sortButtons) {
            const isActive = button.dataset.sortField === sortField;
            button.classList.toggle("active", isActive);
            if (isActive) {
                button.setAttribute("data-sort-direction", sortDirection);
                button.setAttribute("aria-pressed", "true");
            } else {
                button.removeAttribute("data-sort-direction");
                button.setAttribute("aria-pressed", "false");
            }
        }
    }

    function applyFiltersAndRender() {
        renderKeysTable(getDisplayedKeys());
    }

    async function loadKeys() {
        try {
            const response = await apiFetch("/v1/admin/api-keys");
            if (!response.ok) {
                await showResponseError(response);
                return;
            }
            const data = await response.json();
            currentKeys = data.keys || [];
            applyFiltersAndRender();
        } catch (error) {
            console.error(error);
            showNetworkError(error);
        }
    }

    function catalogModelsForSelection() {
        return Array.from(new Set([...availableModels, ...selectedAllowedModels])).sort();
    }

    function createModelCatalogCopy(key) {
        const copy = document.createElement("span");
        copy.className = "hint model-catalog-copy";
        copy.setAttribute("role", "status");
        copy.setAttribute("aria-live", "polite");
        copy.setAttribute("aria-atomic", "true");
        copy.textContent = i18n.t(`api_keys:${key}`);
        return copy;
    }

    function renderModelCatalog() {
        allowedModelsList.dataset.modelCatalogState = modelCatalogState;
        if (destroyed || dialogController.state !== "open" || i18n.currentLocale === null) {
            return;
        }

        if (modelCatalogState === "loading") {
            allowedModelsList.replaceChildren(createModelCatalogCopy("modelCatalogLoading"));
            return;
        }
        if (modelCatalogState === "error") {
            const retryButton = document.createElement("button");
            retryButton.id = "retryModelsBtn";
            retryButton.type = "button";
            retryButton.textContent = i18n.t("api_keys:modelCatalogRetry");
            retryButton.addEventListener("click", () => {
                void loadAvailableModels({retry: true});
            });
            allowedModelsList.replaceChildren(
                createModelCatalogCopy("modelCatalogError"),
                retryButton,
            );
            return;
        }
        if (modelCatalogState !== "ready") return;

        const models = catalogModelsForSelection();
        if (!models.length) {
            allowedModelsList.replaceChildren(createModelCatalogCopy("modelCatalogEmpty"));
            return;
        }
        const fields = models.map((model) => {
            const label = document.createElement("label");
            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.value = model;
            checkbox.checked = selectedAllowedModels.has(model);
            label.append(checkbox, document.createTextNode(` ${model}`));
            return label;
        });
        allowedModelsList.replaceChildren(...fields);
    }

    function rerenderModelCatalogCopy() {
        if (destroyed || dialogController.state !== "open" || i18n.currentLocale === null) {
            return;
        }
        const copy = allowedModelsList.querySelector(".model-catalog-copy");
        if (copy) {
            const key = modelCatalogState === "loading"
                ? "modelCatalogLoading"
                : modelCatalogState === "error"
                    ? "modelCatalogError"
                    : "modelCatalogEmpty";
            copy.textContent = i18n.t(`api_keys:${key}`);
        }
        const retryButton = allowedModelsList.querySelector("#retryModelsBtn");
        if (retryButton) retryButton.textContent = i18n.t("api_keys:modelCatalogRetry");
    }

    function captureLocaleViewState() {
        const activeElement = document.activeElement;
        const hasSelection = typeof activeElement?.selectionStart === "number";
        return {
            activeElement,
            selectionStart: hasSelection ? activeElement.selectionStart : null,
            selectionEnd: hasSelection ? activeElement.selectionEnd : null,
            windowX: window.scrollX,
            windowY: window.scrollY,
            tableWrap: keysArea.querySelector(".keys-table-wrap"),
            tableLeft: keysArea.querySelector(".keys-table-wrap")?.scrollLeft || 0,
            tableTop: keysArea.querySelector(".keys-table-wrap")?.scrollTop || 0,
            modalTop: modalOverlay.querySelector(".modal").scrollTop,
            catalogTop: allowedModelsList.scrollTop,
        };
    }

    function restoreLocaleViewState(state) {
        if (state.activeElement?.isConnected) {
            state.activeElement.focus({preventScroll: true});
            if (state.selectionStart !== null && state.activeElement.setSelectionRange) {
                state.activeElement.setSelectionRange(state.selectionStart, state.selectionEnd);
            }
        }
        if (state.tableWrap?.isConnected) {
            state.tableWrap.scrollLeft = state.tableLeft;
            state.tableWrap.scrollTop = state.tableTop;
        }
        modalOverlay.querySelector(".modal").scrollTop = state.modalTop;
        allowedModelsList.scrollTop = state.catalogTop;
        window.scrollTo(state.windowX, state.windowY);
    }

    function rerenderLocale() {
        if (destroyed || i18n.currentLocale === null) return;
        const viewState = captureLocaleViewState();
        updateKeysTableLocale();
        modalTitle.textContent = modalTitleName === null
            ? i18n.t("api_keys:modal.createTitle")
            : i18n.t("api_keys:modal.editTitle", {name: modalTitleName});
        rerenderModelCatalogCopy();
        messageStatus.rerender();
        modalErrorStatus.rerender();
        rerenderFieldError();
        restoreLocaleViewState(viewState);
    }

    function loadAvailableModels({retry = false} = {}) {
        if (destroyed) return Promise.resolve();
        if (modelCatalogState === "loading" && modelCatalogPromise !== null) {
            return modelCatalogPromise;
        }
        if (modelCatalogState === "ready" || (modelCatalogState === "error" && !retry)) {
            return Promise.resolve();
        }

        modelCatalogState = "loading";
        renderModelCatalog();
        const request = (async () => {
            try {
                const response = await apiFetch("/v1/models");
                if (!response.ok) throw new Error(`HTTP ${response.status}`);
                const data = await response.json();
                const list = (data && (data.data || data.models)) || [];
                const models = list
                    .map((item) => item.id || item.name || item)
                    .filter((model) => typeof model === "string" && model);
                if (destroyed) return;
                availableModels = Array.from(new Set(models)).sort();
                modelCatalogState = "ready";
                renderModelCatalog();
            } catch (_error) {
                if (destroyed) return;
                modelCatalogState = "error";
                renderModelCatalog();
            } finally {
                if (modelCatalogPromise === request) modelCatalogPromise = null;
            }
        })();
        modelCatalogPromise = request;
        return request;
    }

    function readAllowedModels() {
        return Array.from(selectedAllowedModels).sort();
    }

    // Explicit two-mode UX (P1-7): an empty allowed_models list used to mean
    // "all configured models" implicitly, which was easy to misread as "no
    // models allowed". The radio group makes the choice explicit; "all"
    // always serializes to null, "subset" requires >=1 selected model.
    function readAllowedModelsPayload() {
        if (allowedModelsMode === "all") return null;
        const selected = readAllowedModels();
        if (!selected.length) {
            throw new ApiKeysValidationError("api_keys:validation.allowedModelsRequired", "allowedModels");
        }
        return selected;
    }

    function updateAllowedModelsModeUI() {
        allowedModelsModeAll.checked = allowedModelsMode === "all";
        allowedModelsModeSubset.checked = allowedModelsMode === "subset";
        allowedModelsList.style.display = allowedModelsMode === "subset" ? "flex" : "none";
    }

    function setFormLoading(loading) {
        keyFields.disabled = loading;
        saveKeyBtn.disabled = loading;
    }

    function setSaveLabel(saving) {
        saveKeyBtn.dataset.i18n = saving ? "api_keys:modal.actions.saving" : "api_keys:modal.actions.save";
        saveKeyBtn.textContent = i18n.t(saveKeyBtn.dataset.i18n);
    }

    function openCreateModal() {
        modalGeneration++;
        setSaveLabel(false);
        originalRecord = null;
        setFormLoading(false);
        modalFocusOrigin = {kind: "create", keyId: null};
        editingKeyId = null;
        modalTitleName = null;
        currentRecordEtag = null;
        modalTitle.textContent = i18n.t("api_keys:modal.createTitle");
        editOnlyFields.style.display = "none";
        newKeyNotice.style.display = "none";
        clearFieldError();
        modalErrorStatus.clear();
        fieldName.value = "";
        fieldBudget.value = "";
        fieldBudgetPeriod.value = "none";
        fieldRpm.value = "";
        fieldTpm.value = "";
        fieldMetadata.value = "";
        fieldDisabled.checked = false;
        fieldResetSpent.checked = false;
        selectedAllowedModels = new Set();
        allowedModelsMode = "all";
        updateAllowedModelsModeUI();
        dialogController.open();
        renderModelCatalog();
        void loadAvailableModels();
    }

    function openEditModal(record) {
        const generation = ++modalGeneration;
        setSaveLabel(false);
        originalRecord = null;
        modalFocusOrigin = {kind: "edit", keyId: record.id};
        editingKeyId = record.id;
        modalTitleName = record.name;
        currentRecordEtag = null;
        modalTitle.textContent = i18n.t("api_keys:modal.editTitle", {name: modalTitleName});
        editOnlyFields.style.display = "flex";
        newKeyNotice.style.display = "block";
        newKeyValue.textContent = record.api_key || "";
        clearFieldError();
        modalErrorStatus.clear();
        setFormLoading(true);
        fieldName.value = "";
        fieldBudget.value = "";
        fieldBudgetPeriod.value = "none";
        fieldRpm.value = "";
        fieldTpm.value = "";
        fieldMetadata.value = "";
        fieldDisabled.checked = false;
        fieldResetSpent.checked = false;
        selectedAllowedModels = new Set();
        allowedModelsMode = "all";
        updateAllowedModelsModeUI();
        dialogController.open();
        const initialFocus = document.activeElement;
        renderModelCatalog();
        void loadAvailableModels();
        void revealFullApiKey(record.id, generation, initialFocus);
    }

    async function revealFullApiKey(keyId, generation, initialFocus) {
        // The list response only carries a masked api_key; fetch the single
        // record to reveal the real value on demand while the modal is open.
        // The response also carries the ETag used as the If-Match precondition
        // on save, so two tabs editing the same key can't silently clobber
        // each other.
        try {
            const response = await apiFetch(`/v1/admin/api-keys/${keyId}`);
            if (!response.ok) {
                if (generation !== modalGeneration || editingKeyId !== keyId) return;
                await showResponseError(response, modalErrorTarget, generation);
                return;
            }
            const fullRecord = await response.json();
            if (generation !== modalGeneration || editingKeyId !== keyId) return;
            newKeyValue.textContent = fullRecord.api_key || "";
            currentRecordEtag = response.headers.get("ETag");
            originalRecord = fullRecord;
            modalTitleName = fullRecord.name;
            modalTitle.textContent = i18n.t("api_keys:modal.editTitle", {name: modalTitleName});
            fieldName.value = fullRecord.name;
            fieldBudget.value = fullRecord.budget_usd ?? "";
            fieldBudgetPeriod.value = fullRecord.budget_period || "none";
            fieldRpm.value = fullRecord.rpm ?? "";
            fieldTpm.value = fullRecord.tpm ?? "";
            fieldMetadata.value = fullRecord.metadata ? JSON.stringify(fullRecord.metadata, null, 2) : "";
            fieldDisabled.checked = !!fullRecord.disabled;
            selectedAllowedModels = new Set(fullRecord.allowed_models || []);
            allowedModelsMode = selectedAllowedModels.size ? "subset" : "all";
            updateAllowedModelsModeUI();
            renderModelCatalog();
            setFormLoading(false);
            if (document.activeElement === initialFocus) fieldName.focus();
        } catch (error) {
            if (generation !== modalGeneration || editingKeyId !== keyId) return;
            console.error(error);
            showNetworkError(error, modalErrorTarget);
        }
    }

    function closeModal(reason = "cancel") {
        dialogController.close(reason);
    }

    function parseOptionalNumber(value, field) {
        if (value === null || value === undefined) return null;
        const trimmed = String(value).trim();
        if (trimmed === "") return null;
        const n = Number(trimmed);
        if (!Number.isFinite(n)) {
            throw new ApiKeysValidationError("api_keys:validation.invalidNumber", field, String(value));
        }
        return n;
    }

    function parseOptionalInt(value, field) {
        if (value === null || value === undefined) return null;
        const trimmed = String(value).trim();
        if (trimmed === "") return null;
        if (!/^-?\d+$/.test(trimmed)) {
            throw new ApiKeysValidationError("api_keys:validation.invalidInteger", field, String(value));
        }
        const n = Number(trimmed);
        if (!Number.isSafeInteger(n)) {
            throw new ApiKeysValidationError("api_keys:validation.invalidInteger", field, String(value));
        }
        return n;
    }

    function parseMetadata(value, field) {
        const trimmed = value.trim();
        if (!trimmed) return null;
        let parsed;
        try {
            parsed = JSON.parse(trimmed);
        } catch (error) {
            throw new ApiKeysValidationError(
                "api_keys:validation.invalidMetadata",
                field,
                error.message,
            );
        }
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
            throw new ApiKeysValidationError("api_keys:validation.metadataObject", field);
        }
        return parsed;
    }

    async function saveKey() {
        saveKeyBtn.disabled = true;
        const generation = modalGeneration;
        const creating = editingKeyId === null;
        clearFieldError();
        modalErrorStatus.clear();
        try {
            const name = fieldName.value.trim();
            if (!name) throw new ApiKeysValidationError("api_keys:validation.nameRequired", "name");
            for (const [input, field, errorKey] of [
                [fieldBudget, "budget", "invalidNumber"],
                [fieldRpm, "rpm", "invalidInteger"],
                [fieldTpm, "tpm", "invalidInteger"],
            ]) {
                if (input.validity.badInput || (input.value !== "" && Number(input.value) < 0)) {
                    throw new ApiKeysValidationError(`api_keys:validation.${errorKey}`, field, input.value || null);
                }
            }
            const payload = {
                name,
                budget_usd: parseOptionalNumber(fieldBudget.value, "budget"),
                budget_period: fieldBudgetPeriod.value,
                rpm: parseOptionalInt(fieldRpm.value, "rpm"),
                tpm: parseOptionalInt(fieldTpm.value, "tpm"),
                allowed_models: readAllowedModelsPayload(),
                metadata: parseMetadata(fieldMetadata.value, "metadata"),
            };
            let response;
            setSaveLabel(true);
            keyFields.disabled = true;
            if (editingKeyId === null) {
                response = await apiFetch("/v1/admin/api-keys", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify(payload),
                });
            } else {
                payload.disabled = fieldDisabled.checked;
                payload.allowed_models = payload.allowed_models || [];
                const baseline = {...originalRecord, allowed_models: [...(originalRecord.allowed_models || [])].sort()};
                for (const field of Object.keys(payload)) {
                    if (JSON.stringify(payload[field]) === JSON.stringify(baseline[field] ?? null)) delete payload[field];
                }
                if (fieldResetSpent.checked) payload.reset_spent = true;
                const headers = {"Content-Type": "application/json"};
                if (!currentRecordEtag) {
                    throw new ApiKeysValidationError("api_keys:validation.etagMissing", "name");
                }
                headers["If-Match"] = currentRecordEtag;
                response = await apiFetch(`/v1/admin/api-keys/${editingKeyId}`, {
                    method: "PATCH",
                    headers,
                    body: JSON.stringify(payload),
                });
            }
            if (generation !== modalGeneration && !response.ok) return;
            if (response.status === 412) {
                await showConflictError(response, payload, editingKeyId, modalGeneration);
                return;
            }
            if (!response.ok) {
                await showResponseError(response, modalErrorTarget, generation);
                return;
            }
            const data = await response.json();
            if (generation !== modalGeneration) {
                await loadKeys();
                publishStatus({key: creating ? "api_keys:status.created" : "api_keys:status.updated", values: {name: data.name}});
                return;
            }
            if (editingKeyId === null) {
                newKeyNotice.style.display = "block";
                newKeyValue.textContent = data.api_key;
                editingKeyId = data.id;
                currentRecordEtag = response.headers.get("ETag");
                originalRecord = data;
                modalTitleName = data.name;
                modalTitle.textContent = i18n.t("api_keys:modal.editTitle", {name: modalTitleName});
                editOnlyFields.style.display = "flex";
                publishStatus({key: "api_keys:status.created", values: {name: data.name}});
            } else {
                publishStatus({key: "api_keys:status.updated", values: {name: data.name}});
                await loadKeys();
                if (generation !== modalGeneration) return;
                closeModal("submit");
                return;
            }
            await loadKeys();
        } catch (error) {
            if (generation !== modalGeneration) return;
            if (error instanceof ApiKeysValidationError) {
                showFieldError(error);
            } else {
                showNetworkError(error, modalErrorTarget);
            }
        } finally {
            if (generation === modalGeneration) {
                keyFields.disabled = false;
                saveKeyBtn.disabled = false;
                setSaveLabel(false);
            }
        }
    }

    async function deleteKey(record) {
        if (!confirm(i18n.t("api_keys:confirm.delete", {name: record.name}))) return;
        try {
            const response = await apiFetch(`/v1/admin/api-keys/${record.id}`, {method: "DELETE"});
            if (!response.ok && response.status !== 204) {
                await showResponseError(response);
                return;
            }
            publishStatus({key: "api_keys:status.deleted", values: {name: record.name}});
            await loadKeys();
        } catch (error) {
            showNetworkError(error);
        }
    }

    createKeyBtn.addEventListener("click", openCreateModal);
    refreshKeysBtn.addEventListener("click", loadKeys);
    saveKeyBtn.addEventListener("click", saveKey);
    cancelKeyBtn.setAttribute("data-dialog-close", "cancel");
    allowedModelsList.addEventListener("change", (event) => {
        const checkbox = event.target.closest('input[type="checkbox"]');
        if (!checkbox || !allowedModelsList.contains(checkbox)) return;
        if (checkbox.checked) selectedAllowedModels.add(checkbox.value);
        else selectedAllowedModels.delete(checkbox.value);
    });
    for (const radio of [allowedModelsModeAll, allowedModelsModeSubset]) {
        radio.addEventListener("change", () => {
            if (!radio.checked) return;
            allowedModelsMode = radio.value;
            updateAllowedModelsModeUI();
        });
    }

    keysArea.addEventListener("click", (event) => {
        const btn = event.target.closest("button[data-action]");
        if (!btn || !keysArea.contains(btn)) return;
        const tr = btn.closest("tr[data-key-id]");
        if (!tr) return;
        const keyId = Number(tr.getAttribute("data-key-id"));
        const action = btn.getAttribute("data-action");
        const record = currentKeys.find((k) => k.id === keyId);
        if (!record) return;
        if (action === "edit") openEditModal(record);
        if (action === "delete") deleteKey(record);
    });

    keysSearchInput.addEventListener("input", () => {
        clearTimeout(searchDebounceTimer);
        searchDebounceTimer = setTimeout(() => {
            searchDebounceTimer = null;
            searchQuery = keysSearchInput.value;
            applyFiltersAndRender();
        }, 150);
    });
    for (const button of sortButtons) {
        button.addEventListener("click", () => {
            const field = button.dataset.sortField;
            sortDirection = field === sortField && sortDirection === "asc" ? "desc" : "asc";
            sortField = field;
            updateSortButtonsUI();
            applyFiltersAndRender();
        });
    }
    sortSelect.addEventListener("change", () => {
        [sortField, sortDirection] = sortSelect.value.split(":");
        updateSortButtonsUI();
        applyFiltersAndRender();
    });
    updateSortButtonsUI();

    Theme.attachToggle("darkModeToggle");

    window.addEventListener("beforeunload", () => {
        destroyed = true;
        clearTimeout(searchDebounceTimer);
        searchDebounceTimer = null;
        unsubscribeLocale?.();
    });

    void i18n.ready.then(
        () => {
            if (destroyed) return;
            unsubscribeLocale = i18n.subscribe(rerenderLocale);
            renderModelCatalog();
            void loadKeys();
        },
        () => undefined,
    );
})();
