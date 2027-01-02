(function () {
    const SECTION_BUTTONS = Array.from(document.querySelectorAll("[data-playground-section-tab]"));
    const SECTION_PANELS = Array.from(document.querySelectorAll("[data-playground-section-panel]"));
    const WEB_TAB_BUTTONS = Array.from(document.querySelectorAll("[data-web-tab]"));
    const WEB_TAB_PANELS = Array.from(document.querySelectorAll("[data-web-panel]"));
    const MODEL_SELECTS = [
        {id: "chatModel", section: "chat"},
        {id: "searchModel", section: "web_search"},
        {id: "searchReadModel", section: "web_read"},
        {id: "readModel", section: "web_read"},
        {id: "tavilySearchModel", section: "web_search"},
        {id: "tavilySearchReadModel", section: "web_read"},
        {id: "tavilyExtractModel", section: "web_read"},
        {id: "jinaSearchModel", section: "web_search"},
        {id: "jinaSearchReadModel", section: "web_read"},
        {id: "jinaExtractModel", section: "web_read"},
        {id: "researchModel", section: "web_research"},
        {id: "deepResearchModel", section: "web_deep_research"},
        {id: "audioSpeechModel", section: "audio_speech"},
        {id: "audioTranscriptionModel", section: "audio_transcriptions"},
        {id: "audioDiarizationModel", section: "audio_diarizations"},
        {id: "imageGenerationModel", section: "images_generations"},
        {id: "imageEditModel", section: "images_edits"},
        {id: "pdfConversionModel", section: "pdf_conversions"},
    ];
    const STATUS_KINDS = [
        "chat",
        "onevision",
        "search",
        "read",
        "tavily-search",
        "tavily-extract",
        "jina-search",
        "jina-extract",
        "research",
        "deep-research",
        "audio-speech",
        "audio-transcription",
        "audio-diarization",
        "image-generation",
        "image-edit",
        "pdf-conversion",
    ];
    const BLOB_URLS = new Map();
    const VOICE_CACHE = new Map();
    let manualVoiceModels = new Set();
    const PROVIDER_MODEL_CACHE = new Map();
    let voiceRequestToken = 0;
    let providerModelsRequestToken = 0;
    const CHAT_CONTEXT_LIMIT = 20;
    const ONEVISION_MODEL = "llmgateway/onevision";
    const i18n = window.gatewayI18n;
    const KEYS = Object.freeze({
        modelsEmpty: "models.empty",
        modelsFusionSuffix: "models.fusionSuffix",
        modelsSelectFirst: "models.selectFirst",
        modelsLoadingVoices: "models.loadingVoices",
        modelsVoiceNoMatches: "models.voiceNoMatches",
        modelsVoiceUnavailable: "models.voiceUnavailable",
        modelsSelectProvider: "models.selectProvider",
        modelsLoadingProviderModels: "models.loadingProviderModels",
        modelsProviderModelsUnavailable: "models.providerModelsUnavailable",
        providerDefault: "options.providerDefault",
        voiceCatalogEmpty: "status.voiceCatalogEmpty",
        voiceLoadFailed: "status.voiceLoadFailed",
        voiceIdRequired: "status.voiceIdRequired",
        dialogueLineInvalid: "status.dialogueLineInvalid",
        selectModelFirst: "status.selectModelFirst",
        selectProviderFirst: "status.selectProviderFirst",
        providerModelsLoadFailed: "status.providerModelsLoadFailed",
        enterMessage: "status.enterMessage",
        running: "status.running",
        uploadingPdf: "status.uploadingPdf",
        pdfRunning: "status.pdfRunning",
        pdfReconnecting: "status.pdfReconnecting",
        error: "status.error",
        done: "status.done",
        chatDone: "status.chatDone",
        pdfFailed: "status.pdfFailed",
        pdfDone: "status.pdfDone",
        requestFailed: "status.requestFailed",
        chatReset: "status.chatReset",
        chatCancelled: "status.chatCancelled",
        modelsLoadFailed: "status.modelsLoadFailed",
        tooManyFiles: "status.tooManyFiles",
    });
    const PDF_POLL_INTERVAL_MS = 1000;
    const PDF_MAX_CONSECUTIVE_NETWORK_ERRORS = 10;
    const PDF_BACKOFF_MAX_MS = 15000;
    let simpleChatMessages = [];
    let activeChatAbortController = null;
    let pendingChatRenderFrame = null;
    let activePdfAbortController = null;
    let fusionModelNames = new Set();
    let pendingLocaleUiState = null;
    let unsubscribeLocale = null;
    const { apiFetch } = window.gatewayAuth;

    function translate(key, values = {}) {
        return i18n.t(`playground:${key}`, values);
    }

    function numberText(value) {
        const number = Number(value);
        return i18n.formatNumber(Number.isFinite(number) ? number : 0);
    }

    function currencyText(value) {
        return i18n.formatCurrency(Number(value), "USD", {
            minimumFractionDigits: 6,
            maximumFractionDigits: 6,
        });
    }

    function runtimeNumberSpan(value, style = "decimal") {
        const number = Number(value);
        if (!Number.isFinite(number)) {
            return `<span lang="und" dir="auto">${escapeHtml(value)}</span>`;
        }
        const text = style === "currency" ? currencyText(number) : numberText(number);
        return `<span data-playground-number="${style}" data-playground-number-value="${escapeHtml(
            number
        )}">${escapeHtml(text)}</span>`;
    }

    function durationSpan(value) {
        const seconds = Number(value);
        if (!Number.isFinite(seconds)) return "";
        return `<span data-playground-duration data-playground-duration-value="${escapeHtml(
            seconds
        )}">${escapeHtml(formatDuration(seconds))}</span>`;
    }

    function updateRuntimeFormats() {
        document.querySelectorAll("[data-playground-number]").forEach((element) => {
            const number = Number(element.dataset.playgroundNumberValue);
            element.textContent = element.dataset.playgroundNumber === "currency"
                ? currencyText(number)
                : numberText(number);
        });
        document.querySelectorAll("[data-playground-duration]").forEach((element) => {
            element.textContent = formatDuration(Number(element.dataset.playgroundDurationValue));
        });
    }

    function translatedSpan(key, values = {}) {
        return `<span data-playground-i18n="${escapeHtml(key)}" data-playground-i18n-values="${escapeHtml(
            JSON.stringify(values)
        )}">${escapeHtml(translate(key, values))}</span>`;
    }

    function updateDynamicTranslations() {
        document.querySelectorAll("[data-playground-i18n]").forEach((element) => {
            let values = {};
            try {
                values = JSON.parse(element.dataset.playgroundI18nValues || "{}");
            } catch (_error) {
                values = {};
            }
            element.textContent = translate(element.dataset.playgroundI18n, values);
        });
        document.querySelectorAll("[data-playground-i18n-aria]").forEach((element) => {
            element.setAttribute("aria-label", translate(element.dataset.playgroundI18nAria));
        });
    }

    function pythonLiteral(value, indent = 0) {
        const pad = "    ".repeat(indent + 1);
        const closePad = "    ".repeat(indent);
        if (value === null || value === undefined) return "None";
        if (value === true) return "True";
        if (value === false) return "False";
        if (typeof value === "number") return String(value);
        if (typeof value === "string") return JSON.stringify(value);
        if (Array.isArray(value)) {
            if (value.length === 0) return "[]";
            return `[\n${value.map((item) => `${pad}${pythonLiteral(item, indent + 1)},`).join("\n")}\n${closePad}]`;
        }
        const entries = Object.entries(value);
        if (entries.length === 0) return "{}";
        return `{\n${entries.map(([key, item]) => (
            `${pad}${JSON.stringify(key)}: ${pythonLiteral(item, indent + 1)},`
        )).join("\n")}\n${closePad}}`;
    }

    // Ключ шлюза в сниппеты не попадает никогда: вместо него плейсхолдер LLM_GATEWAY_API_KEY.
    function buildCurlSnippet(descriptor) {
        const url = `${window.location.origin}${descriptor.path}`;
        const shellQuote = (text) => `'${String(text).replace(/'/g, "'\\''")}'`;
        const lines = [`curl -N -X ${descriptor.method} ${shellQuote(url)}`];
        lines.push('  -H "Authorization: Bearer $LLM_GATEWAY_API_KEY"');
        Object.entries(descriptor.headers || {}).forEach(([name, value]) => {
            lines.push(`  -H ${shellQuote(`${name}: ${value}`)}`);
        });
        if (descriptor.body !== undefined && descriptor.method !== "GET") {
            lines.push(`  -d ${shellQuote(JSON.stringify(descriptor.body, null, 2))}`);
        }
        return lines.join(" \\\n");
    }

    function buildPythonSnippet(descriptor) {
        const url = `${window.location.origin}${descriptor.path}`;
        const headers = {...(descriptor.headers || {})};
        const headerLines = Object.entries(headers)
            .map(([name, value]) => `        ${JSON.stringify(name)}: ${JSON.stringify(value)},`);
        const call = descriptor.method === "GET" ? "get" : "post";
        const lines = [
            "import os",
            "",
            "import requests",
            "",
            `response = requests.${call}(`,
            `    ${JSON.stringify(url)},`,
            "    headers={",
            '        "Authorization": f"Bearer {os.environ[\'LLM_GATEWAY_API_KEY\']}",',
            ...headerLines,
            "    },",
        ];
        if (descriptor.body !== undefined && descriptor.method !== "GET") {
            lines.push(`    json=${pythonLiteral(descriptor.body, 1)},`);
        }
        lines.push(")", "print(response.status_code)", "print(response.text)");
        return lines.join("\n");
    }

    function ensureRequestInfoBox(kind) {
        let box = document.querySelector(`[data-info-for="${kind}"]`);
        if (box) return box;
        const resultEl = document.querySelector(`[data-result-for="${kind}"]`);
        if (!resultEl) return null;
        box = document.createElement("div");
        box.className = "playground-request-info";
        box.dataset.infoFor = kind;
        resultEl.before(box);
        return box;
    }

    function infoSpan(key, values = {}) {
        const span = document.createElement("span");
        span.dataset.playgroundI18n = key;
        span.dataset.playgroundI18nValues = JSON.stringify(values);
        span.textContent = translate(key, values);
        return span;
    }

    function infoLine(className, key, values) {
        const line = document.createElement("div");
        line.className = className;
        line.appendChild(infoSpan(key, values));
        return line;
    }

    async function copyText(text, notice) {
        try {
            await navigator.clipboard.writeText(text);
            notice.replaceChildren(infoSpan("copy.done"));
        } catch (error) {
            console.error("Clipboard write failed:", error);
            notice.replaceChildren(infoSpan("copy.failed"));
        }
    }

    function renderAttempts(container, requestId, payload) {
        const attempts = Array.isArray(payload && payload.attempts) ? payload.attempts : [];
        container.replaceChildren();
        container.dataset.state = "ready";
        if (attempts.length === 0) {
            container.appendChild(infoLine("route-line", "route.noData"));
            return;
        }
        const winner = [...attempts].reverse().find((attempt) => attempt.success);
        if (winner) {
            container.appendChild(infoLine("route-line route-answered", "route.answered", {
                provider: String(winner.provider ?? ""),
                model: String(winner.model ?? ""),
                gateway_model: String(winner.gateway_model ?? ""),
            }));
        } else {
            container.appendChild(infoLine("route-line route-no-success", "route.noSuccess"));
        }
        container.appendChild(infoLine("route-line route-count", "route.attemptsCount", {count: attempts.length}));
        const list = document.createElement("ol");
        list.className = "route-attempts";
        attempts.forEach((attempt) => {
            const item = document.createElement("li");
            const base = {
                provider: String(attempt.provider ?? ""),
                model: String(attempt.model ?? ""),
                ms: Number(attempt.duration_ms) || 0,
            };
            item.appendChild(attempt.success
                ? infoSpan("route.attemptOk", base)
                : infoSpan("route.attemptFail", {...base, error: String(attempt.error_type || attempt.error_message || "error")}));
            list.appendChild(item);
        });
        container.appendChild(list);
    }

    // Попытки пишутся в БД пакетом (WriteBatcher, ~0.5 с), поэтому сразу после ответа
    // /attempts может вернуть 404. Повторяем только при 404, ограниченное число раз.
    const ATTEMPTS_RETRIES = 3;
    const ATTEMPTS_RETRY_DELAY_MS = 700;

    async function fetchAttempts(requestId) {
        const url = `/v1/api/requests/${encodeURIComponent(requestId)}/attempts`;
        let response = await apiFetch(url);
        for (let retry = 0; retry < ATTEMPTS_RETRIES && response.status === 404; retry += 1) {
            await new Promise((resolve) => setTimeout(resolve, ATTEMPTS_RETRY_DELAY_MS));
            response = await apiFetch(url);
        }
        return response;
    }

    async function loadRouteInfo(container, requestId) {
        container.dataset.state = "loading";
        container.replaceChildren(infoLine("route-line", "route.loading"));
        try {
            const response = await fetchAttempts(requestId);
            if (response.status === 404) {
                container.dataset.state = "empty";
                container.replaceChildren(infoLine("route-line", "route.noData"));
                return;
            }
            if (!response.ok) {
                container.dataset.state = "error";
                container.replaceChildren(infoLine("route-line", "route.loadFailed", {status: response.status}));
                return;
            }
            renderAttempts(container, requestId, await response.json());
        } catch (error) {
            console.error("Failed to load request attempts:", error);
            container.dataset.state = "error";
            container.replaceChildren(infoLine("route-line", "route.loadFailed", {status: 0}));
        }
    }

    // Показывает под запросом: кто реально ответил (по X-Request-ID) и кнопки копирования curl/Python.
    function showRequestInfo(kind, descriptor, requestId) {
        const box = ensureRequestInfoBox(kind);
        if (!box) return;
        box.hidden = false;
        box.replaceChildren();

        const route = document.createElement("div");
        route.className = "playground-route";
        route.dataset.routeFor = kind;
        const routeTitle = document.createElement("strong");
        routeTitle.appendChild(infoSpan("route.title"));
        box.append(routeTitle, route);

        const tools = document.createElement("div");
        tools.className = "playground-copy-tools";
        const notice = document.createElement("span");
        notice.className = "playground-copy-notice";
        notice.setAttribute("role", "status");
        [["curl", buildCurlSnippet], ["python", buildPythonSnippet]].forEach(([name, build]) => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "secondary-button";
            button.dataset.copyKind = name;
            button.appendChild(infoSpan(`copy.${name}`));
            button.addEventListener("click", () => copyText(build(descriptor), notice));
            tools.appendChild(button);
        });
        tools.appendChild(notice);
        box.appendChild(tools);

        if (requestId) {
            void loadRouteInfo(route, requestId);
        } else {
            route.appendChild(infoLine("route-line", "route.noData"));
        }
    }

    function setupPlaygroundTabs() {
        const sectionSelect = document.getElementById("playgroundSectionSelect");
        const webSelect = document.getElementById("webOperationSelect");
        const sectionTabList = SECTION_BUTTONS[0]?.closest('[role="tablist"]');
        const webTabList = WEB_TAB_BUTTONS[0]?.closest('[role="tablist"]');
        [sectionTabList, webTabList].forEach((list) => {
            if (!list) return;
            const hint = list.nextElementSibling;
            const updateHint = () => {
                hint.hidden = window.innerWidth > 700 || list.scrollLeft + list.clientWidth >= list.scrollWidth - 1;
            };
            list.addEventListener("scroll", updateHint);
            const observer = new ResizeObserver(updateHint);
            observer.observe(list);
            list.querySelectorAll("button").forEach((button) => observer.observe(button));
            updateHint();
        });
        const sectionPanels = SECTION_BUTTONS.map((button) => (
            SECTION_PANELS.find((panel) => (
                panel.dataset.playgroundSectionPanel === button.dataset.playgroundSectionTab
            ))
        ));
        const webPanels = WEB_TAB_BUTTONS.map((button) => (
            WEB_TAB_PANELS.find((panel) => panel.dataset.webPanel === button.dataset.webTab)
        ));
        if (
            !sectionTabList
            || !webTabList
            || sectionPanels.some((panel) => !panel)
            || webPanels.some((panel) => !panel)
        ) return;

        const activateSection = async (context) => {
            sectionSelect.value = context.key;
            SECTION_BUTTONS.forEach((button) => {
                button.classList.toggle("active", button === context.tab);
            });
            if (context.key === "audio-speech") {
                await refreshAudioVoiceSelect(context);
            }
        };
        const activateWebTab = (context) => {
            webSelect.value = context.key;
            WEB_TAB_BUTTONS.forEach((button) => {
                button.classList.toggle("active", button === context.tab);
            });
        };

        const sectionTabs = window.gatewayUi.createTabs(sectionTabList, {
            activation: "manual",
            getKey: (button) => button.dataset.playgroundSectionTab,
            initialKey: "web",
            onActivate: activateSection,
            onReselect: activateSection,
            panels: sectionPanels,
        });
        sectionSelect.addEventListener("change", () => {
            void sectionTabs.activate(sectionSelect.value);
        });
        const webTabs = window.gatewayUi.createTabs(webTabList, {
            activation: "manual",
            getKey: (button) => button.dataset.webTab,
            initialKey: "search",
            onActivate: activateWebTab,
            onReselect: activateWebTab,
            panels: webPanels,
        });
        webSelect.addEventListener("change", () => {
            void webTabs.activate(webSelect.value);
        });
    }

    async function loadModels() {
        const response = await apiFetch("/v1/ui/playground/models");
        if (!response.ok) {
            throw new Error(`Failed to load model lists (status ${response.status})`);
        }
        return response.json();
    }

    function populateSelect(select, models, fusionSet) {
        select.innerHTML = "";
        if (!models || models.length === 0) {
            const opt = document.createElement("option");
            opt.value = "";
            opt.dataset.playgroundOptionKey = KEYS.modelsEmpty;
            opt.textContent = translate(KEYS.modelsEmpty);
            opt.disabled = true;
            opt.selected = true;
            select.appendChild(opt);
            select.disabled = true;
            return;
        }
        select.disabled = false;
        models.forEach((name) => {
            const opt = document.createElement("option");
            opt.value = name;
            const isFusion = fusionSet && fusionSet.has(name);
            opt.dataset.playgroundModelLabel = name;
            opt.textContent = isFusion ? `${name} · ${translate(KEYS.modelsFusionSuffix)}` : name;
            if (isFusion) opt.dataset.fusion = "true";
            select.appendChild(opt);
        });
    }

    function setSelectPlaceholder(select, key) {
        select.innerHTML = "";
        const opt = document.createElement("option");
        opt.value = "";
        opt.dataset.playgroundOptionKey = key;
        opt.textContent = translate(key);
        opt.selected = true;
        select.appendChild(opt);
        select.disabled = true;
    }

    function setVoiceSelectState(key, disabled) {
        const select = document.getElementById("audioSpeechVoice");
        if (!select) return;
        select.innerHTML = "";
        const opt = document.createElement("option");
        opt.value = "";
        opt.dataset.playgroundOptionKey = key;
        opt.textContent = translate(key);
        opt.selected = true;
        select.appendChild(opt);
        select.disabled = Boolean(disabled);
    }

    function normalizeVoiceItem(item) {
        if (typeof item === "string") {
            return {id: item, name: item};
        }
        if (!item || typeof item !== "object") return null;
        const id = item.id || item.voice || item.name;
        if (!id) return null;
        return {
            id: String(id),
            name: String(item.name || id),
            language: item.language ? String(item.language) : "",
            gender: item.gender ? String(item.gender) : "",
            source: item.source ? String(item.source) : "",
        };
    }

    function populateVoiceSelect(voices) {
        const select = document.getElementById("audioSpeechVoice");
        if (!select) return;
        select.innerHTML = "";
        const defaultOpt = document.createElement("option");
        defaultOpt.value = "";
        defaultOpt.dataset.playgroundOptionKey = KEYS.providerDefault;
        defaultOpt.textContent = translate(KEYS.providerDefault);
        defaultOpt.selected = true;
        const search = document.getElementById("audioSpeechVoiceSearch");
        const options = (voices || [])
            .map(normalizeVoiceItem)
            .filter(Boolean)
            .map((voice) => {
                const opt = document.createElement("option");
                const meta = [voice.language, voice.gender, voice.source].filter(Boolean);
                opt.value = voice.id;
                opt.textContent = meta.length ? `${voice.name} (${meta.join(", ")})` : voice.name;
                return {opt, text: (voice.id + " " + opt.textContent).toLowerCase()};
            });
        search.hidden = !options.length;
        search.oninput = () => {
            const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
            const selected = select.value;
            const matches = options.filter(({text}) => terms.every(term => text.includes(term)));
            if (terms.length && !matches.length) {
                setVoiceSelectState(KEYS.modelsVoiceNoMatches, true);
                return;
            }
            select.replaceChildren();
            const list = document.createDocumentFragment();
            if (!terms.length) list.append(defaultOpt);
            for (const {opt} of matches) list.append(opt);
            select.append(list);
            select.disabled = false;
            select.value = selected;
            if (select.selectedIndex < 0) select.selectedIndex = 0;
        };
        search.oninput();
    }

    async function refreshAudioVoiceSelect(activationContext = null) {
        const requestToken = ++voiceRequestToken;
        const isStale = () => (
            requestToken !== voiceRequestToken
            || (activationContext && (activationContext.signal.aborted || !activationContext.isCurrent()))
        );
        const modelSelect = document.getElementById("audioSpeechModel");
        const model = modelSelect && !modelSelect.disabled ? modelSelect.value : "";
        const manual = manualVoiceModels.has(model);
        const voiceSelect = document.getElementById("audioSpeechVoice");
        const voiceId = document.getElementById("audioSpeechVoiceId");
        document.querySelector('label[for="audioSpeechVoice"], label[for="audioSpeechVoiceId"]').htmlFor = manual
            ? "audioSpeechVoiceId" : "audioSpeechVoice";
        const search = document.getElementById("audioSpeechVoiceSearch");
        search.hidden = true;
        search.value = "";
        search.oninput = null;
        voiceSelect.hidden = manual;
        voiceId.hidden = !manual;
        voiceId.disabled = !manual;
        voiceId.required = manual;
        if (manual) {
            voiceSelect.disabled = true;
            clearStatus("audio-speech");
            return;
        }
        if (!model) {
            setVoiceSelectState(KEYS.modelsSelectFirst, true);
            return;
        }
        if (VOICE_CACHE.has(model)) {
            populateVoiceSelect(VOICE_CACHE.get(model));
            return;
        }
        setVoiceSelectState(KEYS.modelsLoadingVoices, true);
        try {
            const response = await apiFetch(
                `/v1/audio/voices?model=${encodeURIComponent(model)}`,
                activationContext ? {signal: activationContext.signal} : undefined,
            );
            if (isStale()) return;
            const payload = await response.json().catch(() => ({}));
            if (isStale()) return;
            if (!response.ok) {
                const detail = payload && typeof payload === "object" ? (payload.detail || JSON.stringify(payload)) : "";
                throw new Error(detail || `status ${response.status}`);
            }
            const voices = Array.isArray(payload.data) ? payload.data : [];
            VOICE_CACHE.set(model, voices);
            populateVoiceSelect(voices);
            if (voices.length) clearStatus("audio-speech");
            else setStatus("audio-speech", KEYS.voiceCatalogEmpty, false);
        } catch (err) {
            if (isStale()) return;
            setVoiceSelectState(KEYS.modelsVoiceUnavailable, true);
            setStatus("audio-speech", KEYS.voiceLoadFailed, true, {}, err.message || err);
        }
    }

    function wireAudioVoiceCatalog() {
        const modelSelect = document.getElementById("audioSpeechModel");
        if (!modelSelect) return;
        modelSelect.addEventListener("change", () => {
            refreshAudioVoiceSelect();
        });
    }

    function renderStatusElement(el) {
        const key = el.dataset.statusKey;
        if (!key) return;
        let values = {};
        try {
            values = JSON.parse(el.dataset.statusValues || "{}");
        } catch (_error) {
            values = {};
        }
        const summary = el.querySelector(".playground-status-summary");
        if (summary) summary.textContent = translate(key, values);
    }

    function setStatus(kind, key, isError, values = {}, detail = null) {
        const el = document.querySelector(`[data-status-for="${kind}"]`);
        if (!el) return;
        el.dataset.statusKey = key;
        el.dataset.statusValues = JSON.stringify(values);
        let summary = el.querySelector(".playground-status-summary");
        if (!summary) {
            summary = document.createElement("span");
            summary.className = "playground-status-summary";
            el.appendChild(summary);
        }
        let rawDetail = el.querySelector(".playground-status-detail");
        if (detail != null && String(detail)) {
            if (!rawDetail) {
                rawDetail = document.createElement("span");
                rawDetail.className = "playground-status-detail";
                rawDetail.lang = "und";
                rawDetail.dir = "auto";
                el.append(" — ", rawDetail);
            }
            rawDetail.textContent = String(detail);
        } else if (rawDetail) {
            rawDetail.previousSibling?.remove();
            rawDetail.remove();
        }
        renderStatusElement(el);
        el.classList.toggle("error", Boolean(isError));
    }

    function clearStatus(kind) {
        const el = document.querySelector(`[data-status-for="${kind}"]`);
        if (!el) return;
        delete el.dataset.statusKey;
        delete el.dataset.statusValues;
        el.textContent = "";
        el.classList.remove("error");
    }

    function rerenderStatuses() {
        document.querySelectorAll("[data-status-key]").forEach(renderStatusElement);
    }

    function updateModelOptionTranslations() {
        document.querySelectorAll("option[data-playground-option-key]").forEach((option) => {
            option.textContent = translate(option.dataset.playgroundOptionKey);
        });
        document.querySelectorAll("option[data-playground-model-label]").forEach((option) => {
            const name = option.dataset.playgroundModelLabel;
            option.textContent = option.dataset.fusion === "true"
                ? `${name} · ${translate(KEYS.modelsFusionSuffix)}`
                : name;
        });
    }

    function setResult(kind, html) {
        const el = document.querySelector(`[data-result-for="${kind}"]`);
        if (!el) return;
        el.innerHTML = html;
        el.hidden = false;
    }

    function escapeHtml(value) {
        return String(value == null ? "" : value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function safeHttpUrl(value) {
        const raw = String(value == null ? "" : value).trim();
        if (!raw) return "";
        try {
            const parsed = new URL(raw, window.location.href);
            if (parsed.protocol === "http:" || parsed.protocol === "https:") {
                return parsed.href;
            }
        } catch (_err) {
            return "";
        }
        return "";
    }

    function safeImageDataUrl(value) {
        const raw = String(value == null ? "" : value).trim();
        if (!raw) return "";
        const compact = raw.replace(/\s+/g, "");
        if (/^data:image\/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$/i.test(compact)) {
            return compact;
        }
        return "";
    }

    function safeImageUrl(value) {
        return safeImageDataUrl(value) || safeHttpUrl(value);
    }

    function renderExternalLink(url, label) {
        const text = escapeHtml(label || url || "");
        const safeUrl = safeHttpUrl(url);
        if (!safeUrl) return `<span>${text}</span>`;
        return `<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">${text}</a>`;
    }

    function revokeBlobUrl(key) {
        if (!BLOB_URLS.has(key)) return;
        URL.revokeObjectURL(BLOB_URLS.get(key));
        BLOB_URLS.delete(key);
    }

    function createDownloadUrl(key, content, contentType) {
        revokeBlobUrl(key);
        const blob = content instanceof Blob ? content : new Blob([content || ""], {type: contentType || "text/plain"});
        const url = URL.createObjectURL(blob);
        BLOB_URLS.set(key, url);
        return url;
    }

    function renderDownloadLink(url, fileName, labelKey = "results.download", labelValues = {}) {
        if (!url) return "";
        const linkLabel = translatedSpan(labelKey, labelValues);
        return `<a class="download-link" href="${escapeHtml(url)}" download="${escapeHtml(fileName)}">${linkLabel}</a>`;
    }

    function extensionFromContentType(contentType, fallback) {
        const value = String(contentType || "").toLowerCase();
        if (value.includes("mpeg")) return "mp3";
        if (value.includes("wav")) return "wav";
        if (value.includes("opus")) return "opus";
        if (value.includes("flac")) return "flac";
        if (value.includes("aac")) return "aac";
        if (value.includes("json")) return "json";
        if (value.includes("html")) return "html";
        if (value.includes("markdown")) return "md";
        if (value.includes("vtt")) return "vtt";
        if (value.includes("srt")) return "srt";
        return fallback || "txt";
    }

    function renderMarkdown(text) {
        if (!text) return "";
        if (typeof window.marked === "undefined" || typeof window.DOMPurify === "undefined") {
            return `<pre class="raw-json">${escapeHtml(text)}</pre>`;
        }
        const html = window.marked.parse(String(text), {breaks: true, gfm: true});
        return window.DOMPurify.sanitize(html, {ADD_ATTR: ["target"]});
    }

    function renderUsage(usage) {
        if (!usage) return "";
        const parts = [];
        if (usage.prompt_tokens != null) {
            parts.push(`${translatedSpan("results.usagePrompt")}: ${runtimeNumberSpan(usage.prompt_tokens)}`);
        }
        if (usage.completion_tokens != null) {
            parts.push(`${translatedSpan("results.usageCompletion")}: ${runtimeNumberSpan(usage.completion_tokens)}`);
        }
        if (usage.total_tokens != null) {
            parts.push(`${translatedSpan("results.usageTotal")}: ${runtimeNumberSpan(usage.total_tokens)}`);
        }
        if (usage.cost != null) {
            parts.push(`${translatedSpan("results.usageCost")}: ${runtimeNumberSpan(usage.cost, "currency")}`);
        }
        if (usage.credits != null) {
            parts.push(`${translatedSpan("results.usageCredits")}: ${runtimeNumberSpan(usage.credits)}`);
        }
        if (parts.length === 0) return "";
        return `<div class="result-meta"><span>${translatedSpan("results.usage")}: ${parts.join(" · ")}</span></div>`;
    }

    function renderRawDetails(payload) {
        return `<details class="raw-details"><summary>${translatedSpan("results.rawJson")}</summary><pre class="raw-json">${escapeHtml(
            JSON.stringify(payload, null, 2)
        )}</pre></details>`;
    }

    function trimSimpleChatMessages(messages) {
        let trimmed = messages.slice(-CHAT_CONTEXT_LIMIT);
        while (trimmed.length > 0 && trimmed[0].role === "assistant") {
            trimmed = trimmed.slice(1);
        }
        return trimmed;
    }

    function renderTypingIndicator() {
        const label = escapeHtml(translate("status.assistantTyping"));
        return `<span class="chat-typing-indicator" role="status" aria-label="${label}" data-playground-i18n-aria="status.assistantTyping">` +
            `<span class="chat-typing-dot"></span><span class="chat-typing-dot"></span><span class="chat-typing-dot"></span></span>`;
    }

    function cancelPendingChatRenderFrame() {
        if (pendingChatRenderFrame !== null) {
            cancelAnimationFrame(pendingChatRenderFrame);
            pendingChatRenderFrame = null;
        }
    }

    function renderAssistantBubbleContent(message) {
        const isPendingAndEmpty = message.pending && !message.content;
        const content = isPendingAndEmpty
            ? renderTypingIndicator()
            : renderMarkdown(message.content || "");
        const cancelledMarker = message.cancelled
            ? `<span class="chat-cancelled-marker"> ${translatedSpan("results.cancelled")}</span>`
            : "";
        // Any partial text streamed before the failure stays visible above
        // this — the error never silently replaces or hides real output.
        const errorNote = message.error
            ? `<p class="chat-error-text">${translatedSpan("results.streamError")}${
                message.errorDetail ? `: ${escapeHtml(message.errorDetail)}` : ""
            }</p>`
            : "";
        return `${content}${cancelledMarker}${errorNote}`;
    }

    function renderSimpleChatMessageHtml(message) {
        const role = message.role === "assistant" ? "assistant" : "user";
        const bodyHtml = role === "assistant"
            ? renderAssistantBubbleContent(message)
            : `<p>${escapeHtml(message.content || "")}</p>`;
        const fusionBlock = role === "assistant" && message.fusion
            ? renderFusionBlock(message.fusion)
            : "";
        return `
            <article class="chat-message ${role}">
                <div class="chat-role">${translatedSpan(role === "assistant" ? "results.assistant" : "results.user")}</div>
                <div class="chat-content">${bodyHtml}</div>
                ${fusionBlock}
            </article>
        `;
    }

    function updateLastAssistantBubbleDom(message) {
        const transcript = document.getElementById("simpleChatTranscript");
        if (!transcript) return;
        const assistantBubbles = transcript.querySelectorAll(".chat-message.assistant");
        const lastBubble = assistantBubbles[assistantBubbles.length - 1];
        const contentEl = lastBubble ? lastBubble.querySelector(".chat-content") : null;
        if (!contentEl) {
            renderSimpleChatTranscript();
            return;
        }
        contentEl.innerHTML = renderAssistantBubbleContent(message);
        transcript.scrollTop = transcript.scrollHeight;
    }

    function renderSimpleChatTranscript() {
        const transcript = document.getElementById("simpleChatTranscript");
        if (!transcript) return;
        transcript.hidden = simpleChatMessages.length === 0;
        transcript.innerHTML = simpleChatMessages.map(renderSimpleChatMessageHtml).join("");
        transcript.scrollTop = transcript.scrollHeight;
    }

    function renderFusionAttribution(member) {
        if (!member || typeof member !== "object") return "";
        const provider = member.provider || "?";
        const model = member.model || "?";
        return `${escapeHtml(String(provider))}/${escapeHtml(String(model))}`;
    }

    function renderFusionList(titleKey, values) {
        if (!Array.isArray(values) || values.length === 0) return "";
        const items = values.map((value) => `<li>${escapeHtml(String(value))}</li>`).join("");
        return `<div class="fusion-analysis-section"><h4>${translatedSpan(titleKey)}</h4><ul>${items}</ul></div>`;
    }

    function renderFusionAnalysis(analysis) {
        if (!analysis || typeof analysis !== "object") return "";
        if (typeof analysis.raw === "string") {
            return `<div class="fusion-analysis-section"><h4>${translatedSpan("results.analysisRaw")}</h4><pre class="raw-json">${escapeHtml(analysis.raw)}</pre></div>`;
        }
        if (typeof analysis.error === "string") {
            return `<div class="fusion-analysis-section"><h4>${translatedSpan("results.analysisUnavailable")}</h4><p>${escapeHtml(analysis.error)}</p></div>`;
        }
        const insights = Array.isArray(analysis.per_model_insights)
            ? analysis.per_model_insights
                .map((item) => (item && typeof item === "object"
                    ? `${String(item.model || "?")}: ${String(item.insight || "")}`
                    : ""))
                .filter(Boolean)
            : [];
        return [
            renderFusionList("results.agreements", analysis.agreements),
            renderFusionList("results.disputes", analysis.disputes),
            renderFusionList("results.perModelInsights", insights),
            renderFusionList("results.blindSpots", analysis.blind_spots),
        ].join("");
    }

    function renderFusionPanel(panel) {
        if (!Array.isArray(panel) || panel.length === 0) return "";
        const rows = panel.map((member, index) => {
            if (!member || typeof member !== "object") return "";
            const label = `${translatedSpan("results.modelMember", {number: index + 1})} (${renderFusionAttribution(member)})`;
            let body;
            if (typeof member.error === "string") {
                body = `<p class="fusion-panel-error">${translatedSpan("results.error")}: ${escapeHtml(member.error)}</p>`;
            } else if (typeof member.content === "string") {
                body = `<div class="fusion-panel-content">${renderMarkdown(member.content)}</div>`;
            } else {
                body = `<p class="fusion-panel-content muted">${translatedSpan("results.answerHidden")}</p>`;
            }
            return `<details class="fusion-panel-item"><summary>${label}</summary>${body}</details>`;
        }).join("");
        return `<div class="fusion-panel-section"><h4>${translatedSpan("results.panelAnswers")}</h4>${rows}</div>`;
    }

    function renderFusionBlock(fusion) {
        if (!fusion || typeof fusion !== "object") return "";
        const attribution = `${translatedSpan("results.main")}: ${renderFusionAttribution(fusion.main)} · ${translatedSpan("results.judge")}: ${renderFusionAttribution(fusion.judge)}`;
        const analysis = renderFusionAnalysis(fusion.analysis);
        const panel = renderFusionPanel(fusion.panel);
        return `
            <details class="fusion-block">
                <summary>${translatedSpan("results.fusionSummary")}</summary>
                <div class="fusion-meta">${attribution}</div>
                ${analysis}
                ${panel}
            </details>
        `;
    }

    function extractAssistantMessage(payload) {
        const choice = payload && Array.isArray(payload.choices) ? payload.choices[0] : null;
        const message = choice && choice.message && typeof choice.message === "object" ? choice.message : null;
        const content = message ? message.content : "";
        if (typeof content === "string") return content;
        if (Array.isArray(content)) {
            return content
                .map((part) => {
                    if (typeof part === "string") return part;
                    if (part && typeof part === "object") return part.text || part.content || "";
                    return "";
                })
                .filter(Boolean)
                .join("\n");
        }
        return message ? JSON.stringify(message, null, 2) : JSON.stringify(payload || {}, null, 2);
    }

    function extractStreamDeltaText(parsedEvent) {
        const choice = parsedEvent && Array.isArray(parsedEvent.choices) ? parsedEvent.choices[0] : null;
        const delta = choice && typeof choice.delta === "object" ? choice.delta : null;
        return delta && typeof delta.content === "string" ? delta.content : "";
    }

    // Reads an OpenAI-compatible `text/event-stream` body (`data: {...}\n\n`
    // frames, terminated by `data: [DONE]`) and calls onPartial with the
    // accumulated assistant text after every delta. Yields to the browser
    // between deltas so a concurrent Cancel click can interrupt the stream
    // before the next delta is applied.
    async function streamChatCompletion(body, controller, onPartial) {
        const reader = body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let accumulated = "";
        let sawDone = false;
        try {
            while (true) {
                if (controller.signal.aborted) {
                    throw new DOMException("The user aborted a request.", "AbortError");
                }
                const {value, done} = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, {stream: true});
                let boundary = buffer.indexOf("\n\n");
                while (boundary !== -1) {
                    const rawEvent = buffer.slice(0, boundary);
                    buffer = buffer.slice(boundary + 2);
                    for (const line of rawEvent.split("\n")) {
                        if (!line.startsWith("data:")) continue;
                        const data = line.slice(5).trim();
                        if (!data) continue;
                        if (data === "[DONE]") {
                            sawDone = true;
                            continue;
                        }
                        let parsedEvent;
                        try {
                            parsedEvent = JSON.parse(data);
                        } catch (err) {
                            // Do not silently drop a chunk the gateway sent as
                            // JSON but we could not parse: surface it as a
                            // real error in the chat feed instead of quietly
                            // continuing with a truncated answer.
                            throw new Error(`Malformed stream chunk from gateway: ${err.message}`);
                        }
                        const chunkText = extractStreamDeltaText(parsedEvent);
                        if (!chunkText) continue;
                        accumulated += chunkText;
                        onPartial(accumulated);
                        if (controller.signal.aborted) {
                            throw new DOMException("The user aborted a request.", "AbortError");
                        }
                    }
                    boundary = buffer.indexOf("\n\n");
                }
            }
        } finally {
            try {
                await reader.cancel();
            } catch (_err) {
                // Stream already closed/errored; nothing to clean up.
            }
        }
        // A well-formed OpenAI-compatible stream always ends with `data:
        // [DONE]`. If the body closed without it, either the gateway sent
        // something other than an event-stream (e.g. plain JSON) or the
        // connection was cut short; either way, do not silently present a
        // truncated/empty answer as a completed one.
        if (!sawDone) {
            throw new Error("Stream ended before the gateway sent a completion signal.");
        }
        return accumulated;
    }

    function renderImagesSummary(images) {
        if (!Array.isArray(images) || images.length === 0) return "";
        const links = images
            .map((img) => (typeof img === "string" ? img : img && img.url))
            .filter(Boolean);
        if (links.length === 0) return "";
        return `<div class="images-summary">${translatedSpan("results.images")}: ${links
            .map((url) => renderExternalLink(url, url))
            .join(" ")}</div>`;
    }

    function renderSearchResult(payload) {
        const hits = Array.isArray(payload.data) ? payload.data : [];
        const meta = `<div class="result-meta"><span>${translatedSpan("results.model")}: <code>${escapeHtml(payload.model)}</code></span>` +
            `<span>${translatedSpan("results.resultCount", {count: hits.length})}</span></div>`;
        const items = hits.length === 0
            ? `<p><em>${translatedSpan("results.noResults")}</em></p>`
            : hits.map((h) => `
                <div class="search-hit">
                    ${renderExternalLink(h.url, h.title || h.url)}
                    <div class="snippet">${escapeHtml(h.snippet || "")}</div>
                    ${renderImagesSummary(h.images)}
                    ${h.raw_content ? `<details class="raw-content-details"><summary>${translatedSpan("results.rawContent")}</summary><div class="markdown-render">${renderMarkdown(h.raw_content)}</div></details>` : ""}
                </div>
            `).join("");
        return `<h3>${translatedSpan("results.searchTitle")}</h3>${meta}${items}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderReadResult(payload) {
        const meta = `<div class="result-meta"><span>${translatedSpan("results.model")}: <code>${escapeHtml(payload.model)}</code></span>` +
            `<span>${translatedSpan("results.url")}: ${renderExternalLink(payload.url, payload.url)}</span></div>`;
        const title = payload.title ? `<h4>${escapeHtml(payload.title)}</h4>` : "";
        const body = `<div class="markdown-render">${renderMarkdown(payload.content || "")}</div>`;
        return `<h3>${translatedSpan("results.fetchedArticle")}</h3>${meta}${title}${renderImagesSummary(payload.images)}${body}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderJinaResult(payload) {
        const articles = Array.isArray(payload.data) ? payload.data : [payload.data];
        const items = articles.length === 0
            ? `<p><em>${translatedSpan("results.noResults")}</em></p>`
            : articles.map((article) => `
                <div class="search-hit">
                    ${renderExternalLink(article.url, article.title || article.url)}
                    <div class="snippet">${escapeHtml(article.description || "")}</div>
                    <div class="markdown-render">${renderMarkdown(article.content || "")}</div>
                </div>
            `).join("");
        return `<h3>${translatedSpan("results.jinaTitle")}</h3>${items}${renderRawDetails(payload)}`;
    }

    function renderTavilySearchResult(payload) {
        const hits = Array.isArray(payload.results) ? payload.results : [];
        const meta = `<div class="result-meta"><span>${translatedSpan("results.resultCount", {count: hits.length})}</span>` +
            `<span>${translatedSpan("results.responseTime")}: ${runtimeNumberSpan(payload.response_time)} ${translatedSpan("results.secondsUnit")}</span></div>`;
        const topImages = renderImagesSummary(payload.images);
        const items = hits.length === 0
            ? `<p><em>${translatedSpan("results.noResults")}</em></p>`
            : hits.map((h) => `
                <div class="search-hit">
                    ${renderExternalLink(h.url, h.title || h.url)}
                    <div class="snippet">${escapeHtml(h.content || "")}</div>
                    <div class="result-meta"><span>${translatedSpan("results.score")}: ${runtimeNumberSpan(h.score)}</span></div>
                    ${renderImagesSummary(h.images)}
                    ${h.raw_content ? `<details class="raw-content-details"><summary>${translatedSpan("results.rawContent")}</summary><div class="markdown-render">${renderMarkdown(h.raw_content)}</div></details>` : ""}
                </div>
            `).join("");
        return `<h3>${translatedSpan("results.tavilySearchTitle")}</h3>${meta}${topImages}${items}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderTavilyExtractResult(payload) {
        const results = Array.isArray(payload.results) ? payload.results : [];
        const failed = Array.isArray(payload.failed_results) ? payload.failed_results : [];
        const meta = `<div class="result-meta"><span>${translatedSpan("results.resultCount", {count: results.length})}</span>` +
            `<span>${translatedSpan("results.failedCount", {count: failed.length})}</span>` +
            `<span>${translatedSpan("results.responseTime")}: ${runtimeNumberSpan(payload.response_time)} ${translatedSpan("results.secondsUnit")}</span></div>`;
        const items = results.length === 0
            ? `<p><em>${translatedSpan("results.noExtractedPages")}</em></p>`
            : results.map((item) => `
                <div class="search-hit">
                    ${renderExternalLink(item.url, item.url)}
                    ${renderImagesSummary(item.images)}
                    <div class="markdown-render">${renderMarkdown(item.raw_content || "")}</div>
                </div>
            `).join("");
        const failures = failed.length
            ? `<h4>${translatedSpan("results.failedUrls")}</h4><ul class="sources-list">${failed
                .map((item) => `<li>${escapeHtml(item.url)} — ${escapeHtml(item.error || "")}</li>`)
                .join("")}</ul>`
            : "";
        return `<h3>${translatedSpan("results.tavilyExtractTitle")}</h3>${meta}${items}${failures}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderResearchResult(payload) {
        const meta = `<div class="result-meta"><span>${translatedSpan("results.model")}: <code>${escapeHtml(payload.model)}</code></span>` +
            `<span>${translatedSpan("results.sourcesCount", {count: (payload.sources || []).length})}</span>` +
            `<span>${translatedSpan("results.articlesCount", {count: (payload.articles || []).length})}</span></div>`;
        const output = `<div class="markdown-render">${renderMarkdown(payload.output || "")}</div>`;
        const sources = (payload.sources || []).length
            ? `<h4>${translatedSpan("results.sources")}</h4><ul class="sources-list">${payload.sources
                .map((src) => {
                    const url = typeof src === "string" ? src : (src.url || "");
                    const title = typeof src === "string" ? src : (src.title || src.url || "");
                    return `<li>${renderExternalLink(url, title)}</li>`;
                })
                .join("")}</ul>`
            : "";
        return `<h3>${translatedSpan("results.researchTitle")}</h3>${meta}${output}${sources}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderImageGallery(images) {
        if (!images || images.length === 0) return "";
        const cards = images.map((img) => ({...img, safeUrl: safeHttpUrl(img.url)}))
            .filter((img) => img.safeUrl)
            .map((img) => `
            <figure class="image-card">
                <img src="${escapeHtml(img.safeUrl)}" alt="${escapeHtml(img.alt_text || img.prompt || "")}" loading="lazy">
                <figcaption>${escapeHtml(img.prompt || img.alt_text || "")}</figcaption>
            </figure>
        `).join("");
        if (!cards) return "";
        return `<h4>${translatedSpan("results.generatedIllustrations", {count: images.length})}</h4><div class="images-gallery">${cards}</div>`;
    }

    function renderDeepResearchResult(payload) {
        const images = Array.isArray(payload.images) ? payload.images : [];
        const meta = `<div class="result-meta"><span>${translatedSpan("results.model")}: <code>${escapeHtml(payload.model)}</code></span>` +
            `<span>${translatedSpan("results.sourcesCount", {count: (payload.source_urls || []).length})}</span>` +
            `<span>${translatedSpan("results.imagesCount", {count: images.length})}</span></div>`;
        const output = `<div class="markdown-render">${renderMarkdown(payload.output || "")}</div>`;
        const gallery = renderImageGallery(images);
        const sources = (payload.source_urls || []).length
            ? `<h4>${translatedSpan("results.sourceUrls")}</h4><ul class="sources-list">${payload.source_urls
                .map((url) => `<li>${renderExternalLink(url, url)}</li>`)
                .join("")}</ul>`
            : "";
        return `<h3>${translatedSpan("results.deepResearchTitle")}</h3>${meta}${output}${gallery}${sources}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function dataImageUrl(item) {
        if (!item || typeof item !== "object") return "";
        if (item.url) return safeImageUrl(item.url);
        if (item.b64_json) return safeImageDataUrl(`data:image/png;base64,${String(item.b64_json)}`);
        return "";
    }

    function renderImageOperationResult(payload, titleKey) {
        const items = Array.isArray(payload.data) ? payload.data : [];
        const cards = items.map((item, index) => {
            const src = dataImageUrl(item);
            if (!src) return "";
            const caption = item.revised_prompt || item.prompt || "";
            const fileName = `${titleKey.includes("edited") ? "edited" : "generated"}-image-${index + 1}.png`;
            return `
                <figure class="image-card">
                    <img src="${escapeHtml(src)}" alt="${escapeHtml(caption)}" loading="lazy">
                    ${caption ? `<figcaption>${escapeHtml(caption)}</figcaption>` : ""}
                    ${renderDownloadLink(src, fileName, "results.downloadImage")}
                </figure>
            `;
        }).filter(Boolean).join("");
        const gallery = cards ? `<div class="images-gallery">${cards}</div>` : `<p><em>${translatedSpan("results.noImagePayloads")}</em></p>`;
        return `<h3>${translatedSpan(titleKey)}</h3>${gallery}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
    }

    function renderAudioSpeechResult(blobUrl, contentType, sizeBytes, fileName) {
        return `<h3>${translatedSpan("results.generatedSpeechTitle")}</h3>` +
            `<div class="result-meta"><span>${translatedSpan("results.contentType")}: <code>${escapeHtml(contentType || "audio/mpeg")}</code></span>` +
            `<span>${translatedSpan("results.bytes", {count: Number(sizeBytes || 0)})}</span></div>` +
            `<div class="result-actions">${renderDownloadLink(blobUrl, fileName || "speech.mp3", "results.downloadAudio")}</div>` +
            `<audio class="audio-player" controls src="${escapeHtml(blobUrl)}"></audio>`;
    }

    function renderPlainOrJsonResult(payload, titleKey, download) {
        const actions = download ? `<div class="result-actions">${renderDownloadLink(download.url, download.fileName, download.labelKey)}</div>` : "";
        if (payload && typeof payload === "object" && !payload.__plainText) {
            const text = payload.text || payload.output || payload.content || "";
            const body = text ? `<div class="markdown-render">${renderMarkdown(text)}</div>` : "";
            return `<h3>${translatedSpan(titleKey)}</h3>${actions}${body}${renderUsage(payload.usage)}${renderRawDetails(payload)}`;
        }
        return `<h3>${translatedSpan(titleKey)}</h3>${actions}<pre class="raw-json">${escapeHtml(payload && payload.text ? payload.text : "")}</pre>`;
    }

    function renderDiarizationResult(payload) {
        const segments = payload && typeof payload === "object" && Array.isArray(payload.segments) ? payload.segments : null;
        if (!segments) return renderPlainOrJsonResult(payload, "results.diarizationTitle");
        const rows = segments.map((segment) =>
            `<tr><td>${escapeHtml(segment.speaker)}</td><td>${escapeHtml(segment.start)}</td><td>${escapeHtml(segment.end)}</td></tr>`
        ).join("");
        return `<h3>${translatedSpan("results.diarizationTitle")}</h3>` +
            `<p>${translatedSpan("results.speakersFound", {count: Number(payload.num_speakers || 0)})}</p>` +
            `<table class="diarization-table"><thead><tr><th>${translatedSpan("results.speaker")}</th>` +
            `<th>${translatedSpan("results.segmentStart")}</th><th>${translatedSpan("results.segmentEnd")}</th></tr></thead>` +
            `<tbody>${rows}</tbody></table>${renderRawDetails(payload)}`;
    }

    function formatDuration(seconds) {
        if (seconds == null || !Number.isFinite(Number(seconds))) return "";
        const total = Math.max(0, Math.round(Number(seconds)));
        const minutes = Math.floor(total / 60);
        const rest = total % 60;
        if (minutes <= 0) return translate("results.durationSeconds", {seconds: rest});
        return translate("results.durationMinutes", {minutes, seconds: rest});
    }

    function normalizePercent(value) {
        const numberValue = Number(value || 0);
        if (!Number.isFinite(numberValue)) return 0;
        return Math.max(0, Math.min(100, numberValue));
    }

    function renderPdfDownloadLinks(job, model) {
        const downloads = Array.isArray(job && job.downloads) ? job.downloads : [];
        if (!job || !job.id || downloads.length === 0) return "";
        const links = downloads
            .map((item) => {
                if (!item || !item.artifact) return "";
                const artifact = encodeURIComponent(String(item.artifact));
                const href = `/v1/pdf/jobs/${encodeURIComponent(String(job.id))}/download/${artifact}?model=${encodeURIComponent(model)}`;
                const fileName = item.filename || `${item.artifact}`;
                const labelKey = item.label ? "results.downloadNamedArtifact" : "results.downloadArtifact";
                return renderDownloadLink(href, fileName, labelKey, {name: item.label || ""});
            })
            .filter(Boolean)
            .join("");
        return links ? `<div class="result-actions">${links}</div>` : "";
    }

    function renderPdfProgressEvents(job) {
        const events = Array.isArray(job && job.progress) ? job.progress.slice(-14) : [];
        if (events.length === 0) return "";
        const lines = events.map((item) => {
            const pieces = [item.stage || "progress"];
            if (item.message) pieces.push(item.message);
            if (item.detail) pieces.push(item.detail);
            if (item.current != null && item.total != null) pieces.push(`${item.current}/${item.total}`);
            if (item.percent != null) pieces.push(`${Math.round(normalizePercent(item.percent))}%`);
            return pieces.join(" · ");
        });
        return `<pre class="raw-json progress-events">${escapeHtml(lines.join("\n"))}</pre>`;
    }

    function renderPdfResultPreview(result) {
        if (!result || typeof result !== "object") return "";
        const sections = [];
        if (result.markdown) {
            sections.push(
                `<details class="raw-content-details"><summary>${translatedSpan("results.markdownPreview")}</summary><div class="markdown-render">${renderMarkdown(
                    String(result.markdown).slice(0, 12000)
                )}</div></details>`
            );
        }
        if (result.ocr_preview) {
            sections.push(
                `<details class="raw-content-details"><summary>${translatedSpan("results.ocrPreview")}</summary><pre class="raw-json">${escapeHtml(
                    String(result.ocr_preview)
                )}</pre></details>`
            );
        }
        if (result.mathpix_preview) {
            sections.push(
                `<details class="raw-content-details"><summary>${translatedSpan("results.mathOcrPreview")}</summary><pre class="raw-json">${escapeHtml(
                    typeof result.mathpix_preview === "string"
                        ? result.mathpix_preview
                        : JSON.stringify(result.mathpix_preview, null, 2)
                )}</pre></details>`
            );
        }
        return sections.join("");
    }

    function redactPdfBinaryFields(value) {
        if (!value || typeof value !== "object") return value;
        if (Array.isArray(value)) {
            return value.map(redactPdfBinaryFields);
        }
        const redacted = {};
        Object.entries(value).forEach(([key, item]) => {
            if ((key === "docx_base64" || key === "preprocessed_pdf_base64") && typeof item === "string") {
                redacted[key] = `[base64 omitted, ${item.length} chars]`;
                return;
            }
            redacted[key] = redactPdfBinaryFields(item);
        });
        return redacted;
    }

    function renderPdfJob(job, model, result) {
        const percent = normalizePercent(job && job.percent);
        const elapsed = durationSpan(job && job.elapsed_seconds);
        const eta = durationSpan(job && job.eta_seconds);
        const metaItems = [
            `${translatedSpan("results.status")}: <code>${escapeHtml((job && job.status) || "queued")}</code>`,
            `${translatedSpan("results.stage")}: <code>${escapeHtml((job && job.stage) || "")}</code>`,
            translatedSpan("results.progress", {percent: Math.round(percent)}),
        ];
        if (job && job.current != null && job.total != null) metaItems.push(`${translatedSpan("results.pages")}: ${runtimeNumberSpan(job.current)}/${runtimeNumberSpan(job.total)}`);
        if (elapsed) metaItems.push(`${translatedSpan("results.elapsed")}: ${elapsed}`);
        if (eta) metaItems.push(`${translatedSpan("results.eta")}: ${eta}`);
        const meta = `<div class="result-meta">${metaItems.map((item) => `<span>${item}</span>`).join("")}</div>`;
        const message = job && job.message ? `<p>${escapeHtml(job.message)}</p>` : "";
        const meter = `<div class="progress-meter" aria-label="${escapeHtml(translate("results.pdfProgressAria"))}" data-playground-i18n-aria="results.pdfProgressAria"><span style="width: ${percent}%"></span></div>`;
        const downloads = renderPdfDownloadLinks(job, model);
        const preview = renderPdfResultPreview(result);
        return `<h3>${translatedSpan("results.pdfTitle")}</h3>${downloads}${meta}${meter}${message}${renderPdfProgressEvents(job)}${preview}${renderRawDetails({
            job: redactPdfBinaryFields(job),
            result: redactPdfBinaryFields(result),
        })}`;
    }

    function readFormData(form) {
        const data = {};
        Array.from(form.elements).forEach((el) => {
            if (!el.name) return;
            if (el.type === "file") return;
            if (el.type === "checkbox") {
                data[el.name] = el.checked;
                return;
            }
            if (el.dataset.array === "lines") {
                const values = el.value
                    .split(/[\n,]+/)
                    .map((value) => value.trim())
                    .filter(Boolean);
                if (values.length > 0) data[el.name] = values;
                return;
            }
            if (el.type === "number") {
                if (el.value === "") return;
                data[el.name] = Number(el.value);
                return;
            }
            const value = el.value.trim();
            if (value === "") return;
            data[el.name] = value;
        });
        return data;
    }

    function createLocalizedValidationError(statusKey, statusValues) {
        const error = new Error();
        error.statusKey = statusKey;
        error.statusValues = statusValues;
        return error;
    }

    function readMultipartFormData(form) {
        const formData = new FormData();
        for (const el of Array.from(form.elements)) {
            if (!el.name) continue;
            if (el.type === "file") {
                const files = Array.from(el.files || []);
                const maxFiles = Number(el.dataset.maxFiles || 0);
                if (maxFiles > 0 && files.length > maxFiles) {
                    throw createLocalizedValidationError(KEYS.tooManyFiles, {
                        count: maxFiles,
                        field: el.name,
                    });
                }
                files.forEach((file) => formData.append(el.name, file, file.name));
                continue;
            }
            if (el.type === "checkbox") {
                if (el.checked) formData.append(el.name, "true");
                continue;
            }
            if (el.type === "number") {
                if (el.value !== "") formData.append(el.name, el.value);
                continue;
            }
            const value = el.value.trim();
            if (value !== "") formData.append(el.name, value);
        }
        return formData;
    }

    function selectedFormValue(form, name) {
        const control = form.elements[name];
        if (!control) return "";
        return String(control.value || "").trim();
    }

    function payloadDownloadText(payload, rawText) {
        if (payload && typeof payload === "object" && payload.__plainText) {
            return payload.text || "";
        }
        if (payload && typeof payload === "object") {
            return JSON.stringify(payload, null, 2);
        }
        return rawText || "";
    }

    function buildMultipartDownload(kind, form, payload, rawText, contentType) {
        if (kind === "audio-transcription") {
            const requestedFormat = selectedFormValue(form, "response_format") || extensionFromContentType(contentType, "txt");
            const extension = requestedFormat === "text" ? "txt" : requestedFormat;
            return {
                url: createDownloadUrl(kind, payloadDownloadText(payload, rawText), contentType || "text/plain"),
                fileName: `transcription.${extension}`,
                labelKey: "results.downloadTranscription",
            };
        }
        return null;
    }

    async function submitRequest(kind, url, form, renderer) {
        const body = readFormData(form);
        if (!body.model) {
            setStatus(kind, KEYS.selectModelFirst, true);
            return;
        }
        const button = form.querySelector(".run-button");
        button.disabled = true;
        setStatus(kind, KEYS.running, false);
        const startedAt = performance.now();
        try {
            const isGet = form.dataset.httpMethod === "GET";
            const requestUrl = isGet ? `${url}?${new URLSearchParams(body)}` : url;
            const options = isGet ? {
                method: "GET",
                headers: {"Accept": "application/json"},
            } : {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify(body),
            };
            const response = await apiFetch(requestUrl, options);
            showRequestInfo(kind, {
                method: options.method,
                path: requestUrl,
                headers: isGet ? {} : {"Content-Type": "application/json"},
                body: isGet ? undefined : body,
            }, response.headers.get("X-Request-ID"));
            const text = await response.text();
            let payload;
            try {
                payload = text ? JSON.parse(text) : {};
            } catch (parseErr) {
                payload = {detail: text || parseErr.message};
            }
            if (!response.ok) {
                const detail = typeof payload === "object" && payload ? (payload.detail || JSON.stringify(payload)) : String(payload);
                setStatus(kind, KEYS.error, true, {status: response.status}, detail);
                setResult(kind, `<pre class="raw-json">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`);
                return;
            }
            const durationMs = Math.round(performance.now() - startedAt);
            setStatus(kind, KEYS.done, false, {seconds: durationMs / 1000});
            setResult(kind, renderer(payload));
        } catch (err) {
            setStatus(kind, KEYS.requestFailed, true, {}, err.message || err);
        } finally {
            button.disabled = false;
        }
    }

    async function readErrorResponseDetail(response) {
        const text = await response.text();
        let payload;
        try {
            payload = text ? JSON.parse(text) : {};
        } catch (parseErr) {
            payload = {detail: text || parseErr.message};
        }
        return typeof payload === "object" && payload ? (payload.detail || JSON.stringify(payload)) : String(payload);
    }

    async function buildOneVisionRequest(form) {
        const data = new FormData(form);
        const file = data.get("file");
        const model = data.get("model");
        const prompt = data.get("prompt").trim();
        if (model !== ONEVISION_MODEL) throw createLocalizedValidationError(KEYS.selectModelFirst);
        if (!prompt) throw createLocalizedValidationError(KEYS.enterMessage);
        if (!file?.size || file.size > 16 * 1024 ** 2) throw createLocalizedValidationError("onevision.invalidFile");
        if (file.type === "video/mp4" || (!file.type && /\.mp4$/i.test(file.name))) {
            const video = document.createElement("video");
            const url = URL.createObjectURL(file);
            try {
                // Browser codec support varies. The gateway also validates the duration.
                await new Promise(resolve => {
                    const timer = setTimeout(resolve, 3000);
                    video.onloadedmetadata = video.onerror = () => { clearTimeout(timer); resolve(); };
                    video.preload = "metadata";
                    video.src = url;
                });
                if (Number.isFinite(video.duration) && video.duration > 60) throw createLocalizedValidationError("onevision.tooLong");
            } finally {
                URL.revokeObjectURL(url);
            }
            data.set("prompt", prompt);
            return {path: "/v1/video/analyze", options: {method: "POST", body: data}};
        }
        if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) throw createLocalizedValidationError("onevision.invalidFile");
        const url = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(file);
        });
        const content = [{type: "image_url", image_url: {url}}, {type: "text", text: prompt}];
        const body = {model, messages: [{role: "user", content}], max_tokens: Number(data.get("max_tokens")), stream: false};
        return {path: "/v1/chat/completions", options: {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}};
    }

    async function submitOneVision(event) {
        event.preventDefault();
        const form = event.currentTarget;
        const button = form.querySelector(".run-button");
        button.disabled = true;
        document.querySelector('[data-result-for="onevision"]').hidden = true;
        setStatus("onevision", KEYS.running, false);
        const startedAt = performance.now();
        try {
            const {path, options} = await buildOneVisionRequest(form);
            const response = await apiFetch(path, options);
            if (!response.ok) {
                setStatus("onevision", KEYS.error, true, {status: response.status}, await readErrorResponseDetail(response));
                return;
            }
            const payload = await readJsonResponse(response);
            const text = extractAssistantMessage(payload);
            if (!text) throw createLocalizedValidationError("onevision.noAnswer");
            setResult("onevision", `<div class="markdown-render">${renderMarkdown(text)}</div>${renderUsage(payload.usage)}${renderRawDetails(payload)}`);
            setStatus("onevision", KEYS.done, false, {seconds: Math.round(performance.now() - startedAt) / 1000});
        } catch (error) {
            setStatus("onevision", error.statusKey || KEYS.requestFailed, true, {}, error.statusKey ? null : error.message);
        } finally {
            button.disabled = false;
        }
    }

    async function submitSimpleChatRequest(form) {
        const isProviderSource = chatModelSource() === "provider";
        const provider = isProviderSource ? selectedFormValue(form, "provider") : "";
        const model = selectedFormValue(form, isProviderSource ? "provider_model" : "model");
        const input = form.elements.message;
        const content = input ? String(input.value || "").trim() : "";
        if (isProviderSource && !provider) {
            setStatus("chat", KEYS.selectProviderFirst, true);
            return;
        }
        if (!model) {
            setStatus("chat", KEYS.selectModelFirst, true);
            return;
        }
        if (!content) {
            setStatus("chat", KEYS.enterMessage, true);
            return;
        }

        const requestMessages = trimSimpleChatMessages([
            ...simpleChatMessages,
            {role: "user", content},
        ]);
        // Fusion and Studio OneVision both require buffered responses.
        const isFusionModel = !isProviderSource && fusionModelNames.has(model);
        const isOneVision = isProviderSource ? provider === "studio" && model === "onevision-2.5-4b" : model === ONEVISION_MODEL;
        const button = form.querySelector(".run-button");
        const streamControls = document.getElementById("chatStreamControls");
        const controller = new AbortController();
        activeChatAbortController = controller;
        button.disabled = true;
        if (streamControls) streamControls.hidden = false;
        setStatus("chat", KEYS.running, false);
        const startedAt = performance.now();

        // Render the user's message plus a pending assistant bubble right
        // away; the bubble fills in as the response streams (or pops once
        // the buffered Fusion response arrives).
        if (input) input.value = "";
        simpleChatMessages = [...requestMessages, {role: "assistant", content: "", pending: true}];
        renderSimpleChatTranscript();

        const requestBody = {
            model,
            // Only standard {role, content} fields go upstream; any locally
            // attached Fusion render data is stripped here.
            messages: requestMessages.map((m) => ({role: m.role, content: m.content})),
            stream: !isFusionModel && !isOneVision,
        };
        if (isFusionModel) {
            const detailsCheckbox = document.getElementById("chatFusionDetails");
            requestBody.fusion = {include_details: detailsCheckbox ? detailsCheckbox.checked : true};
        }

        const updateAssistantBubble = (text) => {
            const last = simpleChatMessages[simpleChatMessages.length - 1];
            if (!last || last.role !== "assistant") return;
            last.content = text;
            last.pending = false;
            if (pendingChatRenderFrame === null) {
                pendingChatRenderFrame = requestAnimationFrame(() => {
                    pendingChatRenderFrame = null;
                    const currentLast = simpleChatMessages[simpleChatMessages.length - 1];
                    if (!currentLast || currentLast.role !== "assistant") return;
                    updateLastAssistantBubbleDom(currentLast);
                });
            }
        };

        const requestHeaders = {"Content-Type": "application/json"};
        if (isProviderSource) {
            // Pins the upstream for this one request: the gateway sends the
            // model id straight to that provider, with no fallback chain.
            requestHeaders["X-LLMGateway-Provider"] = provider;
        }

        let chatRequestId = null;
        try {
            const response = await apiFetch("/v1/chat/completions", {
                method: "POST",
                headers: requestHeaders,
                body: JSON.stringify(requestBody),
                signal: controller.signal,
            });
            chatRequestId = response.headers.get("X-Request-ID");

            if (!requestBody.stream) {
                if (!response.ok) {
                    throw Object.assign(new Error(await readErrorResponseDetail(response)), {statusCode: response.status});
                }
                const payload = await response.json().catch((parseErr) => {
                    throw new Error(`Invalid JSON response: ${parseErr.message || parseErr}`);
                });
                const last = simpleChatMessages[simpleChatMessages.length - 1];
                last.content = extractAssistantMessage(payload);
                last.pending = false;
                if (payload && payload.fusion && typeof payload.fusion === "object") {
                    last.fusion = payload.fusion;
                }
            } else {
                if (!response.ok) {
                    throw Object.assign(new Error(await readErrorResponseDetail(response)), {statusCode: response.status});
                }
                if (!response.body) {
                    throw new Error("This browser does not support reading streamed responses.");
                }
                const finalText = await streamChatCompletion(response.body, controller, updateAssistantBubble);
                const last = simpleChatMessages[simpleChatMessages.length - 1];
                last.content = finalText;
                last.pending = false;
            }

            cancelPendingChatRenderFrame();
            simpleChatMessages = trimSimpleChatMessages(simpleChatMessages);
            renderSimpleChatTranscript();
            const durationMs = Math.round(performance.now() - startedAt);
            setStatus("chat", KEYS.chatDone, false, {
                seconds: durationMs / 1000,
                count: simpleChatMessages.length,
                limit: CHAT_CONTEXT_LIMIT,
            });
        } catch (err) {
            cancelPendingChatRenderFrame();
            const isCancelled = err && err.name === "AbortError";
            const last = simpleChatMessages[simpleChatMessages.length - 1];
            if (last && last.role === "assistant") {
                last.pending = false;
                if (isCancelled) {
                    last.cancelled = true;
                } else {
                    last.error = true;
                    last.errorDetail = err && err.message ? err.message : String(err);
                }
            }
            simpleChatMessages = trimSimpleChatMessages(simpleChatMessages);
            renderSimpleChatTranscript();
            if (isCancelled) {
                setStatus("chat", KEYS.chatCancelled, false);
            } else if (err && err.statusCode) {
                setStatus("chat", KEYS.error, true, {status: err.statusCode}, err.message || err);
            } else {
                setStatus("chat", KEYS.requestFailed, true, {}, err.message || err);
            }
        } finally {
            cancelPendingChatRenderFrame();
            button.disabled = false;
            if (streamControls) streamControls.hidden = true;
            activeChatAbortController = null;
            showRequestInfo("chat", {
                method: "POST",
                path: "/v1/chat/completions",
                headers: requestHeaders,
                body: requestBody,
            }, chatRequestId);
        }
    }

    async function submitMultipartRequest(kind, url, form, renderer) {
        const button = form.querySelector(".run-button");
        let body;
        try {
            body = readMultipartFormData(form);
        } catch (error) {
            setStatus(
                kind,
                error.statusKey || KEYS.requestFailed,
                true,
                error.statusValues || {},
                error.statusKey ? null : (error.message || String(error)),
            );
            return;
        }
        if (!body.get("model")) {
            setStatus(kind, KEYS.selectModelFirst, true);
            return;
        }
        button.disabled = true;
        setStatus(kind, KEYS.running, false);
        const startedAt = performance.now();
        try {
            const response = await apiFetch(url, {
                method: "POST",
                body,
            });
            const contentType = response.headers.get("content-type") || "";
            const text = await response.text();
            let payload;
            if (contentType.includes("application/json")) {
                try {
                    payload = text ? JSON.parse(text) : {};
                } catch (parseErr) {
                    payload = {detail: text || parseErr.message};
                }
            } else {
                payload = {__plainText: true, text};
            }
            if (!response.ok) {
                const detail = payload && typeof payload === "object" ? (payload.detail || payload.text || JSON.stringify(payload)) : String(payload);
                setStatus(kind, KEYS.error, true, {status: response.status}, detail);
                setResult(kind, `<pre class="raw-json">${escapeHtml(typeof payload === "string" ? payload : JSON.stringify(payload, null, 2))}</pre>`);
                return;
            }
            const durationMs = Math.round(performance.now() - startedAt);
            setStatus(kind, KEYS.done, false, {seconds: durationMs / 1000});
            const download = buildMultipartDownload(kind, form, payload, text, contentType);
            setResult(kind, renderer(payload, download));
        } catch (err) {
            setStatus(kind, KEYS.requestFailed, true, {}, err.message || err);
        } finally {
            button.disabled = false;
        }
    }

    async function readJsonResponse(response) {
        const text = await response.text();
        if (!text) return {};
        try {
            return JSON.parse(text);
        } catch (err) {
            throw new Error(`Invalid JSON response: ${err.message || err}`);
        }
    }

    async function fetchPdfJobJson(url, options) {
        const response = await apiFetch(url, options);
        const payload = await readJsonResponse(response);
        if (!response.ok) {
            const detail = payload && typeof payload === "object" ? (payload.detail || JSON.stringify(payload)) : String(payload);
            throw new Error(`Error ${response.status}: ${detail}`);
        }
        return payload;
    }

    function abortableDelay(ms, signal) {
        if (signal && signal.aborted) {
            return Promise.reject(new DOMException("The operation was aborted.", "AbortError"));
        }
        return new Promise((resolve, reject) => {
            const onAbort = () => {
                clearTimeout(timer);
                reject(new DOMException("The operation was aborted.", "AbortError"));
            };
            const timer = setTimeout(() => {
                if (signal) signal.removeEventListener("abort", onAbort);
                resolve();
            }, ms);
            if (signal) {
                signal.addEventListener("abort", onAbort, {once: true});
            }
        });
    }

    async function submitPdfJobRequest(kind, form) {
        const button = form.querySelector(".run-button");
        let body;
        try {
            body = readMultipartFormData(form);
        } catch (error) {
            setStatus(
                kind,
                error.statusKey || KEYS.requestFailed,
                true,
                error.statusValues || {},
                error.statusKey ? null : (error.message || String(error)),
            );
            return;
        }
        const model = String(body.get("model") || "").trim();
        if (!model) {
            setStatus(kind, KEYS.selectModelFirst, true);
            return;
        }

        activePdfAbortController?.abort();
        const controller = new AbortController();
        activePdfAbortController = controller;
        const {signal} = controller;

        button.disabled = true;
        setStatus(kind, KEYS.uploadingPdf, false);
        const startedAt = performance.now();
        try {
            let job = await fetchPdfJobJson("/v1/pdf/jobs", {
                method: "POST",
                body,
                signal,
            });
            setResult(kind, renderPdfJob(job, model));

            let consecutiveNetworkErrors = 0;
            while (["pending", "queued", "running"].includes(String(job.status || "").trim().toLowerCase())) {
                const delayMs = consecutiveNetworkErrors > 0
                    ? Math.min(PDF_BACKOFF_MAX_MS, PDF_POLL_INTERVAL_MS * (2 ** (consecutiveNetworkErrors - 1)))
                    : PDF_POLL_INTERVAL_MS;
                await abortableDelay(delayMs, signal);
                try {
                    job = await fetchPdfJobJson(
                        `/v1/pdf/jobs/${encodeURIComponent(String(job.id))}?model=${encodeURIComponent(model)}`,
                        {signal},
                    );
                    consecutiveNetworkErrors = 0;
                } catch (err) {
                    if (signal.aborted || (err && err.name === "AbortError")) throw err;
                    if (!(err instanceof TypeError)) throw err;
                    consecutiveNetworkErrors += 1;
                    if (consecutiveNetworkErrors >= PDF_MAX_CONSECUTIVE_NETWORK_ERRORS) {
                        throw new Error(`Lost connection after ${consecutiveNetworkErrors} retries: ${err.message || String(err)}`);
                    }
                    setStatus(kind, KEYS.pdfReconnecting, false, {}, err.message || String(err));
                    continue;
                }
                setStatus(
                    kind,
                    KEYS.pdfRunning,
                    false,
                    {percent: Math.round(normalizePercent(job.percent))},
                    job.message || job.status || null,
                );
                setResult(kind, renderPdfJob(job, model));
            }

            const durationMs = Math.round(performance.now() - startedAt);
            if (!["completed", "complete", "succeeded", "success", "done"].includes(String(job.status || "").trim().toLowerCase())) {
                const detail = job.error ? JSON.stringify(job.error) : (job.message || "Conversion failed");
                setStatus(
                    kind,
                    KEYS.pdfFailed,
                    true,
                    {seconds: durationMs / 1000},
                    detail,
                );
                setResult(kind, renderPdfJob(job, model));
                return;
            }

            let result = null;
            if (job.result_available) {
                result = await fetchPdfJobJson(
                    `/v1/pdf/jobs/${encodeURIComponent(String(job.id))}/result?model=${encodeURIComponent(model)}`,
                    {signal},
                );
            }
            const downloadCount = Array.isArray(job.downloads) ? job.downloads.length : 0;
            setStatus(kind, KEYS.pdfDone, downloadCount === 0, {
                seconds: durationMs / 1000,
                count: downloadCount,
            });
            setResult(kind, renderPdfJob(job, model, result));
        } catch (err) {
            if (err && err.name === "AbortError") return;
            setStatus(kind, KEYS.requestFailed, true, {}, err.message || err);
        } finally {
            button.disabled = false;
            if (activePdfAbortController === controller) {
                activePdfAbortController = null;
            }
        }
    }

    function parseSpeechDialogue(text) {
        const turns = [];
        const lines = text.split("\n");
        for (let i = 0; i < lines.length; i += 1) {
            const line = lines[i].trim();
            if (!line) continue;
            const separator = line.indexOf(":");
            const voice = separator > 0 ? line.slice(0, separator).trim() : "";
            const turnText = separator > 0 ? line.slice(separator + 1).trim() : "";
            if (!voice || !turnText) return {invalidLine: i + 1};
            turns.push({text: turnText, voice});
        }
        return {turns};
    }

    async function submitAudioSpeechRequest(kind, url, form) {
        const body = readFormData(form);
        if (document.getElementById("audioSpeechDialogue").checked && body.input) {
            const dialogue = parseSpeechDialogue(body.input);
            if (dialogue.invalidLine) {
                setStatus(kind, KEYS.dialogueLineInvalid, true, {line: dialogue.invalidLine});
                return;
            }
            body.input = dialogue.turns;
        }
        const search = document.getElementById("audioSpeechVoiceSearch");
        if (search.value.trim() && !body.voice) {
            setStatus(kind, KEYS.modelsVoiceNoMatches, true);
            return;
        }
        if (manualVoiceModels.has(body.model)) {
            body.voice = document.getElementById("audioSpeechVoiceId").value.trim();
            if (!body.voice) {
                setStatus(kind, KEYS.voiceIdRequired, true);
                return;
            }
        }
        if (!body.model) {
            setStatus(kind, KEYS.selectModelFirst, true);
            return;
        }
        const button = form.querySelector(".run-button");
        button.disabled = true;
        setStatus(kind, KEYS.running, false);
        const startedAt = performance.now();
        try {
            const response = await apiFetch(url, {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify(body),
            });
            const contentType = response.headers.get("content-type") || "audio/mpeg";
            if (!response.ok) {
                const text = await response.text();
                let payload;
                try {
                    payload = text ? JSON.parse(text) : {};
                } catch (_err) {
                    payload = {detail: text};
                }
                const detail = payload.detail || JSON.stringify(payload);
                setStatus(kind, KEYS.error, true, {status: response.status}, detail);
                setResult(kind, `<pre class="raw-json">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`);
                return;
            }
            const blob = await response.blob();
            const blobUrl = createDownloadUrl(kind, blob, contentType);
            const extension = body.response_format || extensionFromContentType(contentType, "mp3");
            const fileName = `speech.${extension}`;
            const durationMs = Math.round(performance.now() - startedAt);
            setStatus(kind, KEYS.done, false, {seconds: durationMs / 1000});
            setResult(kind, renderAudioSpeechResult(blobUrl, contentType, blob.size, fileName));
        } catch (err) {
            setStatus(kind, KEYS.requestFailed, true, {}, err.message || err);
        } finally {
            button.disabled = false;
        }
    }

    function wireForm(kind, formId, endpoint, renderer) {
        const form = document.getElementById(formId);
        if (!form) return;
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            submitRequest(kind, endpoint, form, renderer);
        });
    }

    function chatModelSource() {
        const select = document.getElementById("chatModelSource");
        return select && select.value === "provider" ? "provider" : "gateway";
    }

    function syncChatFusionOptions() {
        const select = document.getElementById("chatModel");
        const options = document.getElementById("chatFusionOptions");
        if (!select || !options) return;
        // Fusion is a gateway-model feature; a provider model never has one.
        options.hidden = chatModelSource() === "provider" || !fusionModelNames.has(select.value);
    }

    function syncChatModelSource() {
        const isProvider = chatModelSource() === "provider";
        const gatewayGroup = document.getElementById("chatGatewayModelGroup");
        const providerGroup = document.getElementById("chatProviderGroup");
        const providerModelGroup = document.getElementById("chatProviderModelGroup");
        const providerHint = document.getElementById("chatProviderHint");
        const gatewaySelect = document.getElementById("chatModel");
        const providerModelSelect = document.getElementById("chatProviderModel");
        if (gatewayGroup) gatewayGroup.hidden = isProvider;
        if (providerGroup) providerGroup.hidden = !isProvider;
        if (providerModelGroup) providerModelGroup.hidden = !isProvider;
        if (providerHint) providerHint.hidden = !isProvider;
        // A hidden control that stays `required` makes the browser refuse to
        // submit the form without ever showing why, so ownership of `required`
        // follows the visible selector.
        if (gatewaySelect) gatewaySelect.required = !isProvider;
        if (providerModelSelect) providerModelSelect.required = isProvider;
        syncChatFusionOptions();
        if (isProvider) refreshChatProviderModels();
    }

    async function refreshChatProviderModels() {
        const providerSelect = document.getElementById("chatProvider");
        const modelSelect = document.getElementById("chatProviderModel");
        if (!providerSelect || !modelSelect) return;
        const provider = providerSelect.disabled ? "" : providerSelect.value;
        if (!provider) {
            setSelectPlaceholder(modelSelect, KEYS.modelsSelectProvider);
            return;
        }
        if (PROVIDER_MODEL_CACHE.has(provider)) {
            populateSelect(modelSelect, PROVIDER_MODEL_CACHE.get(provider), null);
            return;
        }
        const requestToken = ++providerModelsRequestToken;
        setSelectPlaceholder(modelSelect, KEYS.modelsLoadingProviderModels);
        try {
            const response = await apiFetch(`/v1/config/providers/${encodeURIComponent(provider)}/models`);
            const payload = await response.json().catch(() => ({}));
            if (requestToken !== providerModelsRequestToken) return;
            if (!response.ok) {
                const detail = payload && typeof payload === "object" ? (payload.detail || JSON.stringify(payload)) : "";
                throw new Error(detail || `status ${response.status}`);
            }
            const models = (Array.isArray(payload.models) ? payload.models : [])
                .map((item) => (typeof item === "string" ? item : item && item.id))
                .filter(Boolean);
            PROVIDER_MODEL_CACHE.set(provider, models);
            populateSelect(modelSelect, models, null);
            clearStatus("chat");
        } catch (err) {
            if (requestToken !== providerModelsRequestToken) return;
            // The catalog comes from the provider itself: keep the failure
            // visible instead of leaving a stale or empty list looking normal.
            setSelectPlaceholder(modelSelect, KEYS.modelsProviderModelsUnavailable);
            setStatus("chat", KEYS.providerModelsLoadFailed, true, {provider}, err.message || err);
        }
    }

    function wireSimpleChatForm() {
        const form = document.getElementById("simpleChatForm");
        if (!form) return;
        const resetButton = document.getElementById("resetSimpleChatButton");
        const cancelButton = document.getElementById("cancelChatButton");
        const modelSelect = document.getElementById("chatModel");
        const sourceSelect = document.getElementById("chatModelSource");
        const providerSelect = document.getElementById("chatProvider");
        const input = form.elements.message;
        if (modelSelect) modelSelect.addEventListener("change", syncChatFusionOptions);
        if (sourceSelect) sourceSelect.addEventListener("change", syncChatModelSource);
        if (providerSelect) providerSelect.addEventListener("change", refreshChatProviderModels);
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            submitSimpleChatRequest(form);
        });
        if (input) {
            input.addEventListener("keydown", (event) => {
                if (event.key !== "Enter" || event.shiftKey) return;
                event.preventDefault();
                form.requestSubmit();
            });
        }
        if (cancelButton) {
            cancelButton.addEventListener("click", () => {
                cancelPendingChatRenderFrame();
                activeChatAbortController?.abort();
            });
        }
        if (resetButton) {
            resetButton.addEventListener("click", () => {
                // Abort any in-flight stream first so a late chunk cannot
                // resurrect a message into the transcript we are about to clear.
                cancelPendingChatRenderFrame();
                activeChatAbortController?.abort();
                simpleChatMessages = [];
                if (input) input.value = "";
                renderSimpleChatTranscript();
                setStatus("chat", KEYS.chatReset, false);
            });
        }
    }

    function wireMultipartForm(kind, formId, endpoint, renderer) {
        const form = document.getElementById(formId);
        if (!form) return;
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            submitMultipartRequest(kind, endpoint, form, renderer);
        });
    }

    function wireAudioSpeechForm() {
        const form = document.getElementById("audioSpeechForm");
        if (!form) return;
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            submitAudioSpeechRequest("audio-speech", "/v1/audio/speech", form);
        });
    }

    function wirePdfConversionForm() {
        const form = document.getElementById("pdfConversionForm");
        if (!form) return;
        const mdImagesField = document.createElement("div");
        mdImagesField.className = "field-group";
        mdImagesField.innerHTML = `
            <label for="pdfConversionMdImages" data-playground-i18n="labels.mdImages">${escapeHtml(translate("labels.mdImages"))}</label>
            <select id="pdfConversionMdImages" name="md_images">
                <option value="true" selected data-playground-i18n="options.withImages">${escapeHtml(translate("options.withImages"))}</option>
                <option value="false" data-playground-i18n="options.withoutImages">${escapeHtml(translate("options.withoutImages"))}</option>
            </select>`;
        document.getElementById("pdfConversionOutput").closest(".field-group").after(mdImagesField);
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            submitPdfJobRequest("pdf-conversion", form);
        });
    }

    function captureLocaleUiState() {
        const activeElement = document.activeElement;
        const scrollElements = Array.from(document.querySelectorAll(
            ".playground-result, .chat-transcript"
        ));
        return {
            activeElement,
            selectionStart: typeof activeElement?.selectionStart === "number"
                ? activeElement.selectionStart
                : null,
            selectionEnd: typeof activeElement?.selectionEnd === "number"
                ? activeElement.selectionEnd
                : null,
            windowX: window.scrollX,
            windowY: window.scrollY,
            scrollPositions: scrollElements.map((element) => ({
                element,
                left: element.scrollLeft,
                top: element.scrollTop,
            })),
        };
    }

    function restoreLocaleUiState(state) {
        state.scrollPositions.forEach(({element, left, top}) => {
            if (!element.isConnected) return;
            element.scrollLeft = left;
            element.scrollTop = top;
        });
        window.scrollTo(state.windowX, state.windowY);
        if (state.activeElement?.isConnected) {
            state.activeElement.focus({preventScroll: true});
            if (state.selectionStart !== null && typeof state.activeElement.setSelectionRange === "function") {
                state.activeElement.setSelectionRange(state.selectionStart, state.selectionEnd);
            }
        }
    }

    function rerenderLocale() {
        const uiState = pendingLocaleUiState || captureLocaleUiState();
        pendingLocaleUiState = null;
        updateDynamicTranslations();
        updateRuntimeFormats();
        updateModelOptionTranslations();
        rerenderStatuses();
        restoreLocaleUiState(uiState);
    }

    function captureLocaleChange(event) {
        if (event.target?.id === "localeSelect") {
            pendingLocaleUiState = captureLocaleUiState();
        }
    }

    async function bootstrap() {
        await i18n.ready;
        Theme.attachToggle("darkModeToggle");
        setupPlaygroundTabs();
        wireSimpleChatForm();
        const onevisionForm = document.getElementById("onevisionForm");
        onevisionForm.addEventListener("submit", submitOneVision);
        wireForm("search", "searchForm", "/v1/web/search", renderSearchResult);
        wireForm("read", "readForm", "/v1/web/read", renderReadResult);
        wireForm("tavily-search", "tavilySearchForm", "/v1/tavily/search", renderTavilySearchResult);
        wireForm("tavily-extract", "tavilyExtractForm", "/v1/tavily/extract", renderTavilyExtractResult);
        wireForm("jina-search", "jinaSearchForm", "/v1/jina/search", renderJinaResult);
        wireForm("jina-extract", "jinaExtractForm", "/v1/jina/extract", renderJinaResult);
        wireForm("research", "researchForm", "/v1/web/research", renderResearchResult);
        wireForm("deep-research", "deepResearchForm", "/v1/web/deep-research", renderDeepResearchResult);
        wireAudioVoiceCatalog();
        wireAudioSpeechForm();
        wirePdfConversionForm();
        wireMultipartForm("audio-transcription", "audioTranscriptionForm", "/v1/audio/transcriptions", (payload, download) => renderPlainOrJsonResult(payload, "results.transcriptionTitle", download));
        wireMultipartForm("audio-diarization", "audioDiarizationForm", "/v1/audio/diarize", renderDiarizationResult);
        wireForm("image-generation", "imageGenerationForm", "/v1/images/generations", (payload) => renderImageOperationResult(payload, "results.generatedImagesTitle"));
        wireMultipartForm("image-edit", "imageEditForm", "/v1/images/edits", (payload) => renderImageOperationResult(payload, "results.editedImagesTitle"));
        document.addEventListener("change", captureLocaleChange, {capture: true});
        unsubscribeLocale = i18n.subscribe(rerenderLocale);
        try {
            const models = await loadModels();
            const visionModels = (models.chat || []).filter(name => name === ONEVISION_MODEL);
            populateSelect(document.getElementById("onevisionModel"), visionModels);
            onevisionForm.querySelector(".run-button").disabled = !visionModels.length;
            fusionModelNames = new Set(models.fusion || []);
            manualVoiceModels = new Set(models.audio_speech_manual_voice || []);
            MODEL_SELECTS.forEach(({id, section}) => {
                const select = document.getElementById(id);
                if (select) populateSelect(select, models[section] || [], section === "chat" ? fusionModelNames : null);
            });
            const providerSelect = document.getElementById("chatProvider");
            if (providerSelect) populateSelect(providerSelect, models.providers || [], null);
            syncChatModelSource();
        } catch (err) {
            STATUS_KINDS.forEach((kind) => {
                setStatus(kind, KEYS.modelsLoadFailed, true, {}, err.message || err);
            });
        }
    }

    window.addEventListener("beforeunload", () => {
        cancelPendingChatRenderFrame();
        activeChatAbortController?.abort();
        activePdfAbortController?.abort();
        unsubscribeLocale?.();
        document.removeEventListener("change", captureLocaleChange, {capture: true});
    });

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", bootstrap);
    } else {
        bootstrap();
    }
})();
