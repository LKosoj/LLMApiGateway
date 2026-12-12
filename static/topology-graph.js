/* Граф «Топология»: карта маршрутов (модели шлюза -> провайдеры) и живой монитор.
 * Общий модуль для вкладки на /v1/ui/usage-stats и страницы /v1/ui/topology.
 * Зависимости берёт из window: gatewayI18n, gatewayAuth, gatewayUi, gatewayLinks (необязательно). */
(function (global) {
    'use strict';

    function mount({container, refreshButton, autoRefreshInput}) {
        if (!container || !refreshButton) {
            throw new Error('gatewayTopology.mount: container and refreshButton are required');
        }
        const topologyContainer = container;
        const gatewayI18n = global.gatewayI18n;
        const gatewayUi = global.gatewayUi;
        const {apiFetch} = global.gatewayAuth;

        const t = (key, values = {}) => gatewayI18n.t(key, values);
        const formatNumber = (value, options = {}) => gatewayI18n.formatNumber(
            Number.isFinite(Number(value)) ? Number(value) : 0,
            options,
        );
        const notAvailable = () => t('topology:values.notAvailable');
        const isAbortError = (error) => Boolean(error && error.name === 'AbortError');
        const markTechnical = (element) => {
            element.setAttribute('lang', 'und');
            element.setAttribute('dir', 'auto');
            return element;
        };
        const isActivationCurrent = (value) => (
            !(value && value.signal && typeof value.isCurrent === 'function')
            || (!value.signal.aborted && value.isCurrent())
        );
        const circuitBreakerText = (breaker) => {
            if (!breaker) return null;
            if (breaker.state === 'open') {
                return t('topology:circuit.open', {
                    seconds: formatNumber(Math.ceil(breaker.open_remaining_seconds || 0)),
                });
            }
            return t(breaker.state === 'half_open' ? 'topology:circuit.halfOpen' : 'topology:circuit.closed');
        };

        const HEALTH_BORDER_COLOR = {
            ok: 'var(--success)',
            error: 'var(--error)',
            invalid: 'var(--border-strong)',
        };
        // Edge colors must stay concrete hex: ReactFlow writes them into SVG
        // marker attributes where CSS variables are not substituted.
        const EDGE_COLOR = { alias: '#94a3b8', fallback: '#0f766e', context_overflow: '#d97706' };
        const TOPOLOGY_REFRESH_MS = 5000;

        let _topologyRootInstance = null;
        let _topologyMounted = false;
        // Published by the mounted React app so the external toolbar (Refresh button,
        // Auto-refresh checkbox) can drive it without remounting (which would reset
        // the pan/zoom viewport and any selected chain).
        let _topologyApi = null;

        // React Flow ships its layout-critical CSS as a sibling file alongside the
        // JS bundle. Without it nodes render with `position: static` and stack
        // vertically instead of honouring their `transform: translate(...)`.
        function ensureTopologyStylesLoaded() {
            if (document.querySelector('link[data-topology-styles]')) return;
            const link = document.createElement('link');
            link.rel = 'stylesheet';
            link.href = '/static/vendor/topology.bundle.css';
            link.setAttribute('data-topology-styles', '1');
            document.head.appendChild(link);
        }

        function showTopologyFatalError(summaryKey, rawDetail, onRetry) {
            topologyContainer.replaceChildren();
            const errDiv = document.createElement('div');
            errDiv.className = 'topology-error';
            errDiv.setAttribute('role', 'alert');
            errDiv.textContent = t(summaryKey);
            if (rawDetail) {
                const detail = document.createElement('div');
                detail.textContent = rawDetail;
                markTechnical(detail);
                errDiv.appendChild(detail);
            }
            const retryBtn = document.createElement('button');
            retryBtn.textContent = gatewayI18n.t('topology:status.retryAction');
            retryBtn.addEventListener('click', onRetry);
            errDiv.appendChild(retryBtn);
            topologyContainer.appendChild(errDiv);
        }

        // Layered left→right layout in container-pixel space: gateway | models |
        // providers. Computed at zoom=1 so it reads correctly without fitView
        // (which races with the display:none → visible tab transition).
        function topologyLayout(graph, size) {
            const nodes = graph.nodes || [];
            const central = nodes.filter(n => n.type === 'central');
            const models = nodes.filter(n => n.type === 'model');
            const providers = nodes.filter(n => n.type === 'provider');
            const NODE_W = 170;
            const W = size.w || 1000;
            const H = size.h || 520;
            const gatewayX = 24;
            const modelX = Math.max(210, Math.round(W * 0.40));
            const providerX = Math.max(modelX + 220, W - NODE_W - 30);
            const pos = new Map();
            const place = (list, x) => {
                const gap = 92;
                const totalH = Math.max(0, (list.length - 1) * gap);
                const startY = Math.max(16, (H - totalH) / 2 - 24);
                list.forEach((n, i) => pos.set(n.id, { x, y: Math.round(startY + i * gap) }));
            };
            place(central, gatewayX);
            place(models, modelX);
            place(providers, providerX);
            return pos;
        }

        // Which nodes/edges belong to the selected gateway-model's chain.
        function topologyChainSets(graph, selectedModel) {
            if (!selectedModel) return null;
            const edgeIds = new Set();
            const nodeIds = new Set([selectedModel, 'gateway']);
            (graph.edges || []).forEach(e => {
                if (e.source === selectedModel) { edgeIds.add(e.id); nodeIds.add(e.target); }
                if (e.target === selectedModel && e.source === 'gateway') edgeIds.add(e.id);
            });
            return { edgeIds, nodeIds };
        }

        function topologyStyledNode(React, node, position, dimmed, selected) {
            const h = React.createElement;
            const isCentral = node.type === 'central';
            const isModel = node.type === 'model';
            const d = node.data || {};
            const health = d.health || 'ok';
            const active = d.active_requests || 0;
            const hasActive = active > 0;

            const borderColor = isCentral ? 'var(--accent-hover)'
                : isModel ? 'var(--accent)'
                : (HEALTH_BORDER_COLOR[health] || 'var(--border-strong)');

            const lines = [];
            if (isModel) {
                const steps = (d.chain || []).length;
                lines.push(t('topology:node.steps', {count: steps}));
                if (hasActive) lines.push(`▶ ${t('topology:node.active', {count: active})}`);
            } else if (!isCentral) {
                const healthKeys = {
                    ok: 'topology:health.healthyLabel',
                    error: 'topology:health.errorLabel',
                    invalid: 'topology:health.invalidLabel',
                };
                const healthText = healthKeys[health] ? t(healthKeys[health]) : health;
                const configuredSuffix = d.configured === false
                    ? ` (${t('topology:node.notConfiguredSuffix')})`
                    : '';
                lines.push(t('topology:node.health', {value: `${healthText}${configuredSuffix}`}));
                if (hasActive) lines.push(`▶ ${t('topology:node.active', {count: active})}`);
                lines.push(t('topology:node.penalty', {
                    value: formatNumber(typeof d.penalty === 'number' ? d.penalty : 0, {
                        minimumFractionDigits: 2,
                        maximumFractionDigits: 2,
                    }),
                }));
                if (d.circuit_breaker) {
                    lines.push(t('topology:node.circuit', {value: circuitBreakerText(d.circuit_breaker)}));
                }
            }

            const label = h('div', null,
                h('div', { className: 'topology-node-title', lang: 'und', dir: 'auto' }, node.label || node.id),
                lines.length
                    ? h('div', { className: 'topology-node-metrics' },
                        lines.map((line, idx) => h('div', { key: idx }, line)))
                    : null
            );

            return {
                id: node.id,
                type: isCentral ? 'input' : (isModel ? 'default' : 'output'),
                position: position || node.position || { x: 0, y: 0 },
                sourcePosition: 'right',
                targetPosition: 'left',
                connectable: false,
                ariaLabel: t('topology:node.aria', {
                    label: node.label || node.id,
                    details: lines.join('. '),
                }),
                data: { label },
                style: {
                    background: isCentral ? 'var(--accent)' : (isModel ? 'var(--accent-soft)' : undefined),
                    borderColor,
                    borderWidth: 2,
                    borderStyle: 'solid',
                    borderRadius: 8,
                    padding: '8px 14px',
                    width: 170,
                    textAlign: 'center',
                    color: isCentral ? 'var(--accent-contrast)' : undefined,
                    fontWeight: isCentral ? 700 : 600,
                    fontSize: 13,
                    cursor: isCentral ? 'default' : 'pointer',
                    opacity: dimmed ? 0.25 : 1,
                    transition: 'opacity 0.2s, box-shadow 0.2s',
                    boxShadow: selected ? '0 0 0 3px color-mix(in srgb, var(--accent) 45%, transparent)' : undefined,
                    animation: (hasActive && !isCentral) ? 'topology-pulse 1.8s ease-out infinite' : undefined,
                },
            };
        }

        function topologyStyledEdge(edge, chain) {
            const d = edge.data || {};
            const kind = edge.type;
            const inChain = chain ? chain.edgeIds.has(edge.id) : true;
            const dimmed = chain && !inChain;
            const isCtx = kind === 'context_overflow';
            const isAlias = kind === 'alias';
            const stroke = EDGE_COLOR[kind] || EDGE_COLOR.fallback;

            let label;
            if (kind === 'fallback') {
                label = (d.steps && d.steps.length) ? d.steps.join(',') : String(d.priority || '');
            } else if (isCtx) {
                label = t('topology:edge.contextOverflowShort');
            }

            const kindKeys = {
                alias: 'topology:edge.aliasLabel',
                fallback: 'topology:edge.fallbackLabel',
                context_overflow: 'topology:edge.contextOverflowLabel',
            };
            const kindLabel = kindKeys[kind] ? t(kindKeys[kind]) : kind;

            const emphasised = (chain && inChain) || edge.animated;
            const baseWidth = isAlias ? 1.5 : 2;

            return {
                id: edge.id,
                source: edge.source,
                target: edge.target,
                type: 'default',
                animated: !!edge.animated,
                label,
                ariaLabel: t('topology:edge.aria', {
                    source: edge.source,
                    target: edge.target,
                    kind: kindLabel,
                }),
                labelStyle: { fontSize: 11, fontWeight: 700, fill: stroke },
                labelBgStyle: { fill: 'var(--bg-elevated)', fillOpacity: 0.85 },
                labelBgPadding: [4, 2],
                labelBgBorderRadius: 4,
                markerEnd: { type: 'arrowclosed', color: stroke },
                style: {
                    stroke,
                    strokeWidth: emphasised ? baseWidth + 1.5 : baseWidth,
                    strokeDasharray: isCtx ? '6 4' : undefined,
                    opacity: dimmed ? 0.15 : 1,
                    transition: 'opacity 0.2s',
                },
            };
        }

        function topologyBuildGraph(React, graph, selectedModel, size) {
            if (!graph) return { nodes: [], edges: [] };
            const pos = topologyLayout(graph, size);
            const chain = topologyChainSets(graph, selectedModel);
            const nodes = (graph.nodes || []).map(node =>
                topologyStyledNode(React, node, pos.get(node.id),
                    chain && !chain.nodeIds.has(node.id), node.id === selectedModel));
            const edges = (graph.edges || []).map(edge => topologyStyledEdge(edge, chain));
            return { nodes, edges };
        }

        // Ссылка на карточку провайдера/модели. Карточки только для master, поэтому для
        // остальных ролей и без cross-links.js ссылку не показываем. Имя берём из id узла
        // (`provider:<имя>` / `model:<имя>`), как его строит /v1/topology.
        function cardLink(React, detail) {
            const links = global.gatewayLinks;
            if (!links || global.gatewayAuth.state !== 'master') return null;
            const h = React.createElement;
            const isProvider = detail.kind === 'provider';
            const prefix = isProvider ? 'provider:' : 'model:';
            const id = String(detail.node.id || '');
            if (!id.startsWith(prefix)) return null;
            const name = id.slice(prefix.length);
            const href = isProvider ? links.providerUrl(name) : links.modelUrl(name);
            const text = t(isProvider ? 'topology:details.providerCardLink' : 'topology:details.modelCardLink');
            return h('div', { className: 'topology-detail-links' },
                h('a', { href, className: 'topology-detail-link' }, text));
        }

        function topologyDetailPanel(React, detail, onClose) {
            const h = React.createElement;
            const node = detail.node;
            const d = node.data || {};
            const kv = (k, v, technical = false) => h('div', { className: 'topology-detail-row', key: k },
                h('span', { className: 'topology-detail-key' }, k),
                h('span', {
                    className: 'topology-detail-val',
                    lang: technical ? 'und' : undefined,
                    dir: technical ? 'auto' : undefined,
                }, v));

            let body;
            if (detail.kind === 'provider') {
                const healthKey = {
                    ok: 'topology:health.healthyLabel',
                    error: 'topology:health.errorLabel',
                    invalid: 'topology:health.invalidLabel',
                }[d.health];
                body = [
                    kv(
                        t('topology:details.healthLabel'),
                        healthKey ? t(healthKey) : String(d.health || notAvailable()),
                        !healthKey,
                    ),
                    kv(t('topology:details.configuredLabel'), d.configured === false
                        ? t('topology:values.noLabel')
                        : t('topology:values.yesLabel')),
                    kv(t('topology:details.activeRequests'), formatNumber(d.active_requests || 0)),
                    kv(t('topology:details.penaltyLabel'), formatNumber(
                        typeof d.penalty === 'number' ? d.penalty : 0,
                        {minimumFractionDigits: 2, maximumFractionDigits: 2},
                    )),
                    d.circuit_breaker
                        ? kv(t('topology:details.circuitLabel'), circuitBreakerText(d.circuit_breaker))
                        : null,
                    (d.models && d.models.length)
                        ? kv(t('topology:details.modelsLabel'), d.models.join(', '), true)
                        : null,
                ];
            } else {
                const flags = d.flags || {};
                const flagList = Object.keys(flags).filter(k => flags[k]);
                const chainItems = (d.chain || []).map((step, i) =>
                    h('li', { key: i, className: 'topology-chain-step' },
                        h('span', { className: 'topology-chain-prio' }, `#${step.priority}`),
                        h('span', { className: 'topology-chain-target', lang: 'und', dir: 'auto' }, `${step.provider || '?'} / ${step.model || '?'}`),
                        (step.retry_count != null || step.retry_delay != null)
                            ? h('span', { className: 'topology-chain-retry' },
                                step.retry_delay != null
                                    ? t('topology:details.retryWithDelay', {
                                        count: step.retry_count != null ? formatNumber(step.retry_count) : '-',
                                        delay: t('topology:format.milliseconds', {value: formatNumber(step.retry_delay)}),
                                    })
                                    : t('topology:details.retry', {
                                        count: step.retry_count != null ? formatNumber(step.retry_count) : '-',
                                    }))
                            : null
                    )
                );
                body = [
                    kv(t('topology:details.activeRequests'), formatNumber(d.active_requests || 0)),
                    (d.max_total_attempts != null)
                        ? kv(t('topology:details.maxAttempts'), formatNumber(d.max_total_attempts))
                        : null,
                    flagList.length ? kv(t('topology:details.flagsLabel'), flagList.join(', '), true) : null,
                    d.context_overflow
                        ? kv(
                            t('topology:details.contextOverflowLabel'),
                            `${d.context_overflow.provider} / ${d.context_overflow.model || '?'}`,
                            true,
                        )
                        : null,
                    h('div', { className: 'topology-detail-subhead', key: 'chainhead' }, t('topology:details.fallbackChainLabel')),
                    h('ol', { className: 'topology-chain-list', key: 'chain' },
                        chainItems.length ? chainItems : h('li', { key: 'empty' }, t('topology:details.emptyChain'))),
                ];
            }

            return h('div', { className: 'topology-detail' },
                h('div', { className: 'topology-detail-header' },
                    h('span', { className: 'topology-detail-title', lang: 'und', dir: 'auto' }, node.label || node.id),
                    h('button', {
                        className: 'topology-detail-close',
                        onClick: onClose,
                        title: t('topology:details.closeAction'),
                        'aria-label': t('topology:details.closeAction'),
                    }, '×')
                ),
                h('div', { className: 'topology-detail-body' }, body.filter(Boolean)),
                cardLink(React, detail)
            );
        }

        function TopologyApp(props) {
            const { React, ReactFlow, Background, Controls } = props;
            const {
                useState,
                useEffect,
                useLayoutEffect,
                useCallback,
                useMemo,
                useRef,
                createElement: h,
            } = React;

            const [graph, setGraph] = useState(null);
            const [error, setError] = useState(null);
            const [selectedModel, setSelectedModel] = useState(null);
            const [detail, setDetail] = useState(null);
            const [auto, setAuto] = useState(autoRefreshInput ? autoRefreshInput.checked : true);
            const [localeRevision, setLocaleRevision] = useState(0);
            const fetchGeneration = useRef(0);
            const inFlightRef = useRef(false);
            const abortControllerRef = useRef(null);
            const [size, setSize] = useState({
                w: topologyContainer.clientWidth || 1000,
                h: topologyContainer.clientHeight || 520,
            });

            const fetchGraph = useCallback(async () => {
                if (inFlightRef.current) return;
                inFlightRef.current = true;
                const requestGeneration = ++fetchGeneration.current;
                const controller = new AbortController();
                abortControllerRef.current = controller;
                try {
                    const resp = await apiFetch('/v1/topology', {signal: controller.signal});
                    if (requestGeneration !== fetchGeneration.current) return;
                    if (!resp.ok) {
                        const errBody = await resp.json().catch(() => ({}));
                        if (requestGeneration !== fetchGeneration.current) return;
                        setError(gatewayUi.describeApiError(errBody, {
                            status: resp.status,
                            requestId: resp.headers.get('X-Request-ID'),
                        }));
                        return;
                    }
                    const nextGraph = await resp.json();
                    if (requestGeneration !== fetchGeneration.current) return;
                    setGraph(nextGraph);
                    setError(null);
                } catch (e) {
                    if (isAbortError(e) || requestGeneration !== fetchGeneration.current) return;
                    console.error('Failed to fetch topology:', e);
                    const descriptor = gatewayUi.describeApiError(null);
                    setError({...descriptor, rawDetail: e.message});
                } finally {
                    inFlightRef.current = false;
                    if (abortControllerRef.current === controller) {
                        abortControllerRef.current = null;
                    }
                }
            }, []);

            useEffect(() => {
                fetchGraph();
                return () => {
                    abortControllerRef.current?.abort();
                    abortControllerRef.current = null;
                };
            }, [fetchGraph]);

            useEffect(() => {
                if (!auto) return undefined;
                let id = null;
                const startPolling = () => {
                    if (id !== null || document.hidden) return;
                    id = setInterval(() => {
                        // Skip polling while the tab or document is hidden.
                        if (document.hidden || topologyContainer.offsetParent === null) return;
                        fetchGraph();
                    }, TOPOLOGY_REFRESH_MS);
                };
                const stopPolling = () => {
                    if (id !== null) {
                        clearInterval(id);
                        id = null;
                    }
                };
                const handleVisibilityChange = () => {
                    if (document.hidden) {
                        stopPolling();
                    } else {
                        if (topologyContainer.offsetParent !== null) fetchGraph();
                        startPolling();
                    }
                };
                startPolling();
                document.addEventListener('visibilitychange', handleVisibilityChange);
                return () => {
                    stopPolling();
                    document.removeEventListener('visibilitychange', handleVisibilityChange);
                };
            }, [auto, fetchGraph]);

            useEffect(() => {
                let resizeTimer = null;
                const measure = () => setSize({
                    w: topologyContainer.clientWidth || 1000,
                    h: topologyContainer.clientHeight || 520,
                });
                const handleResize = () => {
                    if (resizeTimer !== null) clearTimeout(resizeTimer);
                    resizeTimer = setTimeout(() => {
                        resizeTimer = null;
                        measure();
                    }, 150);
                };
                measure();
                window.addEventListener('resize', handleResize);
                return () => {
                    if (resizeTimer !== null) clearTimeout(resizeTimer);
                    window.removeEventListener('resize', handleResize);
                };
            }, []);

            // Expose refresh / auto-toggle to the external toolbar controls.
            useEffect(() => {
                _topologyApi = {
                    refresh: fetchGraph,
                    setAuto,
                    rerenderLocale: () => setLocaleRevision(revision => revision + 1),
                };
                return () => { _topologyApi = null; };
            }, [fetchGraph]);

            useLayoutEffect(() => {
                const controls = topologyContainer.querySelector('.react-flow__controls');
                if (!controls) return;
                controls.setAttribute('aria-label', gatewayI18n.t('topology:controls.groupLabel'));
                const labels = [
                    ['.react-flow__controls-zoomin', 'topology:controls.zoomInAction'],
                    ['.react-flow__controls-zoomout', 'topology:controls.zoomOutAction'],
                    ['.react-flow__controls-fitview', 'topology:controls.fitViewAction'],
                    ['.react-flow__controls-interactive', 'topology:controls.toggleInteractivityAction'],
                ];
                labels.forEach(([selector, key]) => {
                    const button = controls.querySelector(selector);
                    if (!button) return;
                    const label = t(key);
                    button.setAttribute('aria-label', label);
                    button.setAttribute('title', label);
                });
            }, [graph, localeRevision]);

            const onNodeClick = useCallback((_evt, node) => {
                const raw = ((graph && graph.nodes) || []).find(n => n.id === node.id);
                if (!raw) return;
                if (raw.type === 'model') {
                    setSelectedModel(raw.id);
                    setDetail({ kind: 'model', node: raw });
                } else if (raw.type === 'provider') {
                    setSelectedModel(null);
                    setDetail({ kind: 'provider', node: raw });
                } else {
                    setSelectedModel(null);
                    setDetail(null);
                }
            }, [graph]);

            const onPaneClick = useCallback(() => {
                setSelectedModel(null);
                setDetail(null);
            }, []);

            const styled = useMemo(
                () => topologyBuildGraph(React, graph, selectedModel, size),
                [React, graph, selectedModel, size, localeRevision]
            );

            if (error) {
                return h('div', { className: 'topology-error' },
                    h('div', {role: 'alert'}, t(error.summaryKey, error.summaryValues)),
                    error.rawDetail
                        ? h('div', {lang: 'und', dir: 'auto'}, error.rawDetail)
                        : null,
                    error.requestId
                        ? h('div', {lang: 'und', dir: 'auto'}, t('topology:status.requestId', {id: error.requestId}))
                        : null,
                    h('button', { onClick: fetchGraph }, t('topology:status.retryAction')));
            }

            return h('div', { className: 'topology-body' },
                h('div', { className: 'topology-flow' },
                    graph
                        ? h(ReactFlow, {
                            nodes: styled.nodes,
                            edges: styled.edges,
                            nodesDraggable: false,
                            minZoom: 0.2,
                            onNodeClick,
                            onPaneClick,
                            attributionPosition: 'bottom-right',
                        }, h(Background, null), h(Controls, {
                            'aria-label': gatewayI18n.t('topology:controls.groupLabel'),
                        }))
                        : h('div', { className: 'topology-loading' }, t('topology:status.loading'))
                ),
                detail ? topologyDetailPanel(React, detail, () => { setDetail(null); setSelectedModel(null); }) : null
            );
        }

        async function loadTopology(activationContext = null) {
            ensureTopologyStylesLoaded();
            // Mount once; subsequent activations just trigger a refresh so the
            // viewport and any selected chain survive tab switches.
            if (_topologyMounted) {
                if (_topologyApi) _topologyApi.refresh();
                return;
            }
            topologyContainer.textContent = gatewayI18n.t('topology:status.loading');

            let bundle;
            try {
                bundle = await import('/static/vendor/topology.bundle.mjs');
                if (!isActivationCurrent(activationContext)) return;
            } catch (bundleError) {
                if (!isActivationCurrent(activationContext)) return;
                console.error('Topology bundle load failed:', bundleError);
                showTopologyFatalError('topology:status.bundleFailed', bundleError.message, loadTopology);
                return;
            }

            const { React, createRoot, ReactFlow, Background, Controls } = bundle;
            topologyContainer.replaceChildren();
            const mountEl = document.createElement('div');
            mountEl.style.width = '100%';
            mountEl.style.height = '100%';
            topologyContainer.appendChild(mountEl);

            _topologyRootInstance = createRoot(mountEl);
            _topologyRootInstance.render(
                React.createElement(TopologyApp, { React, ReactFlow, Background, Controls })
            );
            _topologyMounted = true;
        }

        refreshButton.addEventListener('click', () => {
            if (_topologyApi) _topologyApi.refresh(); else loadTopology();
        });
        if (autoRefreshInput) {
            autoRefreshInput.addEventListener('change', () => {
                if (_topologyApi) _topologyApi.setAuto(autoRefreshInput.checked);
            });
        }
        return {
            load: loadTopology,
            rerenderLocale: () => _topologyApi?.rerenderLocale(),
        };
    }

    global.gatewayTopology = Object.freeze({mount});
})(window);
