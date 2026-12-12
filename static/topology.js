document.addEventListener('DOMContentLoaded', () => {
    'use strict';

    const { bootstrapRoleUI } = window.gatewayAuth;
    const i18n = window.gatewayI18n;

    Theme.attachToggle('darkModeToggle');

    let unsubscribeLocale = null;
    let topologyGraph = null;

    window.addEventListener('beforeunload', () => unsubscribeLocale?.());

    Promise.all([bootstrapRoleUI(), i18n.ready, window.gatewayNav?.ready].filter(Boolean)).then(() => {
        topologyGraph = window.gatewayTopology.mount({
            container: document.getElementById('topology-container'),
            refreshButton: document.getElementById('topologyRefreshButton'),
            autoRefreshInput: document.getElementById('topologyAutoRefresh'),
        });
        unsubscribeLocale = i18n.subscribe(() => topologyGraph.rerenderLocale());
        void topologyGraph.load();
    }).catch(() => undefined);
});
