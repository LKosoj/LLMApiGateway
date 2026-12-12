/* Общие адреса и ссылки между страницами: карточки провайдера и модели,
 * Активность с фильтром, Квота. Карточки доступны только master, поэтому
 * страницы вызывают эти функции лишь для master. Тексты ссылок задают сами страницы. */
(function (global) {
    'use strict';

    const ACTIVITY = '/v1/ui/activity';
    let gatewayModelsPromise = null;

    function providerUrl(name) {
        return `/v1/ui/provider?name=${encodeURIComponent(name)}`;
    }

    function modelUrl(name) {
        return `/v1/ui/model?name=${encodeURIComponent(name)}`;
    }

    // Имена параметров — те же, что читает static/activity.js (filtersFromUrl).
    function activityUrl(params) {
        const query = new URLSearchParams();
        Object.entries(params).forEach(([key, value]) => {
            if (value !== null && value !== undefined && value !== '') query.set(key, String(value));
        });
        return `${ACTIVITY}?${query.toString()}`;
    }

    function link(text, href, className) {
        const anchor = document.createElement('a');
        anchor.href = href;
        anchor.textContent = text;
        if (className) anchor.className = className;
        return anchor;
    }

    // Имена gateway-моделей из /v1/models (один запрос на страницу). Ошибку не глотаем:
    // вызывающий решает, что показать, а повторный вызов пробует снова.
    function loadGatewayModels(apiFetch) {
        if (!gatewayModelsPromise) {
            gatewayModelsPromise = apiFetch('/v1/models')
                .then(async (response) => {
                    if (!response.ok) throw new Error(`HTTP ${response.status}`);
                    const body = await response.json();
                    return new Set((body.data || []).map((item) => item.id));
                })
                .catch((error) => {
                    gatewayModelsPromise = null;
                    throw error;
                });
        }
        return gatewayModelsPromise;
    }

    global.gatewayLinks = { providerUrl, modelUrl, activityUrl, link, loadGatewayModels };
})(window);
