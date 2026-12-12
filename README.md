# Отказоустойчивый персональный LLM Gateway

[English version](README_EN.MD)

---
<div align="center" style="text-align: center;">
 <img alt="LLM Gateway" src="https://img.shields.io/badge/LLM-Gateway-blue?style=flat" />&nbsp;
 <a href="https://openrouter.ai"><img alt="OpenRouter" src="https://img.shields.io/badge/OpenRouter-AI-blue?style=flat" /></a>
 &nbsp;
 <a href="https://www.paypal.com/donate/?business=G47L9N4UW8C2C&no_recurring=1&item_name=Thank+you+%21%21%21&currency_code=USD"><img alt="Download" src="https://img.shields.io/badge/Donate-😊-yellow?style=flat" /></a>
 <br>
 <a href="https://cline.bot/"><img alt="Cline" src="https://img.shields.io/badge/Cline-AI Coder-blue?style=flat" /></a>
 <a href="https://roocode.com/"><img alt="RooCode" src="https://img.shields.io/badge/RooCode-AI Coder-blue?style=flat" /></a>
 
</div>
<br>
 
Этот проект представляет собой персональный LLM Gateway, который позволяет разработчикам использовать LLM от разных провайдеров с такими возможностями, как отказоустойчивость, балансировка нагрузки между моделями, кастомизация запросов к моделям, повторные попытки вызова и многое другое.
LLM Gateway работает локально как OpenAI-совместимый LLM API-провайдер с расширенной поддержкой fallback-моделей на случай ошибок ответа.
Его можно использовать с кодовыми агентами вроде Cline и RooCode или со своими приложениями как обычный OpenAI-совместимый LLM API-провайдер.

## Возможности

- **Отказоустойчивость**: автоматически переключается на альтернативные модели, если основная модель недоступна.
- **Порядок провайдеров в OpenRouter**: позволяет задавать порядок провайдеров, через которых маршрутизирует OpenRouter.
- **Ротация моделей**: при необходимости циклически переключает доступные модели для каждого API-ключа, распределяя нагрузку и стоимость между провайдерами.
- **Гибкая конфигурация**: позволяет настраивать последовательности fallback и правила ротации для каждой модели.
- **Пользовательские параметры LLM**: позволяет задавать произвольные параметры запроса для любой модели.
- **Статистика использования**: отслеживает стоимость и расход токенов по часам, дням, неделям и месяцам. Отдельно суммируется поле `cost_saved` — экономия за счёт prompt-caching (если upstream возвращает `usage.cost_saved`/`saved_cost`, значение берётся как есть; иначе gateway делает консервативную оценку из `cached_tokens` и подразумеваемой ставки за prompt-токен).
- **Оценка токенов при обрыве стрима**: если провайдер не прислал финальный `usage`-блок (stream cancelled client-side, timeout и т.п.), gateway дооценивает `prompt_tokens`/`completion_tokens`/`reasoning_tokens` локально через `tiktoken` и помечает запись в БД флагом `is_estimated=1`. В UI такие записи показываются значком `≈` в колонке `Estimated`.
- **Retry-After + jitter**: при ретраях gateway уважает заголовок `Retry-After` downstream-ответа (delta-seconds или HTTP-date, clamp до 120с); иначе применяет к настроенному `retry_delay` jitter ±25%, что сглаживает thundering-herd при одновременных сбоях.
- **Когда не ретраить**: если `Retry-After` больше 10 секунд, gateway не ждёт и сразу переходит к следующей модели цепочки. Ответы `400`, `401`, `403`, `404`, `422` не повторяются на той же модели (смена ключа при rate-limit и понижение `tool_choice` по-прежнему выполняются раньше); в режиме `use_provider_order_as_fallback` gateway переходит к следующему sub-провайдеру. Если клиент отключился во время паузы между ретраями, цепочка прекращается без новых попыток (статус `499`).
- **Временный cooldown upstream-ключа**: если chat-модель в fallback-цепочке получает временный сбой доступности (`429`, `5xx`, timeout/connect, `overloaded`, `rate_limit`, `try again later`), gateway помечает конкретный upstream API-ключ для пары `provider/model` в in-memory cooldown и в следующих запросах выбирает другой доступный ключ без лишнего downstream-вызова. Если сбой относится к rate-limit-классу (`429`, дневная квота, наблюдаемый `remaining == 0` из `x-ratelimit-*`-заголовков) и у провайдера настроено несколько ключей, gateway переключается на следующий доступный ключ немедленно — ещё внутри текущего запроса, тем же правилом и без паузы между попытками. Такие переключения не расходуют `retry_count` модели (их предел равен числу ключей-кандидатов), каждая попытка с отдельным ключом даёт отдельную запись в `attempts[]`, а общий бюджет `max_total_attempts` продолжает действовать поверх. Для большинства временных сбоев cooldown фиксированный — 10 минут; `429` и ошибки дневной квоты используют отдельную эскалационную схему (см. ниже). Метка хранится в памяти процесса и сбрасывается при рестарте.
- **Короткая пауза при перегрузке**: HTTP `429`/`503` с явным сообщением о перегрузке сервера или ограничении одновременных запросов получает паузу 15 секунд; положительный `Retry-After` может её увеличить. Такая ошибка не повышает ступень исчерпания квоты и не используется для обнаружения лимитов. Обычные `429` и явно исчерпанные дневные/месячные квоты сохраняют прежнюю обработку.
- **Эскалация cooldown при 429 и дневных квотах**: одиночный `429` даёт короткий transient cooldown в 90 секунд; при повторных «истощениях» ключа в скользящем окне 24 часа cooldown идёт по лестнице 120с → 600с → 3600с → 86400с. `429`, пришедший, пока ключ уже на паузе (повтор внутри запроса или параллельный запрос), ступень не повышает. Успешный запрос через этот ключ или успешная проверка здоровья (кнопка на странице failures) обнуляет лестницу: следующий `429` снова даёт только 90 секунд. Заголовок `Retry-After` от провайдера в этой ветке работает как нижняя граница и никогда не сокращает cooldown. Ошибки дневной квоты (маркеры вроде `daily`/`quota`/`exhausted` в тексте ошибки) блокируют ключ до полуночи UTC; здесь, наоборот, `Retry-After` от провайдера полностью переопределяет расчёт. Лимиты, упомянутые в тексте ошибки (rpm/tpm/rpd/tpd), распознаются и запоминаются отдельно для каждого upstream-ключа. Если провайдер сам пишет в `429`, когда сбросится лимит (z.ai, код `1308`: «Your limit will reset at 2026-12-06 10:03:25», время пекинское, UTC+8), ключ блокируется ровно до этого момента — вместо лестницы и дневной квоты; уже прошедшее время игнорируется.
- **Cooldown при отказе в доступе (`401`/`403`)**: отказ в доступе — отозванный или неверный ключ, модель вне тарифа, закрытый регион — не относится к классу временных сбоев, поэтому penalty за него не начисляется. Тем не менее gateway ставит паре `(provider, model, upstream key)` тот же фиксированный cooldown на 10 минут и помечает health ключа как `invalid`: без cooldown отвергнутая цель остаётся первой в fallback-цепочке и вызывается заново на каждом запросе. На вкладке **Statistics → Fallback → Chains** такая цепочка сразу, без раскрытия карточки, показывает плашку «Доступ запрещён — модель в кулдауне: `provider/model`», а бейдж самой попытки (`401`/`403`) подсвечивается отдельным цветом. Cooldown отсчитывается от последней неудачной попытки, а любой успешный ответ того же `(provider, model, upstream key)` снимает его немедленно — включая успех локального retry внутри того же запроса, который выполняется тем же ключом и поэтому cooldown не проверяет.
- **Upstream routing state**: gateway ведёт in-memory состояние по `(provider, model, upstream key)`: read-only health (`healthy`/`invalid`/`error`), время последней проверки, последнюю ошибку, cooldown, RPM/RPD/TPM/TPD ledger и быстрые агрегаты success/latency/error. Это не меняет публичный `/health`; данные доступны master-пользователю через API и UI статистики. Дополнительно gateway читает заголовки `x-ratelimit-*` в ответах Groq, Cerebras и OpenRouter и пишет наблюдаемые limit/remaining/reset в тот же реестр по `(provider, model, key)`; когда `remaining` достигает 0, ключ автоматически блокируется до reset и разблокируется после него. Значения видны в `GET /v1/api/upstream-status` как `observed_limits` и `cooldown_escalation_level`.
- **Безопасные ошибки для клиента и attempts trail**: текст upstream-ошибки, попадающий в тело финального ответа клиенту, всегда очищается от секретов (`Bearer`/`Basic`/`Token`/`ApiKey`, ключи вида `sk-`/`gsk_`/`lgk_`/`AIza...`, JWT, URL с учётными данными) и обрезается до 240 символов. Финальный `503` при исчерпании всей fallback-цепочки дополнительно содержит `attempts[]` — провайдер, модель, анонимизированный алиас upstream-ключа (`key1`/`key2`…), `error_class` и `http_status` по каждой попытке — и `retry_after_seconds`: реальный минимальный остаток cooldown среди опробованных upstream-ключей (то же значение продублировано в заголовке `Retry-After`).
- **Причина HTTP-ошибки при потоковом запросе**: шлюз сохраняет HTTP-код и текст ответа провайдера в логах и в `fallback_events.error_message` (виден в деталях попытки в статистике). Для диагностики читаются первые 4096 байт в пределах существующего лимита чтения; ключи и токены скрываются существующей обработкой, текст сокращается до 240 символов. Неполный ответ помечается `[truncated]`. Эти сведения не меняют правила повторов и выбора следующей модели.
- **Failover на «пустой» HTTP-200 ответ**: если non-streaming ответ провайдера технически успешен, но пуст (`empty_completion`) или провайдер проигнорировал `response_format: json_object`/`json_schema` (`format_ignored`), gateway сразу переходит к следующей модели в цепочке — без cooldown и штрафа для ключа, так как это диагностируется как сбой поведения модели, а не ключа/провайдера. Класс ошибки виден в `attempts[].error_class`. Ответы, где есть только `reasoning_content`/`thinking`, но нет `content`, при обычном завершении пустыми не считаются — кроме случая, когда запрошен `response_format: json_object`/`json_schema`: клиенту всё равно нужен JSON в `content`, поэтому такой ответ по-прежнему помечается как `empty_completion`.
- **Рассуждения без ответа при исчерпании токенов**: в обычном, непотоковом ответе непустые `reasoning_content`/`thinking` больше не скрывают отсутствие текста, если причина завершения — `length` или `max_tokens`. Без текста и вызова инструмента такой ответ считается `empty_completion`, и используется следующая модель существующей цепочки без паузы или штрафа ключу. Обычное завершение рассуждений, отказ модели и вызов инструмента сохраняют прежнюю обработку. Потоковый ответ передаётся как прежде: переключения модели после начала передачи нет.
- **Tool-call rescue**: опциональный (по умолчанию выключен) флаг `tool_call_rescue` на fallback-правиле распознаёт 4 текстовых диалекта tool-вызовов — секции Kimi (`<|tool_calls_section_begin|>`), `<function=NAME>{json}</function>`, `<tool_call>{json}</tool_call>` и «голый»/```json-обёрнутый JSON, строго совпадающий с объявленной схемой инструмента — и конвертирует их в структурные `tool_calls` с `finish_reason="tool_calls"`, попутно чиня аргументы под JSON Schema инструмента (снимает двойное JSON-кодирование, приводит строку к массиву/объекту только если этого требует схема). Нераспознанный диалект в non-streaming режиме триггерит failover (`unparsed_tool_call_dialect`); в streaming режиме используется hold-окно до 256 символов с синтезом `delta.tool_calls` на лету, а при неудаче разбора текст передаётся клиенту как есть (failover здесь уже невозможен — заголовки отправлены). Для нативных Anthropic-провайдеров rescue никогда не применяется. Включается чекбоксом в веб-редакторе Fallback Rules.
- **Проверка ответа по JSON-схеме**: опциональный флаг `validate_response_schema` (по умолчанию выключен) на fallback-правиле или пуле `upstream_model_pools` проверяет ответ модели по схеме из `response_format` запроса; не прошедший проверку ответ (`schema_mismatch`) переводит запрос на следующую модель цепочки. Включается чекбоксом в веб-редакторе Fallback Rules.
- **Фильтрация fallback-кандидатов по возможностям модели**: поля fallback-правила `supports_vision`, `supports_tools` (`true`/`false`/не задано) и `context_window` (> 0, если задано) заранее отсеивают заведомо несовместимых кандидатов цепочки — например, запрос с изображениями или tools пропускает модели без соответствующей поддержки, а запрос, чья оценка размера (токены запроса + резерв под ответ) превышает `context_window`, пропускает слишком маленькие модели. Если не осталось ни одного кандидата, gateway возвращает `422` с `code=no_capable_model` и списком отфильтрованных кандидатов с причиной. Незаполненные поля gateway автозаполняет сам: сначала из каталога `/models` самого провайдера, иначе из публичного каталога OpenRouter — и материализует значения прямо в `models_fallback_rules.json`, помечая их служебным полем `capabilities_autofilled`. Ручные значения никогда не затираются; поля ручного ввода показываются в веб-редакторе Fallback Rules только там, где автозаполнение не сработало, а автозаполненные поля отображаются read-only бейджем «значение + источник» с кнопкой «Изменить».
- **Глобальный retry-бюджет**: в fallback-правиле можно задать поле `max_total_attempts` — предел на общее число попыток по всей цепочке, а не только на per-model `retry_count`. Если бюджет исчерпан, цепочка останавливается, даже если следующие модели ещё не попробованы. В UI поле доступно в блоке настроек chat-модели как `Max Total Attempts (chain budget)`.
- **Безопасная диагностика fallback**: dynamic penalty после `429`/`5xx` включается только явно на конкретном fallback-правиле и не меняет порядок маршрутов скрыто. Диагностические заголовки `X-Routed-Via` и `X-Fallback-Attempts` отключены по умолчанию и включаются через `ROUTING_DIAGNOSTIC_HEADERS=true`.
- **Проверка моделей на startup**: при старте gateway опционально ходит в `/models` каждого провайдера из `providers.json` и сверяет ответ с тем, что указано в fallback-/operation-правилах. Operation-маршруты с абсолютным `target_path` (`http(s)://…`) не проверяются: запрос уходит мимо `baseUrl` провайдера, и его `/models` тут ничего не говорит. Режим задаётся `VERIFY_MODELS_ON_STARTUP=off|warn|strict`: `warn` (по умолчанию) логирует отсутствующие модели как предупреждения, `strict` прерывает startup, `off` полностью отключает проверку.
- **Рейтинг бесплатных OpenRouter-моделей**: если настроен официальный провайдер `openrouter` и его API-ключ, gateway каждые 8 часов анализирует бесплатные text-модели OpenRouter. Для scoring можно указать несколько OpenRouter-ключей через запятую: при каждом запросе к OpenRouter выбирается следующий непустой ключ по round-robin. При изменении списка eligible-моделей выполняется полный скоринг по всем eligible-моделям без ограничения количества; lite eval пропускается только для моделей, которые не прошли health probe. Если список не изменился — обновляются health/latency для всех моделей и догоняется lite eval для тех, кто восстановился после неудачного health probe. Итоговый score считается как `round((metadataScore + healthScore + latencyScore - instabilityPenalty) * 0.8 + liteEvalScore * 1.6)` — eval-тесты весят вдвое больше остальных метрик, чтобы модель с большим контекстом, но проваленными тестами не обгоняла модель с реально работающими навыками. Lite eval проверяет instruction following, tool-call JSON, Python code с unit tests, параметризованную арифметику и grounded QA с отказом от галлюцинаций. Результат отображается в read-only вкладке **OpenRouter Free** в `/v1/ui/rules-editor`; над рейтингом показана краткая расшифровка scoring-метрик. Кнопка `Run Full Eval` (или `POST /v1/openrouter/free-models/run`) запускает полную переоценку всех eligible моделей в фоне без ожидания следующего планового цикла; если переоценка уже идёт, endpoint возвращает `409`. Маршрутизация моделей пока не меняется автоматически.
- **Ручной eval fallback-моделей**: во вкладке **Fallback Eval** можно кнопкой запустить такой же lite eval по уникальным `provider/model` из настроенных `fallback_models` и `context_overflow_fallback`. Повторяющиеся цели схлопываются и показывают все gateway-модели, которые на них ссылаются. Если настроен официальный провайдер `openrouter` с API-ключом, gateway подтягивает OpenRouter catalog и сопоставляет metadata по basename модели: `openai/gpt-oss-120b:free` матчится с `gpt-oss-120b`; если для части целей metadata не нашлась, но есть известные OpenRouter-оценки других целей, используется медианный `metadataScore` из известных. Итоговый score считается как `round((metadataScore + healthScore + latencyScore - instabilityPenalty) * 0.8 + liteEvalScore * 1.6)` — eval-тесты весят вдвое больше остальных метрик, чтобы модель с большим контекстом, но проваленными тестами не обгоняла модель с реально работающими навыками; если OpenRouter не настроен или в запуске нет известных metadata-оценок, `metadataScore` остаётся 0. Lite eval запускается для всех доступных целей без ограничения количества. OpenAI-compatible fallback routes оцениваются через `/chat/completions`, native Anthropic routes — через `/v1/messages`; правила маршрутизации eval не меняет.
- **Virtual API keys**: помимо master-ключа `GATEWAY_API_KEY` теперь можно заводить отдельные виртуальные ключи через UI `/v1/ui/api-keys` (доступно только мастеру). Каждый ключ хранится в `db/api_keys.db` в открытом виде и имеет свой бюджет в USD, лимиты RPM/TPM и опциональный whitelist `allowed_models`. При исчерпании бюджета gateway отвечает `429`, при запрете модели — `403`. Виртуальные ключи могут авторизоваться через `Authorization: Bearer <lgk_...>` или `X-Api-Key`; в UI им доступны только **Docs**, **Usage Statistics** и **Quota**, без страниц администрирования. Master-ключ видит общий usage по всем обращениям. Если `budget_usd` не задан, бюджет не отслеживается.
- **Tool-schema compatibility shim**: перед отправкой запросов с `tools` downstream gateway автоматически нормализует JSON Schema-описания function-parameters (flattens `["string","null"]`, сворачивает `anyOf/oneOf` nullable-варианты в `nullable: true`, конвертирует draft-04 boolean `exclusiveMaximum/exclusiveMinimum` в draft-07 numeric, убирает `$schema`/`$id`/`$comment`). Это снимает характерные 400-ошибки на строгих OpenAI-compatible провайдерах и gRPC backends.
- **Empty-text-block shim**: перед отправкой downstream gateway убирает из сообщений пустые текстовые блоки `{"type": "text", "text": ""}`. Клиенты, приводящие каждое сообщение к OpenAI content parts, превращают в такой блок ассистентский ход, состоящий только из `tool_calls`, а строгие провайдеры (например `api.kimi.com`) отвечают на это `400 text content is empty`. Блоки с пробельным текстом не трогаются — они принимаются upstream. Сообщение, у которого после чистки не осталось ни одного блока, отправляется без изменений, если у него нет `tool_calls`: некорректный запрос должен отклонить провайдер, а не молча исправить gateway.
- **Выученное понижение forced `tool_choice`**: некоторые провайдеры принимают `tools`, но отклоняют требование обязательно вызвать инструмент — например compatible-mode эндпоинт alibaba отвечает `400 invalid_parameter_error` на `tool_choice: "required"` (и на объект с именем функции), пока модель работает в thinking mode, который у неё нельзя выключить. Получив такой отказ, gateway один раз повторяет ту же модель с `tool_choice: "auto"`, не тратя retry, и запоминает отказ для пары `(провайдер, модель)`: последующие запросы уходят сразу с `auto`, без заведомо провальной попытки. Понижение ослабляет запрос клиента, поэтому применяется только против upstream, который сам отклонил жёсткую форму; каждое применение пишется в лог, а выученный список виден в `GET /api/upstream-status` (поле `forced_tool_choice_unsupported`). Список живёт в памяти процесса и очищается при рестарте — тогда первый же отказ выучивается заново.
- **Выученный потолок `max_tokens`**: если upstream отвечает `400`/`422` с явным указанием максимума выходных токенов (OpenAI `Expected a value <= N`, Anthropic `max_tokens: X > N`, Groq/DeepSeek/vLLM и т.п.), gateway один раз повторяет ту же модель с лимитом, уменьшенным до `N` (поля `max_tokens`, `max_completion_tokens`, `max_output_tokens`; только если они есть в запросе и больше `N`, никогда не увеличивает), не тратя retry, и запоминает потолок для пары `(провайдер, модель)`: последующие запросы сразу уходят с уменьшенным лимитом. Ошибки переполнения контекста (`maximum context length ... requested ...`) потолком не считаются. Работает для всех моделей без настроек; применение пишется в лог, а потолок виден в `GET /v1/api/upstream-status` (поле `learned_output_token_cap`). Если позже придёт меньший потолок, запоминается меньший. Хранится в памяти процесса и сбрасывается при рестарте. Для Anthropic с extended thinking `thinking.budget_tokens` не меняется: если потолок не больше него, лимит не уменьшается и повтора нет.
- **Синтез терминального `data: [DONE]` в стриме**: часть OpenAI-совместимых провайдеров (например `minimax`) закрывает SSE-поток сразу после финального чанка с `finish_reason` и не присылает маркер `data: [DONE]`. Для gateway отсутствие терминала означает пустой или оборванный ответ, поэтому такой стрим завершался ошибкой `protocol` уже после того, как весь текст ушёл клиенту (в браузере это выглядело как `Streaming error: Load failed` после полностью отрисованного ответа). Теперь gateway дописывает маркер сам — но только если upstream действительно завершил генерацию, то есть прислал чанк с непустым `finish_reason`; каждый такой случай пишется в лог предупреждением. Поток, оборванный без `finish_reason`, по-прежнему считается сбоем, поэтому усечённый ответ никогда не выдаётся за полный.
- **Обрезка «мусора» после терминала стрима**: зеркальная проблема — часть провайдеров, наоборот, дописывает байты уже после маркера `data: [DONE]` (например `anymodel` на моделях `am/*` присылает маркер дважды подряд). По спецификации SSE поток заканчивается на терминале, поэтому всё, что идёт после него, gateway расценивал как нарушение протокола и отвечал `502 Upstream response failed protocol validation` — снова уже после того, как клиент получил полный ответ. Теперь такие байты не пересылаются клиенту, а факт отброса пишется в лог предупреждением с количеством байт. Само содержимое ответа не меняется: обрезается только хвост за терминалом.
- **Fusion-ансамбли**: отдельная gateway-модель (например `llmgateway/fusion-quality`), которая внутри запускает «панель» из нескольких моделей параллельно, затем модель-судья формирует структурный разбор (согласия, расхождения, инсайты по моделям, слепые зоны), а главная модель компилирует единый финальный ответ из ответов панели и разбора, не выбирая одного победителя. Снаружи это обычный вызов `/v1/chat/completions`. Панель и роли (`main_model`, `judge_model`) задаются как пары `provider/model`, поэтому в панель можно ставить как модели любых настроенных провайдеров напрямую, так и сам gateway, зарегистрированный как обычный провайдер. Настраивается во вкладке **Fusion** редактора конфигурации или в `models_fusion_rules.json`.
- **Router-модели**: отдельная gateway-модель (например `llmgateway/router`), которая выбирает одну цель из явного allowlist. По истории инструментов Router напрямую отправляет явные ошибки в единственную `premium`-цель, а успешные тесты после изменения файлов — в единственную `cheap`-цель; `free` напрямую не выбирается. Если сигнал неоднозначен или подходящая цель не определена однозначно, выбор делает настроенная selector-модель из `models_fallback_rules.json`. Цель может быть полной gateway chat-моделью с её обычной fallback-цепочкой или конкретной позицией внутри fallback-цепочки, после которой gateway продолжит fallback с оставшихся элементов. Настраивается во вкладке **Router** редактора конфигурации и хранится в `models_router_rules.json`; Router не подбирает модели вне конфигурации и не использует молчаливую замену при невалидном выборе selector.


## Эндпоинты gateway

  - `/v1/models` - аналог v1, возвращает список доступных моделей. Для gateway-моделей, описанных в chat/embeddings/rerank/images/audio_speech/audio_transcriptions/pdf/web rules, ответ дополнительно включает `capabilities`, а также нормализованную metadata-разметку `type` и `architecture`, объединённые из соответствующих секций. Если запрос приходит в Anthropic-формате, endpoint сохраняет совместимое Anthropic-поле `type: "model"`, а gateway-маркер назначения модели отдаёт в дополнительном поле `gateway_type` вместе с теми же `capabilities` и `architecture`.
  - `/v1/chat/completions` - OpenAI-совместимый API, который маршрутизирует вызовы к другим провайдерам и использует fallback в случае ошибок. Playground включает простой Chat-режим для этого endpoint: он хранит локальный контекст до 20 сообщений и умеет сбрасывать историю кнопкой `Reset chat`. В выпадающем списке моделей доступны Fusion-ансамбли (помечены `· Fusion`) и Router-модели из `models_router_rules.json`. Для Fusion показывается чекбокс `include_details`, а под ответом ассистента раскрывается блок с разбором судьи и ответами панели; Router-ответ дополнительно содержит JSON-поле `router` с выбранной целью.
    - Обрыв потока: если upstream закрыл поток без завершающего события (OpenAI — `finish_reason` или `[DONE]`, Anthropic — `stop_reason`/`message_stop`), gateway не выдаёт его за успешный ответ, а отдаёт клиенту ошибку `upstream_stream_truncated` (OpenAI: error-chunk без `[DONE]`; Anthropic: `event: error`; Responses: `response.failed` и `[DONE]`). Списывается частичная стоимость (оценка prompt + уже полученный текст), как при отключении клиента. Обрыв нативных потоков Anthropic→Anthropic и OpenAI→OpenAI не отслеживается.
    - Если посреди потока пришёл кадр-ошибка (любой, например `mixed_script_word`), фильтры потока (спасение tool calls, удаление `<think>`, снятие JSON-обёртки) сначала отдают придержанный текст, затем ошибку; после неё клиенту больше ничего не отправляется, в том числе `[DONE]`.
    - Кадры рассуждений (`reasoning`, `reasoning_content`, `reasoning_details`) сразу отпускают поток к клиенту. Пока поток ещё неясен (пустые кадры или текст, похожий на ошибку провайдера), он держится в буфере не больше `STREAM_EVENT_MAX_BYTES`; превышение — сбой модели `stream_probe_overflow` и переход к следующей модели fallback-цепочки.
  - `POST /v1/embeddings` - OpenAI Embeddings-совместимый API. Принимает поля `model`, `input`, `encoding_format`, `dimensions`, проксирует запрос в downstream provider согласно rules из `models_operation_rules.json`; несколько routes для одной gateway-модели используются как ordered fallback chain. Каждый route сначала отрабатывает собственные `retry_count`/`retry_delay`; после любой HTTP-ошибки провайдера или ошибки проверки accounting-данных конкретного route endpoint пробует следующий route до начала terminal commit. Rotation не поддерживается.
  - `POST /v1/rerank` - Rerank API. Принимает поля `model`, `query`, `documents` (`list[str]`), `top_n`, `return_documents`, маппит `query -> text_1` и `documents -> text_2`, отправляет запрос в `target_path` (по умолчанию `"/score"`); несколько routes для одной gateway-модели используются как ordered fallback chain. Каждый route сначала отрабатывает собственные `retry_count`/`retry_delay`; следующий route пробуется после любой HTTP-ошибки провайдера, невалидного downstream rerank response или ошибки проверки accounting-данных конкретного route до начала terminal commit. По умолчанию успешный downstream-ответ нормализуется к формату `{"data": [{"index": int, "score": float, "document"?: str}]}`. Если route-поле `response_output_format` задано как `jina_results`, gateway возвращает Jina-style формат `{"results": [{"index": int, "relevance_score": float, "document"?: str}]}`. Если `target_path` задан как абсолютный `http(s)` URL, gateway использует его как готовый downstream URL вместо склейки с `provider.baseUrl`. Для NVIDIA rerank-маршрутов gateway автоматически использует нативный payload `{"query":{"text": ...}, "passages":[{"text": ...}]}`. Для rerank-сервисов, которые ждут `{"query": ..., "texts": [...]}` и возвращают `{"scores": [...]}`, route можно настроить через `request_format: "query_texts"` и `response_format: "scores"`; gateway сопоставит score с исходным индексом документа и отсортирует результаты по score. Параметр `top_n` дополнительно обрезает список результатов, а `return_documents=true` возвращает исходные документы клиента по `index` или позиции.
  - `POST /v1/images` и `POST /v1/images/generations` - OpenAI Images generation-совместимые endpoint'ы. Они принимают JSON payload с `model`, `prompt` и параметрами генерации; несколько routes для одной gateway-модели используются как ordered fallback chain. Каждый route сначала отрабатывает собственные `retry_count`/`retry_delay`, а следующий route пробуется после любой HTTP-ошибки провайдера или `503` gateway-уровня, включая downstream error status, сетевые ошибки, невалидный JSON или невалидный image response. Rotation и streaming не поддерживаются. По умолчанию route работает как OpenAI-compatible passthrough, но при необходимости может использовать mapping-based adapter через поля `request_format`, `response_format`, `request_mapping` и `response_mapping`.
  - `POST /v1/images/edits` - OpenAI Images edits-совместимый endpoint. Поддерживает как JSON body с `images`, так и `multipart/form-data` с файлами `image` / `image[]` (до 16 изображений) и одной необязательной `mask`, подменяет `model` на route-модель; несколько routes для одной gateway-модели используются как ordered fallback chain после любой HTTP-ошибки провайдера или `503` gateway-уровня. Rotation не поддерживается, `stream=true` явно возвращает ошибку. По умолчанию JSON клиента уходит downstream как JSON, а multipart — как multipart; если edit-route задаёт `request_format: "openai_images_multipart"`, JSON body клиента конвертируется в downstream `multipart/form-data` для моделей, которые не принимают image edit JSON. Для downstream API с несовместимым wire-format, например NVIDIA image endpoints, edit-route тоже можно перевести на mapping-based adapter без изменения публичного OpenAI-совместимого API gateway.
  - Для обоих image endpoint'ов (генерация и редактирование) gateway всегда отдаёт картинки в `b64_json`, как OpenAI-модели: если провайдер вернул картинку ссылкой (`url` без `b64_json`, например a6 для `nano-banana-3`, у которого ссылка живёт 5 часов), gateway скачивает её через безопасный fetch (только публичные адреса, ограничение размера) и дописывает `b64_json`, оставляя остальные поля ответа. Клиенты на Vercel AI SDK (например, Cherry Studio) без этого падают с `Type validation failed`. Если клиент сам запросил `response_format: "url"`, ответ провайдера не меняется. Если скачать картинку не удалось, route считается упавшим (`503`) и gateway переходит к следующему route. Так же считается упавшим ответ провайдера без списка `data`, даже с HTTP 200: routerai, например, отвечает 200 с телом `{"error": {...}}`; текст ошибки провайдера пишется в лог перехода на следующий route.
  - `POST /v1/audio/speech` - OpenAI Audio Speech-совместимый endpoint. Принимает JSON с `model`, `input`, `voice`, `response_format`, `speed` и другими OpenAI-style параметрами, подменяет `model` на route-модель из секции `audio_speech` и возвращает raw audio bytes с downstream `content-type`. Fallback/rotation не поддерживаются; для одного route доступны только `retry_count` и `retry_delay`, а `stream=true` возвращает явный `400`.
  - `GET /v1/audio/voices` - список голосов для TTS. С query-параметром `model` возвращает голоса одной gateway-модели; без `model` возвращает общий JSON вида `gateway_model -> voices[]` по всем доступным моделям из `audio_speech` с учётом `allowed_models` virtual key. Gateway нормализует ответы downstream `voices` / `preset_voices` / `custom_voices`; если downstream отдаёт у голоса поле `model`, gateway фильтрует catalog по route-модели выбранной gateway-модели. Gateway добавляет известные `gender` и `language` для встроенных голосов Silero, а неизвестные голоса отдаёт только с понятными `id`, `name` и `source`.
  - `POST /v1/audio/transcriptions` - OpenAI Audio Transcriptions-совместимый endpoint. Принимает `multipart/form-data` с полями OpenAI-style (`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, `timestamp_granularities[]` и т.д.), подменяет `model` на route-модель из `models_operation_rules.json`; несколько routes для одной gateway-модели используются как ordered fallback chain. Каждый route сначала отрабатывает собственные `retry_count`/`retry_delay`, а следующий route пробуется после любой HTTP-ошибки провайдера или `503` gateway-уровня. Rotation не поддерживается, `stream=true` явно возвращает ошибку. По умолчанию route работает как OpenAI-compatible multipart passthrough, но `request_format: "nvidia_riva_grpc"` переключает только downstream transport: gateway по-прежнему принимает OpenAI-style multipart, а внутрь отправляет запрос в NVIDIA Riva gRPC / API Catalog. Для NVIDIA route неподдерживаемые OpenAI-поля клиента тихо игнорируются, а не ломают запрос. JSON-ответы gateway проксирует как JSON, а text/srt/vtt-подобные ответы возвращает как есть, чтобы сохранялась совместимость с официальным OpenAI SDK.
  - `POST /v1/audio/diarize` - диаризация (определение, кто и когда говорил). Принимает `multipart/form-data` с `file`, `model` и опциональными `response_format` (`json` или `rttm`) и `min_duration`, подменяет `model` на route-модель из секции `audio_diarizations` и возвращает ответ downstream как есть: JSON со списком сегментов `speaker`/`start`/`end` или RTTM-текст. Routes работают как fallback chain, как у transcriptions.
  - `POST /v1/pdf/convert`, `POST /v1/pdf/jobs`, `GET /v1/pdf/jobs/{job_id}`, `GET /v1/pdf/jobs/{job_id}/result`, `GET /v1/pdf/jobs/{job_id}/download/{artifact}` - gateway API для PDF-конвертера. `convert` и `jobs` принимают `multipart/form-data` с `file`, `model` и параметрами converter-сервиса, включая `target_language` для перевода перед сборкой DOCX/MD; `model` используется только для выбора gateway route и не отправляется downstream. Job status/result/download требуют `model` в query string, чтобы сохранить такую же проверку доступа по virtual key. Задача PDF привязана к ключу, который её создал: статус, результат и артефакты (`GET /v1/pdf/jobs/{job_id}`, `/result`, `/download/...`) доступны только тому же виртуальному ключу, а задачи master-ключа — только master. Для чужой или неизвестной задачи gateway отвечает `404`, не обращаясь к конвертеру. Задачи, созданные до обновления gateway, тоже возвращают `404` — их нужно создать заново.
  - `POST /v1/web/search` - сервис поиска. Принимает `model`, `query`, опциональные `max_results`, `num_queries`, `language`, а также Tavily-compatible поля `include_raw_content`, `read_model`, `include_domains`, `exclude_domains`, `include_images`. Ответ сохраняет текущий формат `data[]`; при `include_raw_content` каждый результат получает `raw_content`, скачанный через локальный `/v1/web/read` pipeline включая платные adapter fallback, а при `include_images` каждый результат получает `images[]` из поискового адаптера и/или read pipeline (пустой массив, если pipeline не извлёк картинки). Virtual key проверяется на поисковую модель и, если запрошен `raw_content`, на `read_model`. Секция `web_search` задаёт имя сервиса (`gateway_model_name`) и опциональный `query_model` — chat-модель gateway для расширения пользовательского запроса в несколько поисковых; исходный запрос пользователя всегда ищется первым, затем уникальные перефразы. По умолчанию включён free-first пул бесплатных движков (`WEB_FREE_SEARCH_ENABLED=true`, `WEB_FREE_SEARCH_ENGINES=bing,tavily_keyless,anysearch,youcom,firecrawl,keenable,ddg_html,hn`; `searxng` подключается опционально, `WEB_SEARCH_TAVILY_KEYLESS` отключает keyless Tavily, общий бюджет `WEB_FREE_SEARCH_BUDGET_SECONDS=12`): движки запускаются параллельно с проверкой релевантности (поддерживаются латиница, кириллица и CJK), дедупликацией и ранним выходом после кворума (`>= 2` релевантных движка обслуживают запрос без платных вызовов; ровно 1 дополняется одним платным адаптером; 0 переходят к платной цепочке). При `include_images=true` и наличии настроенных платных адаптеров запрос сразу идёт в платную цепочку, чтобы вернуть изображения. Платные встроенные адаптеры работают в фиксированном порядке: Proxy → Tavily → Jina → Z.AI (`PROXY_URL`, `TAVILY_API_KEY`, `JINA_API_KEY`, `ZAI_API_KEY`), с общим кэшем результатов (`WEB_SEARCH_CACHE_TTL_SECONDS=120`, `WEB_SEARCH_CACHE_MAX_ENTRIES=256`; биллинг не кэшируется). Если ни один поисковый движок не ответил (все упали, в cooldown или не уложились в бюджет), эндпоинт возвращает `503` с перечнем движков и типов ошибок (`All web search engines failed: bing: BotWallError, tavily: cooldown`) без текстов исключений; такой ответ не кэшируется и не списывается с бюджета. Если хотя бы один движок ответил без ошибки, но ничего не нашёл, возвращается `200` и пустой `data[]`. В hosted `web_search` для `/v1/responses` и в web-инструментах Fusion ошибка поиска передаётся модели текстом `web_search error: ...`, запрос не прерывается.
  - `POST /v1/web/read` - сервис чтения страницы по ссылке. Принимает `model`, `url`, опциональный `format`; проверяет virtual key только на `model` сервиса чтения. Секция `web_read` задаёт только имя сервиса. При `WEB_READ_SOCIAL_ENABLED=true` (по умолчанию) для постов X/Twitter (`x.com`, `twitter.com`) сначала пробуется бесплатный ридер `FxTwitter` (обходит login wall), а для тредов Reddit после прямого fetch пробуется архив `Arctic Shift` (дешевле браузера); для обычных публикаций при сбое соц-ридера продолжается цепочка. Если FxTwitter отдаёт статью, шлюз возвращает её заголовок и текст по ссылке на публикацию или по ссылке `x.com/<автор>/article/<ID публикации>`. Ссылка на конкретный комментарий Reddit возвращает публикацию, указанный комментарий и доступные ответы из Arctic Shift с проверкой раздела и публикации. Если указанный комментарий или текст по прямой ссылке на статью недоступен, шлюз возвращает `503`. Перед обращением к встроенным платным адаптерам gateway пытается keyless direct HTTP fetch: URL и каждый redirect-hop резолвятся заново, все адреса должны быть публичными, а TCP-connect закрепляется за проверенным IP (без API-ключей: для Medium сначала через Freedium mirror, затем исходный URL; `trafilatura` с сохранением links/images → fallback на встроенный HTML-парсер, извлечение PDF через `pdfminer`, субтитры YouTube через `youtube_transcript_api`). Для YouTube-ссылки единственным источником содержимого считаются субтитры: если транскрипт недоступен (в том числе когда YouTube блокирует IP gateway), запрос завершается ошибкой `503`, а не подменяется HTML-страницей видео; прокси для субтитров задаётся переменной `YOUTUBE_PROXY_URL`. Direct pipeline best-effort добирает изображения из markdown, HTML, `srcset`, OpenGraph/Twitter meta и JSON-LD в `images[]`, но не дописывает отсутствующие картинки в markdown-контент и не падает, если часть изображений не извлеклась. Если ни прямая загрузка, ни адаптеры ниже не дали текста и `WEB_READ_CLOAKBROWSER_ENABLED=true`, gateway делает последнюю локальную попытку (рендер занимает десятки секунд, поэтому идёт в самом конце): рендерит страницу через CloakBrowser и извлекает Markdown через `trafilatura` с сохранением inline-картинок прямо в тексте. По умолчанию локальный CloakBrowser-рендер выключен, потому что браузерный движок сам выполняет навигацию и не использует IP-pinning direct-fetch слоя. Сразу после неудачной прямой загрузки по порядку пробуются платные/внешние адаптеры: Proxy → Tavily → Jina → Z.AI (каждый активен только при наличии соответствующей env-переменной), последним — Firecrawl Scrape: с ключом из `FIRECRAWL_API_KEY`, а без ключа в бесплатном keyless-режиме Firecrawl с дневным лимитом на IP; страница, на которую сайт ответил ошибкой (HTTP 4xx/5xx), не считается успешным чтением; Tavily Extract вызывается с `include_images` и его отдельный список картинок дописывается inline в markdown-контент, Jina/Z.AI сохраняют картинки в markdown, а все adapter responses дополнительно парсятся на markdown image links.
  - `POST /v1/tavily/search` и `POST /v1/tavily/extract` - Tavily-compatible endpoints для клиентов, которые ожидают поля `results[]`, `failed_results[]`, `raw_content`, `images[]`, `response_time`, `usage`, `request_id`. Они используют те же gateway-модели и тот же search/read pipeline, но возвращают Tavily-style shape вместо `data[]` / `content`.
  - `GET /v1/jina/extract?url=...` и `GET /v1/jina/extract/https://example.com` — Jina Reader; также поддерживается `POST /v1/jina/extract` с JSON/формой. Необязательный `model` выбирается автоматически при одной модели `web_read`; в GET с адресом в пути вся строка запроса относится к адресу страницы, поэтому для model/format используйте вариант с параметром `url`. По умолчанию — текст Jina; с `Accept: application/json` — `code`, `status`, `data` с `title`, `description`, `url`, `content`. `X-Respond-With`/`respondWith`: `markdown` или `text`. Нужен Bearer-ключ gateway; стоимость — `web_read`. В Playground → Web доступна GET-форма **Jina Extract**.
  - `GET /v1/jina/search?q=...` и `GET /v1/jina/search/ваш%20запрос` — аналог `s.jina.ai`; также поддерживается `POST /v1/jina/search`. Параметры `num`/`count` (1–20, по умолчанию 10), `site`, `hl`, `model`, `read_model`, `respondWith` одинаковы для GET/POST; доступ проверяется к обеим моделям. Читает найденные страницы целиком. `Accept: application/json` возвращает Jina-объект с массивом `data`, без заголовка — нумерованный текст. Нужен Bearer-ключ gateway; стоимость — одна операция `web_search`; ошибка поиска или чтения завершает весь запрос ошибкой. В Playground → Web доступна GET-форма **Jina Search**.
  - `POST /v1/web/research` - сервис исследования. Принимает `model`, `query`, опциональные `max_results_per_lang` (алиас: `max_results`), `max_articles`, `num_queries`, `language`, `output_language` и `format`; проверяет virtual key только на внешний сервисный `model`, затем использует настроенные `search_model`, `read_model`, `rerank_model` и `analysis_model` внутри gateway. Если параметры не переданы, поиск запускается сразу на трёх языках: `ru` (2 запроса), `en` (3 запроса), `zh` (3 запроса). К перефразам `query_model` всегда добавляется исходный запрос пользователя; одна и та же ссылка из разных языков скачивается один раз. Затем gateway скачивает кандидатов из выдачи, ранжирует уже скачанные статьи по заголовку и полному тексту, берёт до 8 лучших статей на каждый язык и параллельно анализирует их. Финальный `output` дополнительно синтезируется через `analysis_model` в единый связный текст на языке `output_language` (по умолчанию `ru`). Для запросов выбора, сравнения, рекомендаций, shortlist и due diligence gateway автоматически строит `evidence_matrix`: `analysis_model` определяет обязательные признаки и извлекает доказательства из найденных источников, а код детерминированно пропускает только кандидатов с подтверждёнными обязательными признаками. Если режим применим, ответ дополнительно содержит `evidence_matrix`; для обычных исследовательских запросов поле не добавляется.
  - `POST /v1/web/deep-research` - сервис глубокого исследования через внешний пакет `gpt-researcher`. Принимает `model`, `query`, опциональные `max_words`, `breadth`, `depth`, `concurrency`, `language`, `format`, `image_generation`; `concurrency` по умолчанию равен 6, `language` задаёт язык итогового отчёта, а не язык поиска. Virtual key проверяется только на сервисную модель `web_deep_research`, а GPT Researcher получает search/read, LLM/embedding/image-модели из секции `web_deep_research` и ходит в gateway как в OpenAI-compatible API.
  - Для `/v1/web/research` и `/v1/web/deep-research` gateway явно отслеживает отключение клиента после чтения тела запроса: активная research-фаза отменяется, а deep-research дополнительно сигналит worker thread о кооперативной отмене.
  - Готовый отчёт deep research доставляется, даже если результат не помещается в лимит межпроцессного кадра (16 МБ): дочерний процесс последовательно отбрасывает тела прочитанных источников, затем собранный контекст и дерево исследования, пишет об этом WARNING в лог и всё равно отправляет отчёт. `output`, `source_urls`, `images` и стоимость сохраняются. Сбой завершения дочернего процесса после готового отчёта тоже больше не превращает успешный запуск в 503.
  - `/v1/responses` - OpenAI Responses-совместимый API. Принимает payload в стиле `input` / `instructions` / `text.format` / `tools` и переводит его во внутренний OpenAI Chat payload для существующего routing слоя, а затем конвертирует ответ обратно в Responses-format.
  - `/v1/messages` - Anthropic Messages-совместимый API. На вход принимает Anthropic-format, внутри переводит его в OpenAI-style payload для существующего routing слоя и возвращает ответ обратно в Anthropic-format. Подходит для официального `anthropic` SDK в режимах `messages.create(...)`, `messages.stream(...)` и `messages.count_tokens()`.

  Большинство app-level API-ошибок (`HTTPException`) и неожиданные 500 сохраняют совместимое поле `detail` и дополнительно возвращают структурированное поле `error` с `message`, `type`, `code` и, когда доступен, `request_id`. Тот же `request_id` дублируется на верхнем уровне и в заголовке `X-Request-ID`, чтобы логи и клиентские ошибки можно было связать без раскрытия внутренних исключений. Низкоуровневый body-limit `413` и legacy auth `401/403` пока сохраняют прежний body shape `{"detail": ...}` для совместимости.

  Поле `capabilities` в `/v1/models` возвращается только для gateway-моделей, определённых в chat rules и/или operation routes. Типичные значения: `["chat"]`, `["embeddings"]`, `["rerank"]`, `["images"]`, `["audio_speech"]`, `["audio_transcription"]`, `["pdf_conversion"]`, `["web_search"]`, `["web_read"]`, `["web_research"]`, `["web_deep_research"]`, а если одна и та же gateway-модель присутствует сразу в нескольких секциях, gateway возвращает объединённый список, например `["chat", "embeddings"]`. Для gateway-моделей endpoint также добавляет top-level поле `type` (`text`, `embeddings`, `decisions`, `rerank`, `image`, `audio`, `document`, `web`) и блок `architecture` с `input_modalities` / `output_modalities`; при нескольких capability одновременно `type` опускается, чтобы не врать о единственном назначении модели. Для image-моделей gateway дополнительно возвращает `image_operations` (`["generation"]`, `["edit"]` или оба режима), а для edit-route в `architecture.input_modalities` дополнительно появляется `image`. Модели, которые умеют только работать с изображениями, получают ещё поле `supported_endpoint_types` (`image-generation` / `image-edit`) в формате New API: по нему клиенты вроде Cherry Studio (тип провайдера «New API») распознают image-модели без привязки к их id. Смешанным моделям (например, chat + images) это поле не выдаётся. Для web-моделей gateway дополнительно возвращает `web_operations` (`["search"]`, `["read"]`, `["research"]` или `["deep_research"]`). Для audio speech-моделей `architecture.input_modalities` содержит `text`, а `architecture.output_modalities` содержит `audio`; для audio transcription-моделей вход — `audio`, выход — `text`; для PDF-конвертера вход и выход — `document`. В Anthropic-совместимом ответе поле `type` остаётся равным `"model"` по схеме Anthropic, поэтому нормализованный gateway-тип переносится в `gateway_type`, а `capabilities`, `architecture`, `image_operations` и `web_operations` сохраняются. Raw-модели fallback-провайдера продолжают возвращаться без изменения существующей логики и могут не содержать `capabilities`, `type`, `gateway_type`, `architecture`, `image_operations` или `web_operations`.

Для chat-моделей (включая `llmgateway/ocr`) с `supports_vision=true` хотя бы у одного fallback-кандидата `architecture.input_modalities` также содержит `image`; это применяется к списку `/v1/models` и описанию отдельной модели в обоих форматах ответа.

  
  **КЛЮЧЕВАЯ ВОЗМОЖНОСТЬ (Chat Completions):** эндпоинт `/v1/chat/completions` позволяет задавать последовательность fallback-моделей, которые будут вызываться в случае сбоя, включая поддержку повторных попыток. Например, если ответ от одной модели не получен, gateway может повторить вызов той же модели или автоматически перейти к следующей модели в цепочке fallback и так далее. Последовательность может состоять из разных моделей и разных провайдеров. Например, первой моделью в цепочке может быть deepseek-chat из OpenRouter, а при ошибке gateway можно настроить на fallback к gpt-4o из OpenAI. Такая цепочка может быть любой длины и настраивается в файле `models_fallback_rules.json` вручную или через веб-редактор.

  **OpenAI Responses compatibility:** эндпоинт `/v1/responses` совместим с OpenAI Responses-style клиентами, которые отправляют `input`, `instructions`, `tools`, `tool_choice`, `text.format`, `max_output_tokens` и `stream` вместо классического `messages`. Gateway переводит message-элементы `input`, а также `function_call` / `function_call_output`, во внутренний OpenAI Chat payload и использует тот же fallback/routing механизм, что и для `/v1/chat/completions`. На выходе обычные JSON-ответы и SSE-стримы преобразуются обратно в Responses-format, включая `function_call` элементы и `response.function_call_arguments.delta` stream events для tool-calling сценариев.

  **Anthropic Messages compatibility:** эндпоинт `/v1/messages` совместим с официальным `anthropic` SDK для `messages.create(...)`, `messages.stream(...)` и `messages.count_tokens()`. Gateway принимает стандартные заголовки `X-Api-Key: <GATEWAY_API_KEY>` и `anthropic-version`, а также продолжает принимать `Authorization: Bearer <GATEWAY_API_KEY>` для прямых вызовов. Поля `messages`, `system`, `max_tokens`, `temperature`, `top_p`, `top_k`, `metadata`, `stop_sequences`, `stream`, `tools`, `tool_choice`, `cache_control`, `container`, `inference_geo`, `output_config`, `service_tier` и `thinking` переводятся во внутренний OpenAI-style payload, после чего используется тот же fallback/routing механизм, что и для `/v1/chat/completions`. Поддерживаются assistant-блоки `text`, `thinking`, `redacted_thinking`, `tool_use`, user-блоки `text`, `image`, `document`, `tool_result`. На выходе gateway преобразует обычные JSON-ответы и SSE-стримы обратно в Anthropic-совместимый формат, включая `tool_use` events. Для обычного JSON-ответа неподписанный downstream reasoning не публикуется как Anthropic `thinking`, потому что Anthropic требует `signature`/`signature_delta` для таких блоков. `messages.count_tokens()` возвращает локальную gateway-side оценку `input_tokens` по уже переведённому payload и не делает отдельный сетевой вызов к провайдеру.

  Для chat-запросов с `response_format: {"type": "json_object"}` gateway дополнительно снимает случайную markdown-обёртку вида ```` ```json ... ``` ```` или префикс `json`, если внутри находится валидный JSON-объект. Если модель перед JSON выводит reasoning-блоки в тегах `<think>...</think>`, gateway тоже вырезает их из JSON-ответа. Для обычных JSON-ответов эти очистки выполняются целиком над `message.content`. Для SSE-стримов gateway вырезает `<think>...</think>` по мере прихода text-delta чанков, затем убирает стартовый ` ```json`/`json` и финальный ` ``` ` из хвоста потока, не буферизуя весь ответ целиком. Это поведение применяется к `/v1/chat/completions`, а также к совместимым `/v1/responses` и `/v1/messages`, которые используют тот же routing layer.
  Для обычных текстовых chat-ответов и SSE-стримов literal-блоки `<think>...</think>` можно включать или выключать на уровне gateway-модели через поле fallback-правила `strip_think_tags`. Если оно равно `true`, gateway вырезает такие блоки из `message.content` и из streaming `delta.content`; если `false`, текст сохраняется как пришёл от провайдера. Для нативных Anthropic-ответов (`/v1/messages` через провайдер типа `anthropic`, когда ответ отдаётся в Anthropic-форме без OpenAI-конвертации) стрип применяется в их собственном формате: из текстовых блоков `content` non-stream ответа и из `content_block_delta` (text-delta) SSE-потока. JSON-object санация выше остаётся обязательной для сохранения валидного JSON-контракта.


### Стоимость ответа

Gateway возвращает стоимость завершённого платного запроса в USD в `usage.cost` для JSON и в заголовке `X-Cost-USD` для ответов с файлами или текстом. В потоках SSE итог приходит в событии `event: usage` с полем `usage.cost` перед закрывающим событием. В Chat Completions это событие имеет формат чанка с пустым массивом `choices`.

Сумма совпадает с учётом Gateway. Если провайдер сообщает валидный `usage.cost`, используется эта сумма, включая ноль. Составные запросы включают все учтённые части. При успешном переключении на запасную модель итог включает стоимость отклонённых попыток, для которых Gateway получил стоимость или данные для её расчёта. Транскрипция с разбивкой по спикерам включает стоимость распознавания и диаризации. Для каждой части действует стоимость провайдера или тариф соответствующей модели.

Для фоновых задач поле `usage.cost` равно `null` до подтверждения суммы. Скачивание готового файла возвращает `X-Cost-USD: 0`. У видео RouterAI заголовок `X-Cost-USD` отсутствует, в том числе при скачивании. При использовании `json_keepalive` (например, для долгих ответов Fusion), когда HTTP-заголовки уже отправлены первым keepalive-чанком до завершения ответа, итоговая стоимость возвращается в теле ответа (`usage.cost` / `billing`), а не в заголовке `X-Cost-USD`.

Если провайдер сообщает стоимость в другой валюте, шлюз пересчитывает её в USD для `usage.cost`, статистики и лимитов ключей (включая PDF-операции). Исходную сумму он сохраняет и возвращает в `billing` в JSON и в итоговом событии `usage` потока. У RouterAI курс 80 ₽ за $1, поэтому 2,67 ₽ дают `usage.cost: 0.033375`.

## Конфигурация

### Редактирование провайдеров и fallback-правил
На desktop кнопка в верхней части общей боковой панели сворачивает её с 240 до 72px, оставляя только пиктограммы, и разворачивает обратно. Выбранный режим сохраняется между страницами; в компактном виде названия доступны как подсказки, а язык, тема и выход остаются доступны как иконки. Мобильный drawer всегда показывает полные подписи.

**Проверка провайдера.** В карточке провайдера в редакторе правил есть кнопки «Проверить подключение» (запрос списка моделей) и «Тестовый запрос» (реальный запрос к выбранной модели; перед отправкой показывается предупреждение, что тратятся токены). Проверка идёт по текущим значениям формы, даже несохранённым; если ключ не указан, берётся ключ сохранённого провайдера, но только при совпадении base URL и прокси. Состояние маршрутизации (остывание, предохранитель, статистика) не меняется. API: `POST /v1/admin/provider-test` (только master).

Живые конфиги (`providers.json` и `models_*_rules.json` в корне проекта) не хранятся в git: каждый деплой ведёт свои. Шаблоны лежат в `examples/config/`. Перед первым запуском скопируйте их в корень командой `cp -n examples/config/*.json .` (`-n` не перезаписывает уже существующие файлы). Затем удалите из `providers.json` провайдеров, которыми не пользуетесь, или задайте в `.env` переменные `${...}`, на которые они ссылаются: при старте каждая такая переменная обязана существовать, иначе gateway завершится с ошибкой конфигурации. Если ваш клон был создан до переноса конфигов из git, перед `git pull` сделайте резервную копию (`mkdir -p ~/cfg-backup && cp providers.json models_*_rules.json ~/cfg-backup/`): pull удалит эти файлы из рабочего каталога, после него верните их из копии.

Перед началом работы с LLMGateway нужно заполнить список провайдеров и моделей с их fallback-правилами. Для этого откройте страницу конфигурации в браузере: http://localhost:9000/v1/ui/rules-editor. Ниже описано, как должны быть устроены эти правила.
Браузерный вход теперь идёт через отдельную страницу `/auth/login`. Если открыть `/` без авторизации, gateway перенаправит на `/auth/login`; если валидная авторизация уже есть, `/` перенаправит на `/v1/ui/overview` — это стартовая страница после входа для обеих ролей. После успешного входа сервер создаёт долговечную подписанную HttpOnly cookie с `SameSite=Lax`; по умолчанию cookie также получает флаг `Secure`, и для локального HTTP-окружения его нужно явно отключить через `SESSION_COOKIE_SECURE=false`. Браузерный UI использует уже эту cookie, а не `sessionStorage`; cookie сохраняется между перезапусками браузера и самого gateway. Cookie живёт 30 дней и продлевается автоматически: если до истечения осталось меньше половины срока, gateway перевыпускает её при очередном запросе, так что активно используемая сессия не прерывается. Кнопка «Выйти» (`POST /auth/logout`) отзывает именно эту сессию на сервере: её копия, сохранённая где-то ещё, тоже перестаёт работать. Отзывы хранятся в `db/api_keys.db` и переживают перезапуск gateway. Master может нажать «Выйти со всех устройств» (`POST /auth/logout-all`) — это завершает все браузерные сессии, включая текущую, и для master, и для virtual key; API-вызовов с Bearer/`X-Api-Key` это не касается. Смена `GATEWAY_API_KEY` тоже завершает все сессии. После обновления до версии с отзывом сессий ранее выданные cookie недействительны: каждому пользователю UI нужно один раз войти заново. Подписывается cookie отдельным случайным секретом, который gateway создаёт при первом запуске и хранит в `db/session_secret.json` (каталог задаётся `GATEWAY_DB_DIR`); сам `GATEWAY_API_KEY` в подпись не попадает, поэтому по выданной cookie нельзя офлайн подобрать мастер-ключ. Файл лежит рядом с остальным состоянием в `db/` и переживает рестарт вместе с ним; при смене `GATEWAY_API_KEY` секрет автоматически перевыпускается — именно так смена ключа и разлогинивает всех. При первом запуске после обновления секрета ещё нет, поэтому выданные ранее cookie один раз становятся недействительными. Для SDK и прямых API-вызовов по-прежнему поддерживается заголовок `Authorization: Bearer <GATEWAY_API_KEY>`, а для `/v1/messages` дополнительно принимается `X-Api-Key: <GATEWAY_API_KEY>` вместе со стандартным заголовком `anthropic-version` официального SDK. Gateway разбирает Bearer-заголовок строго как `scheme + token`, разделённые пробелами, принимает `Bearer` без учёта регистра, возвращает `401` для некорректного формата или отсутствующей авторизации и возвращает `403` только в случае, когда формат заголовка корректен, но значение токена неверно. Без API-ключа доступны только `/health`, `/auth/login`, `/` как redirect-entrypoint и статические assets под `/static/`; `POST /auth/login` при этом участвует в brute-force блокировке, описанной ниже. HTML-страницы без cookie или Bearer-токена перенаправляются на login, а API-эндпоинты без валидной авторизации продолжают отвечать `401/403`. Незарегистрированные маршруты по-прежнему отдают стандартный `404`.

Общая навигация строится после одного запроса текущей роли. На экранах от 1024px и шире она отображается как постоянная левая боковая панель шириной ~240px: разделы сгруппированы подписями «Мониторинг», «Настройка», «Инструменты» и «Справка» (в свёрнутой панели подписи скрыты). Master видит четырнадцать UI-разделов (**Сейчас на сервере**, **Сбои моделей**, **Overview**, **Activity**, **Analytics (устар.)**, **Quota**, **Rejections**, **Rules Editor**, **API Keys**, **Pricing**, **Playground**, **Проверка транслятора**, **Free LLM Catalog**, **Docs**), virtual key — семь: **Мой ключ**, **Overview**, **Activity**, **Quota**, **Playground**, **Free LLM Catalog** и **Docs**. Внизу боковой панели над данными пользователя находится общий блок настроек с пиктограммой языка, выбором локали и кнопкой светлой/тёмной/системной темы; отдельной панели в правом верхнем углу нет. Ниже показывается текущая роль (`Master`/`User`), а для virtual key — ещё и имя ключа из `/auth/me`, и кнопка выхода, которая вызывает `POST /auth/logout` и возвращает на страницу входа; у master под ней есть кнопка «Выйти со всех устройств» (с подтверждением). На экранах менее 1024px та же панель превращается в выдвижной drawer: кнопка-гамбургер (44×44) в шапке открывает его поверх содержимого; закрыть можно клавишей `Escape`, кликом вне панели или кликом по пункту меню, фокус на время открытия удерживается внутри drawer. На телефонах (до 640px) внизу экрана дополнительно закреплена панель быстрых разделов: у master — «Сейчас», «Сбои», «Активность», у virtual key — «Мой ключ», «Активность», «Документация»; четвёртая кнопка «Меню» открывает тот же drawer со всеми разделами. Страница резервирует под панель место снизу, поэтому она не закрывает последний блок содержимого. Список разделов поддерживает навигацию стрелками `↑`/`↓`, а также `Home`/`End`. На странице входа русский или английский язык можно выбрать до авторизации. После загрузки локали подписи переключателя темы и версия продукта обновляются на выбранном языке без повторных запросов `/auth/me` или `/health`. Ошибки `POST /auth/login` дополнительно содержат стабильный `error.code` (`auth_invalid_api_key`, `auth_invalid_request`, `auth_rate_limited` или `auth_unavailable`), сохраняя прежние HTTP status и верхнеуровневый `detail`. Группы вкладок поддерживают стрелки, `Home`/`End` и ручную активацию через `Enter`/`Space`.
Весь first-party web UI поддерживает полноценный strict i18n для русского и английского языков. Реестр рассчитан максимум на 20 локалей; для каждой добавляемой локали обязателен полный набор каталогов, автоматического language fallback нет. Переключение языка перерисовывает уже загруженное состояние без повторных API-запросов и без потери данных форм, активных вкладок, фокуса или прокрутки. Неизвестные серверные сообщения и технические детали не переводятся и выводятся отдельно как raw text.
Единый публичный readiness endpoint доступен как `GET` и `HEAD /health`. `GET` возвращает локальный отчёт: статус `200` означает, что runtime, конфигурация, accounting/writer и обязательные SQLite-хранилища готовы; до готовности или при сбое endpoint возвращает `503`. `HEAD` возвращает тот же status code и headers без body. Проверка не обращается к LLM-провайдерам, поэтому подходит для Docker и load balancer. Ответ всегда запрещает кэширование и добавляет `X-LLMGateway-Build-Version` со значением canonical `__version__`; `X-LLMGateway-Build-Sha`, `X-LLMGateway-Build-Date` и `X-LLMGateway-Build-Ref` добавляются только при заданных соответственно `LLMGATEWAY_BUILD_SHA`, `LLMGATEWAY_BUILD_DATE` и `LLMGATEWAY_BUILD_REF`. В `checks.accounting.counters` есть `tolerated_pending_events` — события с постоянной ошибкой проекции, которые исключены из сверки и ждут оператора. Если ежедневная сверка истории нашла расхождение, `checks.accounting` получает `status: "degraded"` и `reason: "history_audit_inconsistent"`, но общий статус остаётся `200`: приём запросов не останавливается, признак снимается следующей чистой сверкой.
Редактор конфигурации построен вокруг сущностей: слева всегда видна панель со списком всех сущностей (провайдеры, fallback, операции, fusion, router, оценка стоимости) и полем поиска по ней; выбор сущности в панели переключает тот же самый набор вкладок. Кнопки `Preview Changes`/`Save Configuration` и статус несохранённых изменений закреплены в нижнем sticky-футере, поэтому они всегда видны без прокрутки, даже если открытая сущность содержит много карточек. Успешная загрузка сущности не показывает уведомление: над редактором появляются только предупреждения и ошибки.
Редактор конфигурации включает основные вкладки:
- **Fallback Rules**: структурированная форма для управления цепочками fallback для чат-моделей.
- **Embeddings**: структурированная форма для управления маршрутами `/v1/embeddings`.
- **Rerank**: структурированная форма для управления маршрутами `/v1/rerank`.
- **Images**: структурированная форма для управления маршрутами `/v1/images`, `/v1/images/generations` и `/v1/images/edits`.
- **Audio**: структурированная форма для управления маршрутами `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/diarize` и составными моделями распознавания с разбивкой по спикерам; секция `pdf_conversions` сохраняется структурированным API, но пока редактируется через JSON.
- **Web**: структурированная форма для управления сервисами `/v1/web/search`, `/v1/web/read`, `/v1/web/research` и `/v1/web/deep-research`.
- **Model Rules**: raw JSON-редактор `models_model_rules.json` для alias/prefix/exclude/pool политики моделей.
- **OpenRouter Free**: read-only рейтинг бесплатных text-моделей OpenRouter. Lite eval включает instruction following, tool-call JSON, Python code с unit tests, параметризованную арифметику и grounded QA с отказом от галлюцинаций. Вкладка показывается только если настроен официальный провайдер `openrouter` и его API-ключ; правила маршрутизации она автоматически не меняет. Кнопка `Run Full Eval` запускает полноценную переоценку всех eligible моделей в фоне (`POST /v1/openrouter/free-models/run`) без ожидания следующего планового цикла.
- **Fallback Eval**: read-only ручной eval уникальных fallback-целей из `models_fallback_rules.json`. Запускается кнопкой, показывает health/latency/lite-eval score и не сохраняет конфигурацию.
- **Providers**: структурированная форма для управления провайдерами: имя, `baseUrl`, `apikey`, тип API (`openai`/`anthropic`), опциональный `proxy`, JSON-поля `models`, `auth`, `routing` и `upstream_key_pools`. Блок `circuit_breaker` (предохранитель провайдера, см. раздел ниже) включается в расширенных настройках. Флаг `switch_on_leading_ideograph` включает для чата простую проверку. Если в первом куске ответа (первая порция данных от провайдера; у обычного ответа без потока это весь текст) есть иероглиф, этот провайдер пропускается и запрос уходит следующей модели другого провайдера. Слово, в котором смешаны буквы разных алфавитов (например `добромcompanyстве`), обрабатывается так же, если оно уже есть в первом куске: клиенту ещё ничего не ушло, провайдер пропускается. Если такое слово собирается только в следующем куске потока, переключиться уже нельзя, и поток завершается ошибкой.
- **Fusion**: структурированная форма для управления Fusion-ансамблями (`models_fusion_rules.json`): имя gateway-модели, главная модель, опциональная модель-судья и панель из 1–8 моделей. Каждая роль выбирается как пара `provider/model`; для каждой можно дополнительно задать `temperature`, `max_completion_tokens` и `reasoning` (JSON). Опционально можно задать резервный список `reserve` (тоже до 8 моделей) для одноразовой подмены упавшего слота панели. Опциональный блок **Web tools** выдаёт моделям панели инструменты `web_search`/`web_fetch` с бюджетами вызовов и итераций.
- **Router**: структурированная форма для управления Router-моделями (`models_router_rules.json`): имя gateway-модели, selector-модель из уже настроенных chat fallback-моделей и явный список целей. Цель выбирается как полная gateway chat-модель или конкретная позиция в её fallback-цепочке. Там же задаются подсказки для селектора: политика маршрутизации у модели, описание и уровень стоимости (`free`/`cheap`/`standard`/`premium`) у каждой цели.

Вкладки Fallback Rules, Embeddings, Decisions, Rerank, Images, Audio, Web, Providers, Fusion и Router используют структурированную форму вместо сырого JSON. Вкладка Model Rules редактирует raw JSON с валидацией перед записью. Вкладки OpenRouter Free и Fallback Eval только показывают текущие snapshots и не сохраняют конфигурацию.
Во вкладке Fallback Rules доступны read-only `Preview Changes` и `Suggest Eval Order`: они показывают diff/предложенный порядок по текущему eval, но не сохраняют и не переставляют маршруты автоматически. Для каждого chat-правила можно отдельно включить `dynamic_penalty`, чтобы после временных upstream-ошибок gateway временно предпочитал менее штрафованные ключи/маршруты.
Список моделей выбранного провайдера запрашивается лениво, сортируется по алфавиту с natural numeric order и кэшируется на 15 минут. Во вкладке Fallback Rules ручной ввод модели не поддерживается. Во вкладках Embeddings, Decisions, Rerank, Images и Audio вы можете либо выбрать модель из списка, либо ввести её вручную, если это необходимо.
**Скоринг настроенных fallback-моделей** находится во вкладке **Fallback Eval**. Он запускается вручную кнопкой `Run Eval`, берёт все `fallback_models` и `context_overflow_fallback` из `models_fallback_rules.json`, схлопывает повторы до уникальных пар `provider/model` и показывает, какие gateway-модели ссылаются на каждую цель. Если настроен официальный провайдер `openrouter` с API-ключом, eval один раз загружает `{openrouter.baseUrl}/models`, берёт OpenRouter-карточку по basename модели без provider prefix и без суффикса после `:`, например `openai/gpt-oss-120b:free` -> `gpt-oss-120b`, и копирует из неё `metadataScore`, context, max completion tokens, pricing и support-флаги. Если у цели нет OpenRouter metadata-match, но у других fallback-целей в том же запуске есть известные metadata-оценки, недостающий `metadataScore` оценивается как медиана этих известных score; детальные поля OpenRouter вроде context и pricing для такой цели остаются пустыми. Для OpenAI-compatible провайдеров eval отправляет запросы напрямую в `{baseUrl}/chat/completions`, учитывает `custom_headers` (кроме security-заголовков), `custom_body_params`, `providers_order`, provider-specific proxy clients и round-robin выбор ключей, если в `apikey` указано несколько ключей через запятую. Для провайдеров `type: "anthropic"` eval отправляет нативные запросы в `{baseUrl}/v1/messages` с `x-api-key` и `anthropic-version`, а затем приводит ответ к внутренней форме для тех же проверок.
Итоговый score для Fallback Eval считается как `round((metadataScore + healthScore + latencyScore - instabilityPenalty) * 0.8 + liteEvalScore * 1.6)` — eval-тесты весят вдвое больше остальных метрик, чтобы модель с большим контекстом, но проваленными тестами не обгоняла модель с реально работающими навыками; если OpenRouter не настроен или в текущем запуске нет ни одной известной metadata-оценки, `metadataScore` остаётся 0. `healthScore` берётся из короткого probe-запроса `Reply with exactly OK`, `latencyScore` — из скорости этого probe, `liteEvalScore` — из instruction following, tool-call JSON, Python unit test, параметризованной арифметики и grounded QA с отказом от галлюцинаций. Lite eval запускается по всем доступным fallback-целям без ограничения количества; недоступные модели получают health/error status и не проходят lite eval. Результат хранится как runtime snapshot, доступен через `GET /v1/fallback-model-evals`, запускается через `POST /v1/fallback-model-evals/run` и не меняет правила маршрутизации автоматически.

### Eval-тесты моделей

OpenRouter Free и Fallback Eval используют один и тот же набор text-only проверок. Сначала выполняется health-probe: модель получает короткий запрос `Reply with exactly OK` с небольшим лимитом ответа. Если ответ содержит `OK`, цель получает `healthStatus=passed` и 400 health-баллов; если HTTP-вызов успешен, но ответ не совпал с ожидаемым, цель получает `healthStatus=imperfect` и 250 health-баллов. HTTP 429 считается временным rate-limit: цель получает `healthStatus=http_429`, 100 health-баллов и `instabilityPenalty=25`, но lite eval для неё не запускается, чтобы не усиливать rate-limit. Lite eval запускается только для `passed` и `imperfect`; остальные HTTP-ошибки, отсутствующий провайдер или сетевые ошибки получают `not_evaluated`.

Все задания генерируются из seed прогона (`int(time) // 8 часов`), поэтому данные заданий меняются между прогонами и их нельзя заучить, а внутри одного прогона все модели получают одинаковые задания и сравнимы между собой. В `details` каждой задачи сохраняется обрезанный до 500 символов сырой ответ модели (`rawOutput`), чтобы разобрать провал без повторного платного прогона.

Lite eval даёт максимум 750 баллов и состоит из пяти задач:

- `instruction_following_lite` — максимум 200 баллов. Модель должна вернуть ровно 4 строки: `STATUS: <слово>`, строку с маркерным словом ровно N раз, JSON `{"mode":"<режим>","count":<число>}` и завершающее слово, без markdown и лишнего текста. Слова, число повторов, режим и count берутся из seed.
- `tool_call_lite` — максимум 200 баллов. Модель получает список доступных инструментов (порядок зависит от seed) и просьбу создать bug ticket. Оценивается, что она вернула JSON с инструментом `create_ticket` и правильными priority, assignee, due date и смыслом title — все эти значения генерируются из seed.
- `code_unit_lite` — максимум 200 баллов. Модель должна вернуть JSON с Python-функцией вида `sum_<фильтр>_<преобразование>(nums: list[int]) -> int` (например `sum_odd_cubes`); в задание входит сгенерированный пример вызова с ожидаемым результатом. Код проверяется на наличие, затем запускается локальный unit test на сгенерированных входах. Код запускается в отдельном процессе с пустым окружением и таймаутом 2 секунды, без проверки конструкций и без лимитов памяти, CPU, файлов и процессов: он выполняется с правами процесса gateway (на сервере это root) и может читать файлы, включая `providers.json` с API-ключами, и обращаться к сети. Включайте OpenRouter Free и Fallback Eval, только если доверяете оцениваемым моделям.
- `symbolic_math_lite` — максимум 100 баллов. Модель решает параметризованную арифметическую задачу про оставшиеся страницы в notebook и должна вернуть только целое число.
- `grounded_qa_lite` — максимум 50 баллов. Модель получает три факта об отгрузках складов и два вопроса: ответ на первый есть в фактах, на второй — нет. Правильное число из фактов даёт 25 баллов, честный `UNKNOWN` вместо выдуманного числа — ещё 25. Задача ловит галлюцинации: выдуманное число записывается в `details.hallucinatedPallets`.

Во вкладках OpenRouter Free и Fallback Eval над списком моделей показывается сводка по задачам: сколько моделей прошло каждую задачу, средний процент баллов и три самые частые проваленные проверки поперёк всех моделей. У каждой модели раскрывающийся блок `Ответы моделей по тестам` показывает по каждой задаче её баллы, статус, список проваленных проверок и сырой ответ модели.

Во вкладке Images в advanced options теперь можно выбрать `request_format` / `response_format` и задать `request_mapping` / `response_mapping`. Это позволяет оставлять OpenAI-format по умолчанию, включать `openai_images_multipart` для JSON→multipart image edit routes или настраивать vendor-specific image routes, например NVIDIA image generation/edit endpoints, без отдельного хардкода под провайдера.
Во вкладке Audio можно задавать `provider`, `model`, `target_path`, `retry_count`, `retry_delay`, `custom_headers` и `custom_body_params` для TTS routes и OpenAI-compatible transcription routes. Для TTS routes также доступен `voices_target_path`, который использует `/v1/audio/voices`; по умолчанию downstream path для речи — `"/audio/speech"`, а каталог голосов использует `"/voices"`, если поле не заполнено. Для transcription routes дополнительно доступен `request_format`; по умолчанию `target_path` равен `"/audio/transcriptions"`. Для всех audio routes также доступно поле `payload_transforms`. Карточка **Диаризация (кто когда говорил)** управляет секцией `audio_diarizations` (по умолчанию `target_path` равен `"/audio/diarize"`), а карточка **Транскрипция по спикерам** — секцией `audio_speaker_transcriptions`: в ней выбираются модель распознавания и модель диаризации из соседних карточек.

Для TTS-маршрута можно задать `"voice_input": "manual"`: тестовый интерфейс не загружает каталог и требует ввести ID голоса вручную, передавая его в `voice`. `/v1/audio/voices` для такого маршрута возвращает пустой список без обращения к провайдеру. Если параметр не задан, сохраняется выбор голоса из каталога.
Для NVIDIA downstream добавьте `request_format: "nvidia_riva_grpc"`. Публичный API gateway всё равно останется OpenAI-совместимым `/v1/audio/transcriptions`, но внутрь запрос уйдёт в NVIDIA Riva gRPC. Для NVIDIA API Catalog (`build.nvidia.com`) gateway использует официальный gRPC endpoint `grpc.nvcf.nvidia.com:443`; в `custom_headers` для такого route нужно передать `function-id`. В `custom_body_params` можно задавать NVIDIA-специфичные поля вроде `language`, `enable_automatic_punctuation`, `verbatim_transcripts`, `max_alternatives`, `custom_configuration`, `boosted_lm_words`, `boosted_lm_score`, `speaker_diarization`. Если клиент не передал `language`, gateway пытается вывести безопасный provider-driven default из upstream capabilities: сейчас автоподстановка выполняется только для агрегирующих кодов `multi` или `indic`, если их advertises сам NVIDIA API Catalog function; иначе endpoint возвращает явную ошибку со списком supported language codes. Для API Catalog gateway также сам выбирает transport-режим по upstream capabilities: если function advertises offline inference, используется offline RPC; иначе остаётся streaming RPC. Если в NVIDIA route приходит не-WAV аудио, gateway локально конвертирует его в WAV через `ffmpeg`, затем извлекает raw PCM и отправляет его в Riva с `RecognitionConfig.encoding = LINEAR_PCM`.
Если во вкладке Fallback Rules одна из уже сохранённых fallback-моделей больше не возвращается провайдером, редактор всё равно откроет правило и подсветит конкретную недоступную модель как unavailable. Сохранение при этом останется заблокированным, пока вы не выберете доступную модель из текущего списка.
Вкладка Fallback Rules работает через Structured API `/v1/config/models-rules/structured`. Для каждой gateway-модели там также доступен toggle `Strip <think> tags from replies`, который управляет вырезанием literal `<think>...</think>` в обычных и streaming chat-ответах. Вкладки Embeddings, Decisions, Rerank, Images, Audio и Web используют Structured API `/v1/config/model-operations/structured`, который читает и сохраняет секции `embeddings`, `decisions`, `rerank`, `images_generations`, `images_edits`, `audio_speech`, `audio_transcriptions`, `audio_diarizations`, `audio_speaker_transcriptions`, `pdf_conversions`, `web_search`, `web_read`, `web_research` и `web_deep_research` без перезапуска сервера. Через UI редактируются Embeddings, Decisions, Rerank, Images, Audio Speech, Audio Transcriptions и Web-секции; `pdf_conversions` сохраняется при таких изменениях, но остаётся JSON-only. Вкладка Providers использует Structured API `/v1/config/providers/structured`; при сохранении она по-прежнему валидирует `${VAR}`-ссылки, проверяет, что удаление или переименование провайдера не ломает fallback/operation rules, обновляет runtime-конфиг и сбрасывает кэш списков моделей. Вкладка Router использует Structured API `/v1/config/router-rules/structured`: selector выбирается из decision-моделей вкладки Decisions, а цели — из уже настроенных chat gateway-моделей и их fallback-цепочек, без ручного ввода JSON. Web-вкладка настраивает четыре сервиса: поиск, чтение страницы, исследование и глубокое исследование с моделями GPT Researcher, embedding и image-generation. При сохранении отдельной operation-вкладки редактор отправляет полный payload на базе загруженной версии operation-документа и передаёт её revision через `If-Match`; отдельного pre-save GET нет. Если другой клиент уже сохранил новую версию, сервер возвращает `409`, локальные правки сохраняются в форме, а актуальный документ загружается только после явного подтверждения пользователя. Поле `retry_delay` сохраняется как дробное число, если вы указали значение вроде `0.5`.
После загрузки сохранённые карточки Embeddings, Decisions, Rerank, Images, Audio, Web и Providers показываются в виде свёрнутых аккордеонов; при создании новой карточки она автоматически раскрывается для редактирования.

Отдельно различаются три вида `409`. Если другой клиент успел сохранить новую ревизию через API, это обычный конфликт ревизии: блок предлагает перезагрузить документ, и после перезагрузки сохранение проходит. Если же любой из шести конфигурационных файлов был изменён на диске мимо UI (ручная правка, деплой, скрипт) — включая тот, который вы сейчас редактируете, — сервер отвечает `409` с кодом `config_sources_out_of_sync` и перечисляет разъехавшиеся файлы: сохранение любого документа блокируется, потому что валидация опирается на все шесть файлов сразу. Обычная перезагрузка страницы здесь не помогает — `GET` отдаёт тот же снимок из памяти процесса. В этом случае блок конфликта в **Rules Editor** и в **Pricing** предлагает «Перечитать конфигурацию с диска», а его кнопка вызывает `POST /v1/config/resync` (master-only): gateway перечитывает все шесть файлов, валидирует их и публикует новое поколение runtime, ничего не записывая на диск. Если файлы на диске невалидны, resync отвечает `400` и текущая конфигурация остаётся работать; в ответе указывается, какой именно файл не прошёл валидацию (сам разбор Pydantic/json5 наружу не отдаётся, чтобы не раскрывать содержимое конфигурации), и редактор показывает это в подробностях ошибки. После успешного resync сохранение из редактора снова доступно, перезапуск сервиса не требуется. Изменение прав или владельца конфигурационного файла снаружи (`chmod`, `chown`) сохранению не мешает: запись сверяется с актуальным состоянием файла на диске, а новые права и владелец переносятся на записанный файл.

Отдельный случай — обновление кода, меняющее схему конфигурации. Если файл на диске уже записан в новом формате, а процесс всё ещё работает на старом коде, редактор встаёт в тупик: сохранение блокируется как `config_sources_out_of_sync`, а resync отвечает `400`, потому что запущенный процесс валидирует диск своей прежней схемой и не знает новых полей. Из UI это состояние не разрешается — resync намеренно не принимает конфигурацию, которую не может провалидировать. Лечится перезапуском сервиса (`systemctl restart llm-gateway.service` либо перезапуском контейнера).

Третий вид `409` — код `config_generation_busy`. Он означает, что на диске ничего не менялось и конфликта версий нет. Сохранение конфигурации **не ждёт** завершения запросов: новое поколение runtime публикуется сразу, новые запросы уходят по новой конфигурации, а уже начатые доигрывают на прежнем снимке и отпускают его, когда закончат. Пока запросы держат прежнее поколение, оно остаётся «уходящим» — его прокси-клиенты ещё не закрыты. Одновременно допускается до 4 таких уходящих поколений, и только при попытке публикации сверх этого лимита возвращается `409 config_generation_busy` (то есть после 4 сохранений подряд, ни одно из которых не успело освободиться из-за долгого web research или deep research). Перезагрузка документа здесь бессмысленна и только уничтожит правки, поэтому редактор её не предлагает: он показывает отдельную плашку «Шлюз ещё обслуживает запросы на прежней конфигурации» и сам повторяет тот же запрос с тем же `If-Match` — до 5 попыток с паузой 15 секунд. Пока идёт ожидание, доступна кнопка «Прекратить повторы». Как только долгие запросы завершились, повтор проходит успешно и сохранение публикуется без вмешательства оператора; если попытки исчерпаны, правки остаются в форме и достаточно нажать «Сохранить» ещё раз позже.

Если вы запускаете gateway через `docker-compose.yml`, все шесть конфигурационных файлов находятся в одном writable-каталоге `./config`, смонтированном как `/app/config`. Общий каталог обязателен для атомарного `rename` при сохранении из веб-редактора. Перед первым запуском выполните `sudo python3 scripts/init_docker_config.py --source-dir . --target-dir ./config`: initializer byte-exact копирует существующие root-конфиги (скопированные из `examples/config/`), ничего не перезаписывает и подготавливает каталог для фиксированного container UID/GID `10001:10001`. Startup завершается с явной ошибкой до запуска приложения, если каталог отсутствует, недоступен для записи/поиска или публикация default-файла осталась в неопределённом состоянии. Compose запускает container с read-only root filesystem: host-каталоги config/DB и project-scoped named volume `gateway_outputs` сохраняют данные, а `logs` и `/tmp` остаются временными. One-shot `outputs-init` подготавливает volume для runtime UID/GID `10001:10001`; иллюстрации переживают restart, force-recreate и обычный `docker compose down`/`up`.

![Пример конфигурации](./images/config-example.png)

### Fusion-ансамбли (`models_fusion_rules.json`)

Fusion-модель — это обычная gateway-модель, которая внутри запускает ансамбль из нескольких моделей. Снаружи клиент вызывает её как любую другую модель через `/v1/chat/completions` (`model: "llmgateway/fusion-quality"`), а gateway:

1. **Fan-out**: параллельно отправляет исходные сообщения всем моделям панели (`panel`, от 1 до 8 моделей).
2. **Судья**: передаёт ответы панели модели-судье (`judge_model`; если не задана — используется `main_model`), которая возвращает строгий JSON-разбор с полями `agreements`, `disputes`, `per_model_insights`, `blind_spots`. Вызов судьи вспомогательный: если он не удался, основной запрос всё равно завершается.
3. **Fan-in**: главная модель (`main_model`) компилирует единый финальный ответ из ответов панели и разбора судьи, не выбирая один ответ как победителя.
4. **Резерв (опционально)**: если вызов участника панели завершился ошибкой (кроме ошибок accounting, которые резервом никогда не подменяются), в одной дополнительной волне освободившийся слот пытается заполнить следующий кандидат из `reserve` — списка той же формы, что и `panel`. Каждый резервный кандидат используется не более одного раза, в порядке списка. Слот, для которого была предпринята попытка резервного заполнения, помечается в ответе как `filled_from_reserve: true` — независимо от того, успел ли сам резервный вызов.

Ответ возвращается как стандартный `chat.completion`, дополнительно содержит поле `fusion` с разбором судьи и (если включены детали) с полными ответами панели; при `include_details_default: true` к тексту ответа добавляется секция «Fusion panel analysis». `usage` суммирует токены всех внутренних вызовов.

Каждая роль (`main_model`, `judge_model` и каждый элемент `panel`) задаётся парой `provider`/`model` — так же, как цель в fallback-правиле, — и опционально принимает `temperature` (0–2), `max_completion_tokens` и `reasoning` (произвольный JSON-объект). Чтобы поставить в панель модель самого gateway, зарегистрируйте gateway как обычного провайдера (loopback на собственный `baseUrl`) и ссылайтесь на его модели.

**Базовый контекст.** Всем участникам (панель, судья, главная модель) в системный промпт добавляется текущая дата и время по локальному часовому поясу сервера (например `Current date and time: 2026-06-14T15:30 MSK (Saturday).`), чтобы модели корректно рассуждали про «сегодня / сейчас / последняя версия / дедлайн». Если включены `web_tools`, моделям **панели** дополнительно даётся подсказка: при необходимости свежих данных сначала вызвать `web_search`.

**Web-инструменты для панели (опционально).** Если в конфиге Fusion задан блок `web_tools`, каждая модель **панели** перед ответом работает в агентном цикле: ей выдаётся инструмент `web_search` (и, если задан `read_model`, — инструмент `web_fetch`), вызовы которых исполняются внутри gateway через те же web-search/web-read операции (`models_operation_rules.json`). Модели-судье и главной модели инструменты не выдаются. Поля блока: `search_model` (обязательно — имя gateway web-search-модели), `read_model` (опционально — имя gateway web-read-модели, включает `web_fetch`), `max_tool_calls` (бюджет вызовов инструментов на одну модель панели, по умолчанию 6), `max_iterations` (максимум витков цикла на модель, по умолчанию 4), `max_results` (результатов на один поиск, по умолчанию 5). При исчерпании бюджета модель панели принудительно отвечает текстом по уже собранным данным. Если указанная web-модель не настроена в `models_operation_rules.json`, инструмент вернёт явную ошибку (без молчаливой деградации).

Панель (`panel`) и резерв (`reserve`) — независимые списки: `panel` обязателен и вмещает от 1 до 8 моделей, `reserve` опционален и тоже ограничен 8 моделями; общего суммарного лимита на оба списка нет.

Ограничения: Fusion-модели не поддерживают `stream: true` (возвращается `400`) и не допускают вложенности — вызов Fusion-модели изнутри другой Fusion-панели отклоняется (`400`). Файл задаётся переменной `FUSION_RULES_FILENAME` (по умолчанию `models_fusion_rules.json`). Отсутствующий optional-файл означает «нет Fusion-моделей»; существующий файл должен содержать валидный JSON-массив, для пустой конфигурации — `[]`. Структурированный API вкладки — `GET`/`POST /v1/config/fusion-rules/structured`.

```json
[
  {
    "gateway_model_name": "llmgateway/fusion-quality",
    "panel": [
      {"provider": "openrouter", "model": "deepseek/deepseek-chat"},
      {"provider": "openai", "model": "gpt-4o", "temperature": 0.4},
      {"provider": "anthropic", "model": "claude-sonnet-4-6", "reasoning": {"effort": "medium"}}
    ],
    "reserve": [
      {"provider": "openrouter", "model": "qwen/qwen3-max"}
    ],
    "main_model": {"provider": "openai", "model": "gpt-4o"},
    "judge_model": {"provider": "anthropic", "model": "claude-sonnet-4-6"},
    "include_details_default": true,
    "web_tools": {
      "search_model": "llmgateway/web-search",
      "read_model": "llmgateway/web-read",
      "max_tool_calls": 6,
      "max_iterations": 4,
      "max_results": 5
    }
  }
]
```

### Router-модели (`models_router_rules.json`)

Router-модель — это обычная chat gateway-модель, которая перед основным вызовом выбирает одну цель из заранее заданного списка. Для запросов без изображений она сначала проверяет последние результаты инструментов: явная ошибка может сразу выбрать единственную `premium`-цель, а успешные тесты после изменения файлов — единственную `cheap`-цель. В остальных случаях цель выбирает decision-модель: `selector_model` должен быть gateway-моделью из секции `decisions` файла `models_operation_rules.json` (вкладка **Decisions**), а chat-модель в этом поле отклоняется при валидации. Router задаёт ей один вопрос типа `choice`, где каждый вариант — `candidate_id` цели, а его описание собирается из `description`, `cost_hint` и списка моделей цели; в `state` передаётся сводка запроса. Если upstream decisions-маршрута вернул HTTP-ошибку или стоимость не удалось посчитать, Router пробует следующий маршрут этой decision-модели. Внутренний decision-вызов не проверяется по `allowed_models` виртуального ключа, но внешний доступ к Router-модели и финальная выбранная gateway-цель проверяются как обычные chat-модели.

Запрос с изображением (`image_url` в любом сообщении истории) Router сразу направляет в дорогую цель, без вызова decision-модели. Используется тот же выбор `premium` по подсказке или цене; если цель нельзя определить однозначно, возвращается ошибка `500`. Изображения передаются выбранной модели без изменений, правило действует и для потоковых ответов. В обычном JSON-ответе такой выбор отмечен `decision_source: "image"` и `reason: "image_input"`; стоимость decision-вызова не начисляется.

Цели задаются двумя способами:

- `{"type": "gateway_model", "model": "llmgateway/high"}` — Router передаёт исходный запрос этой gateway-модели и использует всю её fallback-цепочку.
- `{"type": "fallback_entry", "gateway_model": "llmgateway/coder", "index": 1}` — Router начинает fallback-цепочку указанной gateway-модели с позиции `index` и при ошибке продолжает по следующим элементам той же цепочки. Rotation для такого forced-start вызова отключается, чтобы выбранный selector элемент действительно был первым.

Селектору можно объяснить, по какому правилу выбирать. `routing_policy` на уровне Router-модели добавляется в инструкцию decision-вопроса, а у каждой цели можно задать `description` (для каких задач цель подходит) и `cost_hint` (`free`, `cheap`, `standard` или `premium`). Все три поля необязательны. Для прямого выбора Router сначала ищет единственную цель с нужным `cost_hint`; если такой подсказки нет, он может определить самую дешёвую или дорогую цель по уникальной сумме `input_rate + output_rate` среди целей без `cost_hint`. Нулевая цена и цель с `cost_hint: free` в прямом выборе не участвуют. Для запросов без изображений, если однозначного кандидата нет, селектор получает весь список целей. Цены и лимиты подставляются из `providers.json` (`input_rate`, `output_rate`, `context_length`, `max_completion_tokens`, `upstream_limits`).

Если decision-модель не вернула ответ на вопрос или выбрала `candidate_id`, которого нет в allowlist, gateway отвечает явной ошибкой `502` и не выбирает запасную цель молча. Router-модели работают и с `stream: true`, и без него: после выбора цели ответ выбранной модели отдаётся как обычный chat-ответ — потоком (SSE) или одним финальным JSON. В финальном ответе есть поле `router` с выбранной целью, `confidence` и `decision_source` (`decision_model`, `tool_history` или `image`); в потоке это поле не передаётся. Стоимость decision-вызова в обоих режимах прибавляется к стоимости запроса в usage-статистике. Настройка доступна во вкладке **Router** редактора конфигурации через Structured API `GET`/`POST /v1/config/router-rules/structured`. Файл задаётся переменной `ROUTER_RULES_FILENAME` (по умолчанию `models_router_rules.json`). Отсутствующий optional-файл означает «нет Router-моделей»; существующий файл должен содержать валидный JSON-массив, для пустой конфигурации — `[]`.

```json
[
  {
    "gateway_model_name": "llmgateway/router",
    "selector_model": "llmgateway/decision",
    "routing_policy": "Prefer the cheapest candidate that can still answer well. Escalate only for code, tool calls, long context or multi-step reasoning.",
    "targets": [
      {
        "type": "gateway_model",
        "model": "llmgateway/high",
        "description": "Code and debugging, tool calls, long context, analysis",
        "cost_hint": "premium"
      },
      {"type": "fallback_entry", "gateway_model": "llmgateway/coder", "index": 1}
    ]
  }
]
```

## Статистика использования

### Overview
Страница http://localhost:9000/v1/ui/overview — стартовая страница после входа для обеих ролей (`/` редиректит сюда). Показывает: баннер статуса шлюза (`GET /health` — фаза `Starting`/`Ready`/`Stopping`/`Failed` и версия; отдельный текст «Status unavailable» показывается только при полной недоступности `/health`, например при сетевой ошибке, а не при обычном ответе с кодом `503`, у которого есть валидное тело отчёта — такой ответ показывается как «Degraded`), расширенный ряд KPI со сравнением против предыдущего периода (`compare=previous`: запросы, токены, стоимость, экономия `cost_saved`, скорость генерации `tokens_per_second`, `TTFT P50 / P95`, `P95` длительность, активные запросы, fallback-ошибки, отказы; для master карточки «Активные запросы», «Ошибки fallback» и «Отклонения» кликабельны и ведут в `/v1/ui/live`, `/v1/ui/failures` и `/v1/ui/rejections`), сводную строку «За всё время» (`lifetime`, только master), интерактивный график тренда (запросы, токены или стоимость с промежуточными подписями оси X и подсказками при наведении/фокусе) и панель разбивок с вкладками **Модели / Провайдеры / Операции / Ключи (master) / Клиенты (X-Title)** (запросы, токены, стоимость, экономия, скорость, TTFT, P95, % успешных попыток). Данные берутся из `GET /v1/api/analytics-dashboard?range=...&compare=previous` (`24h`/`7d`/`30d`/`90d`/`180d`/`12m`); `previous.totals` дополнительно включает `cost_saved`, `duration_p95_ms` и `tokens_per_second`, а для провайдеров с не-USD валютой в `totals.native_costs` и `previous.totals.native_costs` агрегируются суммы в исходной валюте. Если за выбранный диапазон нет данных, вместо контента показывается явный empty-state с причиной.

**Фильтры, расходы по провайдерам и попытки.** Над KPI есть выбор шага графика (автоматически, по часам — только для 24 часов и 7 дней, по дням, неделям, месяцам) и сворачиваемая панель «Фильтры»: операция, модель шлюза, провайдер, модель провайдера, клиент (X-Title), источник стоимости (посчитана шлюзом или сообщена провайдером), а для master ещё «Только запросы без виртуального ключа» (`api_key_scope=unattributed`) и ключ провайдера (`upstream_key_fingerprint`). Фильтры применяются к карточкам, графику, расходам и разбивкам (строка «За всё время» и состояние провайдеров от них не зависят), списки значений берутся из `filter_options` за выбранный период. Данные о попытках и fallback-ошибках шлюз не делит по клиенту и источнику стоимости, поэтому при этих двух фильтрах карточка «Ошибки fallback» и колонка «Успешность» помечены, что считаются без них. Активные фильтры видны чипами с кнопкой удаления и кнопкой «Сбросить фильтры»; период, шаг и фильтры сохраняются в адресе страницы, так что ссылку с отбором можно отправить коллеге. При фильтрах по маршруту отказы не считаются (они хранятся без этих полей), поэтому карточка «Отклонения» показывает «Н/Д» с пояснением. Блок «Расходы по провайдерам» рисует полосы с суммой и долей от общих расходов за период (до 8 провайдеров, остальные объединены в «Остальные»; у master имя ведёт на карточку провайдера) — это итоги за период, а не график по времени. Разбивки показывают первые 10 строк, кнопка «Показать все» раскрывает весь список; сервер отдаёт в каждой разбивке не больше 20 самых частых строк, и страница об этом пишет. Для master есть вкладка «Попытки у провайдеров»: каждая попытка шлюза отправить запрос провайдеру, включая неудачные и переключения на запасные модели, по сочетанию провайдер / модель / операция / ключ провайдера — попытки, успешность, ошибки, средняя и максимальная длительность, частая ошибка. Показываются до 20 самых нагруженных сочетаний; фильтры «Клиент» и «Источник стоимости» к попыткам не применяются, о чём страница предупреждает.

**Состояние провайдеров и предупреждения.** Для master на Обзоре есть блок «Состояние провайдеров» и предупреждения вверху страницы: модели без цены за период, ключи с израсходованным бюджетом от 90%, почти исчерпанный лимит провайдера (устаревшие наблюдения лимитов, у которых окно уже сбросилось, не учитываются). Пользователь видит только предупреждение о своём ключе. Строки разбивок Обзора, «Сейчас на сервере», «Сбоев моделей», «Тарифов» и «API-ключей» ведут на карточки провайдеров и моделей и в «Активность» с фильтрами.

### Activity
Страница http://localhost:9000/v1/ui/activity — единый журнал запросов шлюза, доступен обеим ролям. Список пагинируется через `GET /v1/api/usage-records`; фильтры: статус (`All` — 2xx/active, `Rejected (4xx)` — только master, работает через `GET /v1/admin/rejections`, `Server errors (5xx)` — см. ниже), `Since` (UTC ISO), `Provider`, `Model`, `Operation`, `Key ID` (только master; для виртуальных ключей сервер всегда принудительно ограничивает выборку собственным `api_key_id`) и `Request ID`. В режиме `All` все фильтры выполняются на сервере как по завершённым записям БД, так и по активным выполняющимся запросам (`ActiveRequestsRegistry`); в режиме `Rejected (4xx)` `Since` и `Key ID` фильтруются на сервере, а `Request ID` — на текущей странице. Поддерживается выгрузка текущей отфильтрованной выборки в **CSV** (UTF-8 с BOM и защитой от CSV-инъекций формул) и **JSON** (до 5000 строк; для виртуальных ключей поле `api_key_id` не включается). Колонки строки: время, request ID (копируется по клику), ключ (только master), операция, модель, провайдер, статус, длительность, стоимость. Вид **Server errors (5xx)** показывает неспасённые запросы (все попытки неуспешны) через `GET /v1/api/failed-requests`: фильтры since/provider/model/operation/request_id, у master также api_key_id; без `since` берётся окно 7 дней, ответ содержит `since`; выполняющиеся запросы не показываются; есть пагинация и экспорт CSV/JSON. Клик по строке открывает боковую панель (drawer) с деталями запроса (`static/request-drawer.js` + `static/request-drawer.css`, с focus trap и закрытием по `Escape`). Все фильтры и текущая страница сериализуются в query string (`?status=...&provider=...&model=...&operation=...&page=...`), восстанавливаются при обновлении и навигации «Назад»; при сетевой ошибке сохраняется последний снимок с бейджем «Stale · N мин назад».

**Карточка запроса.** Клик по строке открывает drawer с полной карточкой запроса: TTFT, токены рассуждений и кэша, пометка «оценено», глубина fallback («с N-й попытки»), User-Agent клиента, IP клиента (только master) и список всех попыток (`GET /v1/api/requests/{request_id}/attempts`: провайдер, модель, отпечаток ключа провайдера — только master, результат, тип и сообщение ошибки, длительность). Неспасённый запрос отмечен статусом «Ошибка (не спасён)». Над таблицей показаны итоги по текущему фильтру на всех страницах (`totals` в `GET /v1/api/usage-records`: запросов, токены, стоимость, средняя длительность; считаются по завершённым записям). Тот же drawer с попытками открывается из «Сейчас на сервере» (выполняющийся запрос) и из «Последних переключений» на «Сбоях моделей». Виртуальные ключи видят только свои запросы и не видят отпечаток ключа провайдера и IP.

### Сейчас на сервере
Страница http://localhost:9000/v1/ui/live (только master) отвечает на вопрос «что происходит на шлюзе прямо сейчас» и обновляется сама каждые 15 секунд (кнопка «Остановить обновление» ставит автообновление на паузу; в скрытой вкладке запросы не идут). Показывает: сколько запросов выполняется сейчас и самый долгий из них, запросы и токены к моделям за последнюю минуту (с итогом и пиковым часом за сутки), расходы за 24 часа и самую дорогую модель — под запросами, токенами и расходами есть строка сравнения с предыдущими 24 часами (например, «▲ 12% к прошлым 24 часам»); почасовой график нагрузки за сутки (запросы, токены или деньги); кто нагружает — по ключам или по клиентам (`X-Title`) с переключением показателя (**Запросы / Токены / Расходы**); таблицу выполняющихся запросов (запросы дольше 30 секунд подсвечены, клик или Enter по строке открывает боковую панель `RequestDrawer` с деталями активного запроса) и таблицу моделей под нагрузкой: запросы и токены в минуту, доля лимита провайдера (если провайдер его сообщает), запросы за сутки и состояние (работает, остывает после ошибок с обратным отсчётом, ошибка, ключ отклонён, не проверялась). Клик по модели в этой таблице открывает под ней отдельный почасовой график запросов именно к этой модели на этом ключе за 24 часа; он обновляется вместе со страницей. Данные берутся из `GET /v1/api/analytics-dashboard?range=24h&compare=previous`, `GET /v1/api/usage-records` и `GET /v1/api/upstream-status`.

### Сбои моделей
Страница http://localhost:9000/v1/ui/failures (только master) — отдельный отчёт о том, какие модели и ключи провайдеров отказали, почему и удалось ли спасти запросы переключением на запасные модели. Период — **24 часа, 7 дней или 30 дней**. Показывает: сколько целей недоступно сейчас (остывают, с ошибкой, на ручной паузе), сколько запросов не спасено (клиент получил ошибку), сколько спасено переключением (включая дополнительную строку **«С первой попытки»** — долю запросов, прошедших без переключений по `first_attempt_requests / fallback_tracked_requests`) и долю неудачных попыток; карточки недоступных моделей с понятной причиной, исходным текстом ошибки, ключом, уровнем остывания и временем последней проверки (у ручной паузы есть кнопка «Снять паузу», у остальных — «Проверить сейчас» и «Пауза»). Форма «Поставить модель на паузу» под карточками хранит паузы в памяти сервиса. Под показателями «Запросов не спасено», «Спасено переключением» и «Неудачных попыток» есть строка сравнения с предыдущим периодом. График ошибок по времени; причины отказов человеческими словами вместе с кодом; надёжность моделей (худшие сверху; клик по модели открывает её отдельный график) и **цепочки переключений с серверной фильтрацией по модели и провайдеру и пагинацией** (`GET /v1/api/fallback-records?limit=10&offset=...&model=...&provider=...`, фильтр работает по многошаговым цепочкам целиком, возвращая `records`, `total_records` и `total`). Кнопка «Проверить все модели» запускает `POST /v1/api/upstream-health/run`.

**Кнопки управления.** На «Сбоях моделей» есть кнопки «Снять остывание» (для цели в cooldown) и «Сбросить предохранитель» (для провайдера с открытым или полуоткрытым circuit breaker); обе просят подтверждение. API: `POST /v1/admin/upstream-cooldowns/clear` и `POST /v1/admin/providers/{name}/circuit/reset` (только master).

### Мой ключ
Страница http://localhost:9000/v1/ui/my-key — для владельцев виртуальных ключей. Показывает имя ключа; предупреждение, если ключ отключён, бюджет исчерпан или израсходован на 80% и больше (с оценкой, на сколько дней хватит остатка при среднем расходе за последние 7 дней); бюджет (потрачено, лимит, период и когда обновится), лимиты запросов и токенов в минуту, запросы за сегодня; как подключиться — адрес API и доступные ключу модели с кнопками «Копировать» и ссылкой на примеры в документации; расходы по дням за 14 дней (если расходов не было, вместо пустого графика показывается надпись «За последние 14 дней расходов не было.»); последние отклонённые запросы за 30 дней с объяснением, что случилось и что делать. Master при открытии страницы видит подсказку перейти в **Quota**. Для страницы `GET /v1/api/quota/keys` дополнительно отдаёт `budget.period`, `budget.reset_at` и `allowed_models`.

### Карточки провайдера и модели
Только master. Страница `/v1/ui/provider?name=<провайдер>` показывает короткий конфиг (без секретов, ключи только отпечатками), состояние каждого ключа и модели (cooldown, пауза, ошибки, наблюдаемые лимиты), автомат circuit breaker (если настроен), скорость и долю успехов, где провайдер используется в правилах и итоги за период (`GET /v1/admin/providers/{name}/card`). Страница `/v1/ui/model?name=<модель>` показывает цепочку целей с состоянием, стратегию, объяснение маршрута без побочных эффектов (для p2c выбор случайный, для lkgp порядок зависит от ключа клиента) и граф топологии (`GET /v1/admin/models/{gateway_model}/card`). Кнопки с подтверждением: сброс circuit breaker, снятие cooldown, тест модели провайдера.

### Фоновые задачи
Страница `/v1/ui/jobs` (только master): список задач видео и PDF (id, тип, модель шлюза, владелец, статус, время создания) с фильтрами по типу и статусу и автообновлением, а также число активных запусков deep research из возможных. Статус — ответ провайдера при последнем опросе задачи клиентом (`GET /v1/videos/{id}`, `GET /v1/pdf/jobs/{id}`): «Выполняется», «Завершена» или «Ошибка» с текстом ошибки провайдера; колонка «Обновлена» — время этого опроса. Шлюз сам провайдеров не опрашивает, поэтому, если клиент перестал спрашивать о задаче, статус остаётся последним известным. «Неизвестно» — клиент ещё ни разу не получил статус (в том числе задачи, созданные до обновления шлюза). Видео с зафиксированным списанием всегда «Завершена». API: `GET /v1/admin/jobs?type=video|pdf&status=running|completed|failed|unknown&limit=` (только master); в ответе у задачи есть `status_error` и `status_updated_at`.

### Analytics (устар.)
На странице http://localhost:9000/v1/ui/usage-stats (в меню только у master; виртуальный ключ по прямой ссылке видит статистику только по своим вызовам) можно посмотреть подробную статистику использования; в навигации пункт подписан «Аналитика (устар.)», так как основной landing-страницей и основным журналом запросов теперь являются **Overview** и **Activity** выше, а эта страница сохранена как более детальная (но временная) альтернатива.

Вкладка **Analytics Dashboard** показывает сводный дашборд по выбранному периоду: KPI по запросам, токенам, стоимости, `cost_saved`, средней длительности, p50/p95 длительности запроса, среднему/p50/p95 TTFT (time to first token — задержке до первого чанка ответа, считается для streaming-ответов), активным запросам, fallback-ошибкам и отказам доступа; график токенов во времени; график стоимости по провайдерам; таблицы по resolved target, `X-Title`, reliability, виртуальным ключам и последним запросам. Дашборд работает через `GET /v1/api/analytics-dashboard` и поддерживает фильтры `range` (`24h`, `7d`, `14d`, `30d`, `90d`, `180d`, `365d`, `12m`), `bucket` (`hour`, `day`, `week`, `month`), `api_key_scope=unattributed`, `operation`, `gateway_model`, `provider`, `model`, `x_title`, `upstream_key_fingerprint`, `usage_source` и `estimated`. Исторические usage-строки с неполными `gateway_model`/`provider`/`model` не отбрасываются из этого дашборда, а группируются как `unknown`.

Дашборд также показывает расширенную аналитику:
- **Токены/с** — скорость генерации (completion-токены в секунду по строкам с известной длительностью) в KPI, в таблице resolved target и в разрезах по провайдерам.
- **Без failover (pin-honored)** — доля chat-запросов, обслуженных без единой неудачной upstream-попытки (по сохранённому в usage-записи полю `fallback_depth`). Считается только по запросам, для которых глубина fallback известна; операции без attempt-трейла в знаменатель не входят.
- **Показатели провайдеров** — отдельная таблица с per-provider скоростью генерации, средним TTFT, p95 длительности и слитой из fallback-событий статистикой попыток/ошибок/успешности; колонки `Ошибки fallback` и `Доля успешных` добавлены и в таблицу resolved target.
- **Счётчики за всё время** (только для master) — запросы, токены и стоимость с момента первого события. Они хранятся в отдельных таблицах `usage_hourly`/`usage_lifetime`, обновляются в той же транзакции, что и usage-запись, один раз бэкофиллятся из существующих строк при первом старте после обновления и переживают автоочистку сырых записей. График серии без активных фильтров строится по почасовым агрегатам, поэтому дальние диапазоны (`365d`, `12m`) показывают историю за пределами retention сырых строк; при любом активном фильтре серия считается по сырым строкам.
- **Client IP и User-Agent** — для каждой chat-usage-записи сохраняются IP пира и заголовок `User-Agent` клиента (обрезается до 256 символов); обе колонки видны в Recent Activity.

**Примечание**: страница статистики теперь учитывает успешные вызовы `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (Anthropic), `/v1/embeddings`, `/v1/rerank`, `/v1/images`, `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/diarize`, `/v1/pdf/convert`, `/v1/pdf/jobs`, `/v1/web/search`, `/v1/web/read`, `/v1/web/research` и `/v1/web/deep-research`. Для embeddings, rerank, image-, audio-, PDF- и web-операций gateway тоже пишет запись в statistics даже если downstream не вернул блок `usage`; в таком случае токеновые поля останутся нулевыми, но счётчик вызовов и metadata маршрута будут видны. Для других провайдеров значения токенов и стоимости всё равно могут оставаться пустыми или нулевыми, если их API не возвращают статистику по токенам или возвращают её в несовместимом формате. Локальный endpoint `/v1/messages/count_tokens` в usage-статистику не попадает.
Сбор usage-статистики выполняется независимо от `LOG_CHAT_ENABLED`. Переменная `LOG_CHAT_ENABLED` управляет только записью подробных chat-логов в директорию `logs/`.
В usage statistics первая колонка `Gateway Model` показывает исходную модель gateway, рядом колонка `Resolved Model` показывает полный фактически выбранный target в формате `provider/model`, например `devbox/zai.glm-5`, а колонка `Operation` показывает тип вызова (`chat` для OpenAI `/v1/chat/completions` и `/v1/responses`, `messages` для Anthropic `/v1/messages`, `embeddings`, `decisions`, `rerank`, `images_generation`, `images_edit`, `audio_speech`, `audio_transcription`, `pdf_conversion`, `web_search`, `web_read`, `web_research`, `web_deep_research`). Исторические записи, сделанные до этой правки, могут по-прежнему показывать `N/A` в `Gateway Model` или `Operation`, если в базе для них ещё не были сохранены `gateway_model` и `operation`.
Для fallback-ошибок c `response_format: {"type": "json_object"}` gateway теперь добавляет в `error_message` ещё и `system_preview` — первые 100 символов первого `system`-сообщения. Это помогает быстрее диагностировать кейсы, где downstream ждёт явное упоминание JSON в инструкциях, а полный prompt при этом остаётся скрыт.
Во вкладке **Latest Usage Records** колонка `Timestamp` показывает дату и время запроса в том же формате, что и **Fallback Chains**: `YYYY-MM-DDTHH:MM:SS`, без микросекунд. Колонка `X-Title` показывает одноимённый входящий HTTP-заголовок клиента, например значение из OpenAI SDK `extra_headers`. Запущенные запросы показываются вверху таблицы и выделяются цветом; после завершения они заменяются обычными usage-записями. Для запущенного chat-запроса (`/chat/completions`, `/responses`, `/messages`) в колонках `Prompt Tokens` и `Total Tokens` отображается предварительная оценка токенов запроса (tiktoken, помечается знаком `≈` в колонке `Estimated`); точные значения от провайдера появляются после завершения запроса. Также у запущенной строки заполняются `Gateway Model`, `Operation`, `Resolved Model`, `X-Title` и `Upstream Key Fingerprint` текущей попытки по мере их определения.
Там же колонка `Duration (ms)` показывает полную длительность обработки запроса gateway в миллисекундах. Для старых записей, созданных до добавления этого поля, значение может быть `N/A`.
Автоочистка usage-статистики запускается раз в сутки и удаляет записи старше 90 дней. Служебные записи учёта (outbox, компоненты, связи rollup, квитанции применения в `api_keys.db`) хранятся `ACCOUNTING_RETENTION_DAYS` дней (по умолчанию `180`, не меньше `90` — иначе gateway не стартует) и удаляются в том же суточном цикле. Ожидающие проекции события не удаляются никогда; квитанция удаляется только после удаления исходного события. Файл БД при этом не уменьшается: освобождённые страницы переиспользуются, `VACUUM` — только вручную.

### Virtual API keys
Страница http://localhost:9000/v1/ui/api-keys (доступна только мастеру под `GATEWAY_API_KEY`) позволяет создавать, редактировать и удалять виртуальные API-ключи с префиксом `lgk_`. Каждый ключ может иметь:

- `budget_usd` — лимит расходов в долларах. `null` = без лимита. Принимаются только конечные неотрицательные значения; `NaN`, `Inf` и отрицательные значения отклоняются с `400` ещё до записи в БД. Как только `spent_usd >= budget_usd`, gateway отвечает `429` на любые LLM-запросы этого ключа. Для каждого точно сопоставленного тарифицируемого маршрута durable accounting service до обращения к upstream атомарно резервирует бюджет (до `USD_BUDGET_RESERVATION_ESTIMATE`, по умолчанию `5.0` USD; если доступный остаток меньше оценки, но больше `0`, адаптивно резервируется доступный остаток вместо отказа `429`) и RPM/TPM. Успешный terminal owner фиксирует usage, outbox и фактическое списание exactly-once; при ошибке, отмене или запросе без terminal usage резерв освобождается. Это закрывает гонку параллельных и стриминговых запросов без дублирующих проверок в endpoint-коде.
  - **Chat-маршруты** (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) при допуске резервируют только `USD_BUDGET_ADMISSION_FLOOR` (по умолчанию `0.01` USD). Перед каждой upstream-попыткой (первая, ретрай, следующая модель fallback-цепочки) резерв пересчитывается по цене выбранной модели из `providers.json`: `оценка prompt-токенов × input_rate + (max_tokens | max_completion_tokens | max_output_tokens | 4096) × output_rate`, но не больше `USD_BUDGET_RESERVATION_ESTIMATE`. Модель без цены резервирует потолок `USD_BUDGET_RESERVATION_ESTIMATE`; Fusion-модели всегда держат потолок. Если остаток не покрывает даже стоимость промпта (но не меньше `USD_BUDGET_ADMISSION_FLOOR`), запрос получает `429 budget_exhausted` без обращения к upstream и без перехода к более дешёвой модели; отказ пишется в журнал отказов. Многошаговые запросы (Router: селектор + целевая модель; Responses web search: несколько шагов) резервируют только текущую попытку, а не накопленную стоимость прошлых шагов.
  - **Бюджет мягкий**: фактическая стоимость (валидный upstream `usage.cost` или локальный расчёт по `providers.json`) списывается полностью, даже если она больше резерва, поэтому `spent_usd` может превысить `budget_usd`; после этого запросы ключа получают `429`. Прочие тарифицируемые маршруты (embeddings, изображения, аудио и т. д.) резервируют фиксированную оценку `USD_BUDGET_RESERVATION_ESTIMATE`, как раньше.
- `rpm` / `tpm` — скользящее окно 60 секунд, хранится in-process. При превышении возвращается `429` с пояснением, какой именно лимит упёрся.
- `allowed_models` — whitelist имён gateway-моделей. Пустой список = доступ к любым моделям; непустой список — только к перечисленным. Этот список также фильтрует `/v1/models` и `GET /v1/models/{id}`: виртуальный ключ видит только разрешённые модели, а попытка запросить одиночную недоступную модель возвращает `403`. Master-ключ `GATEWAY_API_KEY` ограничениям не подчиняется и всегда видит полный каталог. В Web-UI режим выбирается явным переключателем **«Все настроенные модели»** / **«Только выбранные модели»** вместо неявного смысла пустого списка.
- `disabled` — мгновенно блокирует ключ без удаления. Заблокированные ключи возвращают одинаковый `403` с `detail="api_key_disabled"` и для Bearer/`X-Api-Key`, и для UI-сессии (без редиректа на login), чтобы поведение API и браузера оставалось симметричным.
- `metadata` — произвольный JSON-объект, удобно хранить owner/team/tag. Размер сериализованного значения ограничен 16 KB; превышение лимита возвращает `400`, и изменение не записывается.
- `budget_period` — периодический сброс счётчика `spent_usd`. Допустимые значения:
  - `none` (по умолчанию) — кумулятивный режим; `spent_usd` только растёт (историческое поведение).
  - `daily` — `spent_usd` сбрасывается в 0 каждый день в 00:00 UTC.
  - `monthly` — `spent_usd` сбрасывается в 0 первого числа каждого месяца в 00:00 UTC.
  Момент следующего сброса хранится в поле `budget_reset_at` (ISO-8601 UTC; вычисляется автоматически, при `none` — `null`). Фактический сброс выполняется фоновой задачей, которая проверяет наступление границы примерно раз в минуту, поэтому он происходит в пределах минуты от запланированного момента UTC. При изменении `budget_period` поле `budget_reset_at` пересчитывается автоматически. Настраивается через выпадающий список **Budget reset period** в Web-UI «API Keys», а также через Admin API.

Владельцы виртуальных ключей при логине в UI видят **Docs**, **Usage Statistics** со статистикой по собственным вызовам и **Quota**; **Fallback Analytics**, **Rules Editor**, **API Keys** и остальные master-разделы для них скрыты, а master-only API-эндпоинты отвечают `403`. Query-параметр `api_key_id` в usage endpoints не ограничивает master-ключ: master всегда видит общий usage по всем ключам, а virtual-key сессии всегда принудительно ограничены собственным ключом. В **Analytics Dashboard** master может отдельно посмотреть неатрибутированные строки через `api_key_scope=unattributed`. Списание `spent_usd` привязано к `api_key_id` и идёт через тот же `WriteBatcher`, что и основная таблица usage.

На странице `/v1/ui/api-keys` master-админ управляет виртуальными ключами и их лимитами. Таблица ключей загружается независимо от каталога моделей: `/v1/models` запрашивается только при первом открытии Create/Edit и кешируется до перезагрузки страницы. При ошибке диалог показывает явную кнопку повтора, а сохранённые `allowed_models`, которых больше нет в каталоге, остаются доступными для редактирования и не теряются при сохранении. Таблицу ключей можно фильтровать по названию/ID через поле поиска и сортировать по названию, дате создания или последнему использованию. Usage-статистика для master доступна как общий обзор на `/v1/ui/usage-stats`; per-key usage-фильтр для master не применяется.

CRUD над виртуальными ключами доступен через Admin API (master-only):
- `GET /v1/admin/api-keys` — список всех ключей вместе со значениями `api_key`, `spent_usd`, `last_used_at`, `budget_period`, `budget_reset_at`.
- `POST /v1/admin/api-keys` — создать новый ключ; принимает необязательное поле `budget_period` (`none`/`daily`/`monthly`); ответ содержит `api_key`, `budget_period` и `budget_reset_at`. В Web-UI список ключей остаётся замаскированным, а карточка редактирования показывает полный ключ master-админу.
- `PATCH /v1/admin/api-keys/{id}` — частичное обновление полей ключа, включая `reset_spent: true` для обнуления счётчика и `budget_period` для изменения периода сброса; ответ содержит обновлённые `budget_period` и `budget_reset_at`. Поддерживает опциональный заголовок `If-Match` со значением `ETag`, который возвращает `GET /v1/admin/api-keys/{id}`: при несовпадении ответ — `412 Precondition Failed` без применения изменений (защита от потери правок при одновременном редактировании ключа в двух вкладках); без `If-Match` поведение не меняется — сохранена обратная совместимость.
- `DELETE /v1/admin/api-keys/{id}` — удаление ключа.
- `GET /v1/admin/rejections` — список governance-отказов шлюза (только master-ключ). Query-параметры:
  - `api_key_id` (int, опционально) — фильтр по ID виртуального ключа.
  - `category` (string, опционально) — фильтр по категории: `auth_invalid`, `key_disabled`, `model_not_allowed`, `budget_exhausted`, `rate_limited`, `master_only`, `unauthorized`, `ip_blocked`.
  - `since` (ISO 8601 string, опционально) — записи начиная с указанного момента.
  - `limit` (int, по умолчанию 50, максимум 200) — лимит записей в ответе.
  - `offset` (int, по умолчанию 0) — смещение для постраничной выборки (используется UI-страницей).
  Ответ: `{"items": [...], "total": <кол-во по фильтру>}`. Каждый элемент: `id`, `timestamp`, `request_id`, `api_key_id`, `path`, `method`, `client_ip`, `status_code`, `category`, `reason`, `auth_source`, `x_title`.

### Аудит отклонений (Rejections Audit UI)
Страница http://localhost:9000/v1/ui/rejections (только master под `GATEWAY_API_KEY`) показывает журнал governance-отказов шлюза поверх `GET /v1/admin/rejections`. Таблица отображает время, категорию (цветной бейдж), HTTP-статус, метод, путь, ID ключа, входящий `X-Title`, client IP и причину. Доступны фильтры по категории, ID ключа и моменту начала (`since`), выбор размера страницы (25/50/100/200) и постраничная навигация (Newer/Older) через `offset`. Назначение — выявлять перебор ключей и зондирование, диагностировать, почему клиент блокируется (`model_not_allowed`/`budget_exhausted`/`rate_limited`/`ip_blocked`), и вести аудит решений шлюза независимо от логов провайдера. Пункт **Rejections** в верхней навигации виден только master-ключу. На мобильной ширине (<768px) в таблице остаются только Time/Category/Status — остальные поля (метод, путь, ключ, X-Title, client IP, причина) открываются нижним листом по клику на строку. Фильтры и номер страницы синхронизированы с query string, а при ошибке очередного запроса после успешной загрузки страница показывает предыдущий снимок (сохранён в `sessionStorage`) с бейджем «Stale · N мин назад» вместо очистки таблицы.

### Блокировка IP при подборе ключей (brute-force protection)
Шлюз автоматически временно блокирует клиентский IP, с которого идёт подбор API-ключей. Считаются **подряд идущие** неуспешные аутентификации (категория `auth_invalid` — неверный или отсутствующий ключ); успешная аутентификация с того же IP сбрасывает счётчик. Лимиты RPM/бюджета, отключённые ключи и прочие отказы в этот счётчик не входят.

По умолчанию после **5** неудачных попыток подряд IP блокируется на **20 минут**. Пока действует блок, любые запросы к защищённым эндпоинтам с этого IP получают `429 Too Many Requests` с заголовком `Retry-After` ещё до проверки ключа; `POST /auth/login` тоже возвращает `429`, чтобы блокировать дальнейшие попытки входа через форму. Публичные GET-пути (`/health`, `GET /auth/login`, `/static/*`) остаются доступны. Момент срабатывания блокировки один раз записывается в Rejections Audit с категорией `ip_blocked` (последующие заблокированные запросы не пишутся, чтобы не засорять журнал) и в лог приложения. Состояние временных блокировок хранится в памяти и сбрасывается при перезапуске шлюза.

При запуске и затем раз в сутки шлюз проверяет сохранённые события `ip_blocked` за последние 24 часа. Если для IP есть две или больше временных блокировок, он блокируется постоянно. Постоянный запрет хранится в `permanent_ip_blocks` в базе журнала отказов (`tokens_usage.db`), переживает перезапуск и возвращает `403` без `Retry-After` на защищённых маршрутах и при входе. Администратор может снять его в разделе **Постоянные блокировки IP** на странице `/v1/ui/rejections`; после снятия старые события не учитываются, а временный счётчик этого IP сбрасывается. API администратора: `GET /v1/admin/ip-blocks` — список; `DELETE /v1/admin/ip-blocks/{ip}` — снятие блокировки.

Настройки (переменные окружения):
- `IP_BLOCK_ENABLED` (по умолчанию `true`) — включение/выключение механизма.
- `IP_BLOCK_MAX_FAILURES` (по умолчанию `5`) — число неудач подряд до блокировки.
- `IP_BLOCK_DURATION_MINUTES` (по умолчанию `20`) — длительность блокировки в минутах.

### Gateway Documentation UI
Страница http://localhost:9000/v1/ui/docs доступна любому авторизованному пользователю и описывает, как подключаться к gateway-моделям через публичные API. Она показывает текущие gateway-модели из `models_fallback_rules.json`, `models_router_rules.json` и `models_operation_rules.json`, группирует их по capabilities (`chat`, `embeddings`, `decisions`, `rerank`, `images`, `audio_speech`, `audio_transcription`, `pdf_conversion`, `web_*`) и не делает сетевых запросов к downstream-провайдерам. Для virtual key с `allowed_models` каталог показывает только разрешённые gateway-модели.

В верхней части страницы блок **быстрого старта** из четырёх карточек показывает первые шаги: где взять API-ключ (`GATEWAY_API_KEY` или виртуальный ключ через страницу **API-ключи**), пример первого запроса через `curl`, пример на Python SDK (`openai`-клиент с `base_url` gateway) и ссылку на страницу расхода.

На странице отдельно расписаны параметры вызовов для `/v1/rerank`, `/v1/embeddings`, `/v1/images*`, `/v1/audio/speech`, `/v1/audio/voices`, `/v1/audio/transcriptions`, `/v1/audio/diarize`, `/v1/pdf/*` и web-сервисов `/v1/web/search`, `/v1/web/read`, `/v1/tavily/search`, `/v1/tavily/extract`, `/v1/web/research`, `/v1/web/deep-research`.
Все одиннадцать примеров кода снабжены кнопкой копирования (иконка в правом верхнем углу блока временно переключается на «Скопировано!») и используют origin текущей страницы; оглавление раздела на экранах от 1024px закрепляется в правой колонке (`position: sticky`) и подсвечивает текущий раздел при прокрутке, на более узких экранах остаётся обычным блоком ссылок сверху; при открытии Docs через публичный HTTP интерфейс показывает предупреждение о незащищённой передаче API-ключей и запросов.
Отдельная вкладка **Free-tier Providers** на этой же странице загружает Markdown для текущего языка из `static/locales/<locale>/free-tier-providers.md` и строит безопасный DOM без `innerHTML`. Поддерживаемые языки определяет `static/locales/registry.json`; отсутствие локализованного файла завершается явной ошибкой без языкового fallback. Старый `GET /v1/ui/docs/free-tier-providers.md` и `examples/free-tier-providers.md` сохранены только для совместимости.

### Playground
Страница http://localhost:9000/v1/ui/playground (доступна мастеру и обычным ключам) предоставляет UI для ручного тестирования operation endpoints. Обычным ключам показываются только модели, разрешённые их `allowed_models`; пустой список ограничений означает доступ ко всем настроенным моделям. Прямой выбор провайдера доступен только мастеру. Старый путь `/v1/ui/web-playground` сохранён как совместимый alias. Playground разделён на секции **Chat**, **Web**, **Speech to Text**, **Text to Speech**, **Image Generation**, **Image Editing** и **PDF Conversion**; выпадающие списки моделей заполняются из сконфигурированных в `models_operation_rules.json` секций `web_search`, `web_read`, `web_research`, `web_deep_research`, `audio_speech`, `audio_transcriptions`, `images_generations`, `images_edits` и `pdf_conversions`.

**Маршрут ответа и копирование.** После запроса песочница показывает, какая модель и какой провайдер реально ответили и сколько было попыток (по `X-Request-ID`; если журнал попыток ещё не записан, запрос повторяется до 3 раз с паузой 700 мс), а также кнопки «Скопировать как curl» и «Скопировать как Python» (вместо ключа подставляется `$LLM_GATEWAY_API_KEY`).

Для формул `math_ocr_provider=off` отключает распознавание, `auto` включает автоматическое распознавание через DeepSeek; `mathpix` и `local_im2latex` выбирают отдельного провайдера.
Опция `md_images=true|false` выбирает MD с изображениями или без них (по умолчанию `true`); изображения в DOCX не меняются. В песочнице доступен выбор «Изображения в MD».

При временном сетевом обрыве во время опроса PDF-задачи Playground показывает восстановление связи и продолжает запрашивать статус того же задания, не загружая документ повторно. Ошибки HTTP и ошибки самой конвертации по-прежнему завершают запрос.

Кнопки действий используют общие primary/secondary состояния светлой и тёмной темы. На экранах до 480 px группы полей занимают ширину формы без ложной 160-пиксельной flex-высоты, поэтому вертикальный ритм сохраняется во всех секциях.

Секция **Chat** построена вокруг ленты сообщений (chat-first layout): форма отправки закреплена под лентой, а необязательные параметры (`top_p`, `max_tokens`) убраны в раскрывающийся блок «Дополнительные настройки». Обычные (не-Fusion) модели отправляются с `stream: true` и ответ ассистента дозаполняется по мере получения `data:`-чанков SSE; пока идёт стриминг, кнопка `Send` заблокирована и рядом появляется кнопка **Cancel**, обрывающая запрос через `AbortController` — уже полученный текст остаётся в пузыре с пометкой «(отменено)». В поле сообщения `Enter` отправляет чат, а `Shift+Enter` вставляет перенос строки. Селектор моделей секции **Chat** включает обычные fallback-модели, Fusion-ансамбли (`models_fusion_rules.json`) и Router-модели (`models_router_rules.json`); Fusion-модели помечены суффиксом `· Fusion` и, поскольку gateway отклоняет `stream: true` для Fusion, всегда отправляются как обычный буферизованный запрос. При выборе Fusion-модели появляется чекбокс **include_details** (по умолчанию включён) — он передаётся в запрос как `fusion.include_details`. Если в ответе есть поле `fusion`, под текстом ассистента раскрывается блок «Fusion ensemble» с атрибуцией main/judge, структурным разбором судьи (agreements/disputes/per-model insights/blind spots) и ответами панели (контент панели показывается только при включённом `include_details`, ошибочные панелисты помечаются отдельно). Router-модели вызываются как обычный chat, а подробности выбора возвращаются в поле `router` JSON-ответа.

Селектор **Тип моделей** в секции **Chat** переключает форму между моделями шлюза (поведение по умолчанию) и моделями провайдеров. В режиме «Модели провайдеров» вместо списка моделей шлюза появляются два списка: провайдер из `providers.json` и его модель, которая загружается по `GET /v1/config/providers/{provider}/models`. Такой запрос уходит выбранному провайдеру напрямую: gateway передаёт имя модели upstream как есть, не применяя model policy, правила Fusion/Router и цепочку fallback, поэтому ошибка провайдера показывается в чате как есть, без молчаливой подмены другой моделью. Если каталог моделей провайдера загрузить не удалось, список остаётся пустым и под формой выводится причина ошибки. Технически режим включается master-only заголовком `X-LLMGateway-Provider: <provider>` у обычного `POST /v1/chat/completions`, так что учёт токенов и стоимости работает как для остальных чат-запросов; виртуальные ключи получают на этот заголовок `403`, а неизвестный провайдер — `404`.

В секции **Web** остались прежние формы для `/v1/web/search`, `/v1/web/read`, `/v1/tavily/search`, `/v1/tavily/extract`, `/v1/web/research` и `/v1/web/deep-research`. Search/Read-формы поддерживают `include_raw_content`, `read_model`, `include_domains`, `exclude_domains`, `include_images` и Tavily-compatible extract/search параметры. Для deep research доступен чекбокс **Generate illustrations** — если он включён, gateway прогонит запрос через GPT Researcher с включённым image generation.

Остальные секции вызывают существующие OpenAI-compatible маршруты gateway. **Text to Speech** загружает список голосов для выбранной модели через `/v1/audio/voices?model=...`, даёт выбрать язык, отправляет JSON в `/v1/audio/speech`, показывает audio-player и добавляет ссылку на скачивание audio-файла; поле **Инструкции** передаётся как `instructions` (эмоция и стиль речи для моделей вроде Qwen3-TTS). Переключатель **Диалог (несколько голосов)** превращает текст в список реплик: каждая строка пишется как `id_голоса: реплика` и уходит в `input` как `{"text", "voice"}`, а поле **Голос** остаётся голосом по умолчанию; строка без `id_голоса:` останавливает отправку с ошибкой. **Speech to Text** отправляет `multipart/form-data` в `/v1/audio/transcriptions`, поддерживает выбор языка/формата ответа и добавляет скачивание результата; в списке моделей есть и модели с разбивкой по спикерам. **Диаризация** отправляет аудиофайл в `/v1/audio/diarize` с выбором формата (`json`/`rttm`) и `min_duration` и показывает таблицу сегментов «спикер — начало — конец». **Image Generation** и **Image Editing** имеют выбор размера изображения, показывают полученные `url`/`b64_json` изображения в галерее и добавляют ссылки на скачивание; `url` может быть как HTTP(S)-ссылкой, так и `data:image/...;base64,...`. Editing отправляет до 4 файлов `image[]` и опциональный `mask` в `/v1/images/edits`. **PDF Conversion** запускает асинхронную задачу через `/v1/pdf/jobs`, отправляет реальные параметры converter-сервиса (`output=both|docx|md`, `language` в формате вроде `rus+eng`, `target_language` для перевода, `math_ocr_provider`, `formulas_max_pages`, `max_pages`, `password`, `ocr_preprocess_save`), показывает прогресс/ETA и после завершения строит ссылки на скачивание артефактов через `/v1/pdf/jobs/{job_id}/download/{artifact}?model=...`.

Сгенерированные иллюстрации возвращаются в ответе `/v1/web/deep-research` отдельным полем `images[]` (элементы `{url, prompt, alt_text}`). Когда провайдер возвращает байты изображения, gateway атомарно публикует локальный PNG в `<GATEWAY_OUTPUTS_DIR>/images/{research_id}/image_*.png` и отдаёт его по `/outputs/images/...`; startup fail-closed проверяет запись, rename и удаление в этом каталоге. Доступ к `/outputs/images` защищён той же auth-логикой, что и остальные gateway-эндпоинты; отдельный `api_key` не требуется, когда файл отдаётся тому же сеансу, что получил URL. Только эти локально опубликованные PNG автоматически удаляются фоновой задачей через **10 дней** после создания; интервал проверки — раз в сутки. В Docker Compose они находятся в project-scoped volume `gateway_outputs` и сохраняются при restart/recreate и обычном `down`/`up`; `docker compose down -v` удаляет volume безвозвратно. Если провайдер возвращает готовый внешний URL, gateway передаёт его без локального копирования, а срок доступности определяет провайдер.

### Единая система темизации UI
Все страницы UI (`rules-editor`, `usage-stats`, `api-keys`, `gateway-docs`, `web-playground`, `quota`) подключают единый `static/theme.js` и `static/theme.css`. `theme.js` управляет переключением light/dark/system-режима через единый ключ `llmgateway:theme` в `localStorage`, автоматически мигрирует устаревшие ключи (`darkMode`, `theme`) и диспатчит событие `llmgateway:theme-changed`. CSS-переменные (`--bg`, `--bg-elevated`, `--text`, `--border`, `--accent` и др.) объявлены один раз в `theme.css`.

### Проверка транслятора

Инструмент отладки трансляции запросов между форматами OpenAI и Anthropic. Позволяет без реального вызова провайдера посмотреть, как gateway преобразует тело запроса на каждом шаге пайплайна.

- **URL**: `/v1/ui/translator-debug`
- **Права доступа**: только master (GATEWAY_API_KEY). Виртуальные ключи получают 403.
- **Что показывает**: 7-шаговую цепочку трансформаций — от оригинального запроса клиента до итогового ответа в формате клиента, включая промежуточные OpenAI-представления и мок ответа провайдера.
- **Как использовать**: выбрать source/target формат, вставить JSON запроса, опционально вставить мок-ответ провайдера, нажать «Run translation». Каждый шаг отображается в readonly-блоке с кнопкой копирования.
- **Пресеты**: кнопки «OpenAI sample», «Anthropic sample», «Tool-use sample» заполняют поле примерными запросами.

API эндпоинт: `POST /v1/admin/translator/debug` — принимает `{source_format, target_format, request_body, mock_provider_response?}`, возвращает массив из 7 шагов.

### Pricing UI

Страница `/v1/ui/pricing` доступна только master-ключу и позволяет управлять ценами на токены по каждой модели и рассчитывать стоимость запросов.

- **URL**: `/v1/ui/pricing`
- **Права доступа**: только master (GATEWAY_API_KEY); виртуальные ключи получают 403.

**Секция Editor** отображает таблицу (provider, model, input rate, output rate) с редактированием в ячейках. Кнопка «Add Row» добавляет новую строку, «Delete» удаляет, «Save Changes» записывает весь список в `providers.json` через PUT-запрос. Изменённые строки подсвечиваются. Запись атомарная; если файл содержал JSON5-комментарии — они сохраняются в резервную копию перед перезаписью. На мобильной ширине (<768px) в таблице остаются только Provider/Model — колонки ставок скрыты, кнопка «›» у строки открывает нижний лист с редактированием input/output rate для этой строки.

Таблица показывает не только модели, явно прописанные в `providers.json`, но и все модели, реально используемые конфигурацией (`models_fallback_rules.json`, `models_operation_rules.json`, `models_fusion_rules.json`, `models_router_rules.json`) и ещё не имеющие цены. Каждая строка помечена статусом `source`:
- `configured` — цена явно задана в `providers.json` (редактируемая строка, как раньше);
- `openrouter_autofill` — модель провайдера `openrouter` найдена в каталоге OpenRouter (`/api/v1/models`), цена подставлена автоматически и записана в `providers.json` (бейдж «Auto-filled from OpenRouter», строка остаётся редактируемой);
- `operation_default` — модель используется только служебной операцией (embeddings/rerank/images/audio/web/pdf) и ещё не имеет цены; строка нередактируема, показывает `$0.10 за запрос` (значение по умолчанию для операционных моделей, см. ниже) и кнопку «Set manual price» для перехода к ручному вводу;
- `upstream_only` — обычная (chat) модель без известной цены, стоимость которой учитывается только по данным upstream (`usage.cost`); строка тоже нередактируема до нажатия «Set manual price»;
- `awaiting_openrouter_catalog` — модель провайдера `openrouter`, каталог цен которого ещё не был загружен сервисом `OpenRouterFreeModelsService`; после первой успешной синхронизации строка автоматически переклассифицируется в `openrouter_autofill` или в один из статусов выше.

Автозаполнение выполняется на каждом GET-запросе к `/v1/admin/pricing`: если находятся цены для используемых моделей `openrouter`, они атомарно (CAS, с проверкой ревизии) дописываются в `providers.json`, без удаления уже настроенных цен других провайдеров.

**Секция Calculator** — выберите модель из списка, введите количество prompt- и completion-токенов, нажмите «Calculate». Серверный расчёт возвращает точную стоимость в USD с 6 знаками после запятой и текущие ставки модели.

Ставки хранятся в блоке `models` каждого провайдера в `providers.json`:

```json
[
  {
    "openai": {
      "baseUrl": "https://api.openai.com/v1",
      "apikey": "${APIKEY_OPENAI}",
      "models": {
        "gpt-4o": { "input_rate": 2.5, "output_rate": 10.0 },
        "gpt-4o-mini": { "input_rate": 0.15, "output_rate": 0.60 }
      }
    }
  }
]
```

Единицы измерения — **USD за 1 миллион токенов**. Помимо `input_rate` и `output_rate`, для модели можно задать опциональное поле `cached_input_rate` (USD за 1M кешированных входных токенов) — при его наличии локальный расчёт стоимости учитывает `cached_tokens`. После сохранения конфигурация перезагружается без рестарта сервера. Если upstream-ответ не содержит `usage.cost` или возвращает `usage.cost: null`, gateway рассчитывает `cost` локально по текущим ставкам модели и фактическим prompt/completion-токенам; если тариф токенной модели отсутствует или некорректен, применяется default `0.1 USD` за успешный запрос, а запись помечается флагом `cost_unavailable=True`. Валидный upstream `usage.cost`, включая `0`, остаётся источником истины.

API эндпоинты (master-only):
- `GET /v1/admin/pricing` — список пар (provider, model), которые либо явно настроены в `providers.json`, либо реально используются конфигурацией; каждая запись содержит `source` (`configured`/`openrouter_autofill`/`operation_default`/`upstream_only`/`awaiting_openrouter_catalog`) и, для операционных моделей без цены, `default_cost_per_request`.
- `PUT /v1/admin/pricing` — обновить весь список цен; атомарная запись в `providers.json`.
- `POST /v1/admin/pricing/calculate` — `{provider, model, prompt_tokens, completion_tokens}` → `{cost_usd, input_rate, output_rate}`.

### Provider Topology

Тот же граф вынесен на отдельную страницу `/v1/ui/topology` (пункт меню «Топология» рядом с «Фоновые задачи», только master): модели шлюза слева, провайдеры справа, данные обновляются каждые 5 секунд, есть кнопка «Обновить» и переключатель автообновления. В деталях узла (клик по узлу) для провайдера показывается ссылка «Карточка провайдера» (`/v1/ui/provider?name=...`), для модели — «Карточка модели» (`/v1/ui/model?name=...`). Вкладка **Topology** на устаревшей странице аналитики продолжает работать; ссылки на карточки в ней видит только master. Граф общий для обеих страниц (`static/topology-graph.js`, `static/topology-graph.css`).

На странице статистики есть вкладка **Topology** — интерактивная **карта маршрутизации** на основе [@xyflow/react](https://reactflow.dev/). Она показывает не только провайдеров, но и то, как gateway-модели маршрутизируются по fallback-цепочкам, с живыми метриками поверх. Граф читается слева направо тремя слоями:

- **LLM Gateway** — центральный узел слева.
- **Gateway-модели** — по одному узлу на каждое правило из `models_fallback_rules.json`; в подписи число шагов цепочки и счётчик активных запросов.
- **Провайдеры** (справа) — объединение настроенных провайдеров и всех провайдеров, упомянутых в fallback-целях. Цвет рамки: зелёный — `ok`, красный — `error`, серый — `invalid`. Провайдер, на который ссылается правило, но которого нет в конфиге, помечается «not configured» — сигнал, что правило ведёт в никуда.

Рёбра отражают маршруты:

- `gateway → модель` — алиасы; анимируются при активном трафике модели.
- `модель → провайдер` — шаги fallback, подписанные номером приоритета (1, 2, 3…); анимируются и подсвечиваются, когда по маршруту идут активные запросы.
- Пунктирное оранжевое ребро с пометкой `ctx` — `context_overflow_fallback`.

Интерактив:

- **Клик по gateway-модели** подсвечивает её цепочку и приглушает остальное; клик по фону или другому узлу — сброс.
- **Панель деталей** (клик по узлу): для провайдера — health / configured / active / penalty / модели; для gateway-модели — полная цепочка с `retry_count`/`retry_delay`, активные флаги (`rotate_models`, `dynamic_penalty`, `strip_think_tags`, `compress_tool_results`), `max_total_attempts` и цель `context_overflow`.
- **Auto-refresh** (включён по умолчанию) перечитывает данные каждые 5 секунд без сброса масштаба/позиции графа и выбранной цепочки; рядом — кнопка ручного Refresh. Опрос приостанавливается, пока вкладка скрыта.
- **Адаптивная высота**: область карты занимает свободную высоту окна (не опускаясь ниже прежнего минимума ~520px), поэтому на высоких экранах видно больше графа без лишнего пустого пространства снизу.

Привязка активных запросов точна до ребра `модель → провайдер` (в записи активного запроса есть и `gateway_model`, и `provider`). Виртуальный ключ видит только свои активные запросы в поле `active_requests`. Данные кешируются в памяти на 5 секунд.

API эндпоинт: `GET /v1/topology` (требует авторизации; доступен всем ключам).

React + ReactFlow поставляются как локальный ESM-бандл `static/vendor/topology.bundle.mjs` (~300 KB minified) и соседний CSS-файл `static/vendor/topology.bundle.css` (~15 KB) — CSS критичен для раскладки (без него ноды получают `position: static` и стэкаются в столбик вместо слоёной раскладки слева направо). Никаких обращений к внешним CDN из браузера не происходит — UI работает в закрытых сетях. При сбое загрузки бандла отображается сообщение об ошибке с кнопкой Retry.

Пересборка бандла (нужна только если меняются версии React/ReactFlow):

```bash
cd frontend/topology
npm install
npm run build  # выводит static/vendor/topology.bundle.{mjs,css}
```

Источник бандла — `frontend/topology/entry.mjs`, версии зафиксированы в `frontend/topology/package.json`. Готовые `topology.bundle.mjs` и `topology.bundle.css` коммитятся в git; `node_modules/` — нет (см. `.gitignore`).

### Quota Dashboard
Страница http://localhost:9000/v1/ui/quota доступна всем авторизованным пользователям и показывает текущую загрузку rate-limit окон в реальном времени.

**Зарезервированный бюджет и лимиты провайдеров.** У ключа показывается зарезервированный бюджет («зарезервировано под выполняющиеся запросы»; то же на «Моём ключе»). Для master добавлен блок «Лимиты API-провайдеров»: лимиты из `upstream_limits` провайдеров и моделей, то, что шлюз сам насчитал (запросы и токены за минуту и сутки по ключу провайдера), и лимиты, о которых сообщил провайдер (осталось/лимит/время сброса). Данные: `GET /v1/admin/provider-limits` (только master).

- **URL**: `/v1/ui/quota`
- **Права доступа**: master видит все виртуальные ключи; виртуальный ключ видит только свою карточку.
- **Что показывает**: для каждого виртуального ключа — текущие RPM (requests/min) и TPM (tokens/min) в скользящем 60-секундном окне, прогресс-бары с цветовой индикацией (зелёный < 60%, жёлтый 60–85%, красный > 85%), countdown до сброса окна, остаток бюджета и количество fallback-событий за 24 часа.
- **Polling**: данные обновляются каждые 5 секунд; countdown обновляется клиентски каждую секунду без обращения к серверу.
- **Состояния данных**: первая ошибка загрузки показывает кнопку повторной попытки. Если обновление не удалось после успешной загрузки, уже показанные данные сохраняются и помечаются как устаревшие до следующего успешного polling-цикла. Переключение русского/английского языка перерисовывает сохранённый снимок без дополнительного запроса квот.

API эндпоинт: `GET /v1/api/quota/keys` — возвращает JSON-массив с per-key снэпшотом (включая `budget.reserved_usd` — текущий резерв в полёте — и `budget.remaining_usd` — доступный остаток бюджета); кешируется на 5 секунд и автоматически инвалидируется при админских операциях с ключами (`POST`/`PATCH`/`DELETE /v1/admin/api-keys`).

### Upstream subscription quotas

Gateway может отображать остатки квот у upstream-провайдеров (GitHub Copilot, Gemini CLI, Antigravity) прямо в Quota Dashboard.

**Поддерживаемые провайдеры:**
- `github_copilot` — paid и free форматы ответа GitHub Copilot API (`quota_snapshots` / `monthly_quotas` + `limited_user_quotas`).
- `gemini_cli` — проверяет доступность Google Cloud через Cloud Resource Manager.
- `antigravity` — stub-провайдер, возвращает пустой snapshot.

**Необходимые переменные окружения:**
- `GITHUB_COPILOT_TOKEN` (или любое другое имя через `token_env`) — Copilot access token.
- `GEMINI_CLI_TOKEN` — Google Cloud access token для Gemini CLI.

**Конфигурация `providers.json`:**
```json
[
  {
    "github_copilot": {
      "baseUrl": "https://api.github.com",
      "apikey": "${APIKEY_X}",
      "subscription_quota": {
        "kind": "github_copilot",
        "token_env": "GITHUB_COPILOT_TOKEN"
      }
    }
  }
]
```

Блок `subscription_quota` опционален. Провайдеры без него полностью игнорируются фетчером — обратная совместимость сохраняется.

**Endpoint:** `GET /v1/admin/upstream-quotas` — доступен только master-ключу (403 для виртуальных ключей). Возвращает список `SubscriptionQuotaSnapshot` с полями:
- `provider`, `kind`, `plan`, `reset_date` — meta-информация.
- `categories` — словарь `{name: {used, total, remaining, unlimited}}`.
- `error` — `null` при успехе, иначе текст ошибки.

Данные кешируются на 60 секунд (ошибки — на min(30, ttl/2)). В Quota Dashboard upstream-секция отображается только master-пользователю и скрывается при 403.

### Free LLM Catalog
Страница http://localhost:9000/v1/ui/free-models доступна обеим ролям (master и виртуальные ключи) и показывает каталог бесплатных LLM-моделей с [freellmapi.co](https://freellmapi.co/models), отфильтрованный по разумному месячному лимиту токенов.

- **URL**: `/v1/ui/free-models`
- **Источник**: `GET https://api.freellmapi.co/v1/latest` — открытый JSON без парсинга HTML, обновляется у источника примерно раз в сутки.
- **Критерий фильтра**: показываются только модели, у которых нижняя граница месячного токен-бюджета источника (например, `~50-100M` → 50M) не меньше порога — по умолчанию 30 000 000 токенов/мес, настраивается через `FREE_LLM_CATALOG_MIN_MONTHLY_TOKENS`. Модели с неизвестным бюджетом (`free · 40 RPM`, `promo (trial)` и т.п.) в список не попадают. Провайдер отображается, если у него осталась хотя бы одна модель.
- **Что показывает**: группировку по провайдерам (сортировка по максимальному бюджету провайдера), для каждой модели — название, `modelId` (моноширинный, с кнопкой копирования), бюджет-строку источника, заполненные лимиты (RPM/RPD/TPM/TPD — только те, что реально заданы), контекстное окно, бейджи vision/tools и раскрываемый блок «особенности подключения» (quirks).
- **Обновление данных**: фоновая задача забирает каталог при старте шлюза и затем раз в 24 часа; пока нет ни одного успешного снапшота, повтор происходит каждые 5 минут. Данные хранятся в памяти и не поштучно поллятся страницей — она делает один запрос при загрузке плюс повтор по кнопке.
- **Состояния**: пока не было ни одного успешного снапшота — «данные недоступны» с текстом последней ошибки; если снапшот есть, но последнее обновление упало — уже показанные данные остаются на экране с пометкой «по состоянию на \<дата\>» и текстом ошибки.
- **Мобильная ширина**: кнопки «Retry» и копирования `modelId` имеют высоту не менее 44px (сенсорный target).
- **Поиск и разделение «Настроенные/Внешние»**: строка поиска фильтрует модели по названию, `modelId` и имени провайдера (debounce 200мс); переключатель «Все / Настроенные / Внешние» доступен, когда удалось получить список настроенных моделей через `GET /v1/config/providers/structured` (master-роль — у виртуальных ключей этот запрос отдаёт 403, и каталог остаётся единым списком без бейджей, как раньше). При успешном запросе каталог делится на секции «Настроенные (N)» и «Внешние (M)» с бейджами у каждой модели.

API эндпоинт: `GET /v1/api/free-models` — отдаёт `{updatedAt, sourceVersion, sourceGeneratedAt, lastError, minMonthlyTokens, providers}`; доступен обеим ролям.

### Fallback Analytics
На странице статистики доступна вкладка **Fallback Analytics**, которая показывает детальную информацию о переходах между провайдерами (fallback events). Вкладка содержит две подвкладки:

- **Summary** — агрегированная сводка отказов по периодам. Показывает, какой провайдер/модель отказывал, с какой ошибкой (429, timeout и т.д.), сколько раз, и среднее время попытки.
- **Chains** — детальные цепочки фолбэков по конкретным запросам. Показываются только запросы, в которых было 2+ попытки. В заголовке цепочки отображается входящий `X-Title`. Каждую цепочку можно раскрыть и увидеть последовательность: какие провайдеры были попробованы, причину отказа каждого, расширенное сообщение ошибки для generic upstream-ошибок и transport-ошибок (`ReadTimeout`, `ConnectTimeout`, `ConnectError`) с краткой сводкой payload, и сколько времени заняла каждая попытка (с визуальной шкалой длительности). Если в цепочке была попытка с `401`/`403`, свёрнутая карточка дополнительно помечается плашкой «Доступ запрещён — модель в кулдауне» с перечнем `provider/model`: такую цель gateway на 10 минут исключает из ротации, и это сигнал починить ключ или тариф.
- **Upstream Analytics** — быстрые агрегаты по `provider/model/upstream_key_fingerprint`: количество попыток, успехов, ошибок, success rate, средняя и максимальная длительность. Это помогает отличать проблемы конкретного upstream-ключа от проблем всей модели или клиента.

Данные о фолбэках и upstream analytics хранятся в таблице `fallback_events` в той же БД (`tokens_usage.db`) и подлежат той же автоочистке (90 дней). Fallback-события и успешные usage-записи сохраняют название клиента: непустой `X-Title`, иначе `originator`, иначе `User-Agent`. В исходящих запросах с идентификацией гейтвея `HTTP-Referer` указывает на `https://github.com/LKosoj/LLMApiGateway`; usage-записи также сохраняют `upstream_key_fingerprint`, чтобы можно было сверять токены и стоимость с выбранным upstream-ключом или клиентским названием без раскрытия самого секрета.

API эндпоинты:
- `GET /v1/api/fallback-stats/{period}` — агрегированная статистика отказов (period: hour/day/week/month)
- `GET /v1/api/fallback-records?limit=25&offset=0` — цепочки фолбэков с пагинацией
- `GET /v1/api/upstream-status` — read-only runtime status upstream-ключей (`healthy`/`invalid`/`error`, last check, last error, cooldown/quota, `observed_limits`, `cooldown_escalation_level`)
- `POST /v1/api/upstream-health/run` — ручной health probe upstream-ключей из текущих fallback-правил
- `GET /v1/api/upstream-stats/{period}` — агрегаты success/latency/error по provider/model/key (period: hour/day/week/month)

Ответы `GET /v1/api/usage-stats/{period}`, `GET /v1/api/fallback-stats/{period}` и `GET /v1/api/upstream-stats/{period}` кешируются в памяти на 30 секунд. Это защищает SQLite от повторных full-scan агрегаций, когда дашборд открыт сразу в нескольких вкладках и каждая периодически перезапрашивает данные. Задержка в 30 секунд незаметна в UI, который всё равно показывает снимок с последнего polling-цикла.

![Пример конфигурации](./images/statistics-example-01.png)

![Пример конфигурации](./images/statistics-example-02.png)


## Файл .env

Создайте файл `.env` на основе примера `.env.example`:
```bash
cp .env.example .env
```

Переменные окружения процесса всегда имеют приоритет над значениями из `.env`. Если `LLMGATEWAY_ENV_FILE` не задана, direct-запуск читает project `.env` только для переменных, которых ещё нет в окружении процесса. Явно выбранный через `LLMGATEWAY_ENV_FILE` файл должен быть абсолютным regular non-symlink файлом; ошибка чтения/разбора или duplicate key завершает запуск без частичного применения значений. В production systemd эту переменную задаёт сгенерированный `runtime.env`, а пользовательские секреты остаются в отдельном `gateway.env`.

При сохранении конфигурации через редактор или перечитывании изменённых JSON-файлов через `POST /v1/config/resync` выбранный файл окружения читается повторно: новые переменные, например `APIKEY_OPENCODE`, становятся доступны без перезапуска. Уже существующие переменные не перезаписываются; для изменения их значений нужен перезапуск. Само редактирование `.env` перечитывание не запускает.

 ### Пример конфигурации **.env**:
 ```
# У этого gateway должен быть собственный API-ключ, который клиенты используют для доступа
# Передавайте его в HTTP-заголовке как "Authorization: Bearer <ThisGatewayApiKey>"
GATEWAY_API_KEY=<ThisGatewayApiKey>

# Максимальное количество файлов логов, которые нужно хранить
# Более старые файлы будут удаляться
LOG_FILE_LIMIT=15

# Максимум принятых небухгалтерских SQLite-записей в очереди WriteBatcher
WRITE_BATCHER_QUEUE_MAXSIZE=4096

# Максимум дочерних операций одного deep research исследования
DEEP_RESEARCH_MAX_CHILDREN=1024

# Общий byte-budget, очередь одного stream observer и максимум одного SSE event
STREAM_OBSERVATION_BUFFER_MAX_BYTES=33554432
STREAM_CHUNK_QUEUE_MAXSIZE=32
STREAM_EVENT_MAX_BYTES=1048576

# Максимум одного JSON-ответа и общий process-wide budget наблюдения JSON
JSON_RESPONSE_MAX_BYTES=8388608
JSON_RESPONSE_INFLIGHT_MAX_BYTES=33554432

# Лимиты multipart-файлов и process-wide admission для обработки upload
AUDIO_UPLOAD_MAX_BYTES=33554432
IMAGE_UPLOAD_MAX_FILE_BYTES=16777216
IMAGE_UPLOAD_MAX_TOTAL_BYTES=67108864
PDF_UPLOAD_MAX_BYTES=83886080
UPLOAD_INFLIGHT_MAX_BYTES=268435456
UPLOAD_ADMISSION_TIMEOUT_SECONDS=5
AUDIO_DECODED_MAX_BYTES=100663296

# Изолированные процессы deep research и максимальное ожидание admission
DEEP_RESEARCH_PROCESS_CAPACITY=1
DEEP_RESEARCH_ADMISSION_TIMEOUT_SECONDS=5

# Включение/выключение логирования chat-сообщений в папку /logs (true/false)
# Полезно для отладки
LOG_CHAT_ENABLED=false

# Временный debug-режим для расследования fallback-ошибок.
# Когда true, warning-логи не вырезают messages из неуспешных fallback attempts.
# Включайте только на время диагностики, потому что в лог попадёт полный prompt/history.
LOG_FALLBACK_FULL_MESSAGES=false

# Опциональные диагностические заголовки X-Routed-Via и X-Fallback-Attempts
ROUTING_DIAGNOSTIC_HEADERS=false

# Провайдер fallback по умолчанию, который используется, если gateway не распознал
# полученную модель в fallback-правилах
FALLBACK_PROVIDER=openrouter

# Ключи ваших провайдеров. Используются в providers.json
# Заполните нужные вам ключи или добавьте свои
APIKEY_OPENROUTER=<your_openrouter_api_key>
APIKEY_REQUESTY=<your_requesty_api_key>
APIKEY_OPENAI=<your_openai_api_key>
APIKEY_NEBIUS=<your_nebius_api_key>
APIKEY_TOGETHER=<your_together_api_key>
APIKEY_KLUSTERAI=<your_klusterai_api_key>
```

### Переменные окружения

| Переменная | Описание | Значение по умолчанию |
|----------|-------------|---------|
| `GATEWAY_API_KEY` | Фиксированный API-ключ, который клиенты должны использовать для доступа к этому gateway | *required* |
| `GATEWAY_OUTPUTS_DIR` | Абсолютный root для generated outputs; writer, authenticated StaticFiles и retention используют его подкаталог `images` | `<project>/outputs` (`/app/outputs` в Docker) |
| `LLMGATEWAY_ENV_FILE` | Абсолютный путь к единственному explicit environment file. Не задавайте эту переменную внутри самого файла; production systemd записывает её в `runtime.env`. | project `.env` when unset |
| `LLMGATEWAY_LOG_DIR` | Единый абсолютный root для gateway/chat log writers и cleanup | `<project>/logs` (`/var/log/llm-gateway` в systemd) |
| `LLMGATEWAY_EXPECTED_PRODUCT_VERSION` | Обязательное ожидаемое значение canonical product version при Docker-сборке; `docker-compose.yml` читает его из окружения и прерывает сборку при отсутствии или несовпадении | *required for Docker build* |
| `LLMGATEWAY_BUILD_SHA` | Git SHA или другой идентификатор ревизии, публикуется в health response headers и OCI label | empty |
| `LLMGATEWAY_BUILD_DATE` | Время сборки, публикуется в health response headers и OCI label | empty |
| `LLMGATEWAY_BUILD_REF` | Git ref или имя релиза, публикуется в health response headers и OCI label | empty |
| `LOG_FILE_LIMIT` | Максимальное количество файлов логов чата, которое нужно хранить | `15` |
| `WRITE_BATCHER_QUEUE_MAXSIZE` | Общий предел принятых, но ещё не завершённых небухгалтерских SQLite-записей в `WriteBatcher`, включая pre-start, cross-thread handoff, очередь и текущую пачку. Значение должно быть положительным целым числом; перегрузка завершается явной ошибкой без silent drop. | `4096` |
| `USD_BUDGET_RESERVATION_ESTIMATE` | Потолок резерва бюджета в USD на одну chat-попытку (резерв по цене модели не больше этого значения; модель без цены и Fusion резервируют ровно его). Для прочих тарифицируемых маршрутов — фиксированный резерв на запрос при HTTP admission. Если остаток бюджета виртуального ключа меньше оценки, но больше `0`, адаптивно резервируется доступный остаток вместо отказа `429`. | `5.0` |
| `USD_BUDGET_ADMISSION_FLOOR` | Резерв бюджета в USD для chat-запроса при допуске и нижняя граница минимальной оценки перед upstream-попыткой. Не может быть больше `USD_BUDGET_RESERVATION_ESTIMATE` (иначе прижимается к нему). | `0.01` |
| `DEEP_RESEARCH_MAX_CHILDREN` | Максимум дочерних операций (`web_search`, `web_read`, `embeddings`, `chat`), которые одно исследование `POST /v1/web/deep-research` может выполнить за весь run. Считается суммарно, а не по параллелизму: их квитанции удерживаются до итогового rollup-события. Исчерпание лимита возвращает `503` с кодом `active_session_limit`. | `1024` |
| `STREAM_OBSERVATION_BUFFER_MAX_BYTES` | Общий для процесса byte-budget данных, удерживаемых наблюдением за streaming-ответами. Producer ждёт освобождения capacity и тем самым применяет backpressure. | `33554432` |
| `STREAM_CHUNK_QUEUE_MAXSIZE` | Максимум chunk-элементов во всём process-wide stream capacity и в очереди одного stream observer. | `32` |
| `STREAM_EVENT_MAX_BYTES` | Максимальный размер одного собираемого SSE event; превышение завершается явной ошибкой наблюдения. | `1048576` |
| `JSON_RESPONSE_MAX_BYTES` | Максимальный размер одного JSON-ответа, удерживаемого до protocol validation и accounting finalization. | `8388608` |
| `JSON_RESPONSE_INFLIGHT_MAX_BYTES` | Общий process-wide byte-budget одновременно удерживаемых JSON-ответов. Исчерпание завершается явной ошибкой до отправки response headers. | `33554432` |
| `AUDIO_UPLOAD_MAX_BYTES` | Максимальный размер одного multipart audio-файла. | `33554432` |
| `IMAGE_UPLOAD_MAX_FILE_BYTES` | Максимальный размер одного multipart image/mask-файла. | `16777216` |
| `IMAGE_UPLOAD_MAX_TOTAL_BYTES` | Максимальный суммарный размер файлов одного image-edit запроса. | `67108864` |
| `PDF_UPLOAD_MAX_BYTES` | Максимальный размер одного multipart PDF-файла. | `83886080` |
| `UPLOAD_INFLIGHT_MAX_BYTES` | Общий process-wide byte-budget обработки upload после выбора route. Очередь строгая FIFO. | `268435456` |
| `UPLOAD_ADMISSION_TIMEOUT_SECONDS` | Максимальное ожидание process-wide upload capacity; при истечении gateway явно возвращает `503`. | `5` |
| `AUDIO_DECODED_MAX_BYTES` | Максимальный размер нормализованного WAV/PCM для NVIDIA Riva audio route. | `100663296` |
| `DEEP_RESEARCH_PROCESS_CAPACITY` | Максимальное количество одновременно запущенных изолированных GPT Researcher child-процессов. | `1` |
| `DEEP_RESEARCH_ADMISSION_TIMEOUT_SECONDS` | Максимальное ожидание свободного deep-research process slot; истечение завершается явной ошибкой. | `5` |
| `LOG_CHAT_ENABLED` | Включает подробное файловое логирование чата в директорию `logs/`. На сбор usage-статистики не влияет. | `false` |
| `LOG_FALLBACK_FULL_MESSAGES` | Временный debug-флаг для fallback-расследований. Когда включён, warning-логи не вырезают `messages` из неуспешных fallback attempts. Используйте только временно, потому что в лог попадёт полный prompt/history. | `false` |
| `ROUTING_DIAGNOSTIC_HEADERS` | Включает диагностические response headers `X-Routed-Via` и `X-Fallback-Attempts`. По умолчанию выключено, чтобы не раскрывать downstream-маршруты клиентам. | `false` |
| `MAX_REQUEST_BODY_BYTES` | Максимальный размер HTTP request body. Gateway проверяет `Content-Length` и дополнительно считает байты при streaming/chunked body; при превышении отвечает `413 Request body too large`. | `104857600` |
| `SESSION_COOKIE_SECURE` | Добавлять флаг `Secure` к браузерной session cookie. Оставляйте `true` для HTTPS; ставьте `false` только для локального HTTP/test окружения. | `true` |
| `WEB_READ_CLOAKBROWSER_ENABLED` | Включает локальный CloakBrowser-рендер в `/v1/web/read` как последнюю попытку, после direct fetch и всех адаптеров. По умолчанию выключено: браузерный движок сам выполняет навигацию и не использует IP-pinning direct-fetch слоя. | `false` |
| `WEB_READ_CLOAKBROWSER_NO_SANDBOX` | Добавляет `--no-sandbox` к запуску CloakBrowser. Включайте только если окружение запуска действительно требует этот флаг. | `false` |
| `CLOAKBROWSER_LICENSE_KEY` | Лицензионный ключ CloakBrowser (с версии 0.7 без ключа браузер не запускается; бесплатный ключ выдаётся на cloakbrowser.dev по email). Ключ проверяется на сервере CloakBrowser при запуске браузера, бесплатный ключ всегда получает последнюю сборку Chromium и разрешает одну сессию одновременно, поэтому gateway рендерит не больше одной страницы за раз. Не нужен, если задан `CLOAKBROWSER_BINARY_PATH` (так работает Docker-образ). | — |
| `CORS_ALLOW_ORIGINS` | Необязательный список разрешённых origin'ов через запятую. Если переменная не задана, CORS остаётся выключенным, а same-origin UI продолжает работать. | disabled |
| `FREE_LLM_CATALOG_ENABLED` | Включает фоновую задачу, которая забирает каталог бесплатных LLM-моделей с freellmapi.co для страницы `/v1/ui/free-models`. При `false` фоновый цикл не делает сетевых запросов, а API отдаёт пустой снапшот. | `true` |
| `CAPABILITY_AUTOFILL_ENABLED` | Включает фоновую задачу автозаполнения capability-полей (`supports_vision`/`supports_tools`/`context_window`) в правилах фаллбека по каталогам `/models` провайдеров. При `false` фоновый цикл не делает сетевых запросов; автозаполнение при сохранении в редакторе правил продолжает работать. | `true` |
| `FREE_LLM_CATALOG_MIN_MONTHLY_TOKENS` | Порог фильтра каталога бесплатных моделей: нижняя граница месячного токен-бюджета источника, ниже которой модель не попадает на страницу. | `30000000` |
| `FALLBACK_PROVIDER` | Имя провайдера по умолчанию, которое совместно используют `/v1/models` и `/v1/chat/completions`, когда подходящее правило не найдено. Если этого провайдера нет в `providers.json`, приложение завершится с ошибкой при старте. | `openrouter` |
| `VERIFY_MODELS_ON_STARTUP` | Режим startup-проверки доступности моделей: `off` отключает проверку, `warn` выводит warning для отсутствующих моделей, `strict` прерывает startup. | `warn` |
| `PROXY_URL` | Базовый URL вашего Proxy-сервиса для встроенных адаптеров `/v1/web/search` и `/v1/web/read` (`{PROXY_URL}/zai/search` и `{PROXY_URL}/zai/read`). Если не задан, адаптер Proxy пропускается. | disabled |
| `TAVILY_API_KEY` | API-ключ Tavily для встроенных адаптеров `/v1/web/search` (Tavily Search) и `/v1/web/read` (Tavily Extract). Можно указать несколько ключей через запятую: при каждом вызове Tavily gateway выбирает следующий непустой ключ по round-robin. Если не задан, адаптер Tavily пропускается. | disabled |
| `JINA_API_KEY` | API-ключ Jina AI для встроенных адаптеров `/v1/web/search` (Jina Search) и `/v1/web/read` (Jina Reader `r.jina.ai`). Можно указать несколько ключей через запятую: при каждом вызове Jina gateway выбирает следующий непустой ключ по round-robin. Если не задан, адаптер Jina пропускается. | disabled |
| `ZAI_API_KEY` | API-ключ Z.AI для встроенных адаптеров `/v1/web/search` и `/v1/web/read`. Адаптер использует MCP-серверы Z.AI по Streamable HTTP — `web_search_prime` для поиска и `web_reader` для извлечения содержимого страниц (требуется подписка GLM Coding Plan). Регион поиска (`cn`/`us`) выбирается автоматически по запросу. Можно указать несколько ключей через запятую: при каждом вызове Z.AI gateway выбирает следующий непустой ключ по round-robin. Если не задан, адаптер Z.AI пропускается. | disabled |
| `FIRECRAWL_API_KEY` | API-ключ Firecrawl для последнего адаптера `/v1/web/read` (Firecrawl Scrape `api.firecrawl.dev/v2/scrape`) и для движка `firecrawl` в бесплатном пуле `/v1/web/search` (Firecrawl Search `/v2/search`). Можно указать несколько ключей через запятую: при каждом вызове gateway выбирает следующий непустой ключ по round-robin. Если не задан, адаптер и движок поиска всё равно работают — без ключа, в бесплатном keyless-режиме Firecrawl с дневным лимитом на IP (при выходе через VPN/прокси Firecrawl может отказывать). Стоимость чтения и поиска через Firecrawl в аналитике gateway не учитывается (0). | keyless |
| `YOUTUBE_PROXY_URL` | Прокси (`http://`, `https://`, `socks5://`, `socks5h://`) для скачивания субтитров YouTube в `/v1/web/read` и `/v1/web/research`. YouTube блокирует свой endpoint субтитров для IP дата-центров, поэтому при блокировке запрос без прокси завершается ошибкой `503` вместо подмены содержимым HTML-страницы видео. Когда переменная задана, запросы за субтитрами чередуются: один через прокси, следующий напрямую с IP gateway — так квота YouTube расходуется с двух адресов вместо одного. Если переменная не задана, все субтитры запрашиваются напрямую. Для SOCKS-прокси, резолвящих домены на своей стороне, указывайте схему `socks5h://`. | disabled |
| `YOUTUBE_FETCH_INTERVAL_SECONDS` | Пауза между двумя соседними скачиваниями субтитров YouTube. Все такие запросы проходят через общую очередь и выполняются строго по одному: пачка одновременных обращений мгновенно исчерпывает квоту YouTube сразу на обоих адресах, после чего блокировка держится часами. Значение — положительное число секунд. | `5` |
| `APIKEY_PROVIDERNAME` | API-ключ конкретного провайдера, например `APIKEY_OPENROUTER`. В `providers.json` ссылка на env задаётся явно как `${APIKEY_PROVIDERNAME}`. Можно указать несколько ключей через запятую: при каждом downstream-вызове провайдера gateway выбирает следующий непустой ключ по round-robin. OpenRouter Free scoring и ручной Fallback Eval используют то же правило и выбирают ключ отдельно для каждого запроса к провайдеру. | *required for providers in providers.json* |

## Пример провайдеров (`providers.json`)

Полный пример конфигурации провайдеров — `examples/config/providers.json`.

Поле `usage_cost_currency` задаёт валюту сумм, которые сам провайдер возвращает в `usage.cost`. По умолчанию используется `USD`. Для другой валюты укажите `usage_cost_units_per_usd`, число единиц валюты за доллар. У RouterAI заданы `"usage_cost_currency": "RUB"` и `"usage_cost_units_per_usd": 80`. Эти поля также доступны в редакторе провайдеров. Настроенные тарифы `input_rate`, `output_rate` и опциональный `cached_input_rate` (USD за 1M кешированных входных токенов) по-прежнему задаются в USD и используются по существующим правилам, если провайдер не сообщил сумму.
Здесь нужно определить ваших провайдеров. По умолчанию провайдер считается OpenAI-совместимым, но опциональное поле `type` позволяет указать native-формат: `"openai"` (по умолчанию) или `"anthropic"`. Anthropic-провайдеры вызываются по адресу `{baseUrl}/v1/messages` с заголовками `x-api-key` и `anthropic-version`, а их список моделей запрашивается с `{baseUrl}/v1/models`. Gateway автоматически конвертирует запросы и ответы в обе стороны: OpenAI-клиент, попавший в Anthropic-провайдера по fallback, получит OpenAI-совместимый ответ (включая streaming SSE chunks и `tool_calls`), а Anthropic-клиент, попавший в OpenAI-провайдера, получит нативный Anthropic-ответ. Для Anthropic-провайдеров gateway подставляет `max_tokens=32768`, если запрос клиента не указал его явно. Для OpenAI-провайдеров `type` можно опустить — поведение старых `providers.json` остаётся прежним.
Поля `apikey` и `proxy` по умолчанию считаются литералами. Чтобы взять значение из переменной окружения, используйте явный синтаксис `${VAR_NAME}`, например `"apikey": "${APIKEY_OPENROUTER}"`. Значение `"APIKEY_OPENROUTER"` без `${...}` не резолвится через окружение; если такая переменная существует, gateway логирует предупреждение и всё равно использует строку как литерал. Известные шаблонные значения вроде `your-secure-api-key` и `your-openrouter-api-key` запрещены для `GATEWAY_API_KEY` и provider `apikey`: приложение завершит старт или отклонит конфиг вместо запуска с демонстрационным секретом.
Имена провайдеров в `providers.json` должны быть уникальными. Дубли отклоняются при старте приложения, а веб-редактор возвращает `400` вместо молчаливого перезаписывания предыдущей записи.
При сохранении `providers.json` через UI gateway включает строгий режим резолвинга `${VAR}`: если payload ссылается на переменную окружения, которой нет в процессе или в `.env`, gateway отвечает `400` с сообщением `env var X referenced but missing for provider 'Y' field 'Z'` и не записывает файл. Сохранение также повторно валидирует ссылки `provider` из уже загруженных `models_fallback_rules.json` и `models_operation_rules.json`: если переименование или удаление провайдера оставляет в правилах битые ссылки, gateway отвечает `400` со списком сломанных маршрутов вместо тихой записи противоречивого состояния.
Прокси провайдера должен быть полным URL со схемой `http`, `https` или `socks5` и непустым host. Startup и hot-reload создают proxy-клиенты через одну фабрику с одинаковыми timeout, connection limits и HTTP/2. Перед записью raw или structured provider-конфига gateway сначала резолвит и валидирует все прокси и строит полный кандидат клиентов; при ошибке файл и активный runtime остаются без изменений, а ответ не раскрывает URL или credentials прокси.
Для отдельных моделей OpenAI-совместимого провайдера можно один раз выбрать исходящий API: `models.<model>.api_type` = `"responses"` или `"chat_completions"`. Без поля сохраняется прежний API провайдера; перечислять все модели не нужно. Выбор применяется к прямым вызовам и всем резервным цепочкам. В редакторе: `Providers` → `Advanced options` → «Исключения API отдельных моделей». Например, `"gpt-6.1-sol": {"api_type": "responses"}` у `agentrouter`. Шлюз преобразует сообщения, изображения, вызовы функций и их результаты, обычные и потоковые ответы, а также токены и стоимость. При отправке через Responses параметры `frequency_penalty` и `presence_penalty` удаляются и не влияют на ответ; `verbosity` переносится в `text.verbosity`. Несовместимые поля (`n` больше 1, `stop`, `logit_bias`, `seed`, `audio`, `modalities`, `prediction`, `web_search_options`, устаревшие `functions`/`function_call`), а также пока не поддерживаемое шлюзом преобразование `logprobs`/`top_logprobs` отклоняют только текущую Responses-модель. Причина записывается в историю попыток, после чего шлюз переходит к следующей модели настроенной цепочки без повторов и штрафа ключу за неотправленный запрос. Следующая модель получает исходные параметры. Если подходящих моделей не осталось, возвращается ошибка 503 с историей попыток. Автоматического переключения API при ошибке нет. На AgentRouter проверены текст и вызовы функций с `tool_choice: "auto"` в обоих режимах. Принудительный выбор конкретной функции через объект `tool_choice` сейчас вызывает ошибку самого AgentRouter; шлюз не заменяет его на `auto`.

Если `apikey` содержит несколько ключей через запятую, chat fallback выбирает конкретный upstream-ключ с учётом per-key cooldown и upstream-лимитов. Лимиты задаются в `models.<model>.upstream_limits` как `rpm`, `rpd`, `tpm`, `tpd`; это отдельный ledger upstream-провайдера и он не заменяет лимиты virtual API keys клиентов.

Общий лимит **каждого ключа по всем chat-моделям** задаётся полем `upstream_limits` на уровне провайдера, например `"upstream_limits": {"rpm": 100, "tpm": 200000}`. Настройки одинаковы для ключей провайдера, но расход считается отдельно для каждого ключа, включая ключи именованных пулов. Одновременно действуют общий лимит и лимит конкретной модели. `rpm`/`rpd` — запросы за минуту/сутки, `tpm`/`tpd` — токены за минуту/сутки; значения — положительные целые числа, отсутствие поля отключает ограничение. Запросы считаются при начале каждой внешней попытки, токены — по фактическому usage существующего chat-механизма после ответа, без предварительного резервирования токенов. В интерфейсе: **Редактор правил → Провайдеры → Дополнительные параметры → Общие лимиты каждого ключа провайдера**.

Общий предел одновременно выполняющихся обращений задаётся в том же блоке: `"upstream_limits": {"max_concurrency": 2}`. Он действует в существующих chat fallback-цепочках отдельно для каждого ключа провайдера, совместно для моделей этого ключа. Только положительное целое число; отсутствие поля или `null` отключает ограничение. Занятый ключ пропускается без обращения к провайдеру и расхода фактической попытки. Место освобождается при завершении, ошибке или отмене; для потока — при его закрытии. В редакторе поле находится среди общих лимитов ключа; лимиты отдельных моделей не расширяются. Счётчики находятся в памяти процесса.

Ручная временная пауза доступна master-ключу в **Статистика → Аналитика резервных маршрутов → Аналитика upstream → Временные паузы ключей**. Выберите сохранённый ключ, укажите модель (пусто — все chat-модели), длительность в минутах и причину. Пауза запрещает новые chat-попытки через выбранный ключ; уже выполняющиеся запросы продолжаются. По истечении времени ключ снова участвует в выборе; паузу можно снять кнопкой «Возобновить». Ручная пауза независима от автоматического cooldown: успешная проверка здоровья её не снимает, а ручное возобновление не сбрасывает автоматическую паузу. Все эти счётчики и паузы хранятся в памяти и сбрасываются при перезапуске. Отдельные операции embeddings, images, audio и PDF этим chat-механизмом не ограничиваются.

API управления (только master): `GET /v1/admin/upstream-pauses` возвращает сохранённые ключи (`targets`, без секретов) и активные паузы (`pauses`); `POST /v1/admin/upstream-pauses` принимает `provider`, `upstream_key_fingerprint`, необязательный `model`, положительный целый `duration_seconds` и непустой `reason`. `POST /v1/admin/upstream-pauses/resume` принимает тот же адрес ключа и `model` без длительности и причины. Снятие паузы модели не снимает отдельную паузу всего ключа.

В UI редактора (`Providers` → `Advanced options` → `Upstream Limits per Model`) эти лимиты доступны как отдельные поля `Model`, `RPM`, `RPD`, `TPM`, `TPD` для каждой модели; рядом с каждой переменной — иконка `ⓘ` со всплывающей подсказкой о значении параметра. Поле `Models Metadata (JSON)` используется для остальной произвольной метаданных (например, `pricing`); при сохранении gateway сливает структурные лимиты с этим JSON, поэтому два представления не конфликтуют.
Отдельное поле `available_models` задаёт явный список id моделей провайдера в виде JSON-массива строк (например `"available_models": ["deepseek/deepseek-r1:free", "qwen/qwen3-max"]`). Если список задан, gateway использует именно его и не запрашивает `/models` у провайдера — это полезно для прокси без рабочего эндпоинта `/models`. Список применяется везде, где нужен перечень моделей провайдера: dropdown выбора модели в редакторе fallback-правил, валидация правил при сохранении и публичный `/v1/models` (когда провайдер выбран как `FALLBACK_PROVIDER`). Если `available_models` не задан, поведение прежнее — список берётся из API провайдера. Это поле независимо от `models`, поэтому явный список можно сочетать с метаданными/`upstream_limits` в `models`. В UI редактора (`Providers` → `Advanced options`) список вводится в поле `Available Models` — по одному id в строке (запятые тоже допускаются).
Поле `custom_headers` задаёт дополнительные HTTP-заголовки, которые gateway добавляет к **каждому** исходящему запросу к этому провайдеру: chat (включая прямой вызов из playground через `X-LLMGateway-Provider`), операции, список моделей и служебные проверки. Это нужно провайдерам, которые пускают только «свои» клиенты по заголовку `User-Agent`. Заголовки `Authorization`, `Cookie` и `X-Api-Key` здесь запрещены — ключ по-прежнему берётся только из `apikey` / `upstream_key_pools`. Если то же имя задано в `custom_headers` правила fallback или операции, значение правила перекрывает значение провайдера. В UI редактора поле находится в `Providers` → `Advanced options` → `Custom Headers` и вводится как JSON-объект.
Поле `routing` задаёт поведение выбора upstream-ключа по умолчанию: `strategy` (`round-robin`, `fill-first`, `priority`), `session_affinity`, `session_affinity_header` и `session_affinity_ttl_seconds`. `upstream_key_pools` позволяет завести несколько именованных пулов ключей с собственными стратегиями и параметрами affinity. Fallback-строка выбирает пул через `upstream_key_pool`. Если провайдер настроен только через `upstream_key_pools` и без legacy `apikey`, ссылка `upstream_key_pool` обязательна — gateway падает с ошибкой конфигурации, а не откатывается на случайный ключ или другой пул.
Локализованные справочные каталоги free-tier провайдеров лежат в [`static/locales/en/free-tier-providers.md`](static/locales/en/free-tier-providers.md) и [`static/locales/ru/free-tier-providers.md`](static/locales/ru/free-tier-providers.md). Исходный [`examples/free-tier-providers.md`](examples/free-tier-providers.md) сохранён для старого endpoint. Каталоги не применяются автоматически: free-tier условия часто меняются, поэтому провайдеры и лимиты нужно включать вручную.

```json
[
    {
        "openrouter":
        {
            "baseUrl" : "https://openrouter.ai/api/v1",            
            "apikey" : "${APIKEY_OPENROUTER}",  // переменная может содержать несколько ключей через запятую
            "models": {
                "deepseek/deepseek-r1:free": {
                    "upstream_limits": {
                        "rpm": 20,
                        "rpd": 200,
                        "tpm": 60000,
                        "tpd": 1000000
                    }
                }
            }
        }
    },
    {
        "nebius":
        {
            "baseUrl" : "https://api.studio.nebius.ai/v1",            
            "apikey" : "${APIKEY_NEBIUS}" // явная ссылка на переменную окружения с API-ключом провайдера
        }
    },
    {
        "customproxy":
        {
            "baseUrl" : "https://proxy.example/v1",
            "apikey" : "${APIKEY_CUSTOMPROXY}",
            // явный список моделей: gateway не будет запрашивать /models у провайдера
            "available_models" : ["deepseek/deepseek-r1:free", "qwen/qwen3-max"],
            // заголовки на каждый исходящий запрос, включая playground
            "custom_headers" : {"User-Agent": "Cline/1.0"}
        }
    },
    {
        "pooled_proxy":
        {
            "baseUrl" : "https://proxy.example/v1",
            "type" : "openai",
            "routing" : {
                "strategy" : "fill-first",
                "session_affinity" : true,
                "session_affinity_header" : "X-Workspace-Session",
                "session_affinity_ttl_seconds" : 3600
            },
            "upstream_key_pools" : {
                "primary" : {
                    "strategy" : "priority",
                    "keys" : [
                        { "id" : "team-a", "apikey" : "${APIKEY_POOL_A}", "priority" : 100 },
                        { "id" : "team-b", "apikey" : "${APIKEY_POOL_B}", "priority" : 10 }
                    ]
                }
            }
        }
    },
    {
        "openai":
        {
            "baseUrl" : "https://api.openai.com/v1",            
            "apikey" : "${APIKEY_OPENAI}" // явная ссылка на переменную окружения с API-ключом провайдера
        }
    },
    {
        "anthropic":
        {
            "baseUrl" : "https://api.anthropic.com",
            "apikey" : "${APIKEY_ANTHROPIC}",
            "type" : "anthropic" // запросы пойдут на {baseUrl}/v1/messages с заголовками Anthropic
        }
    }
]
```


### Кэш промпта (`prompt_cache`)

Провайдеры Anthropic умеют хранить начало запроса (системный промпт, инструменты, историю диалога) в кэше около 5 минут. Повторный запрос с тем же началом дешевле и быстрее. Чтобы кэш сработал, в запросе нужны метки `cache_control` («кэшировать всё до этого места»). Gateway может ставить их сам.

- Поле `"prompt_cache": "auto"` или `"off"` задаётся у провайдера, а для отдельной модели — в `models.<model>.prompt_cache`. Значение модели важнее значения провайдера. Без поля кэш выключен. В редакторе: `Providers` → «Кэш промпта»; для модели — JSON-поле метаданных моделей.
- При `auto` gateway ставит до трёх меток `{"type": "ephemeral"}`: на последний инструмент (только для провайдеров `type: "anthropic"`), на последний блок системного промпта и на последнее сообщение пользователя или результат инструмента.
- Меток нет, если клиент поставил хотя бы одну свою (тогда запрос не трогается) или если промпт по оценке короче 1024 токенов: провайдер такой короткий промпт всё равно не кэширует.
- Где работает: провайдеры `type: "anthropic"` и OpenRouter (адрес `openrouter.ai`) для моделей `anthropic/*` и `google/gemini*` (у Gemini OpenRouter учитывает только последнюю метку). У провайдера OpenRouter с `auto` остальные модели отправляются без меток. `auto` у модели, которая не поддерживает метки, и `auto` у другого OpenAI-совместимого провайдера — ошибка проверки конфига: сервис не стартует, редактор не сохраняет.
- Свои метки клиента при переводе запроса между форматами OpenAI и Anthropic сохраняются, только если у целевой модели включён `auto`. Без `auto` (в том числе для `anthropic/*` и `google/gemini*` на OpenRouter и для нативного провайдера Anthropic, куда пришёл запрос в формате OpenAI) запрос уходит в прежнем виде, как до появления этой настройки. Fusion, Router и подсчёт токенов (`/v1/messages/count_tokens`, оценка бюджета) всегда видят запрос без меток. Запрос клиента Anthropic к нативному провайдеру Anthropic, как и раньше, передаётся без изменений.
- Для цели с `auto` при переводе сохраняются метки клиента на системном промпте, на частях сообщения пользователя, на `tool_result` и на `tools` (только для нативного Anthropic). Метки в остальных местах теряются: на частях сообщения ассистента, на уровне всего сообщения, верхнеуровневый `cache_control` и на `tools` для OpenRouter. Любая клиентская метка отключает автоматические, поэтому в таком запросе кэша не будет.
- Свои метки клиента OpenAI в Fusion и Router проходят так же, как до появления настройки. Клиент Anthropic, чей запрос Router направил к цели с `auto`, теряет свои метки, а автоматические gateway в этом случае не ставит.
- Если провайдер отклонил запрос из-за меток, это обычная ошибка попытки: gateway переходит к следующей модели и не повторяет запрос без меток. Число добавленных меток пишется в лог.
- Стоимость: если провайдер вернул `usage.cost` (OpenRouter возвращает), используется она. Иначе gateway считает сам: скидка на чтение из кэша учитывается через `cached_input_rate`, а надбавка за запись в кэш (у Anthropic +25% к входным токенам) пока не учитывается, поэтому локальная стоимость для нативного Anthropic может быть занижена.
- Кэш промахивается, если начало запроса меняется между ходами, например при `compress_tool_results` или `strip_think_tags`. В длинных циклах с инструментами одна метка на последнем сообщении может не найти прошлую запись кэша. Это не ошибка, а лишняя стоимость записи.

После добавления поля в конфиг нужен перезапуск сервиса с новой версией кода.

### Предохранитель провайдера (`circuit_breaker`)

Если провайдер «лежит» (сыплет 5xx или не отвечает), каждый запрос тратит время на заведомо проваленную попытку. Предохранитель после серии таких ошибок временно пропускает провайдера и сразу идёт к следующему правилу цепочки. По умолчанию выключен: включается блоком `circuit_breaker` у провайдера в `providers.json`.

```json
{"flaky": {"baseUrl": "https://flaky.example/v1", "apikey": "KEY",
           "circuit_breaker": {"failure_threshold": 5, "window_seconds": 60, "open_seconds": 30}}}
```

- Поля и значения по умолчанию: `failure_threshold` = 5 (целое, 1–1000), `window_seconds` = 60 и `open_seconds` = 30 (больше 0, не более 86400). Нет блока — предохранителя нет; пустой `{}` — включён со значениями по умолчанию. В редакторе: `Providers` → «Расширенные настройки» → «Предохранитель провайдера».
- Что считается ошибкой: HTTP 408/500/502/503/504, таймауты чтения и подключения, ошибки соединения (`ConnectError`, `RemoteProtocolError`, `ReadError`, `WriteTimeout`). Не считаются: 429, 401/403 и прочие 4xx, ошибки поведения модели (пустой ответ, не тот формат и т. п.), обрыв после первого фрагмента потока, событие ошибки внутри потока без HTTP-статуса, коды 520–524/529, `PoolTimeout`.
- Состояния: закрыт (всё работает) → открыт (за `window_seconds` набралось `failure_threshold` ошибок; провайдер пропускается `open_seconds`) → полуоткрыт (пропускается ровно один пробный запрос). Успех пробы закрывает предохранитель, ошибка из списка выше открывает его снова; неучитываемая ошибка пробы предохранитель не закрывает. Окно ошибок скользящее и успехом не сбрасывается.
- Предохранитель работает на уровне провайдера: 5xx от одного плохого ключа пула тоже считается против всего провайдера. Действует в chat-цепочках fallback и `upstream_model_pools`; Fusion, операции, изображения и видео вне его области.
- Пропуск не тратит `max_total_attempts` и виден в журнале попыток как `circuit_open` (в аналитике ошибок он учитывается как неуспешная запись с причиной «Пропуск: предохранитель провайдера открыт», хотя запроса к провайдеру не было). Если в этом правиле провайдер уже успел ответить ошибкой, в ответе остаётся эта настоящая ошибка, а не текст о пропуске. Если пропущены все варианты, ответ 503 содержит `Retry-After`: меньшее из оставшихся ожиданий, причём для пропущенного провайдера — не раньше конца паузы его ключей, если на паузе все опробованные ключи. Пока предохранитель открыт (не полуоткрыт), повторы внутри правила не ждут `retry_delay`. Прямой запрос мастер-ключом с заголовком `X-LLMGateway-Provider` предохранитель игнорирует.
- Состояние хранится только в памяти и сбрасывается при перезапуске. Смотреть его можно в топологии (узел провайдера) и в `GET /v1/api/upstream-status` (поля `circuit_state`, `circuit_open_remaining_seconds`, `circuit_recent_failures`; у провайдера без блока `circuit_breaker` они пустые).

### OpenCode Zen (`opencode-zen`)

В `providers.json` настроен отдельный провайдер `opencode-zen` по адресу `https://opencode.ai/inference/v1` со ссылкой на ключ `${APIKEY_OPENCODE}` и `User-Agent: opencode/latest/2.4.3/cli`. В `.env` можно задать `APIKEY_OPENCODE=public` для публичного доступа или `APIKEY_OPENCODE=public,личный_ключ` для использования обоих ключей. Подключение бесплатных моделей основано на [dsh-opencode-zen-free-provider](https://github.com/jiesou/dsh-opencode-zen-free-provider). Установка DSH и личный ключ для публичного доступа не требуются. Старый адрес `/zen/v1` с одним User-Agent при проверке возвращал `403 FreeTierError`.

Gateway автоматически добавляет `x-opencode-session` при каждом вызове провайдера `opencode-zen`, даже если во входящем запросе этого заголовка нет. Для чата он также добавляет остальные заголовки сессии OpenCode и недостающие описания инструментов `bash`/`read`, которые проверяет бесплатный канал Zen. Он не выполняет эти инструменты: вызовы добавленных gateway инструментов удаляются из ответа. Если клиент сам передал `bash` или `read`, их определения и вызовы сохраняются. Текст, рассуждения и статистика использования сохраняются. Zen всегда вызывается с потоковой передачей; для обычного запроса gateway собирает поток в единый ответ. Для сохранения одной сессии между запросами передавайте одинаковый `x-opencode-session`: gateway сохраняет его без изменений. Прежний `X-Session-Id` также поддерживается. Если обоих заголовков нет, шлюз сохраняет одну сессию на переписку по первому сообщению пользователя и не создаёт новый идентификатор на каждый запрос; вызовы без переписки используют одну сессию на всё время работы процесса. Если клиент прислал `x-opencode-request`, шлюз передаёт его без изменений, иначе задаёт новый идентификатор только для этого вызова. Проверка доступности провайдеров, оценка запасных моделей и ансамбль Fusion для `opencode-zen` идут через тот же адаптер: без `HTTP-Referer` и `X-Title`, с потоковой передачей и инструментами `bash`/`read`. Заголовок `x-opencode-session` добавляется и к вызовам Decisions у `opencode-zen`, включая внутренний выбор Router. Одно общее значение в `providers.json` задавать не нужно. [Официальные требования к сессиям](https://opencode.ai/docs/console/harnesses/#sessions). Это действует и для внутренних вызовов моделей в `/v1/web/research`, включая построение матрицы доказательств: поток собирается в полный ответ с сохранением статистики использования.

Для проверки выберите Playground → Chat → «Provider models» → `opencode-zen` → `mimo-v2.6-flash-free`. В API используйте мастер-ключ, заголовок `X-LLMGateway-Provider: opencode-zen` и `model: "mimo-v2.6-flash-free"` в `/v1/chat/completions`. Каталог загружается из `/models`: показываются только модели с суффиксом `-free`, включая новые модели после обновления существующего 15-минутного кэша. Явный `available_models` не задан; `big-pickle` исключён, поскольку не имеет этого суффикса. Доступность зависит от лимитов, региона и текущих условий Zen. Существующие цепочки gateway не изменяются; автоматического перехода на платный доступ нет. Цены задаются отдельно: для ранее настроенных бесплатных моделей в `models` сохранены нулевые цены в USD за 1 млн входных и выходных токенов по [официальному каталогу Zen](https://opencode.ai/docs/zen/#pricing). Если Zen вернул валидный `usage.cost`, учёт использует эту стоимость; иначе используются настроенные цены. Цены новых моделей добавляются отдельно.

### Пример JSON fallback-правил (`models_fallback_rules.json`):

>[!Note]
> Вы можете редактировать fallback-правила через браузер по адресу `http://localhost:9000/v1/ui/rules-editor`

Каждый `gateway_model_name` в `models_fallback_rules.json` должен быть уникальным. Дубликаты правил модели отклоняются при старте приложения и не записываются веб-редактором.
Веб-редактор больше не просит вводить `provider` и `model` вручную для fallback-правил: provider выбирается из текущего `providers.json`, а model — из списка `/models` соответствующего провайдера. Каталоги провайдеров загружаются лениво только при раскрытии карточки, фокусе поля модели, смене provider или явном повторе после ошибки; начальная отрисовка сохраняет записанные provider/model без сетевого fan-out. Одинаковые одновременные запросы дедуплицируются и кешируются на 15 минут. Временная ошибка каталога не стирает сохранённую модель и не блокирует отправку исходной конфигурации, а подтверждённо отсутствующая fallback-модель остаётся видимой, помечается как недоступная и должна быть заменена перед сохранением.

При сохранении Fallback Rules сервер сверяет каждую fallback-модель со списком `/models` её провайдера. Если свежего кэша нет, но есть устаревший (старше 15 минут) и настройки провайдера не менялись, сервер ждёт ответ провайдера не дольше 1 секунды; медленный провайдер проверяется по последнему сохранённому списку, а его запрос дорабатывает в фоне и обновляет кэш. Без кэша сохранение ждёт ответа провайдера полностью.
Опциональное поле `context_overflow_fallback` позволяет указать отдельную модель, на которую gateway переключится в рамках текущего запроса, если провайдер вернул ошибку нехватки контекста. Для распознавания используются типичные OpenAI-совместимые сигналы вроде `context_length_exceeded`, `maximum context length`, `context window exceeded` и похожие варианты текста ошибки.
Опциональное поле `strip_think_tags` управляет literal-блоками `<think>...</think>` в обычных текстовых ответах для этой gateway-модели. Если поле равно `true`, gateway вырезает такие блоки и в non-stream `message.content`, и в SSE `delta.content`, а для нативных Anthropic-ответов (`/v1/messages`) — из текстовых блоков `content` и из `content_block_delta` SSE-потока. Если поле равно `false` или отсутствует, обычные текстовые ответы остаются без изменений. На JSON-object режим это не влияет: там вырезание `<think>` остаётся частью обязательной санации валидного JSON.

#### Простой fallback
В этом режиме (`rotate_models=false`) gateway всегда начинает с первой модели в каждом запросе и переключается на следующие только в случае ошибок.<br>
Для каждой модели также можно настроить повторные попытки.
```json
[
    {
        "gateway_model_name": "llmgateway/free-stack", // имя модели gateway, по которому к ней обращаются
        "rotate_models" : "false", // без ротации, всегда стартует с первой модели и переключается на следующую при ошибке
        "dynamic_penalty": false, // opt-in: временно предпочитать менее штрафованные маршруты после 429/5xx
        "strip_think_tags": true, // вырезать literal <think>...</think> из обычных и streaming chat-ответов
        "fallback_models" :
        [
            { 
                "provider": "openrouter",
                "model" : "deepseek/deepseek-r1:free",
                "retry_delay" : 15,     // задержка перед повтором в секундах при ошибке этой модели
                "retry_count" : 3,      // сколько раз повторять
                "providers_order" : ["Chutes", "Targon"] // жёсткий порядок провайдеров внутри OpenRouter для этой модели
            },
            {
                "provider": "requesty",
                "model" : "google/gemini-2.5-pro-exp-03-25"
            },
            {
                "provider": "openrouter",
                "model" : "deepseek/deepseek-chat-v3-0324:free",
                "use_provider_order_as_fallback": true, // использовать providers_order как fallback
                "providers_order" : ["Chutes", "Targon"] // если use_provider_order_as_fallback=true, эти провайдеры будут использоваться по очереди
            }
        ]                    
    }
]
```

#### Ротация моделей
В этом режиме (`rotate_models=true`) gateway циклически перебирает все модели между запросами. Это полезно, когда нужно расходовать кредиты разных провайдеров. При ошибках fallback также работает; когда последовательность заканчивается, цикл начинается снова с первой модели.
```json
[
    {
        // пример модели, которая доступна у разных провайдеров
        "gateway_model_name": "llmgateway/deepseek-v3.1", 
        "rotate_models": true,  // если true, gateway будет ротировать модели между запросами; retry_count/retry_delay всё равно применяются к выбранной попытке
        "fallback_models" :
        [
            {
                "provider": "openrouter",
                "model" : "deepseek/deepseek-chat-v3-0324",
                "providers_order" : ["Lambda", "DeepInfra", "Nebius AI Studio"]
            },
            {
                "provider": "nebius",
                "model": "deepseek-ai/DeepSeek-V3-0324"
            },
            {
                "provider": "requesty",
                "model" : "novita/deepseek/deepseek-v3-0324"
            }
        ]                    
    }
]    
```

#### Стратегия выбора модели (`strategy`)
Поле `strategy` задаёт, в каком порядке gateway пробует модели цепочки в каждом запросе. Работает и в правилах fallback, и в пулах `upstream_model_pools`.
- `ordered` (по умолчанию) — порядок из конфига, как раньше.
- `fastest` — сначала модели с наименьшей измеренной задержкой. Для потоковых (stream) запросов меряется время до первого токена (TTFT), для обычных — миллисекунды на один токен ответа. Оценка — скользящее среднее (EWMA), модель считается измеренной после 3 успешных ответов. Неизмеренные модели идут после измеренных в порядке конфига; примерно в 5% запросов gateway делает «разведку» (в лог пишется INFO): ставит первой случайную модель, кроме уже первой. В половине разведок выбор идёт только среди неизмеренных моделей (если они есть), в остальных — среди всех, чтобы перемерить и измеренные модели: иначе модель с устаревшей медленной оценкой никогда бы не вернулась вперёд. При старте статистика прогревается по данным за последние 24 часа из `tokens_usage.db`. Если прогрев не удался, в лог пишется ошибка, а `fastest` использует порядок из конфига, пока не накопятся новые замеры.
- `cheapest` — сначала модели с наименьшей ожидаемой ценой запроса: `input_rate × prompt-токены + output_rate × ожидаемые токены ответа` (берётся `max_tokens`/`max_completion_tokens`/`max_output_tokens`, а если их нет — столько же, сколько prompt-токенов). У каждой модели цепочки и у `context_overflow_fallback` должна быть цена в `providers.json`, иначе конфиг не сохранится; сохранение `providers.json`, удаляющее такую цену, тоже отклоняется. Флаг `"runtime_cost_free": true` в метаданных модели в `providers.json` ставит её первой как бесплатную, но не меняет учёт стоимости.
- `lkgp` (last known good provider — «последний рабочий») — сначала модель, которая последней успешно ответила именно этому клиентскому ключу на эту gateway-модель; остальные идут в порядке конфига. У каждого клиентского API-ключа своя память; мастер-ключ (и вход мастером в web-интерфейс) — один общий «клиент». Запись живёт 30 минут с момента смены модели: повторные успехи той же модели срок не продлевают, чтобы основная модель получала шанс вернуться. Память хранится только в процессе и пропадает при перезапуске. Если запомненной модели уже нет в цепочке или запись устарела — порядок конфига. Успех `context_overflow_fallback` не запоминается.
- `p2c` (power of two choices — «лучшая из двух») — gateway берёт две случайные разные модели цепочки и ставит первой ту, у которой лучше оценка «задержка ÷ доля успешных ответов». Задержка считается как у `fastest`; доля успехов — скользящее среднее (EWMA) по попыткам, причём ошибки, вызванные самим запросом (переполнение контекста, HTTP 400/413/422), и переполнение буфера проверки потока на стороне gateway (`stream_probe_overflow`) в неё не входят. Остальные модели идут в порядке конфига. Модель, по которой меньше 3 замеров, или данные старше 15 минут считаются «неизвестными» и не штрафуются; при равенстве выигрывает та, что выше в конфиге. После перезапуска статистика пуста.
- `least-used` — сначала модель с наименьшим числом запросов к ней за последний час (считаются все попытки к паре «провайдер + модель» через все ключи, правила и клиентов; запросы, заблокированные лимитами, не считаются); при равенстве — порядок конфига; остальные модели идут в порядке конфига. Модель, заблокированная квотой, паузой или cooldown, счётчик не набирает и поэтому остаётся первой (как первая модель при `ordered`), пока блокировка не снимется. Одновременно пришедшие запросы видят одни и те же счётчики и уходят в одну модель. Счётчики хранятся в памяти процесса, после перезапуска начинаются с нуля.

`strategy`, отличная от `ordered`, несовместима с `rotate_models: true`. `dynamic_penalty` применяется поверх стратегии, а цели роутера (router) всегда идут в порядке конфига. Для `lkgp`, `p2c` и `least-used` целью считается пара `provider` + `model`: `providers_order` и `upstream_key_pool` в неё не входят. Прямой запрос мастер-ключом через `X-LLMGateway-Provider` стратегии не применяет. Для потоковых ответов успехом считается начало потока: обрыв посередине не снимает запись `lkgp` и не считается неудачей для `p2c`. После обновления нужен перезапуск сервиса, чтобы новое поле появилось в схеме конфига.
```json
[
    {
        "gateway_model_name": "llmgateway/deepseek-v3.1",
        "strategy": "cheapest",
        "fallback_models": [
            {"provider": "openrouter", "model": "deepseek/deepseek-chat-v3-0324"},
            {"provider": "nebius", "model": "deepseek-ai/DeepSeek-V3-0324"}
        ]
    }
]
```

#### Внедрение пользовательских параметров и заголовков
Для любой модели можно добавлять пользовательские заголовки и дополнительные параметры body, указав их в правилах. `custom_body_params` не может переопределять зарезервированные поля gateway: `stream`, `messages`, `tool_choice`, `tools`, `model`.
Ниже пример использования grok-3-mini-beta от xAI, который поддерживает параметр `reasoning_effort`.
При необходимости можно задавать и пользовательские заголовки.
```json
[
    {
        // пример модели с пользовательским body
        "gateway_model_name": "llmgateway/xAI", 
        "fallback_models" :
        [
            {
                "provider": "xAI",
                "model" : "grok-3-mini-beta",                
                "custom_body_params" : {
                    "reasoning": { "effort": "high" }  // у grok есть параметр reasoning/effort, который можно задать таким образом
                },
                "custom_headers" : {
                    "x-param" : "demo"  // пример пользовательского заголовка
                }
            }
        ]                    
    }       
]    
```

Для ограниченных top-level изменений payload доступно поле `payload_transforms` на fallback-строке и operation route. Оно применяется после базового payload и `custom_body_params`: `defaults` добавляет значение только если поля ещё нет, `overrides` явно заменяет поле, `filters` удаляет поле перед downstream-вызовом. Transform engine работает fail-closed и поддерживает только top-level поля; зарезервированные или auth-sensitive поля (`model`, `messages`, `stream`, `tools`, `tool_choice`, `authorization`, `api_key`, `x-api-key`, `cookie`) менять нельзя. Дополнительно `value_maps` заменяет строковое значение поля по словарю до применения `defaults`/`overrides`/`filters`: например, `{"value_maps": {"language": {"ru": "Russian"}}}` превращает `"language": "ru"` в `"Russian"`. Значения, которых нет в словаре, передаются без изменений.

```json
{
    "provider": "xAI",
    "model": "grok-3-mini-beta",
    "payload_transforms": {
        "defaults": { "top_p": 0.9 },
        "overrides": { "parallel_tool_calls": false },
        "filters": ["seed"]
    }
}
```

#### Специальная fallback-модель для ошибок нехватки контекста
Если у базовой модели меньше контекстное окно, чем у резервной, можно явно задать отдельную модель для ошибок переполнения контекста.
```json
[
    {
        "gateway_model_name": "llmgateway/long-input",
        "fallback_models": [
            {
                "provider": "devbox",
                "model": "zai.glm-5-air"
            },
            {
                "provider": "devbox",
                "model": "zai.glm-5"
            }
        ],
        "context_overflow_fallback": {
            "provider": "openrouter",
            "model": "openai/gpt-4.1"
        }
    }
]
```

Если первая попытка вернула ошибку нехватки контекста, gateway сначала попробует `context_overflow_fallback`, и только если эта попытка тоже завершится ошибкой, продолжит обычную последовательность fallback-моделей.

#### RTK Token Compression

Gateway поддерживает сжатие содержимого tool-результатов перед отправкой к LLM-провайдеру. Это позволяет экономить токены на 20–40% в запросах с большими выводами инструментов (git diff, grep, find, ls, tree, build output и др.).

**Как включить:**
```json
[
    {
        "gateway_model_name": "llmgateway/my-model",
        "compress_tool_results": true,
        "fallback_models": [
            { "provider": "openrouter", "model": "anthropic/claude-3-5-sonnet" }
        ]
    }
]
```

**Как работает:**
- Применяется один раз перед первым запросом в fallback-цепочке (не на каждый retry).
- Обрабатывает только сообщения с role `tool` (OpenAI-формат) и блоки `tool_result` (Anthropic/Claude-формат).
- Ошибочные tool-результаты (`is_error: true`) не сжимаются — их трассировки сохраняются полностью.
- Safe-by-design: при любой ошибке или росте размера возвращается оригинальный текст.
- Метрики сжатия логируются в виде: `[RTK Compression] saved: X% | input: N bytes | output: M bytes | filters: [...]`

**12 поддерживаемых фильтров:**

| Фильтр | Что сжимает |
|---|---|
| `git-diff` | Унифицированные дифференциалы, обрезает хунки > 100 строк |
| `git-status` | Статус репозитория (long и porcelain форматы) |
| `git-log` | Длинные git log с head/tail сохранением |
| `grep` | Группирует по файлу, max 10 совпадений/файл |
| `find` | Группирует по директории, max 10 файлов/директория, 20 директорий |
| `ls` | Компактный вывод ls -la, удаляет шумовые директории |
| `tree` | Удаляет строку-итог, ограничивает 200 строками |
| `dedup-log` | Сворачивает дублирующиеся строки подряд |
| `smart-truncate` | Сохраняет начало и конец длинного вывода |
| `read-numbered` | Компактизирует нумерованные файлы (формат Cursor/Codex) |
| `search-list` | Компактизирует вывод Cursor Glob search |
| `build-output` | Оставляет только ошибки, предупреждения, итог; убирает строки Compiling/Downloading |

**Типичная экономия:**
- git diff 500 строк → ~70% сжатие
- grep с 200 совпадениями → ~60% сжатие
- npm install вывод → ~50% сжатие
- readFile > 250 строк → ~40% сжатие

#### Tool-call rescue

Некоторые модели вместо структурированных `tool_calls` возвращают вызов инструмента как текст: секции Kimi, `<function=NAME>{json}</function>`, `<tool_call>{json}</tool_call>` или «голый»/```json-обёрнутый JSON, совпадающий со схемой одного из объявленных `tools`. Поле `tool_call_rescue` (по умолчанию `false`) включает распознавание этих диалектов и конвертацию их в обычные `tool_calls` с `finish_reason: "tool_calls"`, включая коррекцию аргументов под JSON Schema инструмента (снимает двойное JSON-кодирование, приводит строку к массиву/объекту только если это требует схема). Функция никогда не применяется к нативным Anthropic-провайдерам. В non-streaming режиме нераспознанный диалект (`unparsed_tool_call_dialect`) переводит запрос на следующую модель fallback-цепочки; в streaming режиме gateway удерживает до 256 символов в буфере, пытаясь распознать диалект и синтезировать `delta.tool_calls` на лету, а если распознать не удалось — отдаёт исходный текст как есть (после отправки заголовков откат к следующей модели уже невозможен). Включается чекбоксом в веб-редакторе Fallback Rules.

```json
[
    {
        "gateway_model_name": "llmgateway/kimi-tools",
        "tool_call_rescue": true,
        "fallback_models": [
            { "provider": "openrouter", "model": "moonshotai/kimi-k2" }
        ]
    }
]
```

#### Проверка ответа по JSON-схеме

Поле `validate_response_schema` (по умолчанию `false`) на fallback-правиле или на пуле в `upstream_model_pools` включает проверку ответа по JSON-схеме, которую прислал клиент. Проверка работает, только если флаг включён и запрос несёт схему: `response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}` (Chat Completions), `text.format` с `type: "json_schema"` (Responses API) или `output_config.format` (Anthropic `/v1/messages`). Запрос с `json_object` без схемы не проверяется. Флага в самом запросе нет: включает его только администратор в правиле.

- Схема проверяется по Draft 2020-12 при любом значении `strict`; ключевое слово `format` трактуется как аннотация. Перед разбором снимаются обёртка ` ```json ` и блоки `<think>`, как и для `json_object`.
- Ответ прошёл — клиент получает его без изменений. Не прошёл — попытка помечается `schema_mismatch` (виден в аналитике сбоев), gateway переходит к следующей модели без локального ретрая той же модели. Не прошли все модели — 503 `All configured providers failed ...` с `attempts[].error_class = "schema_mismatch"` и причиной: путь в ответе и сообщение валидатора, не длиннее 300 символов.
- Ответ совсем не в JSON даёт `format_ignored`, пустой ответ — `empty_completion`, в стриме так же, как в non-streaming режиме; `schema_mismatch` означает «JSON, но не по схеме».
- Некорректная схема в запросе — 400 `Invalid response_format JSON schema: ...` до первого обращения к провайдеру. Некорректной считается и схема с `$ref`, который не находится внутри самой схемы (внешние ссылки gateway не загружает), с регулярным выражением, которое не компилируется, схема, где `unevaluatedProperties` сочетается с `patternProperties`, `$schema` где-либо, кроме корня (в том числе внутри `const`/`enum`), `$ref`/`$dynamicRef` вне подсхем (например, в произвольном ключе `x-foo`), регулярка, у которой счётные повторы `{n,m}` в развёрнутом виде дают больше 100 000 элементов на всю схему, корневой `$schema` не Draft 2020-12 и схема больше 256 КБ в сериализованном JSON.
- Каждая регулярка из схемы (`pattern`, `patternProperties`) на каждом значении ограничена 0,25 секунды, а суммарное время работы всех регулярок одной проверки — 1 секундой (считается только время сопоставления, а не вся проверка). Если время вышло, ответ считается непрошедшим проверкой (`schema_mismatch`), а в лог пишется предупреждение.
- **Стрим**: при включённом флаге и наличии схемы gateway читает весь поток провайдера в память и отдаёт клиенту первый байт только после его конца, затем весь поток целиком. Клиент с коротким таймаутом на первый байт может не дождаться длинного ответа. Буфер ограничен 8 МБ: больший ответ считается сбоем попытки `stream_probe_overflow` и запрос уходит к следующей модели.
- Ответы с вызовами инструментов (`tool_calls`, `tool_use`) не проверяются: схема относится к тексту ответа. Отказ модели (`refusal`) считается непрошедшей проверкой, и запрос уходит к следующей модели.
- Anthropic-провайдеры не получают `response_format` (перевод не реализован), поэтому такая модель почти всегда провалит проверку. Ставьте её в цепочку с флагом, только если она нужна для запросов без схемы.
- `context_overflow_fallback` проверяется так же. Router передаёт запрос правилу целевой модели. Итоговый синтез Fusion не проверяется.
- **Учёт отвергнутых ответов**: стоимость попыток, отвергнутых проверкой, списывается с ключа только если запрос в итоге успешно завершился на другой модели (общее правило для отклонённых попыток, см. «Стоимость ответа»). Если ответ отвергли все модели цепочки (503) или схема сломалась уже после ответа провайдера (400), оплаченные провайдеру токены в бюджет ключа не попадают. Клиент с заведомо невыполнимой схемой может тратить деньги провайдера в обход своего бюджета: включайте флаг только для доверенных ключей или следите за `schema_mismatch` в аналитике сбоев.

```json
[
    {
        "gateway_model_name": "llmgateway/structured",
        "validate_response_schema": true,
        "fallback_models": [
            { "provider": "openrouter", "model": "openai/gpt-4o-mini" },
            { "provider": "openrouter", "model": "google/gemini-2.5-flash" }
        ]
    }
]
```

#### Фильтрация fallback-кандидатов по возможностям модели

Поля `supports_vision`, `supports_tools` и `context_window` в элементах `fallback_models` заранее отсекают кандидатов, которые точно не подходят под конкретный запрос, ещё до попытки вызова. Значение `null`/отсутствие поля никогда не фильтрует кандидата — фильтрация срабатывает только когда метаданные явно говорят «нет» (`supports_vision`/`supports_tools` равно `false`) либо когда оценка размера запроса (эстимейт токенов промпта + резерв под ответ, максимум 2000 токенов) превышает `context_window`. Если после фильтрации не остаётся ни одного кандидата, gateway возвращает `422` с `code: "no_capable_model"` и списком отфильтрованных кандидатов вместе с причиной (`vision_unsupported`, `tools_unsupported` или `context_window_exceeded`). Поля редактируются в веб-редакторе Fallback Rules.

При оценке размера запроса содержимое блоков `image_url` (включая base64) не считается текстом: на каждую картинку отводится отдельная оценка в 1000 токенов. Исходная картинка передаётся провайдеру без изменений.

Заполнять эти поля вручную не нужно: gateway автоматически резолвит незаполненные capability-поля и записывает («материализует») их в `models_fallback_rules.json` через тот же транзакционный путь сохранения, что и редактор (с `.bak`-копией). Резолюция пополевая, источники в порядке приоритета: каталог `/models` самого провайдера (если он отдаёт метаданные OpenRouter-совместимой формы — `architecture.input_modalities`, `supported_parameters`, `context_length`), затем публичный каталог OpenRouter (сопоставление по basename модели без суффикса `:...`, как в Fallback Eval: `openai/gpt-oss-120b:free` матчится с `gpt-oss-120b`). Автозаполнение запускается при старте gateway, периодически каждые 8 часов и после каждого сохранения правил в редакторе — независимо от таймера обновления каталога OpenRouter (у него свой отдельный 8-часовой цикл); после холодного старта, пока каталог OpenRouter ещё не наполнен, повторный прогон происходит не через полные 8 часов, а вскоре после первого наполнения каталога OpenRouter. Поля, проставленные автоматикой, перечисляются в служебном списке `capabilities_autofilled` записи кандидата — только их gateway вправе обновлять при следующих прогонах; значения, введённые вручную, не затираются никогда, а если поле не разрезолвилось ни одним источником, оно просто остаётся пустым (ошибки каталогов логируются, ничего не подставляется молча). В веб-редакторе автозаполненные поля показываются read-only бейджем со значением и источником (`provider`/`openrouter`), кнопка «Изменить» переводит поле в ручной режим и исключает его из `capabilities_autofilled`; поля ручного ввода видны только там, где автозаполнение не сработало. Статус последнего прогона (время, ошибка, карта разрезолвленных полей с источниками) доступен через `GET /v1/capability-autofill`.

```json
[
    {
        "gateway_model_name": "llmgateway/vision-safe",
        "fallback_models": [
            {
                "provider": "openrouter",
                "model": "openai/gpt-4o",
                "supports_vision": true,
                "supports_tools": true,
                "context_window": 128000
            },
            {
                "provider": "openrouter",
                "model": "deepseek/deepseek-chat",
                "supports_vision": false,
                "context_window": 64000
            }
        ]
    }
]
```


**Логика fallback и ротации:**

Когда запрос приходит на `/v1/chat/completions`:

1.  Gateway сначала применяет `models_model_rules.json`: alias/prefix правила могут превратить публичное имя модели в внутреннее имя маршрута, а `excluded_models` отклоняет запрещённые имена.
2.  Gateway находит правило, соответствующее resolved `model`, в файле models_fallback_rules.json.
3.  Если модель не найдена в правилах, gateway направляет запрос к fallback-провайдеру, заданному переменной окружения `FALLBACK_PROVIDER` (по умолчанию: `openrouter`). Этот же fallback-провайдер используется и в `/v1/models`. Если настроенного fallback-провайдера нет в `providers.json`, приложение завершится с ошибкой валидации при старте. Имя модели при этом остаётся таким же, каким пришло в запросе.
4.  Если включена ротация моделей (`"rotate_models": true`), gateway выбирает следующую модель в последовательности для каждого запроса.
5.  Если ротация моделей выключена (`"rotate_models": false` или параметр опущен), gateway всегда начинает с первой модели в последовательности и переключается на следующие только при ошибке.
6.  (Только OpenRouter) Если у текущей модели установлен параметр `use_provider_order_as_fallback=true` и задан список `providers_order`, gateway сначала использует только первого провайдера из списка и переключается на следующих только в случае ошибок. Таким образом fallback обрабатывается самим gateway, а не OpenRouter.
7.  Gateway отфильтровывает из цепочки кандидатов, которые заведомо не подходят под запрос по полям fallback-правила `supports_vision`/`supports_tools`/`context_window` (подробности ниже). Если после фильтрации не остаётся ни одного кандидата, запрос завершается ошибкой `422` с `code=no_capable_model` ещё до первого downstream-вызова.
8.  Если выбранная модель завершилась ошибкой нехватки контекста и для правила настроен `context_overflow_fallback`, gateway сначала пытается вызвать именно эту специальную модель.
9.  Если выбранная модель получила временный сбой доступности (`429`, `5xx`, timeout/connect, `overloaded`, `rate_limit`, `try again later`), gateway ставит конкретный upstream-ключ для пары `provider/model` в in-memory cooldown. Для одиночного `429` cooldown короткий (90 секунд); при повторных истощениях ключа в скользящем окне 24 часа cooldown идёт по лестнице 120с → 600с → 3600с → 86400с, а ошибки дневной квоты блокируют ключ до полуночи UTC. Для остальных временных сбоев cooldown фиксированный — 10 минут. Если у провайдера указано несколько ключей и сбой относится к rate-limit-классу (`429`, дневная квота, наблюдаемый `remaining == 0` из заголовков), gateway немедленно перевыбирает другой доступный ключ и повторяет попытку тем же правилом — без паузы и без расхода `retry_count` (предел переключений равен числу ключей-кандидатов); когда доступных ключей не осталось, gateway переходит к следующей модели, как обычно. Для остальных временных сбоев другой доступный ключ этой же модели могут использовать следующие запросы.
10.  Если ответ провайдера пришёл с HTTP 200, но оказался пустым (`empty_completion`) или проигнорировал `response_format: json_object`/`json_schema` (`format_ignored`), gateway тоже сразу переходит к следующей модели — но без cooldown и штрафа для ключа, так как это сбой поведения модели, а не провайдера или ключа.
11.  Для streaming-запросов gateway может безопасно перейти к следующему retry/fallback только до первого реального payload chunk, отправленного клиенту. Keepalive/comment chunks не считаются успешным стартом потока. После первого payload chunk поток уже закреплён за выбранным upstream.
12.  Если выбранная модель завершилась другой ошибкой, либо `context_overflow_fallback` тоже не сработал, gateway пытается вызвать следующую модель в последовательности, пока одна из них не отработает успешно. Ключи в активном cooldown или с исчерпанным upstream ledger пропускаются без downstream-вызова; `dynamic_penalty` меняет порядок только для правил, где он явно включён.
13.  Если ни одна из вызванных моделей не сработала, возвращается HTTP 503 с текстом последней ошибки (очищенным от секретов), полем `attempts[]` (провайдер, модель, анонимизированный алиас ключа, `error_class`, `http_status` по каждой попытке) и, если хотя бы один из опробованных upstream-ключей всё ещё в cooldown, полем `retry_after_seconds` (то же значение продублировано в заголовке `Retry-After`).

**Ротация моделей:**

Функция ротации моделей позволяет распределять запросы между несколькими провайдерами даже тогда, когда ошибок нет. Это полезно для:

- балансировки нагрузки между разными провайдерами;
- обхода rate limit у отдельных провайдеров;
- снижения затрат за счёт распределения использования.

Состояние ротации отслеживается для каждой комбинации API-ключа и gateway-модели, чтобы обеспечить предсказуемое поведение для каждого клиента.

### Model policy (`models_model_rules.json`)
Файл `models_model_rules.json` задаётся переменной `MODEL_RULES_FILENAME` и опционален. Он применяется поверх chat rules и operation routes до выбора downstream-маршрута:

- `aliases` публикует дополнительное имя модели и резолвит его в существующую gateway-модель. Alias отображается в `/v1/models` как отдельная запись с `aliases_to`.
- `prefixes` переписывает имена по префиксу: либо в фиксированный `target`, либо заменой `prefix` на `target_prefix`.
- `excluded_models` скрывает и запрещает модели. Поддерживается точное имя и простой wildcard в конце (`"legacy/*"`).
- `upstream_model_pools` создаёт синтетические fallback rules из того же набора полей, что `models_fallback_rules.json`. Это удобно для отдельных upstream pools без ручного дублирования в основном файле.

```json
{
    "aliases": {
        "public-fast": "pool-fast"
    },
    "prefixes": [
        { "prefix": "openai/", "target_prefix": "gateway/openai/" }
    ],
    "excluded_models": ["legacy/*"],
    "upstream_model_pools": {
        "pool-fast": {
            "fallback_models": [
                { "provider": "pooled_proxy", "model": "fast-model", "upstream_key_pool": "primary" }
            ],
            "rotate_models": false
        }
    }
}
```

### Конфигурация operation routes (`models_operation_rules.json`)
Gateway также умеет загружать отдельный конфиг operation routes для секций `embeddings`, `decisions`, `rerank`, `images_generations`, `images_edits`, `audio_speech`, `audio_transcriptions`, `audio_diarizations`, `audio_speaker_transcriptions`, `pdf_conversions`, `web_search`, `web_read`, `web_research` и `web_deep_research`. Этот файл опционален: если `models_operation_rules.json` отсутствует, приложение стартует с пустыми секциями для всех этих operation-type. Существующий файл должен содержать валидный JSON-объект; для пустой конфигурации используйте `{}` — zero-byte файл отклоняется. Эндпоинт `/v1/models` объединяет эти секции с chat rules и возвращает для gateway-моделей список `capabilities`, например `["chat", "embeddings"]`, `["images"]`, `["audio_speech"]`, `["audio_transcription"]`, `["pdf_conversion"]`, `["web_research"]` или `["web_deep_research"]`.
Эндпоинт `/v1/embeddings` использует именно этот конфиг: для каждой `gateway_model_name` routes обрабатываются по порядку как fallback chain. Внутри одного route сначала применяются `retry_count` и `retry_delay`; после любой HTTP-ошибки провайдера или ошибки проверки accounting-данных ответа endpoint логирует переход и пробует следующий route, пока terminal accounting commit ещё не начался. Model rotation для operation routes не поддерживается.
Эндпоинт `/v1/rerank` использует тот же конфиг operation routes и ту же ordered fallback-семантику routes. Для rerank-маршрутов `target_path` по умолчанию равен `"/score"`, если его не указать явно. Если `target_path` начинается с `http://` или `https://`, gateway использует его как готовый downstream URL и не склеивает с `provider.baseUrl`. Форматы vendor-specific запроса и ответа теперь тоже задаются конфигом route через `request_format` и `response_format`: например, `request_format: "query_passages"` включает payload `{"query":{"text": ...}, "passages":[{"text": ...}]}`, а `response_format: "rankings_logit"` включает чтение NVIDIA-ответа из `rankings`/`logit`. Для self-hosted rerank-сервисов с payload `{"query": ..., "texts": [...]}` используйте `request_format: "query_texts"` вместе с `response_format: "scores"` для ответа `{"scores": [...]}`. Те же routes могут задавать `retry_count` и `retry_delay`, чтобы повторять тот же запрос внутри route до перехода на следующий fallback route. Отдельное поле `response_output_format` управляет уже форматом ответа самого gateway: по умолчанию это `{"data": [{"index": ..., "score": ...}]}`, а `response_output_format: "jina_results"` переключает ответ на `{"results": [{"index": ..., "relevance_score": ...}]}`. Без этих полей gateway использует обычный формат `text_1`/`text_2` и ожидает downstream-ответ в `results` или `data`. После нормализации `top_n` дополнительно ограничивает длину ответа, а `return_documents=true` добавляет в результаты исходные документы клиента.
Эндпоинты `/v1/images` и `/v1/images/generations` используют секцию `images_generations`. Эндпоинт `/v1/images/edits` использует секцию `images_edits` и поддерживает либо JSON body с `images`, либо `multipart/form-data` с файлами `image` / `image[]` и `mask`. Для generation/edit несколько routes одной gateway-модели используются как ordered fallback chain: текущий route сначала исчерпывает свои `retry_count`/`retry_delay`, а следующий route пробуется после любой HTTP-ошибки провайдера или `503` gateway-уровня. Ошибки валидации клиентского запроса и ошибки конфигурации route не маскируются fallback. Для edit-маршрутов `target_path` по умолчанию равен `"/images/edits"`, если его не указать явно. Если edit-route задаёт `request_format: "openai_images_multipart"`, gateway принимает JSON body клиента, но отправляет downstream `multipart/form-data`; значения `images`/`mask` в JSON должны содержать raw `bytes` внутри gateway, строковый base64/data URL или объект с `data_url`, `b64_json`, `base64`, `image_url`/`url` с base64/data URL. HTTP(S)-ссылки на изображения в таком режиме не скачиваются и возвращают `400`. Для image-endpoint’ов streaming не поддерживается и при `stream=true` gateway явно возвращает `400`. В multipart поддерживается до восьми файлов изображений и одна необязательная маска; действующие ограничения размера сохраняются.
Эндпоинт `/v1/audio/speech` использует секцию `audio_speech` и принимает OpenAI-style JSON body с `model`, `input`, `voice`, `response_format`, `speed` и другими параметрами downstream TTS-сервиса. Для speech routes `target_path` по умолчанию равен `"/audio/speech"`, если его не указать явно. Gateway использует первый route выбранной gateway-модели (исключение — музыкальные маршруты NeuralDeep с резервными записями, описанные ниже): fallback/rotation для остальных TTS не поддерживаются, но внутри route можно задать `retry_count` и `retry_delay`. Downstream-ответ возвращается как raw audio; если downstream не прислал `content-type`, gateway ставит `audio/mpeg`. Эндпоинт `/v1/audio/voices` использует те же `audio_speech` routes и ходит в `voices_target_path` route; если поле не указано, используется `"/voices"` относительно `provider.baseUrl`. С `model` endpoint возвращает список голосов одной TTS-модели, без `model` — общий каталог по всем доступным TTS gateway-моделям. Если downstream catalog содержит поле `model` у голосов, gateway фильтрует его по route-модели выбранной gateway-модели. Для встроенных Silero-голосов gateway добавляет известные `gender` и `language`, для остальных голосов не выдумывает metadata.
Для сцен с несколькими персонажами (например, `fish-audio/drama-3` через RouterAI/OpenRouter) поле `input` можно передать не строкой, а списком реплик: `"input": [{"text": "Добрый вечер!", "voice": "<id голоса 1>"}, {"text": "Здравствуйте.", "voice": "<id голоса 2>"}]`. У каждой реплики должен быть непустой `text`, `voice` и `instructions` у реплики необязательны. Gateway пересылает список без изменений. RouterAI при этом требует и верхнеуровневый `voice` (голос по умолчанию), без него отвечает `voice is missing`. Теги `<|speaker:N|>` в тексте вместе с `reference_id` из собственного API Fish Audio через RouterAI не работают: озвучка выходит одним голосом.
Для Silero и CosyVoice можно передать `"llm_enhance": false` в JSON-запросе `/v1/audio/speech`, чтобы отключить подготовку текста и автоматическую разметку через LLM. Параметр имеет тип boolean, по умолчанию в этих сервисах равен `true`; gateway пересылает его без изменений. Silero и CosyVoice продолжают делить длинный текст на части и собирать полный аудиофайл независимо от этого параметра. В Playground на вкладке «Текст в речь» есть переключатель «Улучшение речи через LLM (Silero / CosyVoice)», по умолчанию включённый. В CosyVoice инструкции об эмоциях и стиле из поля `instructions` (также поддерживается прежнее `instruct`) передаются и в LLM для расстановки разметки. При `llm_enhance=false` они применяются только при озвучке. Другие TTS-сервисы могут не поддерживать этот параметр.

### Звуковые эффекты (SFX)

`llmgateway/small-sfx` вызывается через `POST /v1/audio/speech`: описание передаётся в `input`, общая длительность при необходимости — в `duration`. Описывайте слышимый результат, различайте отдельный эффект, постоянный фон и сцену с событиями; общую длительность лучше задавать целыми секундами, максимум 120. Результат нужно проверять прослушиванием.

[Полная инструкция для агента: правила, примеры и шаблон](static/docs/sfx-prompt-guide.ru.md). Краткие правила и ссылки для скачивания также находятся на странице документации, в разделе Audio → SFX.

### Музыка NeuralDeep через Audio Speech

`POST /v1/audio/speech` с `model: "llmgateway/music"` использует NeuralDeep `lyria-3-pro` (Google Lyria 3 Pro). Gateway создаёт задачу в `/music/generate`, опрашивает её каждые 3 секунды и возвращает готовый аудиофайл, а не JSON с номером задачи. Общее ожидание ограничено 360 секундами: превышение даёт HTTP 504, неудачная генерация — HTTP 502. После получения номера задачи повторного создания в NeuralDeep нет. Указанные коды ошибок относятся к одному маршруту; если настроена следующая запись, gateway сначала пробует её. Каталог голосов для этой модели пустой.

Для музыкальных маршрутов, начинающихся с NeuralDeep /music/generate, следующие записи используются при исчерпании квоты (HTTP 429), ошибках провайдера 5xx, сетевой ошибке или превышении времени ожидания. В llmgateway/music настроен порядок NeuralDeep → sa3/sa3-medium. Ошибки запроса 400/401/402/422 не вызывают переключения. Для sa3-medium audio_duration передаётся как seconds; если длительность не задана, используется 30 секунд. В резервный запрос входят только model, input, seconds и response_format: lyrics и остальные специальные параметры NeuralDeep не передаются. Попытки видны в журнале переключений; успешный вызов учитывается один раз за фактически ответившим провайдером.

Если NeuralDeep отвечает 429 и указывает срок сброса в Retry-After, X-Quota-Reset или error.reset_at, gateway сохраняет cooldown — временную паузу для этой модели и ключа. До указанного срока новые запросы пропускают NeuralDeep и сразу используют следующий маршрут; после срока NeuralDeep снова пробуется. Из нескольких корректных сроков используется самый поздний. Если корректного будущего срока нет, cooldown не назначается. Состояние хранится в памяти процесса и сбрасывается при его перезапуске.

Маршрут в секции `audio_speech` файла `models_operation_rules.json`:

```json
{
  "gateway_model_name": "llmgateway/music",
  "routes": [
    {"provider": "neuraldeep", "model": "lyria-3-pro", "target_path": "/music/generate"},
    {"provider": "sa3", "model": "sa3-medium", "target_path": "/audio/speech", "custom_body_params": {"seconds": 30}}
  ]
}
```

Провайдер `sa3` в `providers.json`: `baseUrl: "http://46.242.114.160:8300/v1"`, `apikey: "${SA3_TOKEN}"`. Значение `SA3_TOKEN` хранится только в локальном окружении.

Параметры JSON-запроса:

| Поле | Значение |
|---|---|
| `model` | Обязательно: `llmgateway/music`. |
| `input` | Обязательная непустая строка: описание жанра, инструментов, настроения и вокала. Передаётся NeuralDeep как `prompt`. |
| `lyrics` | Необязательный текст песни; поддерживаются метки `[verse]`, `[chorus]`, `[bridge]`. Для инструментальной музыки передайте `[instrumental]`. |
| `vocal_language` | Язык вокала, например `ru` или `en`. |
| `audio_duration` | Желаемая длина от 10 до 300 секунд. Точная длительность не гарантируется. |
| `bpm` | Желаемый темп в ударах в минуту. |
| `key_scale` | Желаемая тональность. |
| `time_signature` | Желаемый музыкальный размер. |
| `seed` | Начальное число для повторения результата. |
| `response_format` | `mp3` (по умолчанию), `wav`, `wav32`, `flac`, `opus`, `aac`. Передаётся как `audio_format` при скачивании готового трека. |
| `batch_size` | Если указан, только `1`: один трек за запрос. |

Остальные музыкальные параметры необязательны: без них используются настройки NeuralDeep. `bpm`, `key_scale` и `time_signature` — пожелания модели; официальная справка не задаёт для них точных типов и диапазонов. Поле `prompt` отдельно не нужно: оно формируется из `input`. Параметры речи `voice`, `speed`, `instructions` не управляют музыкой. `stream: true` не поддерживается. NeuralDeep молча отбрасывает неизвестные поля; каверы, редактирование фрагментов, отдельные дорожки, файлы и другие `task_type` недоступны.

```bash
curl http://localhost:9000/v1/audio/speech \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"llmgateway/music","input":"Спокойный джаз, пианино и контрабас","lyrics":"[instrumental]","audio_duration":60,"response_format":"mp3"}' \
  --output music.mp3
```

[Официальная справка NeuralDeep Music API](https://neuraldeep.ru/docs/music.md). Оплата у провайдера — за готовый трек, не за токены; отдельная цена в USD в конфигурацию gateway этой правкой не добавляется.


Эндпоинт `/v1/audio/transcriptions` использует секцию `audio_transcriptions` и принимает `multipart/form-data` с OpenAI-style полями вроде `file`, `model`, `language`, `prompt`, `response_format`, `temperature`, `timestamp_granularities[]`. Для audio transcription routes `target_path` по умолчанию равен `"/audio/transcriptions"`, если его не указать явно. Routes обрабатываются по порядку как fallback chain: внутри одного route сначала применяются `retry_count` и `retry_delay`, а следующий route пробуется после любой HTTP-ошибки провайдера или `503` gateway-уровня, включая сетевые/downstream HTTP-ошибки и невалидный JSON-ответ downstream. Rotation не поддерживается, `stream=true` явно возвращает `400`. По умолчанию route работает как OpenAI-compatible multipart passthrough. Если route задаёт `request_format: "nvidia_riva_grpc"`, публичный OpenAI-compatible запрос gateway преобразует в NVIDIA Riva gRPC downstream-вызов. Для стандартного NVIDIA API Catalog-провайдера `https://integrate.api.nvidia.com/v1` gateway автоматически использует gRPC endpoint `grpc.nvcf.nvidia.com:443` и требует `custom_headers.function-id`; для self-hosted Riva можно указать свой host:port в `provider.baseUrl` (например `https://speech.example:50051`). NVIDIA gRPC adapter поддерживает `response_format` значений `json`, `text`, `verbose_json`, word/segment timestamps через `timestamp_granularities[]`, а NVIDIA-специфичные настройки задаются через `custom_body_params` (`language`, `enable_automatic_punctuation`, `verbatim_transcripts`, `max_alternatives`, `custom_configuration`, `boosted_lm_words`, `boosted_lm_score`, `speaker_diarization` и т.д.). Для API Catalog route gateway не пробрасывает `model` в gRPC `RecognitionConfig`, потому что модель уже выбирается через `function-id`, и сам выбирает offline или streaming RPC по upstream capabilities. Если клиент не передал `language`, gateway пытается вывести provider-driven default из upstream capabilities; сейчас автоподстановка выполняется только для агрегирующих language codes `multi` или `indic`, если их advertises сам NVIDIA API Catalog function, а в остальных случаях endpoint возвращает явную ошибку со списком supported values. Перед downstream-вызовом gateway нормализует входное аудио до WAV через `ffmpeg` при необходимости, извлекает raw PCM и отправляет его в Riva с `RecognitionConfig.encoding = LINEAR_PCM`. OpenAI-поля клиента, у которых нет NVIDIA-эквивалента, gateway для такого route молча игнорирует. Если downstream возвращает JSON, gateway отдаёт JSON; если downstream возвращает plain text / srt / vtt-подобный ответ, gateway проксирует его как есть.

Эндпоинт `/v1/audio/diarize` использует секцию `audio_diarizations`: формат записи такой же, как у `audio_transcriptions` (`gateway_model_name` и `routes`), по умолчанию `target_path` равен `"/audio/diarize"`. Gateway пересылает `file` и остальные поля формы (`response_format`, `min_duration`) downstream-сервису и возвращает его ответ как есть; при любой HTTP-ошибке провайдера пробуется следующий route. Каждый вызов учитывается в статистике как одна операция `audio_diarization`. Пример:

```json
"audio_diarizations": [
    {
        "gateway_model_name": "llmgateway/diarizations",
        "routes": [
            {"provider": "neuraldeep", "model": "nemotron-3-diarization", "target_path": "/audio/diarize"}
        ]
    }
]
```

Секция `audio_speaker_transcriptions` описывает составные модели распознавания с разбивкой по спикерам. Запись не содержит `routes`: в ней указываются `gateway_model_name`, `transcription_model` (модель из `audio_transcriptions`) и `diarization_model` (модель из `audio_diarizations`). Такая модель вызывается через обычный `POST /v1/audio/transcriptions`: gateway параллельно отправляет файл в модель распознавания (с `response_format=verbose_json` и временными метками сегментов) и в модель диаризации, затем каждому сегменту текста назначает спикера с наибольшим пересечением по времени и склеивает подряд идущие фразы одного спикера. Ответ: `text` со строками вида `SPEAKER_0: ...`, `num_speakers` и `segments` (`start`, `end`, `speaker`, `text`). Поддерживаются `response_format` `json`, `verbose_json` и `text`; другие форматы возвращают `400`. Если любая из двух моделей вернула ошибку или распознавание не вернуло сегменты с временными метками, запрос завершается ошибкой без частичного результата. Точность разбивки ограничена длиной сегментов модели распознавания: смена спикера внутри одного сегмента не видна, весь сегмент получает преобладающего спикера. В статистике вызов учитывается как одна операция распознавания.

```json
"audio_speaker_transcriptions": [
    {
        "gateway_model_name": "llmgateway/stt-speakers",
        "transcription_model": "llmgateway/whisper-large-v3",
        "diarization_model": "llmgateway/diarizations"
    }
]
```

Для TTS-моделей с выбором эмоции и стиля (например, neuraldeep Qwen3-TTS) клиент передаёт в `/v1/audio/speech` поле `instructions` свободным текстом — gateway пересылает его как есть. Если downstream ожидает полное название языка (`Russian`, `English`, `Auto`), а клиенты присылают коды (`ru`, `en`), коды переводятся через `payload_transforms.value_maps` в route.
PDF-конвертер использует секцию `pdf_conversions`. `POST /v1/pdf/convert` и `POST /v1/pdf/jobs` принимают `multipart/form-data` с `file`, `model` и параметрами downstream converter API; поле `model` выбирает gateway route и не отправляется downstream. Для перевода перед сборкой DOCX/MD передайте `target_language`, например `English`; если поле пустое или отсутствует, перевод не запускается. `GET /v1/pdf/jobs/{job_id}`, `/result` и `/download/{artifact}` требуют `model` в query string, чтобы virtual key проверялся по той же gateway-модели. Для PDF routes `target_path` по умолчанию равен `"/api"`, но для сервисов, опубликованных вне `provider.baseUrl`, можно указать абсолютный URL, например `http://host:18080/pdf/api`; gateway добавит к нему `/convert`, `/jobs`, `/jobs/{id}` и download-пути.
Multipart upload ограничены одним audio-файлом, максимум четырьмя image-файлами плюс одним mask и одним PDF-файлом. Размеры задают `AUDIO_UPLOAD_MAX_BYTES`, `IMAGE_UPLOAD_MAX_FILE_BYTES`, `IMAGE_UPLOAD_MAX_TOTAL_BYTES` и `PDF_UPLOAD_MAX_BYTES`; process-wide FIFO admission задают `UPLOAD_INFLIGHT_MAX_BYTES` и `UPLOAD_ADMISSION_TIMEOUT_SECONDS`. Локальные `413`/`503` upload-ошибки не запускают provider fallback. Spool остаётся открытым до завершения route attempt и перематывается перед каждой HTTP-попыткой.
Эндпоинт `/v1/web/search` использует секцию `web_search`: запись содержит только `gateway_model_name` и опциональное `query_model` (chat-модель gateway для расширения запроса в несколько поисковых; исходный запрос пользователя всегда ищется первым, затем уникальные перефразы). Он также принимает Tavily-compatible поля `include_raw_content`, `read_model`, `include_domains`, `exclude_domains`, `include_images`; базовый ответ остаётся прежним (`data[]`), а `raw_content` и `images[]` при включении соответствующих флагов добавляются в элементы результатов. Реальные поисковые провайдеры встроены в gateway и фиксированы — Proxy → Tavily → Jina → Z.AI; каждый активируется соответствующей env-переменной (`PROXY_URL`, `TAVILY_API_KEY`, `JINA_API_KEY`, `ZAI_API_KEY`) и пробуется по порядку, первый непустой ответ выигрывает. Если заданы `include_domains`/`exclude_domains`, adapter считается успешным только когда после доменной фильтрации остались результаты. Эндпоинт `/v1/web/read` использует секцию `web_read` (в записи только `gateway_model_name`) и тоже принимает `include_images`. Сначала gateway пытается keyless direct HTTP fetch: URL и каждый redirect-hop резолвятся заново, все адреса должны быть публичными, а TCP-connect закрепляется за проверенным IP; для Medium URL он сначала читает через Freedium mirror, а при ошибке возвращается к исходному Medium URL. Direct extraction сохраняет links/images, которые уже вернул extractor в markdown, и best-effort добирает картинки из HTML, `srcset`, OpenGraph/Twitter meta и JSON-LD только в `images[]`; если часть картинок не извлеклась, запрос не падает и не уходит в следующий источник только из-за неполных изображений. Если direct fetch вернул пусто или упал, gateway по порядку пробует встроенные адаптеры: Proxy → Tavily → Jina → Z.AI → Firecrawl (Firecrawl работает и без ключа, в keyless-режиме). Если и они не дали текста и `WEB_READ_CLOAKBROWSER_ENABLED=true`, последним рубежом идёт локальный CloakBrowser-рендер (медленный, десятки секунд); по умолчанию он выключен, потому что браузерный движок сам выполняет навигацию и не использует IP-pinning direct-fetch слоя. Tavily вызывается с `include_images`, а его отдельный список картинок дописывается inline в markdown-контент; Z.AI reader с `retain_images`, Jina reader с image-retention headers, а ответы всех адаптеров дополнительно парсятся на markdown image links. Дополнительно доступны `/v1/tavily/search` и `/v1/tavily/extract`: они используют те же gateway-модели и pipeline, но возвращают Tavily-style `results[]` / `failed_results[]` / `raw_content` / `images[]`; top-level Tavily-compatible `images[]` собирается из result images, если `include_images=true`. Эндпоинт `/v1/web/research` использует секцию `web_research`, где `search_model` ссылается на модель из `web_search`, `read_model` ссылается на модель из `web_read`, `rerank_model` ссылается на модель из `rerank`, а `analysis_model` задаёт внутреннюю chat-модель для извлечения фактов и финального синтеза. По умолчанию research ищет `ru` (2 запроса), `en` (3 запроса) и `zh` (3 запроса); `max_results_per_lang`/`max_results` ограничивает число найденных и скачиваемых кандидатов на каждый язык (по умолчанию 10, максимум 20), `max_articles` задаёт количество лучших скачанных статей, выбранных после rerank для анализа на каждый язык (по умолчанию 8, максимум 10), `num_queries` при передаче переопределяет количество query rewrites для выбранных языков (исходный запрос пользователя всегда добавляется первым и не считается перефразом), `language` выбирает языки поиска (`all`, `ru`, `en`, `zh` или список через запятую), а `output_language` задаёт язык итогового текста (по умолчанию `ru`). Перед скачиванием одинаковые URL из разных языков схлопываются в одно вхождение. После скачивания статей контент длиннее 16 000 символов сначала целиком проходит через `analysis_model`: модель оставляет только релевантный пользовательскому запросу текст без слепой обрезки хвоста. Затем `rerank_model` ранжирует статьи по заголовку и подготовленному тексту без URL в тексте документа, статьи анализируются параллельно без дополнительной жёсткой обрезки, а затем `analysis_model` собирает единый связный `output` на выбранном языке. Эндпоинт `/v1/web/deep-research` использует внешний `gpt-researcher`, но search/read часть подменяется на gateway-native адаптеры: `search_model` ссылается на сервис из `web_search`, а `read_model` ссылается на сервис из `web_read`. В deep research поле запроса `language` задаёт язык итогового отчёта и передаётся в GPT Researcher как `LANGUAGE`; поисковые запросы, которые уже сформировал GPT Researcher, gateway отправляет в search напрямую без дополнительного `query_model` rewrite, поэтому язык отчёта не меняет язык поиска. В этой же секции задаются `fast_model`, `smart_model`, `strategic_model`, опциональный `embedding_model`, а также `image_generation_model` и `image_generation_size` для режима картинок. `image_generation_model` обязательно должен быть gateway-моделью из секции `images_generations`, потому что генерация картинок тоже идёт через `/v1/images/generations` самого gateway, а не напрямую во внешний провайдер. Gateway передаёт LLM-настройки в GPT Researcher как `FAST_LLM`, `SMART_LLM`, `STRATEGIC_LLM`, `LANGUAGE` и `EMBEDDING`, а OpenAI-compatible base URL указывает на сам gateway. Лимиты ответа закреплены как `FAST_TOKEN_LIMIT=3000`, `SMART_TOKEN_LIMIT=6000`, `STRATEGIC_TOKEN_LIMIT=4000`. Фрагменты скачанных страниц для LLM GPT Researcher всегда отбирает по embedding-модели: встроенный в `gpt-researcher` 0.16 переход на keyword-ранжирование (BM25) при сбое embeddings отключён, ошибка embedding-вызова не подменяется молча другим способом отбора. Если запрос содержит `image_generation: true`, gateway требует image-настройки в `web_deep_research`, после создания GPT Researcher явно устанавливает собственный `GatewayImageGenerator` в `researcher.image_generator.image_provider` и передаёт параметры как `IMAGE_GENERATION_ENABLED=true`, `IMAGE_GENERATION_MODEL`, `IMAGE_GENERATION_SIZE` и `IMAGE_GENERATION_PROVIDER=gateway`. Отдельный API-ключ провайдера картинок при этом не нужен — всё идёт через gateway API-ключ. Для virtual key доступ проверяется по внешней сервисной модели из запроса (`llmgateway/web-search`, `llmgateway/web-read`, `llmgateway/web-research` или `llmgateway/web-deep-research`); если поиск запрашивает `raw_content`, дополнительно проверяется выбранный `read_model`. Внутренние `query_model` / `rerank_model` / `analysis_model` обычного research не требуют отдельного разрешения; модели и сервисы, вызываемые GPT Researcher внутри deep research, наследуют ACL исходного ключа и должны входить в его `allowed_models`.

Deep research не передаёт raw virtual key во внутренний worker. Вместо него gateway выдаёт короткоживущий process-local HMAC-signed context token. Каждый успешный внутренний LLM-, embedding-, image-, search- и read-вызов получает отдельные admission, reservation и typed charge event исходного пользователя. Внешний `/v1/web/deep-research` фиксирует только zero-cost rollup со ссылками на child receipts, поэтому повторного списания и повторного TPM accounting нет; usage в ответе собирается из immutable child events. Значение `GPTResearcher.get_costs()` используется только для диагностического сравнения; источником истины остаются durable child events. Если accounting в момент дочернего вызова временно закрыл приём (`admission_closed`), gateway повторяет резервирование до 3 раз с backoff 0.3 / 0.6 c — иначе кратковременная блокировка убивала бы весь многоминутный run, потому что первый отказ колбэка терминален для GPT Researcher. Любая другая причина отказа (бюджет, rate limit, исчерпанный `DEEP_RESEARCH_MAX_CHILDREN`) повторов не получает и сразу завершает исследование ошибкой.

Для запросов выбора/сравнения кандидатов `/v1/web/research` автоматически включает `evidence_matrix`. Сначала `analysis_model` классифицирует запрос и строит обязательные критерии; если режим применим, тот же `analysis_model` извлекает из скачанных источников структурированные доказательства по каждому кандидату. Итоговый pass/fail не берётся из LLM: gateway сам группирует доказательства, принимает только `supports` с цитатой, найденной в тексте источника, и отбрасывает кандидатов без всех обязательных признаков. Если ни один кандидат не прошёл проверку, `output` явно сообщает о недостатке подтверждений. Для обычных research-запросов поле `evidence_matrix` не добавляется. Если `analysis_model` вернула невалидный JSON или структуру, gateway повторяет вызов до 3 раз и передаёт модели причину отказа валидатора — это касается и классификации запроса, и извлечения доказательств. Неудачная классификация остаётся терминальной: без плана матрицу строить не из чего, поэтому после третьей попытки запрос завершается ошибкой `502`. Источник, который так и не дал валидную структуру, исключается из матрицы, а исследование продолжается на остальных источниках; если не удалось разобрать ни один источник, запрос завершается явной ошибкой `502`. Генерация итогового `output` в обоих режимах research тоже повторяется до 3 раз: разовый сбой upstream не должен обнулять многоминутное исследование.

Во внутреннем web pipeline operation fallback применяется к gateway operation-моделям: `web_research.rerank_model` использует ordered fallback из секции `rerank`, а `web_deep_research.embedding_model` передаётся в GPT Researcher как gateway embedding model через `OPENAI_BASE_URL`, поэтому embedding-вызовы идут через `/v1/embeddings` и его fallback chain.

Для deep research Tavily не обязателен: GPT Researcher получает URL через `web_search`, а контент страниц через `web_read`. Внешние retriever-настройки GPT Researcher не используются в gateway endpoint'е `/v1/web/deep-research`.
Отдельный недоступный источник не срывает исследование. Если `web_read` вернул ошибку для конкретного URL (страница удалена, платный доступ, YouTube не отдал субтитры), этот URL исключается из выборки, а исследование продолжается на остальных источниках; каждый пропуск пишется в лог шлюза как ошибка callback с указанием URL и причины. Ошибки поиска (`web_search`) и генерации иллюстраций по-прежнему терминальны и завершают исследование с ошибкой — как и обрыв внутреннего канала между процессами: молча вернуть пустой отчёт вместо сломанного соединения шлюз не будет. Генерация итогового отчёта повторяется до 3 раз при сбое upstream, чтобы уже собранное исследование не выбрасывалось из-за одной неудачной попытки; ошибки внутреннего протокола между процессами повторов не получают и остаются терминальными.
По умолчанию image-route работает как OpenAI-compatible passthrough. Если downstream image API использует другой wire-format, route может переключиться на другой адаптер через `request_format` / `response_format`. Сейчас встроены `openai_images`, `openai_images_multipart` и `nvidia_genai_json` для request-side, а также `openai_images` и `nvidia_artifacts` для response-side. `openai_images_multipart` поддерживается только для `images_edits` и нужен для принудительной конвертации JSON-запроса клиента в downstream multipart. Поля `request_mapping` и `response_mapping` задают маппинг полей и позволяют описывать такие маршруты конфигом, а не кодом.
При генерации и редактировании изображений, если клиент явно указал `size` в формате `WIDTHxHEIGHT`, gateway проверяет фактические размеры каждого возвращённого изображения; каждая сторона может отличаться от запрошенной не больше чем на 10%. При большем отклонении запрос к тому же маршруту повторяется ещё до двух раз (всего до трёх результатов). Если размер выходит за допуск во всех трёх попытках, шлюз пробует следующий настроенный маршрут. Если это был последний маршрут, клиент получает `502`. Изображения по ссылкам скачиваются только в память, данные освобождаются сразу после чтения размеров, файлы на диске не создаются. Если изображение невозможно прочитать, возвращается явная ошибка `502`. Без `size` или при `size: "auto"` проверка не выполняется; размер из настроек маршрута не включает её автоматически. Если клиент запросил `output_format: "gif"`, возвращённый GIF принимается без проверки размера: провайдер режет анимацию из общего листа кадров, и кадр бывает меньше заказанного; изображение другого формата в ответ на такой запрос проверяется как обычно.

Для image mapping'ов дополнительно встроены общие transform'ы `size_width`, `size_height`, `to_data_url`, `to_data_url_list` и `first_image_to_reference`. Последний нужен для downstream API, которые принимают не загруженный файл, а ссылку/идентификатор изображения. Например, preview edit route у NVIDIA `flux.2-klein-4b` принимает только строки вида `data:image/png;example_id,{0-3}` и не поддерживает произвольные upload-файлы через OpenAI `/v1/images/edits`; gateway валидирует это заранее и возвращает явный `400`, не отправляя заведомо неверный downstream-запрос.
Для mapping-based image-route gateway не молча отбрасывает неподдерживаемые client-поля: если поле не разрешено конфигом mapping’а, endpoint возвращает явный `400`. Если клиентское поле нужно принять для совместимости, но downstream его не поддерживает, его можно замапить в пустой target-key `""`; такое поле считается разрешённым, но не попадает в downstream JSON. Так настроен NVIDIA `flux.2-klein-4b` generation для OpenAI-параметра `n`.
Для OpenAI-compatible image routes, где downstream почти совместим с OpenAI Images API, но отвергает отдельные client-поля, можно задать `request_mapping.omit_client_fields`, например `["response_format", "seed"]`. Gateway примет эти поля от клиента, а в downstream JSON их не отправит.

Структура `models_operation_rules.json` состоит из секций `embeddings`, `decisions`, `rerank`, `images_generations`, `images_edits`, `audio_speech`, `audio_transcriptions`, `audio_diarizations`, `audio_speaker_transcriptions`, `pdf_conversions`, `web_search`, `web_read`, `web_research` и `web_deep_research`. Route-based запись (`embeddings`, `decisions`, `rerank`, `images_generations`, `images_edits`, `audio_speech`, `audio_transcriptions`, `audio_diarizations`, `pdf_conversions`) содержит `gateway_model_name` и список `routes`, где для каждого route доступны поля `provider`, `model`, `target_path`, `custom_headers`, `custom_body_params`, `payload_transforms`, `retry_count` и `retry_delay`; для `audio_speech` route также можно указать `voices_target_path`, если список голосов живёт не на `"/voices"`. Для `embeddings`, `decisions`, `rerank`, `images_generations`, `images_edits` и `audio_transcriptions` порядок routes задаёт fallback chain; для `audio_speech` и `pdf_conversions` используется первый route. Для image routes также доступны `request_format`, `response_format`, `request_mapping` и `response_mapping`; для rerank routes — опциональные поля `request_format`, `response_format` и `response_output_format`; для audio transcription routes — поле `request_format`. Секции `web_search` и `web_read` не содержат downstream routes вообще: запись состоит только из `gateway_model_name` (и опционально `query_model` для `web_search`), а реальные поисковые и reader-провайдеры встроены в gateway и выбираются по наличию env-переменных `PROXY_URL` / `TAVILY_API_KEY` / `JINA_API_KEY` / `ZAI_API_KEY`. Старые поля `routes` под `web_search`/`web_read` больше не поддерживаются: если они остались в `models_operation_rules.json`, gateway не стартует и падает с явной ошибкой валидации — нужно удалить блок `routes` из этих секций вручную. Запись `web_research` задаёт сервисную модель, ссылки на gateway search/read (`search_model`, `read_model`), модель ранжирования (`rerank_model`) и chat-модель анализа (`analysis_model`). Запись `web_deep_research` не содержит downstream routes: она задаёт сервисную модель, ссылки на gateway search/read (`search_model`, `read_model`), модели GPT Researcher (`fast_model`, `smart_model`, `strategic_model`, `embedding_model`) и image-настройки (`image_generation_model`, `image_generation_size`). `image_generation_model` всегда ссылается на gateway-модель из `images_generations`. При сохранении operation routes gateway дополнительно проверяет cross-section ссылки: `analysis_model`, `fast_model`, `smart_model`, `strategic_model` должны быть объявлены в fallback rules, `rerank_model` — в `rerank`, `embedding_model` — в `embeddings`, `image_generation_model` — в `images_generations`, а `search_model` / `read_model` — в `web_search` / `web_read`. В web-вкладке rules editor все эти поля реализованы выпадающими списками с автообновлением при изменении соответствующих секций.

Для image-, audio-, PDF- и web-моделей можно опционально задать policy фиксированной стоимости на уровне gateway-модели: `"cost_calculator": {"unit": "operation", "rate_usd": 0.25}`. `rate_usd` задаётся в USD, должен быть конечным неотрицательным числом; явный `0` означает бесплатную операцию, а отсутствие калькулятора выбирает policy `0.1 USD` за операцию. Durable accounting service уже применяет эту policy: валидный upstream `usage.cost`, включая `0`, остаётся источником истины; иначе выбранная ставка начисляется ровно один раз за успешно завершённый клиентский запрос, с учётом выполненных платных попыток, стоимость которых известна Gateway. Ошибки, отмены и незавершённые PDF jobs не тарифицируются; повторный успешный poll одного PDF job идемпотентен. В Rules Editor поле доступно на вкладках Images, Audio и Web; PDF остаётся JSON-only, но его `cost_calculator` сохраняется при изменениях через другие вкладки.
Для каждого `gateway_model_name` внутри одной секции имя должно быть уникальным. Каждый `provider` должен существовать в `providers.json`. Для `rerank` поле `target_path` по умолчанию равно `"/score"`, для `images_edits` — `"/images/edits"`, для `audio_speech` — `"/audio/speech"`, для `audio_transcriptions` — `"/audio/transcriptions"`, а для `pdf_conversions` — `"/api"`, если его не указать явно. `target_path` может быть либо относительным путём, начинающимся с `/`, либо абсолютным `http(s)` URL. Для audio route с `request_format: "nvidia_riva_grpc"` поле `target_path` должно оставаться дефолтным `"/audio/transcriptions"`, потому что реальный downstream идёт через gRPC transport, а не через HTTP path. Одинаковый `gateway_model_name` разрешён одновременно в chat rules и operation routes, потому что это разные конфигурационные секции.

```json
{
  "embeddings": [
    {
      "gateway_model_name": "gateway/embed-small",
      "routes": [
        {
          "provider": "openrouter",
          "model": "text-embedding-3-small",
          "target_path": "/embeddings",
          "retry_count": 2,
          "retry_delay": 1,
          "custom_headers": {
            "X-Embed-Version": "2026-03"
          },
          "custom_body_params": {
            "encoding_format": "float"
          }
        }
      ]
    }
  ],
  "rerank": [
    {
      "gateway_model_name": "gateway/rerank-v1",
      "routes": [
        {
          "provider": "cohere",
          "model": "rerank-v3.5",
          "retry_count": 1,
          "retry_delay": 2,
          "request_format": "query_passages",
          "response_format": "rankings_logit",
          "response_output_format": "jina_results",
          "custom_headers": {
            "X-Rerank-Version": "2026-03"
          },
          "custom_body_params": {
            "return_documents": true
          }
        }
      ]
    }
  ],
  "images_generations": [
    {
      "gateway_model_name": "gateway/image-generation-v1",
      "routes": [
        {
          "provider": "openrouter",
          "model": "openai/gpt-image-1",
          "target_path": "/images/generations",
          "custom_body_params": {
            "size": "1024x1024",
            "quality": "high"
          }
        }
      ]
    }
  ],
  "images_edits": [
    {
      "gateway_model_name": "gateway/image-edit-v1",
      "routes": [
        {
          "provider": "openrouter",
          "model": "openai/gpt-image-1",
          "custom_body_params": {
            "input_fidelity": "high"
          }
        }
      ]
    }
  ],
  "audio_transcriptions": [
    {
      "gateway_model_name": "gateway/audio-transcription-v1",
      "routes": [
        {
          "provider": "openrouter",
          "model": "gpt-4o-mini-transcribe",
          "custom_body_params": {
            "language": "en",
            "response_format": "json"
          }
        },
        {
          "provider": "nvidia",
          "model": "nvidia/whisper-large-v3",
          "request_format": "nvidia_riva_grpc",
          "custom_headers": {
            "function-id": "b702f636-f60c-4a3d-a6f4-f3568c13bd7d"
          },
          "custom_body_params": {
            "language": "ru",
            "enable_automatic_punctuation": true
          }
        }
      ]
    }
  ],
  "web_search": [
    {
      "gateway_model_name": "gateway/web-search",
      "query_model": "llmgateway/light_model"
    }
  ],
  "web_read": [
    {
      "gateway_model_name": "gateway/web-read"
    }
  ],
  "web_research": [
    {
      "gateway_model_name": "gateway/web-research",
      "search_model": "gateway/web-search",
      "read_model": "gateway/web-read",
      "rerank_model": "gateway/rerank",
      "analysis_model": "llmgateway/light_model"
    }
  ],
  "web_deep_research": [
    {
      "gateway_model_name": "gateway/web-deep-research",
      "search_model": "gateway/web-search",
      "read_model": "gateway/web-read",
      "fast_model": "llmgateway/light_model",
      "smart_model": "llmgateway/light_model",
      "strategic_model": "llmgateway/light_model",
      "embedding_model": "llmgateway/embedding",
      "image_generation_model": "gateway/image-generation-v1",
      "image_generation_size": "1024x1024"
    }
  ]
}
```

## Запуск

## Через pip

Проект требует Python 3.14+. Создайте и активируйте локальное виртуальное окружение, затем установите зависимости из актуального `requirements.txt`:
```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp -n examples/config/*.json .
python main.py
```

Для разработки установите закреплённый dev-набор. Он включает `pytest`, `pytest-cov`, Ruff, Playwright, `httpx2` для Starlette TestClient, pytest-плагин `pytest-playwright` с fixture `page`, а также `pip-tools` и `pip-audit` для проверки dependency pipeline:
```bash
pip install -r requirements-dev.txt
python -m playwright install chromium
```

Для `/v1/web/deep-research` дополнительно нужен внешний пакет `gpt-researcher`. Он вынесен из runtime-зависимостей и устанавливается явно:
```bash
pip install -r requirements-research.txt
```

Временно используется пакет `gpt-researcher==0.17.0+llmgateway.1` из каталога `vendor/`. Он собран из официального выпуска 0.17.0. В этой сборке `unstructured` устанавливается только с дополнительным набором `documents`. Gateway читает материалы по ссылкам через свой сервис и этот набор не устанавливает. Для воспроизводимой сборки пакета запустите `python scripts/build_gpt_researcher_wheel.py` в окружении разработки.

> `requirements.txt`, `requirements-dev.txt`, `requirements-research.txt` и `requirements-container.txt` — сгенерированные файлы, не правьте их вручную. `security-constraints.txt` содержит только проверенные точные security pins. Отдельный `compatibility-constraints.txt` содержит проверенные cross-extra ограничения, которые не являются security policy; `requests<2.35` требуется для `arxiv==4.1.0`, а `playwright<1.65` — проверенная граница для CloakBrowser (сам CloakBrowser 0.8.0 требует `playwright<1.66`). Ограничения на `htmldate` и `python-dateutil` позволяют использовать исправленную версию LiteLLM. Точные версии фиксируются в сгенерированных файлах. Оба constraint-файла применяются ко всем четырём locks. Обычные direct dependencies меняйте в `pyproject.toml`, security pins — в `security-constraints.txt`, а согласованные compatibility bounds — в `compatibility-constraints.txt`, затем запускайте единый fail-fast entrypoint:
> ```bash
> ./scripts/compile_requirements.sh
> ```
> Canonical `pip-compile` команды определены только в `scripts/check_dependency_contract.py`: script последовательно генерирует runtime, dev, research и container locks с одинаковыми security/compatibility inputs, затем выполняет статическую проверку. `requirements-container.txt` повторяет production closure research-lock, добавляет SHA-256 для `--require-hashes` и не включает dev tools. Активные installer dependencies (`pip`/`setuptools`) включаются как обычные exact pins; comments-only unsafe omission footer считается ошибкой контракта. Обычная регенерация не использует `--upgrade` и может сохранять существующие lock preferences. Независимый `python scripts/check_dependency_contract.py --verify-bootstrap` копирует только source inputs во временный каталог и заново компилирует все четыре locks без существующих outputs, не изменяя repository locks. Статический checker также проверяет активные direct dependencies и markers для Python 3.14, security/compatibility contract, exact lock pins, совпадение общих версий, container hashes и headers, но намеренно не подменяет resolver. Resolver closure дополнительно закрывают clean bootstrap, установка `requirements-dev.txt` в чистое окружение, `python -m pip check` и `python -m pip_audit -r requirements-dev.txt` без молчаливого исключения advisory. Локальную `.venv` после изменения lock следует пересоздать, а не дополнять пакетами вручную.
>
> Pytest трактует предупреждения об устаревших API как ошибки. Есть два точечных исключения для сторонних библиотек. Первое касается вызова `asyncio.iscoroutinefunction` внутри LangSmith на Python 3.14. Второе касается импорта `langchain-community` в PyMuPDF-обработчике `gpt-researcher==0.17.0+llmgateway.1` и действует до 2027-01-15. Для обоих исключений проверяется полный текст предупреждения и модуль.

### Через Docker
Если вы предпочитаете запуск через Docker, смотрите [это руководство](/docker/README.md) (спасибо [canadaduane](https://github.com/canadaduane)!👍)

Docker image собирается на `python:3.14.10-slim-trixie` и устанавливает hash-locked зависимости из `requirements-container.txt`, поэтому обновления зависимостей попадают в контейнер при пересборке image.

Canonical product version хранится только в `llm_gateway_core/version.py`. Перед любой Compose-командой в новой shell-сессии получите её из source и передайте fail-fast контракту сборки:

```bash
export LLMGATEWAY_EXPECTED_PRODUCT_VERSION="$(python3 scripts/check_product_version.py --print)"
docker compose up -d --build
```

Docker build сравнивает обязательный `LLMGATEWAY_EXPECTED_PRODUCT_VERSION` с canonical source до установки зависимостей и прерывается при отсутствии или несовпадении. Проверенное значение используется только для OCI version label и не становится runtime-настройкой. Product version в OpenAPI, startup log, UI и health header `X-LLMGateway-Build-Version` всегда берётся из Python source; прежний `LLMGATEWAY_BUILD_VERSION` больше не читается. Независимые build args `LLMGATEWAY_BUILD_SHA`, `LLMGATEWAY_BUILD_DATE` и `LLMGATEWAY_BUILD_REF` по-прежнему задают revision/date/ref labels и health headers. Docker healthcheck делает одну попытку `HEAD /health`; расписание повторных проверок задаёт сам Docker.

При использовании `docker-compose.yml` один writable-каталог `./config` монтируется как `/app/config`; отдельные file bind mounts больше не используются, потому что они не поддерживают атомарную замену файла через same-directory `rename`. Перед первым запуском подготовьте каталог и перенесите существующие root-конфиги без перезаписи (если их ещё нет — сначала скопируйте шаблоны из `examples/config/`):

```bash
cp -n examples/config/*.json .
sudo python3 scripts/init_docker_config.py --source-dir . --target-dir ./config
```

Все шесть путей конфигурации направлены в этот каталог, поэтому веб-редактор сохраняет Providers, Fallback, Operations, Fusion, Router и Model Rules атомарно. До запуска обязательны `providers.json` и `models_fallback_rules.json`: entrypoint больше не синтезирует fallback-модель. Если отсутствуют Operations или Model Rules, он атомарно создаёт `{}`; для Fusion и Router — `[]`. Docker image задаёт `APP_DIR=/app`; при ручном переопределении допускается только непустой абсолютный путь, а относительные имена config-файлов разрешаются от него. Обязательные файлы, application/config paths и поддержка writable/search/rename проверяются до startup side effects. Неоднозначная post-publish ошибка завершается fail-closed с marker `publication=uncertain`. Финальная команда получает PID 1 через безопасный `exec`-переход; системная ошибка запуска возвращает только фиксированную причину и не выводит аргументы команды.

Compose хранит generated images в своём `gateway_outputs` volume. Обычный `docker compose down` сохраняет его, а `docker compose down -v` удаляет безвозвратно. Named volume не является backup: проверяемые команды migration, backup и restore с manifest `count`/SHA-256/`mtime_ns` приведены в [Docker deployment guide](docker/docker-deployment.md). Gateway должен быть остановлен на время migration/restore; legacy source удаляйте вручную только после совпадения manifest.

### Через systemd service
Если нужен локальный systemd-сервис вне Docker, сначала подготовьте отдельный deploy checkout и `.venv` с зависимостями из `requirements.txt`:
```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Перед `sudo` убедитесь, что canonical checkout, `.venv`, `main.py` и deployment helpers принадлежат root и недоступны на запись service identity; обычный group-writable development checkout намеренно не проходит trust preflight. В корне checkout должны лежать обязательные `providers.json` и `models_fallback_rules.json` (скопируйте их из `examples/config/` и отредактируйте). Затем используйте deployment-скрипт:
```bash
sudo sh docker/setup-gateway-service.sh
```

Эта команда изменяет host: при необходимости создаёт фиксированный system account `llmgateway:llmgateway` с UID/GID `10001:10001`, подготавливает FHS-каталоги, мигрирует данные, устанавливает unit и запускает service. Production installer не принимает overrides путей, имени service или identity; `--test-mode` предназначен только для hermetic tests. Подробный read-only inventory перед установкой приведён в [Docker deployment guide](docker/docker-deployment.md#host-systemd-alternative).

Секреты и пользовательские переменные хранятся в `/etc/llm-gateway/gateway.env`, а сгенерированные пути — в `/etc/llm-gateway/runtime.env`; оба файла принадлежат `root:llmgateway` и имеют mode `0640`. `runtime.env` направляет configs/DB/outputs в `/var/lib/llm-gateway`, logs — в `/var/log/llm-gateway`, CloakBrowser cache — в `/var/cache/llm-gateway` и фиксирует один worker. До любой мутации installer выполняет secret-safe inventory. Duplicate/reserved env keys, неизвестные state-файлы, небезопасные targets и отсутствие source/target environment либо обязательных Providers/Fallback завершают установку без молчаливого переноса; существующие безопасные targets остаются authoritative, а source никогда не удаляется.

Лимит остановки текущего host-сервиса задан в `/etc/systemd/system/llm-gateway.service.d/timeout.conf`: `[Service]` → `TimeoutStopSec=20s`. После изменения unit/drop-in выполните `sudo systemctl daemon-reload`; проверка: `systemctl show llm-gateway.service -p TimeoutStopUSec`. Это ограничивает ожидание остановки, а не время запуска.

При запуске учёт восстанавливает все незавершённые списания независимо от возраста и проверяет последние 24 часа до приёма платных запросов. Граница суток фиксируется один раз при запуске. Расхождение в этой стартовой проверке переводит учёт в `FAILED`. События с постоянной ошибкой проекции исключаются из сверки только по своим идентификаторам. Более старая история проверяется раз в сутки в цикле автоочистки (первый раз — через несколько секунд после старта) в окне `ACCOUNTING_AUDIT_WINDOW_DAYS` дней (по умолчанию `30`, должно выполняться `ACCOUNTING_AUDIT_WINDOW_DAYS + 2 ≤ ACCOUNTING_RETENTION_DAYS`) порциями до 256 операций: обе базы читаются по одному набору идентификаторов под короткой блокировкой, которая освобождается между порциями. Новые списания продолжают обрабатываться во время проверки. Расхождение в суточной проверке не останавливает приём запросов: оно пишется в лог как ошибка, а `/health` показывает `checks.accounting` как `degraded`; очистка учёта в этой итерации пропускается. Копия базы для проверки не создаётся. Миграция source-схемы v3 добавляет индексы `accounting_outbox(created_at, event_id)` и `tokens_usage(timestamp, accounting_event_id)` для быстрой выборки последних суток. Построение индексов выполняется один раз при первом запуске обновлённой версии. Миграция v4 добавляет индекс `ix_accounting_event_links_child` для быстрой очистки учёта. Автоматического отката у неё нет: **перед рестартом на новую версию сделайте бэкап `db/`** (например, `sqlite3 db/tokens_usage.db ".backup tokens_usage.backup.db"`). Для возврата на предыдущую версию при остановленном сервисе выполните в `db/tokens_usage.db`: `DROP INDEX ix_accounting_event_links_child; DELETE FROM gateway_schema_migrations WHERE component='accounting_source' AND version=4;`.

Unit проходит `systemd-analyze verify`, получает hardening и два обязательных `EnvironmentFile` в порядке `gateway.env` → `runtime.env`. Bounded `ExecStartPost` повторяет локальный `HEAD /health` до 60 секунд (`TimeoutStartSec=75`) и не обращается к LLM providers. При замене unit/runtime installer сохраняет mode-`0600` backups и публикует файлы атомарно; ошибка откатывает их и оставляет service остановленным. Полностью converged повторный запуск при уже active/enabled service не изменяет файлы и не вызывает mutating `systemctl`.

Для повседневного перезапуска уже установленного сервиса установщик не нужен — он предназначен для установки и миграции. Есть отдельный скрипт, который перезапускает unit и сразу открывает его журнал:
```bash
sh docker/restart-gateway-service.sh
```

Он выполняет `sudo systemctl restart llm-gateway.service`, а затем `sudo journalctl -u llm-gateway.service -f` (выход — Ctrl+C). Если рестарт не удался, скрипт завершается с ошибкой и журнал не открывает, чтобы неудача не выглядела как успешный запуск.

Если gateway стоит за reverse-proxy, задайте `TRUSTED_PROXIES` списком IP/CIDR непосредственных прокси. Заголовок `X-Forwarded-For` используется для auth/rejection/IP-block логики только от доверенного peer; заголовки от прямых клиентов игнорируются.

## Проверки при разработке

Запускайте локальные проверки из корня проекта внутри `.venv`:

```bash
source .venv/bin/activate
pytest -q
python -m pytest -q
python -m ruff check .
```

И `pytest -q`, и `python -m pytest -q` работают из корня проекта без ручной настройки `PYTHONPATH`.


## Использование с Cline
После настройки gateway можно использовать с любым локальным инструментом, который умеет работать с OpenAI-совместимыми API-сервисами, например с **Cline** и **RooCode**. Для этого достаточно настроить его как OpenAI-совместимого провайдера. Ниже показан пример использования gateway с Cline, настроенным на модель `'llmgateway/free-stack'`, которая использует только бесплатные модели, как это задано в примере выше.

![Пример Cline](./images/cline-example.png)

## Decisions — модели решений

Поле **Target Path** во вкладке Decisions можно редактировать: укажите путь относительно адреса провайдера или полный URL. Для Jev в OpenCode Zen используется `https://opencode.ai/inference/systemone/v1/systemone`.

В существующих цепочках Embeddings, Rerank, генерации и редактирования изображений, распознавания аудио и разделения по говорящим любая HTTP-ошибка провайдера (включая `400`, `401`, `403`, `404`) запускает следующий настроенный маршрут. Ошибки проверки входящего запроса и локальные ограничения шлюза не считаются ответом провайдера. После начала выдачи ответа или записи расходов переход не выполняется.

`POST /v1/decisions` принимает `model` (имя gateway-модели), `state` (текст, объект или массив JSON) и непустой словарь `questions`. Вопросы поддерживают `noul` (вероятность «да»), `choice` (выбор из объекта `criteria`) и `score` (оценка по массиву `criteria`). Поле `instructions` обязательно. Поля `answers` и поля расхода провайдера сохраняются, итог в USD возвращается в `usage.cost`; потоковая выдача не поддерживается.

В редакторе маршрутов есть вкладка **Decisions**. Секция `decisions` в `models_operation_rules.json` использует `gateway_model_name` и `routes`, как Embeddings; путь по умолчанию — `/decisions`. Маршруты выполняются по порядку: `opencode-zen / jev-1.13-free` → `routerai / ~typesafe/jev-latest` → `aitunnel / pplx-decider-v1.1-27b`. После любой HTTP-ошибки провайдера или ошибки учёта ответа шлюз пробует следующий маршрут до начала записи расходов. Неверный входящий запрос отклоняется до обращения к провайдерам; учёт успешного результата включает отклонённые платные попытки с известной стоимостью. Имена конкретных моделей, ограничения вопросов и поддержка изображений зависят от провайдера. Например, AITUNNEL принимает `jev-1.13`; изображения в `state` поддерживает `gpt-6-luna-decisions`, а `span-01` принимает только `noul`.

Настроена gateway-модель `llmgateway/decision`: сначала OpenCode Zen `jev-1.13-free` по полному адресу выше, затем RouterAI `~typesafe/jev-latest` (`https://routerai.ru/api/v1/decisions`), затем AITUNNEL `pplx-decider-v1.1-27b` с путём `/decisions`. Для `jev-1.13-free` и `~typesafe/jev-latest` задана та же цена, что у AITUNNEL `jev-1.13`. В `providers.json` указаны цены из [каталога OpenRouter](https://openrouter.ai/api/v1/models?output_modalities=decisions) для точной модели `typesafe/jev-1.13`: $0.042 за миллион входных токенов и $0 за выходные. Это цена OpenRouter для учёта в USD, а не пересчёт рублёвого тарифа AITUNNEL. Валидный `usage.cost` в USD имеет приоритет; иначе стоимость считается по настроенным ценам и фактическим токенам. `usage.cost_rub` остаётся в ответе, но не подменяет USD. Без USD-стоимости и цены модели запрос завершится ошибкой учёта расходов.

```json
{
  "model": "llmgateway/jev-1.13",
  "state": "Клиент просит вернуть деньги за подписку",
  "questions": {
    "refund": {"type": "noul", "instructions": "Does the customer request a refund?"},
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this ticket?",
      "criteria": {"billing": "Payments and refunds", "tech": "Technical support"}
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this ticket?",
      "criteria": ["Can wait", "Today", "Immediately"]
    }
  }
}
```

Отправьте этот JSON обычным HTTP-клиентом на `/v1/decisions`, с заголовками `Authorization: Bearer <ключ шлюза>` и `Content-Type: application/json`. В отличие от чата здесь нет `messages` и текстовой генерации. Имена вопросов возвращаются ключами в `answers`:

```json
{
  "answers": {
    "refund": {"type": "noul", "noul": 0.97},
    "team": {"type": "choice", "choice": "billing", "confidence": 0.9,
             "probabilities": {"billing": 0.95, "tech": 0.05}},
    "urgency": {"type": "score", "score": 1.2, "confidence": 0.8,
                "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
                "legend": {"0": "Can wait", "1": "Today", "2": "Immediately"}}
  },
  "usage": {"input_tokens": 1000, "output_tokens": 0, "cost_rub": 0.0084}
}
```

Это пример структуры ответа, не результат реального запроса. `noul` — вероятность «да» от 0 до 1; `choice` — выбранный ключ и вероятности вариантов; `score` — взвешенная позиция на шкале, где первый уровень имеет индекс 0. Порог принятия решения выбирает ваш код. `criteria` для `noul` необязателен; если задан, нужны оба ключа `true` и `false`. Для `choice` нужен непустой объект вариантов, для `score` — непустой массив уровней от низшего к высшему.

Контракт: [Decisions API AITUNNEL](https://aitunnel.ru/docs/decisions).

## Генерация видео

### Mischief 1

Модель `llmgateway/mischief-1` работает через [RouterAI](https://routerai.ru/models/tbc/mischief-1) с существующим ключом `APIKEY_ROUTERAI`. Укажите непустой промпт, длительность `3` или `5` секунд и ровно одно изображение с `frame_type: "first_frame"`. Изображение можно передать ссылкой или в виде data URI. Шлюз подставляет `480p` и `16:9`, если эти поля не заданы.

В локальном `models_operation_rules.json` модель задаётся в секции `videos_generations` одним маршрутом `{"provider":"routerai","model":"tbc/mischief-1","target_path":"/videos","request_format":"routerai_videos"}`.

Тело запроса `POST /v1/videos`:

```json
{
  "model": "llmgateway/mischief-1",
  "prompt": "Птица взлетает над морем",
  "duration": 3,
  "frame_images": [
    {"type": "image_url", "image_url": {"url": "https://example.com/first.jpg"}, "frame_type": "first_frame"}
  ]
}
```

Проверяйте статус по `polling_url` и скачивайте готовое видео по `content_url` с тем же ключом шлюза.

### Wan 3.0

Модель `llmgateway/wan3.0` создаёт видео через BetterToken (`wan3.0-video`), затем RouterAI (`alibaba/wan-3.0`) при явном отказе первого провайдера создать задачу. В локальном `.env` заполните `APIKEY_BETTERTOKEN=`; RouterAI использует существующий `APIKEY_ROUTERAI`.

Модель `llmgateway/minimax-h3` создаёт видео через BetterToken (`MiniMax-H3`) с тем же ключом `APIKEY_BETTERTOKEN` и тем же форматом запроса, что и `llmgateway/wan3.0`. Запасного провайдера у неё нет. Допустимые длительность, разрешение и соотношение сторон определяет BetterToken; при недопустимых значениях провайдер вернёт ошибку.

Модель `llmgateway/happywan` создаёт видео через BetterToken (`happywan`) с тем же ключом `APIKEY_BETTERTOKEN`. Запасного провайдера у неё нет. `duration` — целое от 4 до 45 секунд (у остальных видеомоделей максимум 30), `aspect_ratio` дополнительно принимает `adaptive` (только у happywan). Звук всегда включён, поэтому `generate_audio: false`, `seed` и `provider_options` шлюз отклоняет сразу с ошибкой 422. `frame_images` и `input_references` нельзя смешивать; роли: `first_frame`, `last_frame`, `reference_image` (до 10), `reference_audio` (до 5, 2–45 с), `reference_video`. Генерация идёт минуты (на пике до ~26 минут), поэтому клиентский таймаут опроса должен быть большим.

Запросы используют формат [RouterAI](https://routerai.ru/models/alibaba/wan-3.0); гейтвей преобразует их для [BetterToken](https://docs.bettertoken.ai/en/api-reference/videos).

Для WAN можно передать `"provider_options":{"alibaba":{"prompt_extend":false}}`, чтобы провайдер не дописывал промпт автоматически. Поле необязательное; без него сохраняется поведение провайдера. Значение должно быть JSON boolean, не строка.

```bash
curl "$GATEWAY_URL/v1/videos" \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: my-video-request-1' \
  -d '{
    "model": "llmgateway/wan3.0",
    "prompt": "Птица летит над морем, плавное движение камеры",
    "duration": 5,
    "resolution": "720p",
    "aspect_ratio": "16:9",
    "generate_audio": true,
    "input_references": [
      {"type": "image_url", "image_url": {"url": "https://example.com/reference.jpg"}}
    ]
  }'
```

Ответ содержит `id`, `status`, `polling_url` и `content_url`. Адреса относительные, ведут через гейтвей и требуют тот же ключ доступа:

- `GET /v1/videos/{id}` — статус; `completed` означает завершение. BetterToken также сообщает готовность скачивания через `delivery_status: ready`.
- `GET /v1/videos/{id}/content` — скачивание MP4; поддерживается заголовок `Range`.

Вместо `input_references` можно передать `frame_images`: `[{"type":"image_url","image_url":{"url":"https://example.com/first.jpg"},"frame_type":"first_frame"}]`. Ссылки и data URI передаются провайдеру. `input_references` поддерживает объекты `image_url`, `video_url`, `audio_url`; конкретные ограничения определяет провайдер. BetterToken не поддерживает смешивание опорных кадров и свободных референсов: его явный отказ позволит перейти к RouterAI без удаления референсов.

Порядок маршрутов задаётся в `models_operation_rules.json`, секция `videos_generations`, и редактируется в web-интерфейсе «Изображения и видео». `request_format` выбирает `bettertoken_videos` или `routerai_videos` (по умолчанию RouterAI).

Фаллбэк разрешён только при HTTP `400/401/402/403/404/413/415/422` без ID принятой задачи. При таймауте, `409/429/5xx`, некорректном ответе или отсутствии ID повторная генерация автоматически не запускается: исход создания может быть неизвестен. Для BetterToken заголовок `Idempotency-Key` передаётся провайдеру; сохраните и повторно используйте его с тем же телом при неопределённом исходе. После получения ID ошибка генерации или опроса не запускает фаллбэк.

При отказе создать видеозадачу HTTP-статус, код и описание ошибки BetterToken или RouterAI сохраняются в истории попыток (`error_message`, до 500 символов).

Выбранный провайдер, его ID и адрес API сохраняются в `llmgateway_video_jobs.db` внутри каталога баз (`GATEWAY_DB_DIR`). Опрос после перезапуска продолжает обращаться к этому провайдеру, даже если порядок маршрутов изменился. Ключи провайдера берутся из текущей конфигурации.

Для маршрутов с расчётом в USD стоимость учитывается один раз после завершения задачи. Валидный `usage.cost` имеет приоритет, затем используется `billing.net_amount` в валюте провайдера. Если на статусе `completed` счёт провайдера ещё не закрыт (`billing.status` не `settled`, у BetterToken в этот момент `net_amount` равен 0), записывается предварительная сумма `billing.reserved_amount`: клиент после `completed` обычно перестаёт опрашивать задачу. Если провайдер потом сделает возврат, запись в истории его не учтёт. Если итоговой суммы в USD пока нет, шлюз ждёт её при следующем опросе. Повторный опрос и скачивание не создают повторного списания. Длительность записи в истории — время от создания задачи до опроса, на котором шлюз увидел статус `completed`.

Валюту расчёта провайдера задают поля `usage_cost_currency` и `usage_cost_units_per_usd` в `providers.json`. BetterToken выставляет счёт за видео в рублях (`billing.currency: RUB`), поэтому у него указано `"usage_cost_currency": "RUB"` и курс `"usage_cost_units_per_usd": 80.0`. Если провайдер прислал стоимость в другой валюте, чем указано в его настройках, шлюз не записывает стоимость и пишет в лог предупреждение `Video provider ... billed task ... in RUB, but its usage_cost_currency is USD`.

Пока видеозадача не завершена, она видна на странице **Сейчас на сервере** (`/v1/ui/live`) и вверху истории **Activity** как запрос в процессе (операция `video_generation`); длительность считается от создания задачи. Состояние обновляется при каждом опросе статуса клиентом: на статусе `completed`, `failed`, `cancelled` или `expired` задача пропадает из списка. Если клиент перестал опрашивать задачу, она исчезает через 10 минут после последнего опроса. Список хранится в памяти процесса, поэтому после перезапуска задача снова появится при следующем опросе.

Для видео RouterAI исходная сумма возвращается в `"billing": {"currency": "RUB", "net_amount": 2.67, "status": "settled"}`, а пересчитанная сумма в USD приходит в `usage.cost` и учитывается в лимите ключа. Правило действует и для Wan 3.0 при переключении на RouterAI.
