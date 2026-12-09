import os
import math
from pydantic_settings import BaseSettings, SettingsConfigDict

from .environment import load_application_environment


load_application_environment()

IMAGE_UPLOAD_MAX_PARTS = 17
IMAGE_DATA_URL_OVERHEAD_BYTES = 64


def _max_image_materialization_peak_bytes(
    *,
    max_file_bytes: int,
    max_total_bytes: int,
) -> int:
    raw_total = min(max_total_bytes, IMAGE_UPLOAD_MAX_PARTS * max_file_bytes)
    part_count = min(IMAGE_UPLOAD_MAX_PARTS, raw_total)
    largest_part = min(max_file_bytes, raw_total - (part_count - 1))
    encoded_total = (
        4 * ((raw_total + (2 * part_count)) // 3)
        + (IMAGE_DATA_URL_OVERHEAD_BYTES * part_count)
    )
    largest_encoded = (
        4 * ((largest_part + 2) // 3)
        + IMAGE_DATA_URL_OVERHEAD_BYTES
    )
    return encoded_total + largest_part + largest_encoded


def _get_positive_int_env(var_name: str, default: int) -> int:
    raw_value = os.getenv(var_name)
    if raw_value is None:
        return default

    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        raise ValueError(
            f"key={var_name} reason=positive_integer_required"
        ) from None

    if value <= 0:
        raise ValueError(
            f"key={var_name} reason=positive_integer_required"
        ) from None

    return value


def _get_positive_float_env(var_name: str, default: float) -> float:
    raw_value = os.getenv(var_name)
    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(
            f"key={var_name} reason=positive_finite_number_required"
        ) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"key={var_name} reason=positive_finite_number_required"
        ) from None
    return value


def _get_non_negative_float_env(var_name: str, default: float) -> float:
    raw_value = os.getenv(var_name)
    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(
            f"key={var_name} reason=non_negative_finite_number_required"
        ) from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"key={var_name} reason=non_negative_finite_number_required"
        ) from None
    return 0.0 if value == 0.0 else value


def _get_non_empty_str_env(var_name: str, default: str) -> str:
    raw_value = os.getenv(var_name)
    if raw_value is None:
        return default

    value = raw_value.strip()
    return value or default


def _get_bool_env(var_name: str, default: bool = False) -> bool:
    raw_value = os.getenv(var_name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}

class Settings(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # It's generally better practice to load .env once at the start
    # and access variables directly via os.getenv within the class definition
    # or use Pydantic's built-in .env file handling.
    # Sticking closer to original for now, but consider refactoring this.

    fallback_provider: str = _get_non_empty_str_env("FALLBACK_PROVIDER", "openrouter")
    gateway_api_key: str | None = os.getenv("GATEWAY_API_KEY")
    log_file_limit: int = _get_positive_int_env("LOG_FILE_LIMIT", 15) # Provide default directly
    gateway_port: int = _get_positive_int_env("GATEWAY_PORT", 9000)
    provider_injection_enabled: bool = os.getenv("PROVIDER_INJECTION_ENABLED", "true").lower() == "true"
    log_chat_messages: bool = os.getenv("LOG_CHAT_ENABLED", "false").lower() == "true"
    log_fallback_full_messages: bool = os.getenv("LOG_FALLBACK_FULL_MESSAGES", "false").lower() == "true"
    routing_diagnostic_headers: bool = _get_bool_env("ROUTING_DIAGNOSTIC_HEADERS", False)
    max_request_body_bytes: int = _get_positive_int_env("MAX_REQUEST_BODY_BYTES", 100 * 1024 * 1024)
    write_batcher_queue_maxsize: int = _get_positive_int_env(
        "WRITE_BATCHER_QUEUE_MAXSIZE",
        4096,
    )
    deep_research_max_children: int = _get_positive_int_env(
        "DEEP_RESEARCH_MAX_CHILDREN",
        1024,
    )
    stream_observation_buffer_max_bytes: int = _get_positive_int_env(
        "STREAM_OBSERVATION_BUFFER_MAX_BYTES",
        32 * 1024 * 1024,
    )
    stream_chunk_queue_maxsize: int = _get_positive_int_env(
        "STREAM_CHUNK_QUEUE_MAXSIZE",
        32,
    )
    stream_event_max_bytes: int = _get_positive_int_env(
        "STREAM_EVENT_MAX_BYTES",
        1024 * 1024,
    )
    json_response_max_bytes: int = _get_positive_int_env(
        "JSON_RESPONSE_MAX_BYTES",
        8 * 1024 * 1024,
    )
    json_response_inflight_max_bytes: int = _get_positive_int_env(
        "JSON_RESPONSE_INFLIGHT_MAX_BYTES",
        32 * 1024 * 1024,
    )
    audio_upload_max_bytes: int = _get_positive_int_env(
        "AUDIO_UPLOAD_MAX_BYTES",
        32 * 1024 * 1024,
    )
    image_upload_max_file_bytes: int = _get_positive_int_env(
        "IMAGE_UPLOAD_MAX_FILE_BYTES",
        16 * 1024 * 1024,
    )
    image_upload_max_total_bytes: int = _get_positive_int_env(
        "IMAGE_UPLOAD_MAX_TOTAL_BYTES",
        64 * 1024 * 1024,
    )
    pdf_upload_max_bytes: int = _get_positive_int_env(
        "PDF_UPLOAD_MAX_BYTES",
        80 * 1024 * 1024,
    )
    upload_inflight_max_bytes: int = _get_positive_int_env(
        "UPLOAD_INFLIGHT_MAX_BYTES",
        256 * 1024 * 1024,
    )
    upload_admission_timeout_seconds: float = _get_positive_float_env(
        "UPLOAD_ADMISSION_TIMEOUT_SECONDS",
        5.0,
    )
    deep_research_process_capacity: int = _get_positive_int_env(
        "DEEP_RESEARCH_PROCESS_CAPACITY",
        1,
    )
    deep_research_admission_timeout_seconds: float = _get_positive_float_env(
        "DEEP_RESEARCH_ADMISSION_TIMEOUT_SECONDS",
        5.0,
    )
    deep_research_job_timeout_seconds: float = _get_positive_float_env(
        "DEEP_RESEARCH_JOB_TIMEOUT_SECONDS",
        1800.0,
    )
    usd_budget_reservation_estimate: float = _get_non_negative_float_env(
        "USD_BUDGET_RESERVATION_ESTIMATE",
        5.0,
    )
    usd_budget_admission_floor: float = _get_non_negative_float_env(
        "USD_BUDGET_ADMISSION_FLOOR",
        0.01,
    )
    audio_decoded_max_bytes: int = _get_positive_int_env(
        "AUDIO_DECODED_MAX_BYTES",
        96 * 1024 * 1024,
    )

    def model_post_init(self, __context: object) -> None:
        if self.stream_event_max_bytes > self.stream_observation_buffer_max_bytes:
            raise ValueError(
                "STREAM_EVENT_MAX_BYTES must not exceed "
                "STREAM_OBSERVATION_BUFFER_MAX_BYTES"
            )
        if self.json_response_max_bytes > self.json_response_inflight_max_bytes:
            raise ValueError(
                "JSON_RESPONSE_MAX_BYTES must not exceed "
                "JSON_RESPONSE_INFLIGHT_MAX_BYTES"
            )
        upload_limits = {
            "AUDIO_UPLOAD_MAX_BYTES": self.audio_upload_max_bytes,
            "IMAGE_UPLOAD_MAX_TOTAL_BYTES": self.image_upload_max_total_bytes,
            "PDF_UPLOAD_MAX_BYTES": self.pdf_upload_max_bytes,
        }
        for name, value in upload_limits.items():
            if value > self.max_request_body_bytes:
                raise ValueError(f"{name} must not exceed MAX_REQUEST_BODY_BYTES")
        if self.image_upload_max_file_bytes > self.image_upload_max_total_bytes:
            raise ValueError(
                "IMAGE_UPLOAD_MAX_FILE_BYTES must not exceed "
                "IMAGE_UPLOAD_MAX_TOTAL_BYTES"
            )
        image_materialization_peak = _max_image_materialization_peak_bytes(
            max_file_bytes=self.image_upload_max_file_bytes,
            max_total_bytes=self.image_upload_max_total_bytes,
        )
        minimum_upload_capacity = max(
            self.image_upload_max_total_bytes,
            image_materialization_peak,
            self.pdf_upload_max_bytes,
            self.audio_upload_max_bytes + (2 * self.audio_decoded_max_bytes),
        )
        if self.upload_inflight_max_bytes < minimum_upload_capacity:
            raise ValueError(
                "UPLOAD_INFLIGHT_MAX_BYTES must cover the largest configured "
                "upload working set"
            )
        if self.accounting_audit_window_days + 2 > self.accounting_retention_days:
            raise ValueError(
                "ACCOUNTING_AUDIT_WINDOW_DAYS + 2 must not exceed "
                "ACCOUNTING_RETENTION_DAYS"
            )

    # Brute-force protection: block a client IP after repeated failed
    # authentications (key guessing). Counts consecutive auth_invalid rejections
    # per IP; a successful auth resets the counter.
    ip_block_enabled: bool = _get_bool_env("IP_BLOCK_ENABLED", True)
    ip_block_max_failures: int = _get_positive_int_env("IP_BLOCK_MAX_FAILURES", 5)
    ip_block_duration_minutes: int = _get_positive_int_env("IP_BLOCK_DURATION_MINUTES", 20)
    trusted_proxies: str = os.getenv("TRUSTED_PROXIES", "")
    session_cookie_secure: bool = _get_bool_env("SESSION_COOKIE_SECURE", True)

    # Accounting retention: projected outbox events, their components, rollup
    # links and applied receipts older than this are deleted daily. The daily
    # history audit covers the last ACCOUNTING_AUDIT_WINDOW_DAYS and must stay
    # newer than the retention horizon.
    accounting_retention_days: int = _get_positive_int_env("ACCOUNTING_RETENTION_DAYS", 180)
    accounting_audit_window_days: int = _get_positive_int_env("ACCOUNTING_AUDIT_WINDOW_DAYS", 30)

    # Add CORS settings
    cors_allow_origins_str: str | None = os.getenv("CORS_ALLOW_ORIGINS") # Load as string

    @property
    def cors_allow_origins(self) -> list[str] | None:
        """Parses the comma-separated CORS origins string into a list."""
        if self.cors_allow_origins_str:
            return [origin.strip() for origin in self.cors_allow_origins_str.split(",") if origin.strip()]
        return None # Return None if env var is not set or empty

    # Add debug mode setting
    debug_mode: bool = os.getenv("DEBUG_MODE", "false").lower() == "true"
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
    gateway_host: str = os.getenv("GATEWAY_HOST", "0.0.0.0")

    # Startup verification of configured models against each provider's
    # /models endpoint. "off" skips the check; "warn" logs warnings for
    # missing models; "strict" aborts startup if any configured model is
    # missing (or a provider fails to answer).
    verify_models_on_startup: str = _get_non_empty_str_env(
        "VERIFY_MODELS_ON_STARTUP", "warn"
    ).lower()

    # Keys for built-in web_search/web_read adapters (Proxy → Tavily → Jina → Z.AI).
    # Tavily/Jina/Z.AI accept one key or comma-separated keys; order is fixed.
    proxy_url: str | None = os.getenv("PROXY_URL") or None
    tavily_api_key: str | None = os.getenv("TAVILY_API_KEY") or None
    jina_api_key: str | None = os.getenv("JINA_API_KEY") or None
    zai_api_key: str | None = os.getenv("ZAI_API_KEY") or None
    # Firecrawl Scrape is the last web_read adapter; without a key it is called keyless.
    firecrawl_api_key: str | None = os.getenv("FIRECRAWL_API_KEY") or None
    web_read_cloakbrowser_enabled: bool = _get_bool_env("WEB_READ_CLOAKBROWSER_ENABLED", False)
    web_read_cloakbrowser_no_sandbox: bool = _get_bool_env("WEB_READ_CLOAKBROWSER_NO_SANDBOX", False)
    # Keyless social readers (FxTwitter for X posts, Arctic Shift for Reddit threads)
    # in the web_read chain; any failure falls through to the existing paid adapters.
    web_read_social_enabled: bool = _get_bool_env("WEB_READ_SOCIAL_ENABLED", True)

    # Free-first web search: keyless engines run in parallel before the paid adapter
    # chain; paid adapters stay as the fallback. Comma lists are parsed at use site.
    web_free_search_enabled: bool = _get_bool_env("WEB_FREE_SEARCH_ENABLED", True)
    web_free_search_engines: str = os.getenv(
        "WEB_FREE_SEARCH_ENGINES", "bing,tavily_keyless,anysearch,youcom,firecrawl,keenable,ddg_html,hn"
    )
    web_free_search_budget_seconds: float = _get_positive_float_env("WEB_FREE_SEARCH_BUDGET_SECONDS", 12.0)
    searxng_instances: str = os.getenv(
        "SEARXNG_INSTANCES",
        "https://opnxng.com,https://priv.au,https://searx.be,"
        "https://searx.tiekoetter.com,https://search.inetol.net,https://paulgo.io",
    )
    searxng_bearer_token: str | None = os.getenv("SEARXNG_BEARER_TOKEN") or None
    # Global web-search result cache; TTL 0 disables it. Billing is never cached.
    web_search_cache_ttl_seconds: float = _get_non_negative_float_env("WEB_SEARCH_CACHE_TTL_SECONDS", 120.0)
    web_search_cache_max_entries: int = _get_positive_int_env("WEB_SEARCH_CACHE_MAX_ENTRIES", 256)
    # Kill switch for the FREE tavily_keyless engine in the free pool (x-tavily-access-mode
    # header, no api_key). Works even when TAVILY_API_KEY is set: the keyed mode stays
    # a separate PAID adapter in the fallback chain. On by default (egress is not blocked).
    web_search_tavily_keyless: bool = _get_bool_env("WEB_SEARCH_TAVILY_KEYLESS", True)

    # Optional proxy for YouTube transcript downloads. YouTube blocks the caption
    # endpoint for datacenter IPs, so transcripts are fetched through this proxy when
    # it is set; when unset they are fetched directly. With the proxy set, calls
    # alternate between it and the gateway's own address to spread the per-IP quota,
    # and the pause below spaces out the shared queue that serialises them.
    youtube_proxy_url: str | None = os.getenv("YOUTUBE_PROXY_URL") or None
    youtube_fetch_interval_seconds: float = _get_positive_float_env(
        "YOUTUBE_FETCH_INTERVAL_SECONDS", 5.0
    )

    # Free-tier LLM catalog (freellmapi.co): minimum monthly token budget floor
    # a model must clear to be shown on the /ui/free-models page, and a kill
    # switch for the periodic fetch (test environments disable the real HTTP call).
    free_llm_catalog_min_monthly_tokens: int = _get_positive_int_env(
        "FREE_LLM_CATALOG_MIN_MONTHLY_TOKENS", 30_000_000
    )
    free_llm_catalog_enabled: bool = _get_bool_env("FREE_LLM_CATALOG_ENABLED", True)

    # Kill switch for the periodic capability-autofill loop that fetches
    # provider /models catalogs to fill unset supports_vision/supports_tools/
    # context_window fields in fallback rules (test environments disable the
    # real HTTP call). Editor-save triggered autofill is not affected.
    capability_autofill_enabled: bool = _get_bool_env("CAPABILITY_AUTOFILL_ENABLED", True)

    # Example of Pydantic's .env handling (alternative approach)
    # class Config:
    #     env_file = '.env' # Relative to where the script is run
    #     env_file_encoding = 'utf-8'

# Create a single instance for the application to import
settings = Settings()
