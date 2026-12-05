from __future__ import annotations

import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_PATH = PROJECT_ROOT / "examples" / "config" / "providers.json"


def _is_env_reference(value: str) -> bool:
    return value.startswith("${") and value.endswith("}")


def _literal_provider_api_key_offenders(providers: list[object]) -> list[str]:
    offenders: list[str] = []
    for item in providers:
        if not isinstance(item, dict):
            continue
        for provider_name, details in item.items():
            if not isinstance(details, dict):
                continue
            api_key = details.get("apikey")
            # Zen's public channel uses this documented, non-secret literal.
            is_zen_public_key = (
                provider_name == "opencode-zen"
                and details.get("baseUrl") == "https://opencode.ai/inference/v1"
                and api_key == "public"
            )
            if isinstance(api_key, str) and api_key and not _is_env_reference(api_key) and not is_zen_public_key:
                offenders.append(provider_name)

            pools = details.get("upstream_key_pools")
            if not isinstance(pools, dict):
                continue
            for pool_name, pool in pools.items():
                if not isinstance(pool, dict):
                    continue
                keys = pool.get("keys")
                if not isinstance(keys, list):
                    continue
                for index, key_spec in enumerate(keys):
                    if not isinstance(key_spec, dict):
                        continue
                    pool_api_key = key_spec.get("apikey")
                    if isinstance(pool_api_key, str) and pool_api_key and not _is_env_reference(pool_api_key):
                        offenders.append(f"{provider_name}.upstream_key_pools.{pool_name}.keys[{index}]")
    return offenders


def test_example_providers_json_does_not_store_literal_api_keys():
    providers = json.loads(PROVIDERS_PATH.read_text(encoding="utf-8"))
    offenders = _literal_provider_api_key_offenders(providers)

    assert not offenders, (
        "examples/config/providers.json must use environment placeholders for apikey; "
        f"literal values found for providers: {', '.join(sorted(offenders))}"
    )


def test_gitignore_has_local_runtime_config_overrides():
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "providers.local.json" in gitignore
    assert "providers.secret.json" in gitignore
    assert "models_*_rules.local.json" in gitignore
    assert "models_*_rules.secret.json" in gitignore


def test_only_zen_public_key_is_allowed_as_a_literal():
    assert _literal_provider_api_key_offenders([{
        "opencode-zen": {"baseUrl": "https://opencode.ai/inference/v1", "apikey": "public"},
    }]) == []
    for provider, url, key in (
        ("other", "https://opencode.ai/inference/v1", "public"),
        ("opencode-zen", "https://example.com/v1", "public"),
        ("opencode-zen", "https://opencode.ai/inference/v1", "secret-key"),
    ):
        assert _literal_provider_api_key_offenders([{
            provider: {"baseUrl": url, "apikey": key},
        }]) == [provider]


EXAMPLE_CONFIG_DIR = PROJECT_ROOT / "examples" / "config"
EXAMPLE_CONFIG_NAMES = (
    "providers.json",
    "models_fallback_rules.json",
    "models_operation_rules.json",
    "models_fusion_rules.json",
    "models_router_rules.json",
    "models_model_rules.json",
)


def test_example_configs_load_complete_with_placeholder_env(tmp_path, monkeypatch):
    from llm_gateway_core.config.loader import ConfigLoader

    monkeypatch.setenv("GATEWAY_DB_DIR", str(tmp_path))
    texts = [(EXAMPLE_CONFIG_DIR / name).read_text(encoding="utf-8") for name in EXAMPLE_CONFIG_NAMES]
    for variable in sorted(set(re.findall(r"\$\{([A-Z0-9_]+)\}", "\n".join(texts)))):
        # Proxy fields are validated as URLs; every other placeholder is an opaque key.
        value = "http://proxy.example:8080" if variable.startswith("PROXY_") else f"placeholder-{variable.lower()}"
        monkeypatch.setenv(variable, value)

    loader = ConfigLoader(
        providers_filename=str(EXAMPLE_CONFIG_DIR / "providers.json"),
        fallback_rules_filename=str(EXAMPLE_CONFIG_DIR / "models_fallback_rules.json"),
        operation_rules_filename=str(EXAMPLE_CONFIG_DIR / "models_operation_rules.json"),
        fusion_rules_filename=str(EXAMPLE_CONFIG_DIR / "models_fusion_rules.json"),
        model_rules_filename=str(EXAMPLE_CONFIG_DIR / "models_model_rules.json"),
        router_rules_filename=str(EXAMPLE_CONFIG_DIR / "models_router_rules.json"),
    ).load_complete()

    assert loader.providers_config
    assert loader.fallback_rules


def test_example_configs_do_not_contain_literal_ipv4_addresses():
    offenders = [
        name
        for name in EXAMPLE_CONFIG_NAMES
        if re.search(r"([0-9]{1,3}\.){3}[0-9]{1,3}", (EXAMPLE_CONFIG_DIR / name).read_text(encoding="utf-8"))
    ]

    assert not offenders, f"examples/config must not expose infrastructure IPs: {offenders}"
