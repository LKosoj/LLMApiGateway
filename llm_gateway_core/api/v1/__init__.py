# This file marks llm_gateway_core/api/v1 as a Python package
# and can be used to aggregate routers from this version.

from fastapi import APIRouter
from .chat import router as chat_router, anthropic_router, responses_router, video_analysis_router
from .models import router as models_router # Import the new models router
from .embeddings import router as embeddings_router
from .decisions import router as decisions_router
from .images import router as images_router
from .audio import router as audio_router
from .pdf import router as pdf_router
from .videos import router as videos_router
from .web import router as web_router
from .admin_api_keys import admin_api_keys_router
from .quota import quota_router
from .free_llm_catalog import free_llm_catalog_router
from . import admin_subscription_quotas
from .admin_translator_debug import translator_debug_router
from .admin_topology import router as admin_topology_router
from .entity_cards import router as entity_cards_router
from .admin_pricing import admin_pricing_router
from .admin_rejections import admin_rejections_router
from .admin_provider_limits import admin_provider_limits_router
from .admin_jobs import admin_jobs_router
from .provider_test import provider_test_router
from .request_trace import request_trace_router

# Aggregate all routers for v1
router = APIRouter()
router.include_router(chat_router, prefix="/chat", tags=["Chat Completions V1"])
# Support both /v1/chat/completions and /v1/v1/chat/completions
router.include_router(chat_router, prefix="/v1/chat", tags=["Chat Completions V1 (Double Prefix Compat)"])
router.include_router(responses_router, tags=["OpenAI Responses V1"])
router.include_router(video_analysis_router, tags=["Video analysis"])
router.include_router(anthropic_router, tags=["Anthropic Messages V1"])
# Support both /v1/messages and /v1/v1/messages for compatibility with some SDKs
router.include_router(anthropic_router, prefix="/v1", tags=["Anthropic Messages V1 (Double Prefix Compat)"])
router.include_router(models_router, prefix="/models", tags=["Models V1"]) # Include the models router
# Support both /v1/models and /v1/v1/models
router.include_router(models_router, prefix="/v1/models", tags=["Models V1 (Double Prefix Compat)"])
router.include_router(embeddings_router, tags=["Embeddings V1"])
router.include_router(decisions_router, tags=["Decisions V1"])
router.include_router(images_router, tags=["Images V1"])
router.include_router(audio_router, tags=["Audio V1"])
router.include_router(pdf_router, tags=["PDF V1"])
router.include_router(videos_router, tags=["Videos V1"])
router.include_router(web_router, tags=["Web V1"])
router.include_router(admin_api_keys_router, tags=["Admin API Keys V1"])
router.include_router(quota_router, prefix="", tags=["Quota V1"])
router.include_router(free_llm_catalog_router, prefix="", tags=["Free LLM Catalog V1"])
router.include_router(admin_subscription_quotas.router, tags=["Admin Upstream Quotas"])
router.include_router(translator_debug_router, prefix="", tags=["Translator Debugger V1"])
router.include_router(admin_topology_router, prefix="", tags=["Topology V1"])
router.include_router(entity_cards_router, prefix="", tags=["Entity Cards"])
router.include_router(admin_pricing_router, tags=["Admin Pricing V1"])
router.include_router(admin_rejections_router, tags=["Admin Rejections V1"])
router.include_router(admin_provider_limits_router, tags=["Admin Provider Limits V1"])
router.include_router(admin_jobs_router, tags=["Admin Jobs V1"])
router.include_router(provider_test_router, tags=["Admin Provider Test V1"])
router.include_router(request_trace_router, tags=["Request Trace V1"])

# You could add other v1 routers here
