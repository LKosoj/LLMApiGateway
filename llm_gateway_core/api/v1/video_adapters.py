"""Translate the RouterAI video request contract to BetterToken."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

MISCHIEF_MODEL = "llmgateway/mischief-1"
HAPPYWAN_MODEL = "llmgateway/happywan"
UPSCALER_MODEL = "llmgateway/ai-upscaler"
STUDIO_H3_MODEL = "llmgateway/ai-minimax-h3"
STUDIO_H3_RESOLUTIONS = ("480p", "576p", "720p", "768p", "1080p", "2k")
STUDIO_H3_MAX_DURATION = 26


class VideoReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url", "video_url", "audio_url"]
    image_url: dict[str, str] | None = None
    video_url: dict[str, str] | None = None
    audio_url: dict[str, str] | None = None
    frame_type: Literal["first_frame", "last_frame"] | None = None

    @model_validator(mode="after")
    def validate_source(self):
        source = getattr(self, self.type)
        if not source or not source.get("url"):
            raise ValueError(f"{self.type}.url is required")
        for kind in ("image_url", "video_url", "audio_url"):
            if kind != self.type and getattr(self, kind) is not None:
                raise ValueError("Only the selected reference type may have a source")
        return self


class AlibabaVideoOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_extend: StrictBool | None = None


class VideoProviderOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alibaba: AlibabaVideoOptions | None = None


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    prompt: str | None = Field(default=None, min_length=1)
    video_url: str | None = None
    duration: StrictInt | None = Field(default=None, ge=2, le=45)
    resolution: Literal["480p", "576p", "720p", "768p", "1080p", "2k", "4k"] | None = None
    aspect_ratio: Literal["16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"] | None = None
    seed: StrictInt | None = None
    turbo: StrictBool | None = None
    generate_audio: StrictBool = True
    provider_options: VideoProviderOptions | None = None
    frame_images: list[VideoReference] = Field(default_factory=list)
    input_references: list[VideoReference] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_media(self):
        if self.model == UPSCALER_MODEL:
            if not self.video_url or not self.video_url.strip():
                raise ValueError("Upscaler requires a non-empty video_url")
            if self.resolution not in ("1080p", "2k", "4k"):
                raise ValueError("Upscaler resolution must be 1080p, 2k, or 4k")
            if self.frame_images or self.input_references:
                raise ValueError("Upscaler does not accept frame_images or input_references")
            return self
        if self.video_url is not None:
            raise ValueError("video_url is supported only by the upscaler model")
        if not self.prompt or not self.prompt.strip():
            raise ValueError("prompt is required")
        if self.turbo is not None and self.model != STUDIO_H3_MODEL:
            raise ValueError("turbo is supported only by MiniMax-H3")
        if self.model == STUDIO_H3_MODEL:
            if self.resolution is not None and self.resolution not in STUDIO_H3_RESOLUTIONS:
                raise ValueError("MiniMax-H3 supports resolution 480p, 576p, 720p, 768p, 1080p, or 2k")
            if self.duration is not None:
                if self.duration < 4:
                    raise ValueError("MiniMax-H3 requires a duration of at least 4 seconds")
                if self.duration > STUDIO_H3_MAX_DURATION:
                    raise ValueError(f"MiniMax-H3 supports at most {STUDIO_H3_MAX_DURATION} seconds")
        for frame in self.frame_images:
            if frame.type != "image_url" or frame.frame_type is None:
                raise ValueError("frame_images require image_url and frame_type")
        if len({frame.frame_type for frame in self.frame_images}) != len(self.frame_images):
            raise ValueError("Duplicate frame_type")
        if any(reference.frame_type for reference in self.input_references):
            raise ValueError("frame_type belongs in frame_images")
        if self.model != HAPPYWAN_MODEL:
            if self.duration is not None and self.duration > 30:
                raise ValueError("Duration above 30 seconds is supported only by HappyWan")
            if self.aspect_ratio == "adaptive":
                raise ValueError("adaptive aspect ratio is supported only by HappyWan")
        else:
            if self.duration is not None and self.duration < 4:
                raise ValueError("HappyWan requires a duration of 4 to 45 seconds")
            if self.seed is not None or self.provider_options is not None:
                raise ValueError("HappyWan does not support seed and provider_options")
            if not self.generate_audio:
                raise ValueError("HappyWan always generates audio")
        if self.model == MISCHIEF_MODEL:
            if self.duration not in (3, 5):
                raise ValueError("Mischief 1 requires a duration of 3 or 5 seconds")
            if [frame.frame_type for frame in self.frame_images] != ["first_frame"] or self.input_references:
                raise ValueError("Mischief 1 requires exactly one first frame and no input references")
            if not self.prompt.strip():
                raise ValueError("Mischief 1 requires a prompt")
        return self


def build_video_payload(body: VideoRequest, model: str, request_format: str | None) -> dict:
    if request_format == "upscaler_videos":
        return {
            "model": model,
            "video_url": body.video_url,
            "resolution": body.resolution,
        }
    if request_format in (None, "routerai_videos"):
        if model == "tbc/mischief-1":
            payload = body.model_dump(exclude_none=True, exclude_unset=True, exclude={"input_references"})
            payload.setdefault("aspect_ratio", "16:9")
            payload.setdefault("resolution", "480p")
            return {**payload, "model": model}
        return {**body.model_dump(exclude_none=True), "model": model}
    if request_format != "bettertoken_videos":
        raise ValueError("Unsupported video request format")
    payload = {
        "model": model,
        "prompt": body.prompt,
        "operation": (
            "image_to_video" if body.frame_images
            else "reference_to_video" if body.input_references
            else "text_to_video"
        ),
        "output": {"format": "mp4"},
    }
    if model != "MiniMax-H3":
        payload["audio"] = {"mode": "on" if body.generate_audio else "off"}
    if body.duration is not None:
        payload["duration"] = {"mode": "fixed", "seconds": body.duration}
    for name in ("resolution", "aspect_ratio"):
        if getattr(body, name) is not None:
            payload["output"][name] = getattr(body, name)
    if body.seed is not None:
        payload["seed"] = body.seed
    if body.turbo is not None:
        payload["turbo"] = body.turbo
    if body.provider_options is not None:
        payload["provider_options"] = body.provider_options.model_dump(exclude_none=True)
    media = []
    for index, reference in enumerate(body.frame_images + body.input_references):
        media_type = reference.type.removesuffix("_url")
        media.append({
            "id": f"media-{index + 1}",
            "type": media_type,
            "role": reference.frame_type or f"reference_{media_type}",
            "source": getattr(reference, reference.type)["url"],
        })
    if media:
        payload["media"] = media
    return payload


def video_cost_details(payload: dict, *, currency: str) -> tuple[float | None, bool]:
    """Read video cost and whether it is an unsettled reservation."""
    estimated = False
    usage = payload.get("usage")
    value = usage.get("cost") if isinstance(usage, dict) else None
    if value is None and currency == "RUB" and isinstance(usage, dict):
        value = usage.get("cost_rub")
    if value is None:
        billing = payload.get("billing")
        if not isinstance(billing, dict) or billing.get("currency") != currency:
            return None, False
        status = billing.get("status")
        # At "completed" BetterToken may not have settled yet and reports net_amount 0;
        # the client stops polling then, so the reserved amount is recorded instead.
        estimated = status is not None and status != "settled"
        value = billing.get("reserved_amount") if estimated else billing.get("net_amount")
    if value is None:
        return None, False
    if isinstance(value, bool):
        raise ValueError("Invalid video cost")
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid video cost")
    return cost, estimated


def video_cost(payload: dict, *, currency: str) -> float | None:
    return video_cost_details(payload, currency=currency)[0]
