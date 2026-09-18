"""Regression tests for image params reaching custom image providers.

Two independent drops are pinned here, both provider-agnostic (the assertions use a
recording handler rather than any real adapter, because the fix lives in core routing):

1. ``get_optional_params_image_gen`` mapped ``n``/``size``/``quality``/``response_format``
   only for ``openai``/``azure``/``openai_compatible_providers``. A provider registered via
   ``litellm_settings.custom_provider_map`` matched none of them and fell through to the
   generic branch, which only re-adds params *outside* ``openai_params`` — so every standard
   OpenAI image param was silently discarded and the handler never saw the caller's request
   shape (e.g. ``n=3`` produced one image).

2. ``image_edit`` handed ``kwargs`` straight to the custom handler, but the OpenAI image-edit
   params are *named* parameters and never appear in ``kwargs`` — so the same ``n``/``size``
   were invisible on the edit path too.
"""

from __future__ import annotations

import base64
from typing import Any

import litellm
import pytest

from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import ImageObject, ImageResponse, ImageUsage, ImageUsageInputTokensDetails
from litellm.utils import get_optional_params_image_gen

PROVIDER = "recording-image"
PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _image_response() -> ImageResponse:
    return ImageResponse(
        created=1,
        data=[ImageObject(b64_json=base64.b64encode(PNG_1PX).decode())],
        usage=ImageUsage(
            input_tokens=0,
            input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=0),
            output_tokens=0,
            total_tokens=0,
        ),
    )


class _RecordingImageLLM(CustomLLM):
    """Records the ``optional_params`` LiteLLM forwards, then returns a valid response."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def aimage_generation(
        self,
        model: str,
        prompt: str,
        api_key: str | None = None,
        api_base: str | None = None,
        model_response: ImageResponse | None = None,
        optional_params: dict[str, Any] | None = None,
        logging_obj: Any = None,
        timeout: float | None = None,
        client: Any = None,
    ) -> ImageResponse:
        self.calls.append(("generation", dict(optional_params or {})))
        return _image_response()

    async def aimage_edit(
        self,
        model: str,
        image: Any,
        prompt: str,
        model_response: ImageResponse | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        optional_params: dict[str, Any] | None = None,
        logging_obj: Any = None,
        timeout: float | None = None,
        client: Any = None,
    ) -> ImageResponse:
        self.calls.append(("edit", dict(optional_params or {})))
        return _image_response()

    def image_edit(
        self,
        model: str,
        image: Any,
        prompt: str,
        model_response: ImageResponse | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        optional_params: dict[str, Any] | None = None,
        logging_obj: Any = None,
        timeout: float | None = None,
        client: Any = None,
    ) -> ImageResponse:
        self.calls.append(("sync_edit", dict(optional_params or {})))
        return _image_response()


@pytest.fixture
def recording_provider(monkeypatch) -> _RecordingImageLLM:
    handler = _RecordingImageLLM()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": PROVIDER, "custom_handler": handler}],
    )
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers, PROVIDER])
    return handler


class TestOptionalParamMapping:
    """`get_optional_params_image_gen` must map standard OpenAI params for custom providers."""

    def test_custom_provider_receives_n_size_and_quality(self, monkeypatch):
        monkeypatch.setattr(litellm, "_custom_providers", [PROVIDER])

        optional_params = get_optional_params_image_gen(
            model="grok-imagine-image-2.0",
            n=3,
            size="1024x1024",
            quality="high",
            custom_llm_provider=PROVIDER,
        )

        assert optional_params == {"n": 3, "size": "1024x1024", "quality": "high"}

    def test_custom_provider_mapping_matches_the_openai_branch(self, monkeypatch):
        """The custom branch must not diverge from how openai itself is mapped."""
        monkeypatch.setattr(litellm, "_custom_providers", [PROVIDER])

        kwargs: dict[str, Any] = {"model": "m", "n": 2, "size": "512x512", "quality": "low"}
        custom = get_optional_params_image_gen(custom_llm_provider=PROVIDER, **kwargs)
        openai = get_optional_params_image_gen(custom_llm_provider="openai", **kwargs)

        assert custom == openai

    def test_unregistered_provider_gains_no_new_params(self):
        """Only providers actually registered as custom are affected."""
        optional_params = get_optional_params_image_gen(
            model="m",
            n=2,
            size="1024x1024",
            custom_llm_provider="some-unregistered-provider",
        )

        assert "n" not in optional_params
        assert "size" not in optional_params


class TestGenerationForwarding:
    @pytest.mark.asyncio
    async def test_n_and_size_reach_the_handler(self, recording_provider):
        await litellm.aimage_generation(
            model=f"{PROVIDER}/some-model",
            prompt="a blue cup",
            n=3,
            size="1024x1024",
        )

        kind, optional_params = recording_provider.calls[0]
        assert kind == "generation"
        assert optional_params["n"] == 3
        assert optional_params["size"] == "1024x1024"


class TestEditForwarding:
    @pytest.mark.asyncio
    async def test_n_and_size_reach_the_handler(self, recording_provider):
        """Before the fix `n` was dropped here, so `n=2` edited a single image."""
        await litellm.aimage_edit(
            model=f"{PROVIDER}/some-model",
            image=[PNG_1PX],
            prompt="make it green",
            n=2,
            size="1024x1024",
        )

        kind, optional_params = recording_provider.calls[0]
        assert kind == "edit"
        assert optional_params["n"] == 2
        assert optional_params["size"] == "1024x1024"

    def test_sync_edit_forwards_the_same_params(self, recording_provider):
        litellm.image_edit(
            model=f"{PROVIDER}/some-model",
            image=PNG_1PX,
            prompt="make it green",
            n=2,
        )

        kind, optional_params = recording_provider.calls[0]
        assert kind == "sync_edit"
        assert optional_params["n"] == 2

    @pytest.mark.asyncio
    async def test_absent_params_are_not_synthesised(self, recording_provider):
        """Unset params must not be invented as None/empty entries."""
        await litellm.aimage_edit(
            model=f"{PROVIDER}/some-model",
            image=[PNG_1PX],
            prompt="make it green",
        )

        _, optional_params = recording_provider.calls[0]
        assert "n" not in optional_params
        assert "size" not in optional_params

    @pytest.mark.asyncio
    async def test_non_openai_kwargs_still_reach_the_handler(self, recording_provider):
        """The merge must not shadow provider-specific escape hatches."""
        await litellm.aimage_edit(
            model=f"{PROVIDER}/some-model",
            image=[PNG_1PX],
            prompt="make it green",
            n=2,
            seed=42,
        )

        _, optional_params = recording_provider.calls[0]
        assert optional_params["n"] == 2
        assert optional_params["seed"] == 42
