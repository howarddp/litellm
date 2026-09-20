"""Tests for the BaoBao cliproxyapi (xAI Grok Imagine) custom image provider.

Regression context: cliproxyapi's ``/v1/images/edits`` returns a ``usage``
object containing only ``cost_in_usd_ticks``. LiteLLM's built-in OpenAI
image-edit transformer feeds that straight into ``ImageResponse(**raw)``, whose
``ImageUsage`` requires ``input_tokens`` / ``input_tokens_details`` /
``output_tokens`` / ``total_tokens`` — so the edit call failed with a pydantic
``ValidationError`` surfaced as a 500 ``APIConnectionError``.

``grok_image_handler`` normalizes that payload. These tests pin the
normalization (the failure that motivated the handler), the xAI cost
conversion, and the request shapes sent to cliproxyapi.
"""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import litellm
import pytest

from grok_image_handler import (
    GROK_PROVIDER,
    TICKS_PER_USD,
    GrokImageLLM,
    _as_bytes,
    _cost_from_payload,
    _to_response,
    _usage_from_payload,
    grok_image_instance,
)
from litellm.types.utils import ImageResponse

# A 1x1 transparent PNG — the smallest realistic edit input.
_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

# The exact usage shape cliproxyapi returns for BOTH generations and edits.
_CLIPROXY_USAGE = {"cost_in_usd_ticks": 700000000}


def _payload(**overrides: Any) -> dict[str, Any]:
    """A minimal cliproxyapi image payload (b64 JPEG body trimmed for tests)."""
    payload: dict[str, Any] = {
        "created": 1789718883,
        "data": [{"b64_json": base64.b64encode(_PNG_1PX).decode()}],
        "usage": dict(_CLIPROXY_USAGE),
    }
    payload.update(overrides)
    return payload


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def json(self) -> dict[str, Any]:
        return self._payload


class TestUsageNormalization:
    """The regression that made edits return 500 must stay fixed."""

    def test_cost_only_usage_yields_full_image_usage(self):
        usage = _usage_from_payload({"usage": dict(_CLIPROXY_USAGE)})

        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0
        # The strict model requires this sub-object; it must always be present.
        assert usage.input_tokens_details.image_tokens == 0
        assert usage.input_tokens_details.text_tokens == 0

    def test_cost_only_usage_builds_a_valid_image_response(self):
        """Before the handler this raised ValidationError for 4 missing fields."""
        response = _to_response(_payload(), ImageResponse())

        assert isinstance(response, ImageResponse)
        assert response.usage is not None
        assert response.usage.input_tokens == 0

    def test_upstream_token_counts_are_preserved_when_present(self):
        usage = _usage_from_payload(
            {
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 34,
                    "total_tokens": 46,
                    "input_tokens_details": {"image_tokens": 5, "text_tokens": 7},
                }
            }
        )

        assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (12, 34, 46)
        assert usage.input_tokens_details.image_tokens == 5
        assert usage.input_tokens_details.text_tokens == 7

    @pytest.mark.parametrize("payload", [{}, {"usage": None}, {"usage": "nonsense"}])
    def test_missing_or_malformed_usage_does_not_raise(self, payload: dict[str, Any]):
        usage = _usage_from_payload(payload)

        assert usage.input_tokens == 0
        assert usage.total_tokens == 0


class TestCostConversion:
    def test_ticks_convert_to_usd(self):
        assert _cost_from_payload({"usage": dict(_CLIPROXY_USAGE)}) == pytest.approx(0.07)

    def test_response_cost_is_stamped_from_upstream_ticks(self):
        response = _to_response(_payload(), ImageResponse())

        assert response._hidden_params["response_cost"] == pytest.approx(0.07)

    @pytest.mark.parametrize("usage", [{}, {"usage": None}, {"usage": {"cost_in_usd_ticks": "x"}}])
    def test_absent_cost_is_not_stamped(self, usage: dict[str, Any]):
        assert _cost_from_payload(usage) is None

    def test_ticks_per_usd_matches_xai_documentation(self):
        assert TICKS_PER_USD == 10**10


class TestResponseShaping:
    def test_url_based_images_are_mapped(self):
        response = _to_response(_payload(data=[{"url": "https://example.com/a.png"}]), ImageResponse())

        assert response.data[0].url == "https://example.com/a.png"

    def test_empty_data_raises_rather_than_returning_a_blank_image(self):
        with pytest.raises(ValueError, match="no image data"):
            _to_response(_payload(data=[]), ImageResponse())

    def test_hidden_params_from_model_response_are_preserved(self):
        model_response = ImageResponse()
        model_response._hidden_params = {"model": "grok-imagine-image-2.0"}

        response = _to_response(_payload(), model_response)

        assert response._hidden_params["model"] == "grok-imagine-image-2.0"


class TestImageInputHandling:
    def test_raw_bytes_pass_through(self):
        assert _as_bytes(_PNG_1PX) == _PNG_1PX

    def test_tuple_form_takes_the_file_object(self):
        assert _as_bytes(("a.png", _PNG_1PX, "image/png")) == _PNG_1PX

    def test_file_like_objects_are_read(self):
        import io

        assert _as_bytes(io.BytesIO(_PNG_1PX)) == _PNG_1PX

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="unsupported image input type"):
            _as_bytes(12345)


class TestProviderRequests:
    """The handler must call cliproxyapi's OpenAI-shaped endpoints."""

    @pytest.mark.asyncio
    async def test_generation_posts_json_with_model_and_prompt(self):
        handler = GrokImageLLM()
        client = MagicMock()
        client.post = AsyncMock(return_value=_FakeResponse(_payload()))

        result = await handler.aimage_generation(
            model="grok-imagine-image-2.0",
            prompt="a red apple",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
            model_response=ImageResponse(),
            optional_params={"n": 2, "size": "1024x1024"},
            client=client,
        )

        url = client.post.call_args.args[0]
        body = client.post.call_args.kwargs["json"]
        assert url == "http://cliproxyapi:8317/v1/images/generations"
        assert body["model"] == "grok-imagine-image-2.0"
        assert body["prompt"] == "a red apple"
        assert body["n"] == 2
        assert body["size"] == "1024x1024"
        assert client.post.call_args.kwargs["headers"]["Authorization"] == "Bearer sk-test"
        assert isinstance(result, ImageResponse)

    @pytest.mark.asyncio
    async def test_edit_posts_multipart_with_image_file(self):
        handler = GrokImageLLM()
        client = MagicMock()
        client.post = AsyncMock(return_value=_FakeResponse(_payload()))

        await handler.aimage_edit(
            model="grok-imagine-image-2.0",
            image=[_PNG_1PX],
            prompt="make it green",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
            model_response=ImageResponse(),
            optional_params={"size": "1024x1024"},
            client=client,
        )

        url = client.post.call_args.args[0]
        data = client.post.call_args.kwargs["data"]
        files = client.post.call_args.kwargs["files"]
        assert url == "http://cliproxyapi:8317/v1/images/edits"
        assert data["model"] == "grok-imagine-image-2.0"
        assert data["prompt"] == "make it green"
        # The image must travel as a multipart file part named "image".
        assert files[0][0] == "image"
        assert files[0][1][1] == _PNG_1PX

    @pytest.mark.asyncio
    async def test_multiple_images_are_all_uploaded(self):
        handler = GrokImageLLM()
        client = MagicMock()
        client.post = AsyncMock(return_value=_FakeResponse(_payload()))

        await handler.aimage_edit(
            model="grok-imagine-image-2.0",
            image=[_PNG_1PX, _PNG_1PX],
            prompt="blend these",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
            model_response=ImageResponse(),
            client=client,
        )

        assert len(client.post.call_args.kwargs["files"]) == 2

    @pytest.mark.asyncio
    async def test_edit_without_an_image_is_rejected(self):
        handler = GrokImageLLM()

        with pytest.raises(ValueError, match="at least one input image"):
            await handler.aimage_edit(
                model="grok-imagine-image-2.0",
                image=[],
                prompt="nothing to edit",
                model_response=ImageResponse(),
            )

    @pytest.mark.asyncio
    async def test_upstream_error_status_becomes_a_clear_failure(self):
        handler = GrokImageLLM()
        client = MagicMock()
        bad = _FakeResponse({}, status_code=500)
        bad.text = "boom"
        client.post = AsyncMock(return_value=bad)

        with pytest.raises(ValueError, match="500"):
            await handler.aimage_generation(
                model="grok-imagine-image-2.0",
                prompt="x",
                api_base="http://cliproxyapi:8317/v1",
                model_response=ImageResponse(),
                client=client,
            )

    @pytest.mark.asyncio
    async def test_api_base_defaults_to_the_container_network_name(self):
        handler = GrokImageLLM()
        client = MagicMock()
        client.post = AsyncMock(return_value=_FakeResponse(_payload()))

        await handler.aimage_generation(
            model="grok-imagine-image-2.0",
            prompt="x",
            api_base=None,
            model_response=ImageResponse(),
            client=client,
        )

        assert client.post.call_args.args[0].startswith("http://cliproxyapi:8317/v1")


class TestRealLitellmDispatch:
    """Drive the real LiteLLM entrypoints with the provider registered.

    The unit tests above prove the handler works in isolation. These prove
    LiteLLM actually *routes* image generation and editing to it when
    ``custom_provider_map`` is configured exactly as ``config.yaml`` does —
    i.e. that the fix takes effect through the public API, not just in tests.
    """

    @pytest.fixture
    def registered_provider(self, monkeypatch):
        """Register the provider the way the proxy config does, and stub HTTP."""
        calls: list[str] = []

        class _FakeAsyncClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

            async def post(self, url: str, **kwargs: Any):
                calls.append(url)
                return _FakeResponse(_payload())

        monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
        monkeypatch.setattr(
            litellm,
            "custom_provider_map",
            [{"provider": GROK_PROVIDER, "custom_handler": grok_image_instance}],
        )
        monkeypatch.setattr(
            litellm,
            "_custom_providers",
            [*litellm._custom_providers, GROK_PROVIDER],
        )
        return calls

    @pytest.mark.asyncio
    async def test_generation_routes_to_handler(self, registered_provider):
        response = await litellm.aimage_generation(
            model=f"{GROK_PROVIDER}/grok-imagine-image-2.0",
            prompt="a red apple",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
        )

        assert "http://cliproxyapi:8317/v1/images/generations" in registered_provider
        assert response.usage is not None
        assert response.data[0].b64_json

    @pytest.mark.asyncio
    async def test_edit_routes_to_handler_without_usage_validation_error(self, registered_provider):
        """The original bug: this raised 500 APIConnectionError ValidationError."""
        response = await litellm.aimage_edit(
            model=f"{GROK_PROVIDER}/grok-imagine-image-2.0",
            image=[_PNG_1PX],
            prompt="make it green",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
        )

        assert "http://cliproxyapi:8317/v1/images/edits" in registered_provider
        assert response.usage is not None
        assert response.data[0].b64_json

    @pytest.mark.asyncio
    async def test_upstream_cost_reaches_response_hidden_params(self, registered_provider):
        response = await litellm.aimage_edit(
            model=f"{GROK_PROVIDER}/grok-imagine-image-2.0",
            image=[_PNG_1PX],
            prompt="make it green",
            api_key="sk-test",
            api_base="http://cliproxyapi:8317/v1",
        )

        assert response._hidden_params.get("response_cost") == pytest.approx(0.07)
