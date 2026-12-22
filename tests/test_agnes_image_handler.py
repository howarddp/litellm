"""Tests for the BaoBao Agnes (Sapiens AI) custom image provider.

Context: Agnes is OpenAI-shaped but (a) has no ``/v1/images/edits`` -- an edit
is a generation carrying data-URI frames in ``extra_body.image``, (b) rejects
any ``n`` other than 1 with HTTP 400, and (c) returns no ``usage`` object while
``ImageResponse`` validates ``ImageUsage`` strictly.

These tests pin exactly those three, because each one is a hard failure rather
than a degradation: a forwarded ``n`` 400s the request, a multipart edit hits a
route that does not exist, and a missing ``usage`` raises ValidationError.
"""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import litellm
from agnes_image_handler import (
    AGNES_PROVIDER,
    AgnesImageLLM,
    _as_bytes,
    _build_body,
    _data_uri,
    _repeat_count,
    _to_response,
    _zero_usage,
    agnes_image_instance,
)
from litellm.types.utils import ImageResponse

# A 1x1 transparent PNG -- the smallest realistic edit input.
_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_JPEG_HEAD = b"\xff\xd8\xff\xe0" + b"\x00" * 16
_API_BASE = "https://apihub.agnes-ai.com/v1"
_GENERATIONS = f"{_API_BASE}/images/generations"
_MODEL = "agnes-image-2.1-flash"


def _payload(**overrides: Any) -> dict[str, Any]:
    """The exact shape Agnes returns -- note the absent ``usage`` key."""
    payload: dict[str, Any] = {
        "data": [
            {
                "url": "",
                "b64_json": base64.b64encode(_PNG_1PX).decode(),
                "revised_prompt": "",
            }
        ],
        "created": 1789909213,
        "task_id": "task_K1KuublOI315bICJHBErxB8BWFi8gYGz",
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


def _client(payload: dict[str, Any] | None = None) -> MagicMock:
    client = MagicMock()
    client.post = AsyncMock(return_value=_FakeResponse(payload or _payload()))
    return client


class TestUsageIsAlwaysComplete:
    """Agnes sends no usage at all; the strict ImageResponse still needs one."""

    def test_zero_usage_populates_every_required_field(self):
        usage = _zero_usage()

        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0
        # The strict model requires this sub-object; it must always be present.
        assert usage.input_tokens_details.image_tokens == 0
        assert usage.input_tokens_details.text_tokens == 0

    def test_payload_without_usage_builds_a_valid_image_response(self):
        """A bare ImageResponse(**payload) would raise ValidationError here."""
        response = _to_response([_payload()], ImageResponse())

        assert isinstance(response, ImageResponse)
        assert response.usage is not None
        assert response.usage.total_tokens == 0

    def test_no_cost_is_stamped(self):
        """Cost is recorded as zero by decision, never invented from the payload."""
        response = _to_response([_payload()], ImageResponse())

        assert "response_cost" not in response._hidden_params


class TestNIsNeverForwarded:
    """Agnes 400s on `n != 1`, so the caller's n becomes repeated calls."""

    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_body_never_carries_n(self, n: int):
        body = _build_body(_MODEL, "a red apple", {"n": n, "size": "1024x1024"})

        assert "n" not in body
        assert "n" not in body.get("extra_body", {})

    @pytest.mark.parametrize(
        ("params", "expected"),
        [({}, 1), ({"n": None}, 1), ({"n": 1}, 1), ({"n": 3}, 3), ({"n": 0}, 1), ({"n": "x"}, 1)],
    )
    def test_repeat_count(self, params: dict[str, Any], expected: int):
        assert _repeat_count(params) == expected

    @pytest.mark.asyncio
    async def test_n_images_means_n_calls_and_n_images(self):
        handler = AgnesImageLLM()
        client = _client()

        response = await handler.aimage_generation(
            model=_MODEL,
            prompt="a red apple",
            api_key="sk-test",
            api_base=_API_BASE,
            model_response=ImageResponse(),
            optional_params={"n": 3},
            client=client,
        )

        assert client.post.await_count == 3
        assert len(response.data) == 3


class TestRequestShape:
    """Both operations go to /images/generations as JSON -- never multipart."""

    @pytest.mark.asyncio
    async def test_generation_posts_json_to_generations(self):
        handler = AgnesImageLLM()
        client = _client()

        result = await handler.aimage_generation(
            model=_MODEL,
            prompt="a red apple",
            api_key="sk-test",
            api_base=_API_BASE,
            model_response=ImageResponse(),
            optional_params={"size": "1024x1024", "response_format": "b64_json"},
            client=client,
        )

        body = client.post.call_args.kwargs["json"]
        assert client.post.call_args.args[0] == _GENERATIONS
        assert body["model"] == _MODEL
        assert body["prompt"] == "a red apple"
        assert body["size"] == "1024x1024"
        # Agnes takes response_format nested, and no image key on a generation.
        assert body["extra_body"] == {"response_format": "b64_json"}
        assert client.post.call_args.kwargs["headers"]["Authorization"] == "Bearer sk-test"
        assert isinstance(result, ImageResponse)

    @pytest.mark.asyncio
    async def test_edit_posts_data_uris_to_the_same_endpoint(self):
        handler = AgnesImageLLM()
        client = _client()

        await handler.aimage_edit(
            model=_MODEL,
            image=[_PNG_1PX],
            prompt="make it green",
            api_key="sk-test",
            api_base=_API_BASE,
            model_response=ImageResponse(),
            optional_params={"response_format": "b64_json"},
            client=client,
        )

        body = client.post.call_args.kwargs["json"]
        # The endpoint Agnes actually serves -- /images/edits does not exist.
        assert client.post.call_args.args[0] == _GENERATIONS
        # JSON, not multipart: a files= upload would 404 upstream.
        assert "files" not in client.post.call_args.kwargs
        assert body["extra_body"]["image"] == [f"data:image/png;base64,{base64.b64encode(_PNG_1PX).decode()}"]

    @pytest.mark.asyncio
    async def test_multiple_input_images_are_all_sent(self):
        handler = AgnesImageLLM()
        client = _client()

        await handler.aimage_edit(
            model=_MODEL,
            image=[_PNG_1PX, _JPEG_HEAD],
            prompt="blend these",
            api_base=_API_BASE,
            model_response=ImageResponse(),
            client=client,
        )

        images = client.post.call_args.kwargs["json"]["extra_body"]["image"]
        assert len(images) == 2
        assert images[1].startswith("data:image/jpeg;base64,")

    def test_omitted_params_are_not_materialised(self):
        """Agnes rejects unknown keys, so nothing empty may be sent."""
        body = _build_body(_MODEL, "a red apple", None)

        assert body == {"model": _MODEL, "prompt": "a red apple"}

    @pytest.mark.asyncio
    async def test_edit_without_an_image_is_rejected(self):
        handler = AgnesImageLLM()

        with pytest.raises(ValueError, match="at least one input image"):
            await handler.aimage_edit(
                model=_MODEL,
                image=[],
                prompt="nothing to edit",
                model_response=ImageResponse(),
            )

    @pytest.mark.asyncio
    async def test_upstream_error_status_becomes_a_clear_failure(self):
        handler = AgnesImageLLM()
        client = MagicMock()
        bad = _FakeResponse({}, status_code=400)
        bad.text = "n must be 1"
        client.post = AsyncMock(return_value=bad)

        with pytest.raises(ValueError, match="400"):
            await handler.aimage_generation(
                model=_MODEL,
                prompt="x",
                api_base=_API_BASE,
                model_response=ImageResponse(),
                client=client,
            )

    @pytest.mark.asyncio
    async def test_api_base_defaults_to_the_vendor_host(self):
        handler = AgnesImageLLM()
        client = _client()

        await handler.aimage_generation(
            model=_MODEL,
            prompt="x",
            api_base=None,
            model_response=ImageResponse(),
            client=client,
        )

        assert client.post.call_args.args[0] == _GENERATIONS


class TestResponseShaping:
    def test_b64_images_are_mapped(self):
        response = _to_response([_payload()], ImageResponse())

        assert response.data[0].b64_json == base64.b64encode(_PNG_1PX).decode()

    def test_blank_b64_falls_through_to_url(self):
        """Agnes blanks the unused key rather than omitting it."""
        payload = _payload(data=[{"url": "https://example.com/a.png", "b64_json": ""}])

        response = _to_response([payload], ImageResponse())

        assert response.data[0].url == "https://example.com/a.png"

    def test_empty_data_raises_rather_than_returning_a_blank_image(self):
        with pytest.raises(ValueError, match="no image data"):
            _to_response([_payload(data=[])], ImageResponse())

    def test_hidden_params_from_model_response_are_preserved(self):
        model_response = ImageResponse()
        model_response._hidden_params = {"model": _MODEL}

        response = _to_response([_payload()], model_response)

        assert response._hidden_params["model"] == _MODEL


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

    @pytest.mark.parametrize(
        ("blob", "mime"),
        [
            (_PNG_1PX, "image/png"),
            (_JPEG_HEAD, "image/jpeg"),
            (b"GIF89a" + b"\x00" * 8, "image/gif"),
            (b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 4, "image/webp"),
            (b"totally-unknown-bytes", "image/png"),
        ],
    )
    def test_data_uri_media_type_is_sniffed(self, blob: bytes, mime: str):
        assert _data_uri(blob).startswith(f"data:{mime};base64,")


class TestRealLitellmDispatch:
    """Drive the real LiteLLM entrypoints with the provider registered.

    The unit tests above prove the handler works in isolation. These prove
    LiteLLM actually *routes* both image operations to it when
    ``custom_provider_map`` is configured exactly as ``config.yaml`` does.
    """

    @pytest.fixture
    def registered_provider(self, monkeypatch):
        """Register the provider the way the proxy config does, and stub HTTP."""
        calls: list[tuple[str, dict[str, Any]]] = []

        class _FakeAsyncClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc: object) -> None:
                return None

            async def post(self, url: str, **kwargs: Any):
                calls.append((url, kwargs.get("json") or {}))
                return _FakeResponse(_payload())

        monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
        monkeypatch.setattr(
            litellm,
            "custom_provider_map",
            [{"provider": AGNES_PROVIDER, "custom_handler": agnes_image_instance}],
        )
        monkeypatch.setattr(
            litellm,
            "_custom_providers",
            [*litellm._custom_providers, AGNES_PROVIDER],
        )
        return calls

    @pytest.mark.asyncio
    async def test_generation_routes_to_handler(self, registered_provider):
        response = await litellm.aimage_generation(
            model=f"{AGNES_PROVIDER}/{_MODEL}",
            prompt="a red apple",
            api_key="sk-test",
            api_base=_API_BASE,
        )

        assert [url for url, _ in registered_provider] == [_GENERATIONS]
        assert response.usage is not None
        assert response.data[0].b64_json

    @pytest.mark.asyncio
    async def test_edit_routes_to_handler_and_never_hits_images_edits(self, registered_provider):
        response = await litellm.aimage_edit(
            model=f"{AGNES_PROVIDER}/{_MODEL}",
            image=[_PNG_1PX],
            prompt="make it green",
            api_key="sk-test",
            api_base=_API_BASE,
        )

        urls = [url for url, _ in registered_provider]
        assert urls == [_GENERATIONS]
        assert not any(url.endswith("/images/edits") for url in urls)
        assert response.usage is not None
        assert response.data[0].b64_json

    @pytest.mark.asyncio
    async def test_caller_n_survives_the_proxy_without_reaching_agnes(self, registered_provider):
        """Fork commit 426cd172 forwards `n` to custom providers; Agnes 400s on it."""
        response = await litellm.aimage_generation(
            model=f"{AGNES_PROVIDER}/{_MODEL}",
            prompt="a red apple",
            n=2,
            api_key="sk-test",
            api_base=_API_BASE,
        )

        assert len(registered_provider) == 2
        assert all("n" not in body for _, body in registered_provider)
        assert len(response.data) == 2
