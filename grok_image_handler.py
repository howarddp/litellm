"""BaoBao custom image provider for cliproxyapi (xAI Grok Imagine).

Why this exists
---------------
cliproxyapi's ``/v1/images/edits`` returns an OpenAI-shaped payload whose
``usage`` object carries only ``cost_in_usd_ticks`` (xAI's native cost field):

    {"created": ..., "data": [{"b64_json": ...}], "usage": {"cost_in_usd_ticks": 700000000}}

LiteLLM's built-in OpenAI image-*edit* path hands that dict straight to
``ImageResponse(**raw)`` (``litellm/llms/openai/image_edit/transformation.py``),
which strictly validates ``ImageUsage`` (``input_tokens``,
``input_tokens_details``, ``output_tokens``, ``total_tokens`` are all required)
and raises a pydantic ``ValidationError`` turned into a 500
``APIConnectionError``. The *generation* path is unaffected because it goes
through ``convert_to_model_response_object`` → ``convert_to_image_response``,
which backfills zeroes.

This handler registers as a LiteLLM custom provider, performs both image
operations against cliproxyapi itself, and normalizes ``usage`` so the strict
``ImageResponse`` model is satisfied. It also surfaces the upstream xAI cost
(``cost_in_usd_ticks`` / 1e10 USD) as ``response_cost``.

Routing note: LiteLLM resolves a model name to one *provider*, and a provider
serves both image operations. So a model that opts into this handler uses it
for generation *and* editing — hence both methods are implemented here.

Deployment
----------
Registered from ``config.yaml`` via::

    litellm_params:
      model: "grok-image/grok-imagine-image-2.0"
      api_base: "http://cliproxyapi:8317/v1"
      api_key: os.environ/CLIPROXY_API_KEY

    litellm_settings:
      custom_provider_map:
      - {"provider": "grok-image", "custom_handler": grok_image_handler.grok_image_instance}

``get_instance_fn`` resolves the dotted path relative to the config file's
directory, so this module must sit next to ``config.yaml`` (``/app`` in the
container).
"""

from __future__ import annotations

import base64
import io
from typing import Any, Final

import httpx

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_llm import CustomLLM
from litellm.types.utils import (
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
)

#: xAI reports image cost in integer "ticks"; 10^10 ticks == 1 USD.
#: https://docs.x.ai/docs/guides/cost-tracking
TICKS_PER_USD: Final = 10**10

#: The provider name registered in ``litellm_settings.custom_provider_map`` and
#: used as the model prefix, e.g. ``grok-image/grok-imagine-image-2.0``.
GROK_PROVIDER: Final = "grok-image"

_DEFAULT_API_BASE: Final = "http://cliproxyapi:8317/v1"
_DEFAULT_TIMEOUT_S: Final = 600.0
#: Content type used when re-encoding an input image for the multipart upload.
_UPLOAD_MIME: Final = "image/png"


def _base_url(api_base: str | None) -> str:
    """Normalize the configured ``api_base`` into a URL with no trailing slash."""
    base = (api_base or _DEFAULT_API_BASE).strip().rstrip("/")
    return base or _DEFAULT_API_BASE


def _usage_from_payload(payload: dict[str, Any]) -> ImageUsage:
    """Build a fully-populated ``ImageUsage`` from an upstream payload.

    cliproxyapi (xAI) omits every token field, so each one defaults to 0 and the
    ``input_tokens_details`` sub-object is always materialized — that is what
    the strict ``ImageResponse`` validation requires.
    """
    raw = payload.get("usage") or {}
    if not isinstance(raw, dict):
        raw = {}
    details = raw.get("input_tokens_details")
    if not isinstance(details, dict):
        details = {}
    return ImageUsage(
        input_tokens=int(raw.get("input_tokens") or 0),
        input_tokens_details=ImageUsageInputTokensDetails(
            image_tokens=int(details.get("image_tokens") or 0),
            text_tokens=int(details.get("text_tokens") or 0),
        ),
        output_tokens=int(raw.get("output_tokens") or 0),
        total_tokens=int(raw.get("total_tokens") or 0),
    )


def _cost_from_payload(payload: dict[str, Any]) -> float | None:
    """Convert xAI's ``cost_in_usd_ticks`` into USD, or ``None`` when absent."""
    raw = payload.get("usage") or {}
    if not isinstance(raw, dict):
        return None
    ticks = raw.get("cost_in_usd_ticks")
    if ticks is None:
        return None
    try:
        return float(ticks) / TICKS_PER_USD
    except (TypeError, ValueError):
        return None


def _image_objects(payload: dict[str, Any]) -> list[ImageObject]:
    """Map the upstream ``data`` array onto LiteLLM ``ImageObject`` entries."""
    out: list[ImageObject] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        if item.get("b64_json"):
            out.append(ImageObject(b64_json=item["b64_json"]))
        elif item.get("url"):
            out.append(ImageObject(url=item["url"]))
    return out


def _to_response(payload: dict[str, Any], model_response: ImageResponse) -> ImageResponse:
    """Assemble the ``ImageResponse`` LiteLLM expects, with normalized usage."""
    images = _image_objects(payload)
    if not images:
        raise ValueError("cliproxyapi returned no image data")

    response = ImageResponse(
        created=int(payload.get("created") or 0),
        data=images,
        usage=_usage_from_payload(payload),
    )
    response._hidden_params = dict(getattr(model_response, "_hidden_params", None) or {})
    # Preserve provider passthrough fields the OpenAI payload may carry.
    for key in ("background", "output_format", "quality", "size"):
        if payload.get(key) is not None:
            response._hidden_params[key] = payload[key]

    cost = _cost_from_payload(payload)
    if cost is not None:
        # SpendLogs prefer this over a price-table lookup, so the ledger records
        # xAI's own number rather than a placeholder catalog price.
        response._hidden_params["response_cost"] = cost
    return response


def _as_bytes(image: Any) -> bytes:
    """Normalize one entry of the ``image`` argument to raw bytes.

    LiteLLM accepts ``bytes``, a file-like object, a path, or a
    ``(filename, file, content_type)`` tuple; multipart upload needs bytes.
    """
    if isinstance(image, tuple):
        image = image[1] if len(image) > 1 else image[0]
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if hasattr(image, "read"):
        data = image.read()
        if isinstance(data, str):
            data = base64.b64decode(data)
        return bytes(data)
    if isinstance(image, (str, bytes)):
        with open(image, "rb") as fh:
            return fh.read()
    raise ValueError(f"unsupported image input type: {type(image)!r}")


def _as_png_upload(blob: bytes, index: int) -> tuple[str, bytes, str]:
    """Return a multipart ``(filename, content, mime)`` triple.

    Upstream accepts the original bytes; PNG is only a normalization fallback
    when Pillow is unavailable, so a missing optional dep never breaks the call.
    """
    try:
        from PIL import Image  # noqa: PLC0415 — optional, mirrors other adapters

        with Image.open(io.BytesIO(blob)) as im:
            if (im.format or "").upper() == "PNG":
                return (f"image-{index}.png", blob, _UPLOAD_MIME)
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            return (f"image-{index}.png", buf.getvalue(), _UPLOAD_MIME)
    except Exception:
        return (f"image-{index}.png", blob, _UPLOAD_MIME)


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def _post_json(
    url: str,
    body: dict[str, Any],
    api_key: str | None,
    timeout: float,
    client: AsyncHTTPHandler | None,
) -> dict[str, Any]:
    """POST a JSON body and return the decoded payload."""
    if client is not None:
        resp = await client.post(url, json=body, headers=_auth_headers(api_key), timeout=timeout)
    else:
        async with httpx.AsyncClient() as http:
            resp = await http.post(url, json=body, headers=_auth_headers(api_key), timeout=timeout)
    if resp.status_code >= 400:
        raise ValueError(f"cliproxyapi image request failed {resp.status_code}: {resp.text[:300]}")
    return resp.json()


async def _post_multipart(
    url: str,
    data: dict[str, Any],
    files: list[tuple[str, tuple[str, bytes, str]]],
    api_key: str | None,
    timeout: float,
    client: AsyncHTTPHandler | None,
) -> dict[str, Any]:
    """POST a multipart form (image edits) and return the decoded payload."""
    if client is not None:
        resp = await client.post(url, data=data, files=files, headers=_auth_headers(api_key), timeout=timeout)
    else:
        async with httpx.AsyncClient() as http:
            resp = await http.post(url, data=data, files=files, headers=_auth_headers(api_key), timeout=timeout)
    if resp.status_code >= 400:
        raise ValueError(f"cliproxyapi image request failed {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _request_options(optional_params: dict[str, Any] | None) -> dict[str, Any]:
    """Pull the OpenAI image params LiteLLM forwards via ``optional_params``.

    xAI expects a pixel ``size`` (mapped to the nearest supported bucket) and
    rejects unknown keys, so only the documented fields are forwarded.
    """
    params = optional_params or {}
    out: dict[str, Any] = {}
    for key in ("n", "size", "quality", "response_format", "user"):
        value = params.get(key)
        if value is not None:
            out[key] = value
    return out


class GrokImageLLM(CustomLLM):
    """Image generation/editing backed by cliproxyapi's xAI Grok Imagine models."""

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
        client: AsyncHTTPHandler | None = None,
    ) -> ImageResponse:
        body: dict[str, Any] = {"model": model, "prompt": prompt}
        body.update(_request_options(optional_params))
        payload = await _post_json(
            f"{_base_url(api_base)}/images/generations",
            body,
            api_key,
            timeout or _DEFAULT_TIMEOUT_S,
            client,
        )
        return _to_response(payload, model_response or ImageResponse())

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
        client: AsyncHTTPHandler | None = None,
    ) -> ImageResponse:
        blobs = image if isinstance(image, list) else [image]
        files = [
            ("image", _as_png_upload(_as_bytes(blob), index)) for index, blob in enumerate(blobs) if blob is not None
        ]
        if not files:
            raise ValueError("image edit requires at least one input image")

        data: dict[str, Any] = {"model": model, "prompt": prompt}
        data.update(_request_options(optional_params))
        payload = await _post_multipart(
            f"{_base_url(api_base)}/images/edits",
            data,
            files,
            api_key,
            timeout or _DEFAULT_TIMEOUT_S,
            client,
        )
        return _to_response(payload, model_response or ImageResponse())

    # Sync variants: the proxy always calls the async methods, but CustomLLM
    # declares both, and leaving them unimplemented would raise at import time.
    def image_generation(
        self,
        model: str,
        prompt: str,
        api_key: str | None = None,
        api_base: str | None = None,
        model_response: ImageResponse | None = None,
        optional_params: dict[str, Any] | None = None,
        logging_obj: Any = None,
        timeout: float | None = None,
        client: HTTPHandler | None = None,
    ) -> ImageResponse:
        raise NotImplementedError("Grok image generation is async-only")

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
        client: HTTPHandler | None = None,
    ) -> ImageResponse:
        raise NotImplementedError("Grok image editing is async-only")


grok_image_instance: Final = GrokImageLLM()
