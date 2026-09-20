"""BaoBao custom image provider for Agnes (Sapiens AI -- apihub.agnes-ai.com).

Why this exists
---------------
Agnes is OpenAI-shaped but diverges in three ways the built-in OpenAI image
path cannot express:

1. **There is no ``/v1/images/edits``.** Text-to-image and image-to-image are
   both served by ``/v1/images/generations``; an edit is a generation that
   carries its input frames in ``extra_body.image`` as a data-URI array. The
   built-in path posts multipart to ``/images/edits``, which Agnes does not
   have.
2. **``n`` must be 1.** Any other value is rejected outright with HTTP 400
   ``"n must be 1"``, so forwarding a caller's ``n=3`` fails the whole request
   instead of returning three images. This handler repeats the call instead --
   the same thing ``image_core/providers/agnes.py`` does on the BYOK path, so
   routing a model through the gateway does not silently lose ``n``.
3. **There is no ``usage`` object at all**, while ``ImageResponse`` validates
   ``ImageUsage`` strictly (``input_tokens``, ``input_tokens_details``,
   ``output_tokens``, ``total_tokens`` are all required).

Verified against the live API on 2026-09-20 (``agnes-image-2.1-flash``).
Generation and edit both answer::

    {"data": [{"url": ..., "b64_json": ..., "revised_prompt": ...}],
     "created": ..., "task_id": ...}

with no ``usage`` and no cost field of any kind. ``response_format`` is
honoured both top-level and inside ``extra_body``; it is sent nested here so
every Agnes-specific field of an edit body lives in one place. Omitted
entirely, Agnes defaults to ``url``.

No cost is reported: Agnes returns none, and BaoBao deliberately records zero
for these models (decided 2026-09-20), so spend falls back to the configured
price rather than a fabricated number.

Routing note: LiteLLM resolves a model name to one *provider*, and a provider
serves both image operations -- so a model that opts into this handler uses it
for generation *and* editing, and both are implemented here.

Deployment
----------
Registered from ``config.yaml`` via::

    litellm_params:
      model: "agnes-image/agnes-image-2.1-flash"
      api_base: "https://apihub.agnes-ai.com/v1"
      api_key: os.environ/AGNES_API_KEY

    litellm_settings:
      custom_provider_map:
      - {"provider": "agnes-image", "custom_handler": agnes_image_handler.agnes_image_instance}

``get_instance_fn`` resolves the dotted path relative to the config file's
directory, so this module must sit next to ``config.yaml`` (``/app`` in the
container).

The request/response plumbing below deliberately mirrors
``grok_image_handler`` rather than sharing a module with it: the two handlers
are deployed as loose files next to ``config.yaml``, so a shared third module
would add deployment surface and make each provider depend on the other being
present. Extract one when a third image provider arrives.
"""

from __future__ import annotations

import base64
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

#: The provider name registered in ``litellm_settings.custom_provider_map`` and
#: used as the model prefix, e.g. ``agnes-image/agnes-image-2.1-flash``.
AGNES_PROVIDER: Final = "agnes-image"

_DEFAULT_API_BASE: Final = "https://apihub.agnes-ai.com/v1"
#: Both operations are slow (i2i measured between 13s and 31s) and the vendor
#: guidance suggests a 60-360s client timeout, so we sit at the top of that band.
_DEFAULT_TIMEOUT_S: Final = 360.0
#: Agnes serves text-to-image and image-to-image from this one endpoint.
_IMAGES_PATH: Final = "/images/generations"

#: Data-URI media types Agnes accepts, keyed by the magic bytes that identify
#: them. Mislabelling an input would be silently wrong, and the container has no
#: guaranteed image library, so the few formats in play are sniffed directly.
_MAGIC: Final = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


def _base_url(api_base: str | None) -> str:
    """Normalize the configured ``api_base`` into a URL with no trailing slash."""
    base = (api_base or _DEFAULT_API_BASE).strip().rstrip("/")
    return base or _DEFAULT_API_BASE


def _zero_usage() -> ImageUsage:
    """Agnes reports no usage, but ``ImageResponse`` requires a complete one.

    Every field is zero on purpose: fabricating token counts would put invented
    numbers into SpendLogs. Cost for these models is recorded as zero by
    decision, so there is nothing to carry over from the payload.
    """
    return ImageUsage(
        input_tokens=0,
        input_tokens_details=ImageUsageInputTokensDetails(image_tokens=0, text_tokens=0),
        output_tokens=0,
        total_tokens=0,
    )


def _image_objects(payload: dict[str, Any]) -> list[ImageObject]:
    """Map one upstream ``data`` array onto LiteLLM ``ImageObject`` entries.

    Agnes always returns both keys and blanks the unused one, so emptiness --
    not absence -- decides which representation was actually sent.
    """
    out: list[ImageObject] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        if item.get("b64_json"):
            out.append(ImageObject(b64_json=item["b64_json"]))
        elif item.get("url"):
            out.append(ImageObject(url=item["url"]))
    return out


def _to_response(payloads: list[dict[str, Any]], model_response: ImageResponse) -> ImageResponse:
    """Fold one call per requested image into a single ``ImageResponse``."""
    images = [obj for payload in payloads for obj in _image_objects(payload)]
    if not images:
        raise ValueError("Agnes returned no image data")

    response = ImageResponse(
        created=int(payloads[0].get("created") or 0),
        data=images,
        usage=_zero_usage(),
    )
    response._hidden_params = dict(getattr(model_response, "_hidden_params", None) or {})
    return response


def _as_bytes(image: Any) -> bytes:
    """Normalize one entry of the ``image`` argument to raw bytes.

    LiteLLM accepts ``bytes``, a file-like object, a path, or a
    ``(filename, file, content_type)`` tuple; Agnes needs base64 either way.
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


def _data_uri(blob: bytes) -> str:
    """Encode input bytes the way Agnes expects an ``extra_body.image`` entry."""
    mime = next((m for magic, m in _MAGIC if blob.startswith(magic)), None)
    if mime is None and blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        mime = "image/webp"
    return f"data:{mime or 'image/png'};base64,{base64.b64encode(blob).decode()}"


def _repeat_count(optional_params: dict[str, Any] | None) -> int:
    """How many Agnes calls one request needs -- Agnes only ever returns one image."""
    try:
        return max(1, int((optional_params or {}).get("n") or 1))
    except (TypeError, ValueError):
        return 1


def _build_body(
    model: str,
    prompt: str,
    optional_params: dict[str, Any] | None,
    images: list[bytes] | None = None,
) -> dict[str, Any]:
    """Build one Agnes request body.

    Only the parameters Agnes is known to accept are forwarded. ``n`` is
    deliberately never sent (it must be 1, and the caller's value is honoured by
    repeating the call); ``quality`` and ``user`` are left out because Agnes
    rejects unknown keys and neither has been verified against it.
    """
    params = optional_params or {}
    body: dict[str, Any] = {"model": model, "prompt": prompt}
    if params.get("size"):
        body["size"] = params["size"]

    extra: dict[str, Any] = {}
    if params.get("response_format"):
        extra["response_format"] = params["response_format"]
    if images:
        extra["image"] = [_data_uri(blob) for blob in images]
    if extra:
        body["extra_body"] = extra
    return body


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
        raise ValueError(f"Agnes image request failed {resp.status_code}: {resp.text[:300]}")
    return resp.json()


class AgnesImageLLM(CustomLLM):
    """Image generation/editing backed by Agnes' single generations endpoint."""

    async def _run(
        self,
        body: dict[str, Any],
        api_key: str | None,
        api_base: str | None,
        count: int,
        timeout: float | None,
        client: AsyncHTTPHandler | None,
        model_response: ImageResponse | None,
    ) -> ImageResponse:
        url = f"{_base_url(api_base)}{_IMAGES_PATH}"
        # ponytail: sequential because Agnes is the slow part and n is small in
        # practice; parallelise only if a measured n>1 latency complaint appears
        # and Agnes is confirmed not to rate-limit concurrent calls.
        payloads = [await _post_json(url, body, api_key, timeout or _DEFAULT_TIMEOUT_S, client) for _ in range(count)]
        return _to_response(payloads, model_response or ImageResponse())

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
        return await self._run(
            _build_body(model, prompt, optional_params),
            api_key,
            api_base,
            _repeat_count(optional_params),
            timeout,
            client,
            model_response,
        )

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
        images = [_as_bytes(blob) for blob in blobs if blob is not None]
        if not images:
            raise ValueError("image edit requires at least one input image")

        return await self._run(
            _build_body(model, prompt, optional_params, images=images),
            api_key,
            api_base,
            _repeat_count(optional_params),
            timeout,
            client,
            model_response,
        )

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
        raise NotImplementedError("Agnes image generation is async-only")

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
        raise NotImplementedError("Agnes image editing is async-only")


agnes_image_instance: Final = AgnesImageLLM()
