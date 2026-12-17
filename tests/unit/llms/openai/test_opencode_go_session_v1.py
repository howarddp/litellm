import hashlib
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openai.common_utils import with_opencode_go_session

_GO: Final = "https://opencode.ai/inference/go/openai/v1"
_NON_GO: Final = "https://api.openai.com/v1"
_SESSION_HEADER: Final = "x-opencode-session"
_CALLER_SESSION: Final = "prod/team/workspace/test-conversation"
_EXPECTED: Final = hashlib.sha256(_CALLER_SESSION.encode()).hexdigest()


@pytest.mark.parametrize(
    "url",
    (
        "http://opencode.ai/inference/go/openai/v1",
        "https://opencode.ai:8443/inference/go/openai/v1",
        "https://opencode.ai.example/inference/go/openai/v1",
        "https://opencode.ai@proxy.example/inference/go/openai/v1",
        "https://opencode.ai/inference/openai/v1/responses",
        "https://opencode.ai/inference/go/openai/v10/responses",
        "https://opencode.ai/inference/go/openai/v1/responses?other=1",
        "https://[malformed",
    ),
)
def test_other_targets_do_not_get_go_header(url: str) -> None:
    headers: Final = {"X-Session-ID": _CALLER_SESSION}
    assert with_opencode_go_session(url, headers) == headers
    assert headers == {"X-Session-ID": _CALLER_SESSION}


def test_consistent_namespace_and_explicit_header_precedence() -> None:
    headers: Final = {"X-Session-ID": _CALLER_SESSION}
    assert with_opencode_go_session(_GO + "/", headers)[_SESSION_HEADER] == _EXPECTED
    assert with_opencode_go_session(_GO + "/responses", headers)[_SESSION_HEADER] == _EXPECTED
    assert with_opencode_go_session(_GO, {"x-session-id": "bot/other"})[_SESSION_HEADER] != _EXPECTED
    assert with_opencode_go_session(_GO, {"x-session-id": " "}) == {"x-session-id": " "}
    assert with_opencode_go_session(_GO, {}) == {}
    explicit: Final = {**headers, "X-OpenCode-Session": "existing"}
    assert with_opencode_go_session(_GO, explicit) == explicit
    assert (
        with_opencode_go_session(_GO, headers, get_default_headers=lambda: {"X-OpenCode-Session": "sdk-default"})
        == headers
    )
    assert headers == {"X-Session-ID": _CALLER_SESSION}


def _wire_response(protocol: str, stream: bool) -> httpx.Response:
    if protocol == "responses":
        payload = {
            "id": "resp_go_wire",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "muse-ember-1.1",
            "output": [],
            "usage": {
                "input_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 1,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 3,
            },
        }
        event = {"type": "response.completed", "sequence_number": 1, "response": payload}
        wire = f"data: {json.dumps(event)}\n\n"
    else:
        payload = {
            "id": "chatcmpl_go_wire",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-v4.1-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
        event = {
            **payload,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }
        wire = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"
    if stream:
        return httpx.Response(200, content=wire, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", (_GO, _NON_GO))
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("protocol", ("chat", "responses"))
async def test_session_header_on_actual_outbound_request(
    monkeypatch: pytest.MonkeyPatch, base_url: str, is_async: bool, stream: bool, protocol: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/muse-ember-1.1",
        {"litellm_provider": "openai", "mode": "responses", "supports_native_streaming": True},
    )
    user_headers: Final = {"X-Session-ID": _CALLER_SESSION}
    common: Final = {
        "api_base": base_url,
        "api_key": "sk-test",
        "stream": stream,
        "extra_headers": user_headers,
    }
    path: Final = "/responses" if protocol == "responses" else "/chat/completions"
    with respx.mock() as mock:
        route: Final = mock.post(base_url + path).mock(return_value=_wire_response(protocol, stream))
        if protocol == "responses":
            if is_async:
                result = await litellm.aresponses(model="openai/muse-ember-1.1", input="hi", **common)
            else:
                result = litellm.responses(model="openai/muse-ember-1.1", input="hi", **common)
        else:
            messages = [{"role": "user", "content": "hi"}]
            if is_async:
                result = await litellm.acompletion(model="openai/deepseek-v4.1-flash", messages=messages, **common)
            else:
                result = litellm.completion(model="openai/deepseek-v4.1-flash", messages=messages, **common)
        if stream:
            chunks = [chunk async for chunk in result] if is_async else list(result)
            assert chunks
        assert route.call_count == 1
        sent: Final = route.calls.last.request
        assert bool(json.loads(sent.content).get("stream")) is stream
        assert sent.headers.get(_SESSION_HEADER) == (_EXPECTED if base_url == _GO else None)
        assert sent.headers["x-session-id"] == _CALLER_SESSION
        assert _SESSION_HEADER not in user_headers


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("target", ("https://other.example/response", "https://opencode.ai/console"))
async def test_response_redirect_does_not_send_derived_header(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, target: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=False) as mock:
        first: Final = mock.post(_GO + "/responses").mock(
            return_value=httpx.Response(307, headers={"location": target})
        )
        second: Final = mock.post(target).mock(return_value=_wire_response("responses", False))
        options: Final = {"api_base": _GO, "api_key": "sk-test", "extra_headers": {"x-session-id": _CALLER_SESSION}}
        with pytest.raises(litellm.APIError) as caught:
            if is_async:
                await litellm.aresponses(model="openai/muse-ember-1.1", input="hi", **options)
            else:
                litellm.responses(model="openai/muse-ember-1.1", input="hi", **options)
        assert first.call_count == 1
        assert first.calls.last.request.headers[_SESSION_HEADER] == _EXPECTED
        assert caught.value.status_code == 307
        assert second.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("session_value", (_CALLER_SESSION, _CALLER_SESSION.encode("ascii")), ids=("text", "bytes"))
async def test_response_accepts_text_and_byte_session_ids(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, session_value: str | bytes
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    options: Final = {"api_base": _GO, "api_key": "sk-test", "extra_headers": {"x-session-id": session_value}}
    with respx.mock() as mock:
        route: Final = mock.post(_GO + "/responses").mock(return_value=_wire_response("responses", False))
        if is_async:
            await litellm.aresponses(model="openai/muse-ember-1.1", input="hi", **options)
        else:
            litellm.responses(model="openai/muse-ember-1.1", input="hi", **options)
        sent: Final = route.calls.last.request.headers
        assert sent["x-session-id"] == _CALLER_SESSION
        assert sent[_SESSION_HEADER] == _EXPECTED


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_response_preserves_explicit_http_client_header(monkeypatch: pytest.MonkeyPatch, is_async: bool) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    handler: Final = AsyncHTTPHandler() if is_async else HTTPHandler()
    handler.client.headers["X-OpenCode-Session"] = "set-by-caller"
    options: Final = {
        "api_base": _GO,
        "api_key": "sk-test",
        "extra_headers": {"x-session-id": _CALLER_SESSION},
        "client": handler,
    }
    try:
        with respx.mock() as mock:
            route: Final = mock.post(_GO + "/responses").mock(return_value=_wire_response("responses", False))
            if is_async:
                await litellm.aresponses(model="openai/muse-ember-1.1", input="hi", **options)
            else:
                litellm.responses(model="openai/muse-ember-1.1", input="hi", **options)
            assert route.calls.last.request.headers.get_list(_SESSION_HEADER) == ["set-by-caller"]
            assert handler.client.headers[_SESSION_HEADER] == "set-by-caller"
    finally:
        if isinstance(handler, AsyncHTTPHandler):
            await handler.client.aclose()
        else:
            handler.client.close()
