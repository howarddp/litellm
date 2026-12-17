import hashlib
from contextlib import AsyncExitStack
from typing import Final, Literal

import httpx
import pytest
import respx
from openai import AsyncOpenAI, OpenAI

import litellm
from litellm.llms.openai.openai import OpenAIChatCompletion

_GO: Final = "https://opencode.ai/inference/go/openai/v1"
_CHAT: Final = f"{_GO}/chat/completions"
_MODEL: Final = "deepseek-v4.1-flash"
_SESSION_HEADER: Final = "x-opencode-session"
_SESSION_ID: Final = "test-chat-session"
_DERIVED: Final = hashlib.sha256(_SESSION_ID.encode()).hexdigest()
_EXPLICIT: Final = "caller-selected"


def _chat_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl_go_redirect",
            "object": "chat.completion",
            "created": 1,
            "model": _MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        },
    )


async def _complete(is_async: bool, extra_headers: dict[str, str], **kwargs: object) -> None:
    options = {
        "model": f"openai/{_MODEL}",
        "messages": [{"role": "user", "content": "hello"}],
        "api_base": _GO,
        "api_key": "sk-test",
        "extra_headers": extra_headers,
        **kwargs,
    }
    if is_async:
        await litellm.acompletion(**options)
    else:
        litellm.completion(**options)


@pytest.fixture(autouse=True)
def _use_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    # respx intercepts HTTPX's native transport, not an aiohttp network request.
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "client_session", None)
    monkeypatch.setattr(litellm, "aclient_session", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize("destination", ("https://opencode.ai/other/chat", "https://redirect.example/chat"))
@pytest.mark.parametrize("explicit", (False, True), ids=("derived", "explicit"))
async def test_go_chat_redirect_only_preserves_explicit_header(
    is_async: bool, destination: str, explicit: bool
) -> None:
    headers: Final = {"X-Session-ID": _SESSION_ID, **({"X-OpenCode-Session": _EXPLICIT} if explicit else {})}
    original: Final = headers.copy()
    with respx.mock(assert_all_called=True) as mock:
        first: Final = mock.post(_CHAT).mock(return_value=httpx.Response(307, headers={"location": destination}))
        second: Final = mock.post(destination).mock(return_value=_chat_response())
        await _complete(is_async, headers)

    assert first.call_count == second.call_count == 1
    first_request: Final = first.calls.last.request
    second_request: Final = second.calls.last.request
    assert first_request.headers.get(_SESSION_HEADER) == (_EXPLICIT if explicit else _DERIVED)
    assert second_request.headers.get(_SESSION_HEADER) == (_EXPLICIT if explicit else None)
    assert first_request.headers["x-session-id"] == second_request.headers["x-session-id"] == _SESSION_ID
    assert first_request.content == second_request.content
    assert headers == original


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))
async def test_go_chat_does_not_derive_when_redirect_arrives_at_exact_url(is_async: bool) -> None:
    with respx.mock(assert_all_called=True) as mock:
        first: Final = mock.post(_CHAT, params={"other": "1"}).mock(
            return_value=httpx.Response(307, headers={"location": _CHAT})
        )
        second: Final = mock.post(_CHAT).mock(return_value=_chat_response())
        sdk: Final = OpenAIChatCompletion().get_openai_client(is_async=is_async, api_key="sk-test", api_base=_GO)
        options: Final = {
            "model": _MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "extra_headers": {"X-Session-ID": _SESSION_ID},
            "extra_query": {"other": "1"},
        }
        if isinstance(sdk, AsyncOpenAI):
            await sdk.chat.completions.create(**options)
        else:
            assert isinstance(sdk, OpenAI)
            sdk.chat.completions.create(**options)

    assert first.call_count == second.call_count == 1
    assert _SESSION_HEADER not in first.calls.last.request.headers
    assert _SESSION_HEADER not in second.calls.last.request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize("client_kind", ("injected", "shared"))
async def test_go_chat_does_not_derive_on_caller_transport(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, client_kind: Literal["injected", "shared"]
) -> None:
    # Avoid reusing the cached, privately owned SDK from another test.
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", litellm.in_memory_llm_clients_cache.__class__())
    async with AsyncExitStack() as stack:
        sdk: OpenAI | AsyncOpenAI | None = None
        if is_async:
            async_http: Final = await stack.enter_async_context(httpx.AsyncClient(follow_redirects=True))
            transport: httpx.AsyncClient | httpx.Client = async_http
            if client_kind == "injected":
                sdk = AsyncOpenAI(api_key="sk-test", base_url=_GO, http_client=async_http)
            else:
                monkeypatch.setattr(litellm, "aclient_session", async_http)
        else:
            sync_http: Final = stack.enter_context(httpx.Client(follow_redirects=True))
            transport = sync_http
            if client_kind == "injected":
                sdk = OpenAI(api_key="sk-test", base_url=_GO, http_client=sync_http)
            else:
                monkeypatch.setattr(litellm, "client_session", sync_http)
        with respx.mock(assert_all_called=True) as mock:
            route: Final = mock.post(_CHAT).mock(return_value=_chat_response())
            await _complete(is_async, {"X-Session-ID": _SESSION_ID}, client=sdk)

        assert route.call_count == 1
        assert _SESSION_HEADER not in route.calls.last.request.headers
        assert not transport.event_hooks["request"]
