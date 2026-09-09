"""Offline acceptance of the exact temporary V4.1 route (no API calls)."""

import copy

import pytest

import litellm
from litellm.llms.deepseek.chat.transformation import DeepSeekChatConfig

MODEL = "deepseek-v4.1-flash-expires-on-0910"
IMAGE = "data:image/png;base64,iVBORw0KGgo="


@pytest.fixture
def v41_router(monkeypatch):
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    return litellm.Router(
        model_list=[
            {
                "model_name": MODEL,
                "litellm_params": {
                    "model": "deepseek/" + MODEL,
                    "api_base": "https://api.deepseek.com/v1",
                    "api_key": "offline-test-not-a-real-key",
                },
                "model_info": {
                    "id": "v41-offline-acceptance",
                    "mode": "chat",
                    "supports_vision": True,
                    "supports_function_calling": True,
                    "input_cost_per_token": 0.44e-6,
                    "output_cost_per_token": 1.32e-6,
                    "cache_read_input_token_cost": 0.014e-6,
                },
            }
        ],
        fallbacks=[{MODEL: []}],
    )


def image_message():
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe the picture."},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ],
    }


def test_exact_v41_router_registers_vision(v41_router):
    assert litellm.supports_vision(model=MODEL, custom_llm_provider="deepseek")
    assert v41_router.fallbacks == [{MODEL: []}]


def test_exact_v41_sync_transform_preserves_image(v41_router):
    message = image_message()
    body = DeepSeekChatConfig().transform_request(
        model=MODEL,
        messages=[copy.deepcopy(message)],
        optional_params={"thinking": {"type": "disabled"}},
        litellm_params={},
        headers={},
    )
    assert body["messages"][0]["content"] == message["content"]
    assert body["thinking"] == {"type": "disabled"}


@pytest.mark.asyncio
async def test_exact_v41_async_transform_preserves_image(v41_router):
    message = image_message()
    body = await DeepSeekChatConfig().async_transform_request(
        model=MODEL,
        messages=[copy.deepcopy(message)],
        optional_params={"thinking": {"type": "disabled"}},
        litellm_params={},
        headers={},
    )
    assert body["messages"][0]["content"] == message["content"]
    assert body["thinking"] == {"type": "disabled"}
