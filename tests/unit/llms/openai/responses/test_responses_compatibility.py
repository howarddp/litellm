"""OpenAI-compatible Responses payloads: missing fields versus explicitly invalid values."""

import time
from unittest.mock import MagicMock

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.types.llms.openai import ResponsesAPIResponse


def _make_logging_obj(stream: bool) -> LitellmLogging:
    return LitellmLogging(
        model="openai/codex-mini-latest",
        messages=[{"role": "user", "content": "Hey"}],
        stream=stream,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="test-123",
        function_id="test-fn",
    )


def test_get_assembled_streaming_response_normalizes_dict_responses_api_payload():
    import datetime

    from litellm.types.llms.openai import ResponseCompletedEvent, ResponsesAPIResponse

    logging_obj = _make_logging_obj(stream=True)
    result = ResponseCompletedEvent.model_construct(
        type="response.completed",
        response={
            "id": "resp-dict",
            "output": [],
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
            },
        },
    )

    assembled = logging_obj._get_assembled_streaming_response(
        result=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )

    assert isinstance(assembled, ResponsesAPIResponse)
    assert assembled.created_at > 0
    assert isinstance(assembled.usage, dict)
    assert assembled.usage["prompt_tokens"] == 11
    assert assembled.usage["completion_tokens"] == 7


@pytest.mark.parametrize(
    "event_cls, event_type",
    [
        ("ResponseCompletedEvent", "response.completed"),
        ("ResponseIncompleteEvent", "response.incomplete"),
        ("ResponseFailedEvent", "response.failed"),
    ],
)
def test_get_assembled_streaming_response_normalizes_sparse_terminal_payload(event_cls, event_type):
    """Provider-compatible terminal events may omit output from their response payload."""
    import datetime
    import importlib

    from litellm.types.llms.openai import ResponsesAPIResponse

    openai_types = importlib.import_module("litellm.types.llms.openai")
    EventClass = getattr(openai_types, event_cls)
    logging_obj = _make_logging_obj(stream=True)
    result = EventClass.model_construct(
        type=event_type,
        response={
            "id": "resp-sparse-terminal",
            "created_at": 1_786_689_290,
        },
    )

    assembled = logging_obj._get_assembled_streaming_response(
        result=result,
        start_time=datetime.datetime.now(),
        end_time=datetime.datetime.now(),
        is_async=True,
        streaming_chunks=[],
    )

    assert isinstance(assembled, ResponsesAPIResponse)
    assert assembled.created_at == 1_786_689_290
    assert assembled.output == []
    assert assembled.usage is None


def test_get_assembled_streaming_response_rejects_explicit_null_output():
    """A present but null output remains an invalid provider payload."""
    import datetime

    from pydantic import ValidationError

    from litellm.types.llms.openai import ResponseCompletedEvent

    logging_obj = _make_logging_obj(stream=True)
    result = ResponseCompletedEvent.model_construct(
        type="response.completed",
        response={
            "id": "resp-null-output",
            "created_at": 1_786_689_290,
            "output": None,
        },
    )

    with pytest.raises(ValidationError):
        logging_obj._get_assembled_streaming_response(
            result=result,
            start_time=datetime.datetime.now(),
            end_time=datetime.datetime.now(),
            is_async=True,
            streaming_chunks=[],
        )


def test_translate_responses_chunk_allows_empty_function_argument_delta():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    tool_call_index_map: dict[int, int] = {}
    empty_result = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_123",
            "output_index": 2,
            "delta": "",
            "sequence_number": 11,
        },
        tool_call_index_map=tool_call_index_map,
    )
    argument_result = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_123",
            "output_index": 2,
            "delta": '{"path":"index.html"}',
            "sequence_number": 12,
        },
        tool_call_index_map=tool_call_index_map,
    )

    empty_tool_call = empty_result.choices[0].delta.tool_calls[0]
    argument_tool_call = argument_result.choices[0].delta.tool_calls[0]
    assert empty_tool_call.index == 0
    assert empty_tool_call.function.arguments == ""
    assert argument_tool_call.index == 0
    assert argument_tool_call.function.arguments == '{"path":"index.html"}'
    assert tool_call_index_map == {2: 0}


def test_translate_responses_chunk_rejects_missing_function_argument_delta():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    with pytest.raises(ValueError, match="Invalid function argument delta"):
        OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_123",
                "output_index": 2,
                "sequence_number": 11,
            }
        )


class TestOpenAIResponsesAPIConfig:
    def setup_method(self):
        self.config = OpenAIResponsesAPIConfig()
        self.model = "gpt-4o"
        self.logging_obj = MagicMock()

    def test_transform_response_api_response_defaults_missing_created_at(self):
        raw_response = httpx.Response(
            status_code=200,
            json={
                "id": "resp_missing_created_at",
                "model": self.model,
                "object": "response",
                "output": [],
                "status": "completed",
            },
        )
        before = int(time.time())

        result = self.config.transform_response_api_response(
            model=self.model,
            raw_response=raw_response,
            logging_obj=self.logging_obj,
        )

        assert before <= result.created_at <= int(time.time())

    def test_transform_compact_response_api_response_defaults_missing_created_at(self):
        raw_response = httpx.Response(
            status_code=200,
            json={
                "id": "resp_compact_missing_created_at",
                "model": self.model,
                "object": "response",
                "output": [],
                "status": "completed",
            },
        )
        before = int(time.time())

        result = self.config.transform_compact_response_api_response(
            raw_response=raw_response,
            logging_obj=self.logging_obj,
        )

        assert before <= result.created_at <= int(time.time())

    def test_transform_streaming_response_defaults_missing_created_at(self):
        completed_chunk = {
            "type": "response.completed",
            "response": {
                "id": "resp_stream_missing_created_at",
                "model": self.model,
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "total_tokens": 18,
                },
            },
        }
        before = int(time.time())

        result = self.config.transform_streaming_response(
            model=self.model,
            parsed_chunk=completed_chunk,
            logging_obj=self.logging_obj,
        )

        assert isinstance(result.response, ResponsesAPIResponse)
        assert before <= result.response.created_at <= int(time.time())
