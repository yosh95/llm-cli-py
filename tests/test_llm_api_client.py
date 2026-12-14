"""Tests for the OpenAI-compatible API client (request body and response parsing)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from llm_cli_py.models import Message, Role, ToolSchema
from llm_cli_py.utils.http import HttpError
from tests.conftest import completion, make_client, tool_call


def _tool_call(arguments: str = '{"code": "print(1)"}') -> dict:
    return tool_call("call_1", "execute_python", arguments)


def test_request_targets_chat_completions_with_the_prompt_and_tools() -> None:
    client = make_client("gpt-4o")
    schema = ToolSchema(name="execute_python", description="Run Python", parameters={"type": "object"})

    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion("Answer")) as post:
        result = client.send("hello", [schema])

    url, body = post.call_args.args[0], post.call_args.args[1]
    assert url == "https://api.example.invalid/v1/chat/completions"
    assert body["model"] == "gpt-4o"
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["tools"][0]["function"]["name"] == "execute_python"
    assert "stream" not in body
    assert post.call_args.kwargs["api_key"] == "k"
    assert result.text == "Answer"


def test_without_instructions_the_conversation_starts_empty() -> None:
    """No ``LLM_CLI.md`` means no system message: the first request is the user turn alone."""
    client = make_client()

    assert client.state.conversation == []

    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion("ok")) as post:
        first = client.send("hello", [])

    message = client.state.conversation[0]
    assert (message.role.value, message.content) == ("user", "hello")
    assert post.call_args.args[1]["messages"] == [{"role": "user", "content": "hello"}]
    assert first.text == "ok"


def test_thinking_is_left_to_the_model_by_default() -> None:
    """Nothing is sent that would turn thinking off unless it was asked for."""
    client = make_client()

    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion("ok")) as post:
        client.send("hello", [])

    assert "reasoning_effort" not in post.call_args.args[1]


def test_no_thinking_asks_for_no_reasoning_in_every_request() -> None:
    """The flag is one body field, sent with each request of the run.

    ``reasoning_effort`` is the OpenAI field for this and ``"none"`` is its "do
    not think" value: Ollama's OpenAI-compatible endpoint reads it as
    ``think: false``. It rides along beside the model and messages, so a second
    turn asks for the same thing the first one did.
    """
    client = make_client(no_thinking=True)

    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion("ok")) as post:
        client.send("hello", [])
        client.send("again", [])

    assert [c.args[1]["reasoning_effort"] for c in post.call_args_list] == ["none", "none"]
    # Still an ordinary request otherwise: the model is named, tools offered.
    assert post.call_args.args[1]["model"] == "m"
    assert client.state.conversation[-1].content == "ok"


def test_the_answer_is_recorded_in_the_conversation() -> None:
    client = make_client()
    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion("Hi there")):
        client.send("hello", [])

    assert [(m.role.value, m.content) for m in client._state.conversation] == [
        ("user", "hello"),
        ("assistant", "Hi there"),
    ]


def test_tool_calls_are_parsed_and_replayed_as_json_strings() -> None:
    client = make_client()
    with patch("llm_cli_py.providers.llm_api.post_json", return_value=completion(None, [_tool_call()])):
        result = client.send("run it", [])

    (tc,) = result.tool_calls
    assert (tc.id, tc.name, tc.arguments, tc.parse_error) == (
        "call_1",
        "execute_python",
        {"code": "print(1)"},
        None,
    )
    calls = client._state.conversation[-1].tool_calls
    assert calls is not None and calls[0]["function"]["arguments"] == '{"code": "print(1)"}'


def test_unparseable_tool_arguments_are_reported_as_a_parse_error() -> None:
    client = make_client()
    with patch(
        "llm_cli_py.providers.llm_api.post_json",
        return_value=completion(None, [_tool_call('{"code": "pri')]),
    ):
        result = client.send("run it", [])

    (tc,) = result.tool_calls
    assert tc.arguments == {} and tc.parse_error == '{"code": "pri'


def test_a_failing_request_propagates_the_http_error() -> None:
    client = make_client()
    with (
        patch("llm_cli_py.providers.llm_api.post_json", side_effect=HttpError("401 Client Error")),
        pytest.raises(HttpError),
    ):
        client.send("hello", [])


def test_tool_result_messages_use_the_openai_shape() -> None:
    client = make_client()
    client._state.conversation = [Message(role=Role.TOOL, content="42", tool_call_id="call_1")]
    assert client._build_messages() == [{"role": "tool", "tool_call_id": "call_1", "content": "42"}]
