# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager

import pytest

from tests.config_utils import create_test_vllm_config
from vllm.entrypoints.openai.chat_completion.message_assembly import get_echo_content
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.cohere import CohereRenderer
from vllm.renderers.deepseek_v32 import DeepseekV32Renderer
from vllm.renderers.deepseek_v4 import DeepseekV4Renderer, DeepseekV41Renderer
from vllm.renderers.ergo import ErgoRenderer
from vllm.renderers.hf import HfRenderer
from vllm.renderers.hy_v4 import HYV4Renderer
from vllm.renderers.kimi_k3 import KimiK3Renderer
from vllm.renderers.mistral import MistralRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.params import ChatParams, RawChatParams
from vllm.renderers.qwen4 import Qwen4Renderer
from vllm.renderers.types import ChatTemplateConfig


# === Helpers ==================================================================


@contextmanager
def _make_online_renderer(renderer_cls):
    renderer = renderer_cls(create_test_vllm_config(), tokenizer=None)
    try:
        yield OnlineRenderer(renderer.model_config, renderer, request_logger=None)
    finally:
        renderer.shutdown()


def _make_request(role="assistant", **kwargs):
    return ChatCompletionRequest(
        messages=[{"role": role, "content": "prefix"}], **kwargs
    )


def _call_role_and_echo(renderer_cls, request, response_role="bot"):
    with _make_online_renderer(renderer_cls) as online:
        role = online.get_chat_response_role(request, response_role)
        return role, get_echo_content(request.messages, role)


# === Continuation flags =======================================================


class TestChatContinuationFlags:
    """Explicit flags override defaults. Implicit defaults stay out of kwargs."""

    def test_implicit_flags_do_not_change_template_kwargs(self, make_renderer) -> None:
        request = RawChatParams(chat_template_kwargs=None)
        resolved = make_renderer().resolve_chat_params(request)

        assert isinstance(resolved, ChatParams)
        assert resolved.chat_template_kwargs == {}
        assert resolved.add_generation_prompt is True
        assert resolved.continue_final_message is False
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert "add_generation_prompt" not in kwargs
        assert "continue_final_message" not in kwargs

    @pytest.mark.parametrize(("override", "expected"), [(None, True), (False, False)])
    def test_request_flag_inherits_only_when_unset(
        self, make_renderer, override, expected
    ):
        config = ChatTemplateConfig(
            default_chat_template_kwargs={
                "add_generation_prompt": True,
                "continue_final_message": True,
            }
        )
        renderer = make_renderer(chat_template_config=config)
        overrides = {"add_generation_prompt": False, "continue_final_message": override}
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_kwargs=overrides)
        )

        assert resolved.add_generation_prompt is False
        assert resolved.continue_final_message is expected
        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["add_generation_prompt"] is False
        assert kwargs["continue_final_message"] is expected
        assert overrides["continue_final_message"] is override

    def test_both_flags_true_raises_validation_error(self):
        with pytest.raises(VLLMValidationError, match="Cannot set both"):
            _make_request(add_generation_prompt=True, continue_final_message=True)


# === Response role and echo ===================================================


class TestResponseRole:
    """Continuation selects the last role. Echo includes only matching content."""

    def test_default_flags_use_configured_role(self):
        assert _call_role_and_echo(DeepseekV32Renderer, _make_request()) == ("bot", "")

    def test_default_response_role_echoes_closed_assistant_message(self):
        request = _make_request(
            add_generation_prompt=False, continue_final_message=False, echo=True
        )
        role, echo = _call_role_and_echo(
            DeepseekV32Renderer, request, response_role="assistant"
        )
        assert (role, echo) == ("assistant", "prefix")

    @pytest.mark.parametrize(
        "chat_request",
        [None, ChatCompletionRequest(messages=[], add_generation_prompt=False)],
    )
    def test_missing_history_uses_configured_role(self, chat_request):
        with _make_online_renderer(HfRenderer) as online:
            assert online.get_chat_response_role(chat_request, "bot") == "bot"

    @pytest.mark.parametrize(
        "renderer_cls, continue_final, role, echo",
        [
            (HfRenderer, False, "assistant", "prefix"),
            (CohereRenderer, False, "bot", ""),
            (CohereRenderer, True, "bot", ""),
            (DeepseekV32Renderer, False, "bot", ""),
            (DeepseekV32Renderer, True, "assistant", "prefix"),
            (DeepseekV4Renderer, False, "bot", ""),
            (DeepseekV41Renderer, False, "bot", ""),
            (DeepseekV41Renderer, True, "assistant", "prefix"),
            (ErgoRenderer, False, "bot", ""),
            (ErgoRenderer, True, "assistant", "prefix"),
            (HYV4Renderer, False, "bot", ""),
            (HYV4Renderer, True, "assistant", "prefix"),
            (KimiK3Renderer, False, "bot", ""),
            (KimiK3Renderer, True, "bot", ""),
            (MistralRenderer, False, "bot", ""),
            (MistralRenderer, True, "assistant", "prefix"),
            (Qwen4Renderer, False, "bot", ""),
        ],
    )
    def test_final_assistant_uses_renderer_continuation_rule(
        self, renderer_cls, continue_final, role, echo
    ):
        request = _make_request(
            add_generation_prompt=False, continue_final_message=continue_final
        )
        assert _call_role_and_echo(renderer_cls, request) == (role, echo)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"raw_last_assistant": True},
            {"fallback_strategy": "reasoning_toolcall_retry"},
        ],
    )
    def test_hyv4_prefill_only_continues_assistant(self, kwargs):
        assistant = _make_request(chat_template_kwargs=kwargs)
        user = _make_request(
            role="user", add_generation_prompt=False, chat_template_kwargs=kwargs
        )
        assert _call_role_and_echo(HYV4Renderer, assistant) == ("assistant", "prefix")
        assert _call_role_and_echo(HYV4Renderer, user) == ("bot", "")

    @pytest.mark.parametrize(
        "renderer_cls, kwargs, expected",
        [
            (HYV4Renderer, {}, "user"),
            (CohereRenderer, {}, "user"),
            (CohereRenderer, {"template_id": "cmd4-v1"}, "bot"),
        ],
    )
    def test_custom_template_keeps_base_policy_unless_overridden(
        self, renderer_cls, kwargs, expected
    ):
        request = _make_request(role="user", add_generation_prompt=False)
        params = ChatParams(
            chat_template="{{ messages[-1].content }}",
            chat_template_kwargs={"add_generation_prompt": False, **kwargs},
        )
        with _make_online_renderer(renderer_cls) as online:
            assert online.get_chat_response_role(request, "bot", params) == expected

    def test_v32_user_without_generation_prompt_keeps_user_role(self):
        request = _make_request(role="user", add_generation_prompt=False)
        assert _call_role_and_echo(DeepseekV32Renderer, request) == ("user", "prefix")

    def test_v32_closed_tool_result_uses_configured_role_without_echo(self):
        request = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "Weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
            add_generation_prompt=False,
            echo=True,
        )
        assert _call_role_and_echo(DeepseekV32Renderer, request) == ("bot", "")

    def test_ergo_user_with_continuation_uses_configured_role(self):
        request = _make_request(
            role="user", add_generation_prompt=False, continue_final_message=True
        )
        assert _call_role_and_echo(ErgoRenderer, request) == ("bot", "")
