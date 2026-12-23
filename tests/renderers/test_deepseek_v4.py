# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.config_utils import create_test_vllm_config
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.deepseek_v4 import DeepseekV4Renderer
from vllm.renderers.online_renderer import OnlineRenderer


@pytest.fixture
def online():
    renderer = DeepseekV4Renderer(create_test_vllm_config(), tokenizer=None)
    try:
        yield OnlineRenderer(renderer.model_config, renderer, request_logger=None)
    finally:
        renderer.shutdown()


def test_explicit_continuation_raises_validation_error(online):
    request = ChatCompletionRequest(
        messages=[{"role": "assistant", "content": "prefix"}],
        add_generation_prompt=False,
        continue_final_message=True,
    )
    params = online.effective_chat_params(request)
    with pytest.raises(VLLMValidationError, match="DeepSeek V4") as exc:
        online.renderer.render_messages(request.messages, params)
    assert exc.value.parameter == "continue_final_message"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "in_progress"])
async def test_partial_response_raises_validation_error(online, status):
    request = ResponsesRequest(
        input=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": status,
                "content": [
                    {"type": "output_text", "text": "1, 2,", "annotations": []}
                ],
            }
        ]
    )
    with pytest.raises(VLLMValidationError, match="DeepSeek V4") as exc:
        await online.render_responses(request)
    assert exc.value.parameter == "continue_final_message"
