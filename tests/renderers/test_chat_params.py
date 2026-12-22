# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.renderers.params import RawChatParams
from vllm.renderers.types import ChatTemplateConfig


# === Helpers ==================================================================


def _make_configured_renderer(make_renderer, **config):
    return make_renderer(chat_template_config=ChatTemplateConfig(**config))


def _call_template_kwargs(make_renderer, *, defaults=None, template=None, request=None):
    renderer = _make_configured_renderer(
        make_renderer, default_chat_template_kwargs=defaults
    )
    resolved = renderer.resolve_chat_params(
        RawChatParams(chat_template_kwargs=request), template_kwargs=template
    )
    return resolved.chat_template_kwargs


# === Configuration conversion =================================================


class TestChatTemplateConfigToChatParams:
    """`to_chat_params` forwards exactly the three chat-only fields."""

    def test_explicit_values_forwarded(self) -> None:
        config = ChatTemplateConfig(
            chat_template="template.jinja",
            chat_template_content_format="string",
            default_chat_template_kwargs={"foo": "bar"},
        )
        params = config.to_chat_params()
        assert params.chat_template == "template.jinja"
        assert params.chat_template_content_format == "string"
        assert params.chat_template_kwargs == {"foo": "bar"}

    def test_none_kwargs_becomes_empty_dict(self) -> None:
        params = ChatTemplateConfig(default_chat_template_kwargs=None).to_chat_params()
        assert params.chat_template_kwargs == {}

    def test_none_template_forwarded_as_none(self) -> None:
        assert ChatTemplateConfig().to_chat_params().chat_template is None


# === Request overrides ========================================================


class TestReasoningEffort:
    """Top-level effort takes precedence and is resolved into template kwargs."""

    @pytest.mark.parametrize(("effort", "expected"), [(None, "low"), ("high", "high")])
    def test_explicit_effort_overrides_template_effort(
        self, make_renderer, effort: str | None, expected: str
    ) -> None:
        request = RawChatParams(
            reasoning_effort=effort,
            chat_template_kwargs={"reasoning_effort": "low"},
        )
        resolved = make_renderer().resolve_chat_params(request)

        kwargs = resolved.get_apply_chat_template_kwargs()
        assert kwargs["reasoning_effort"] == expected
        assert not hasattr(resolved, "reasoning_effort")
        assert request.reasoning_effort == effort


class TestTemplate:
    """The request selects the template. The server fills a missing value."""

    @pytest.mark.parametrize(
        ("server", "requested", "expected"),
        [
            ("server", "request", "request"),
            ("server", None, "server"),
            (None, None, None),
        ],
    )
    def test_missing_template_falls_back_to_server(
        self, make_renderer, server, requested, expected
    ):
        renderer = _make_configured_renderer(make_renderer, chat_template=server)
        resolved = renderer.resolve_chat_params(RawChatParams(chat_template=requested))
        assert resolved.chat_template == expected


class TestContentFormat:
    """Explicit formats win over server defaults. Only auto inherits."""

    @pytest.mark.parametrize(
        ("server", "requested", "expected"),
        [
            ("auto", "auto", "auto"),
            ("string", "auto", "string"),
            ("string", "string", "string"),
            ("string", "openai", "openai"),
        ],
    )
    def test_request_format_inherits_only_when_auto(
        self, make_renderer, server, requested, expected
    ):
        renderer = _make_configured_renderer(
            make_renderer, chat_template_content_format=server
        )
        resolved = renderer.resolve_chat_params(
            RawChatParams(chat_template_content_format=requested)
        )
        assert resolved.chat_template_content_format == expected

    def test_invalid_request_format_raises(self, make_renderer) -> None:
        params = RawChatParams(
            chat_template_content_format="invalid",  # type: ignore[arg-type]
        )
        renderer = make_renderer()
        with pytest.raises(ValueError, match="chat_template_content_format"):
            renderer.resolve_chat_params(params)


# === Template keyword arguments ===============================================


class TestTemplateKwargs:
    """Request values take priority over resolver values, then server defaults."""

    @pytest.mark.parametrize(
        ("template", "requested", "expected"),
        [
            ({"bar": "resolver"}, None, {"foo": "server", "bar": "resolver"}),
            ({"foo": "resolver"}, None, {"foo": "resolver"}),
            ({"foo": "resolver"}, {"foo": "request"}, {"foo": "request"}),
        ],
    )
    def test_overlapping_keys_keep_highest_priority_value(
        self, make_renderer, template, requested, expected
    ):
        kwargs = _call_template_kwargs(
            make_renderer,
            defaults={"foo": "server"},
            template=template,
            request=requested,
        )
        assert kwargs == expected

    def test_request_without_server_defaults_overrides_resolver(self, make_renderer):
        kwargs = _call_template_kwargs(
            make_renderer, template={"foo": "resolver"}, request={"foo": "request"}
        )
        assert kwargs == {"foo": "request"}

    def test_array_override_preserves_identity(self, make_renderer):
        suffix = np.array(["explicit", "override"])
        kwargs = _call_template_kwargs(
            make_renderer, defaults={"suffix": ["default"]}, request={"suffix": suffix}
        )
        assert kwargs["suffix"] is suffix

    @pytest.mark.parametrize(("value", "expected"), [(None, True), (False, False)])
    def test_none_inherits_thinking_default(self, make_renderer, value, expected):
        kwargs = _call_template_kwargs(
            make_renderer,
            defaults={"enable_thinking": True},
            request={"enable_thinking": value},
        )
        assert kwargs["enable_thinking"] is expected

    @pytest.mark.parametrize("value", [None, "auto"])
    def test_unset_value_without_default_is_dropped(self, make_renderer, value):
        assert _call_template_kwargs(make_renderer, request={"mode": value}) == {}
