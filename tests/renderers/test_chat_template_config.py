# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest

from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from vllm.renderers.hf import HfRenderer
from vllm.renderers.types import ChatTemplateConfig


# === Helpers ==================================================================


def _make_trust_config(trusted: bool) -> ChatTemplateConfig:
    return ChatTemplateConfig(trust_request_chat_template=trusted)


def _call_validate_template(renderer, *, trusted=None):
    config = None if trusted is None else _make_trust_config(trusted)
    renderer.validate_chat_template("template.jinja", None, template_config=config)


# === Configuration validation =================================================


class TestTemplateSource:
    """`None` leaves the template unset, and explicit paths must be readable."""

    def test_invalid_template_raises(self) -> None:
        with pytest.raises(VLLMValidationError, match="not a valid chat template type"):
            ChatTemplateConfig(
                chat_template={"default": "Hello"},  # type: ignore[arg-type]
            )

    def test_missing_template_file_raises_with_filename(self, tmp_path: Path) -> None:
        template = tmp_path / "missing.jinja"
        with pytest.raises(FileNotFoundError) as exc:
            ChatTemplateConfig(chat_template=template)
        assert exc.value.filename == str(template)


class TestChatTemplateConfigContentFormat:
    """An explicit request format wins, and `auto` inherits the configured format."""

    def test_auto_without_configured_format_stays_auto(self) -> None:
        assert ChatTemplateConfig().resolve_content_format("auto") == "auto"

    def test_auto_with_configured_format_inherits_it(self) -> None:
        config = ChatTemplateConfig(chat_template_content_format="string")
        assert config.resolve_content_format("auto") == "string"

    def test_explicit_format_overrides_configured_format(self) -> None:
        config = ChatTemplateConfig(chat_template_content_format="string")
        assert config.resolve_content_format("openai") == "openai"

    def test_unknown_configured_format_raises(self) -> None:
        with pytest.raises(ValueError, match="chat_template_content_format"):
            ChatTemplateConfig(
                chat_template_content_format="opneai",  # type: ignore[arg-type]
            )


class TestChatTemplateConfigReasoningEffortMap:
    """Validate key and value types before checking the supported effort names."""

    @pytest.mark.parametrize(
        "effort_map",
        [[("medium", "high")], {1: "high", "ultra": "max"}, {"medium": 1}],
        ids=["list", "mixed_key_types", "non_string_value"],
    )
    def test_malformed_effort_map_raises(self, effort_map: object) -> None:
        with pytest.raises(ValueError, match="mapping reasoning efforts to strings"):
            ChatTemplateConfig(
                reasoning_effort_map=effort_map,  # type: ignore[arg-type]
            )

    def test_unknown_effort_key_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown efforts"):
            ChatTemplateConfig(reasoning_effort_map={"ultra": "max"})


# === Offline template selection ===============================================


class TestOfflineTemplate:
    """The legacy template fills an unset template in the constructor config."""

    @pytest.mark.parametrize(
        ("configured_template", "expected"),
        [(None, "{{ legacy }}"), ("{{ configured }}", "{{ configured }}")],
        ids=["legacy_fallback", "config_wins"],
    )
    def test_legacy_template_only_fills_unset_config_template(
        self, configured_template: str | None, expected: str
    ) -> None:
        config = ChatTemplateConfig(chat_template=configured_template)
        resolved = ChatTemplateConfig.resolve_offline_chat_template_config(
            config, legacy_chat_template="{{ legacy }}"
        )
        assert resolved is not None
        assert resolved.chat_template == expected


# === Request validation =======================================================


class TestTemplateTrust:
    """Explicit trust wins. Missing or reset policies reject request templates."""

    @pytest.mark.parametrize("reset_config", [False, True])
    def test_default_policy_rejects_template(self, make_renderer, reset_config):
        renderer = make_renderer()
        if reset_config:
            renderer.set_chat_template_config(_make_trust_config(True))
            renderer.set_chat_template_config(None)
        assert renderer.chat_template_config == ChatTemplateConfig()
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            _call_validate_template(renderer)

    @pytest.mark.parametrize(("default", "override"), [(False, True), (True, None)])
    def test_trusted_request_passes(self, make_renderer, default, override):
        renderer = make_renderer(chat_template_config=_make_trust_config(default))
        _call_validate_template(renderer, trusted=override)

    @pytest.mark.parametrize(("default", "override"), [(True, False), (False, None)])
    def test_untrusted_request_raises(self, make_renderer, default, override):
        renderer = make_renderer(chat_template_config=_make_trust_config(default))
        with pytest.raises(VLLMValidationError, match="trust-request-chat-template"):
            _call_validate_template(renderer, trusted=override)


class TestEnableThinking:
    """Only booleans and None are valid, even without a custom template."""

    @pytest.mark.parametrize("value", [None, False, True])
    def test_boolean_or_none_passes(self, make_renderer, value):
        make_renderer().validate_chat_template(None, {"enable_thinking": value})

    @pytest.mark.parametrize("value", [0, "false"])
    def test_non_boolean_value_raises(self, make_renderer, value) -> None:
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match="enable_thinking"):
            renderer.validate_chat_template(None, {"enable_thinking": value})


class TestServerOwnedKwargs:
    """`HfRenderer` reserves the tokenizer-owned HF names."""

    @pytest.mark.parametrize("kwarg", sorted(HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS))
    def test_each_server_owned_kwarg_raises(self, kwarg: str) -> None:
        with pytest.raises(VLLMValidationError, match=kwarg):
            HfRenderer.validate_request_chat_template_kwargs({kwarg: True})

    def test_multiple_reserved_kwargs_raise(self) -> None:
        with pytest.raises(VLLMValidationError):
            HfRenderer.validate_request_chat_template_kwargs(
                {"tokenize": True, "padding": True}
            )

    @pytest.mark.parametrize("kwargs", [{}, {"foo": 1}, {"reasoning_effort": "high"}])
    def test_non_reserved_kwargs_pass(self, kwargs) -> None:
        HfRenderer.validate_request_chat_template_kwargs(kwargs)
