# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.params import RawChatParams


# === Helpers ==================================================================


def _call_validate_overrides(renderer, processor, media):
    renderer.validate_request_mm_kwargs(
        mm_processor_kwargs=processor, media_io_kwargs=media
    )


def _make_video_request(**options):
    return RawChatParams(media_io_kwargs={"video": options})


# === Request validation =======================================================


class TestUntrustedOverrides:
    """Reject processor overrides before media overrides. Empty values pass."""

    @pytest.mark.parametrize(
        ("processor", "media", "error"),
        [
            ({"x": 1}, None, "mm_processor_kwargs"),
            (None, {"image": {"x": 1}}, "media_io_kwargs"),
            ({"a": 1}, {"image": {"b": 2}}, "mm_processor_kwargs"),
        ],
    )
    def test_nonempty_overrides_raise_first_error(
        self, make_renderer, processor, media, error
    ):
        renderer = make_renderer()
        with pytest.raises(VLLMValidationError, match=error):
            _call_validate_overrides(renderer, processor, media)

    def test_empty_overrides_do_not_enable_later_overrides(self, make_renderer):
        renderer = make_renderer()
        _call_validate_overrides(renderer, None, None)
        _call_validate_overrides(renderer, {}, {})
        with pytest.raises(VLLMValidationError, match="mm_processor_kwargs"):
            _call_validate_overrides(renderer, {"x": 1}, None)


# === Multimodal parameter resolution ==========================================


class TestMediaIO:
    """Filter startup-only video options regardless of other defaults."""

    def test_configured_gpu_backend_survives_request(self, make_renderer) -> None:
        renderer = make_renderer()
        renderer.model_config.multimodal_config = MultiModalConfig(
            media_io_kwargs={"video": {"backend": "deepstream", "pool_size": 2}}
        )
        request = _make_video_request(backend="deepstream", pool_size=4)
        resolved = renderer.resolve_chat_params(request)
        assert resolved.media_io_kwargs == {
            "video": {"backend": "deepstream", "pool_size": 2}
        }

    @pytest.mark.parametrize("media_io_kwargs", [None, {}])
    def test_empty_media_io_kwargs_resolve_to_none(
        self, make_renderer, media_io_kwargs
    ) -> None:
        request = RawChatParams(media_io_kwargs=media_io_kwargs)
        assert make_renderer().resolve_chat_params(request).media_io_kwargs is None

    @pytest.mark.parametrize(
        "defaults",
        [
            {},
            {"template_kwargs": {"tools": []}},
            {"mm_processor_kwargs": {"crop": True}},
        ],
        ids=["none", "template", "processor"],
    )
    def test_video_request_drops_only_startup_options(
        self, make_renderer, defaults
    ) -> None:
        request = _make_video_request(num_frames=8, max_width=512)
        resolved = make_renderer().resolve_chat_params(request, **defaults)

        assert resolved.media_io_kwargs == {"video": {"num_frames": 8}}
        assert request.media_io_kwargs == {"video": {"num_frames": 8, "max_width": 512}}


class TestProcessorDefaults:
    """Request overrides and processor defaults are merged recursively."""

    def test_unset_request_inherits_processor_defaults(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_chat_params(
            RawChatParams(), mm_processor_kwargs={"foo": 1}
        )
        assert resolved.mm_processor_kwargs == {"foo": 1}

    def test_size_override_preserves_default_crop(self, make_renderer) -> None:
        renderer = make_renderer()
        resolved = renderer.resolve_chat_params(
            RawChatParams(mm_processor_kwargs={"image": {"size": 2}}),
            mm_processor_kwargs={"image": {"size": 1, "crop": True}},
        )
        assert resolved.mm_processor_kwargs == {"image": {"size": 2, "crop": True}}
