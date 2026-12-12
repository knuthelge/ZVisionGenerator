"""Test provenance payload construction and serializability."""

from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests._factories import make_extend_source, mp4_box, stub_mp4

from zvisiongenerator.core.image_types import ImageGenerationRequest, ImageWorkingArtifacts
from zvisiongenerator.core.video_types import AudioTrack, ExtendCut, ExtendSource, ExtendSpec, VideoGenerationRequest, VideoWorkingArtifacts
from zvisiongenerator.utils.extend_data import append_extend_data, read_extend_data
from zvisiongenerator.utils.ffmpeg import STAGING_FILE_PREFIX, staging_path
from zvisiongenerator.utils.provenance import (
    IMAGE_CONFIG_SCHEMA,
    VIDEO_CONFIG_SCHEMA,
    build_image_config_payload,
    build_video_config_payload,
    build_video_hdr_payload,
    build_video_upscale_payload,
    chain_config_payload,
    config_from_probe,
    embed_mp4_config,
    read_config,
    mp4_config_args,
    embed_png_config,
    image_prompt_text,
    optional_float,
    optional_int,
    optional_text,
    read_png_config,
    recorded_settings,
    with_copied_from,
)


_MP4_STUB = stub_mp4(mp4_box(b"free"))


def _write_stub(path: Path) -> Path:
    path.write_bytes(_MP4_STUB)
    return path


def _make_image_request(**overrides):
    defaults = dict(
        backend=None,
        model=None,
        prompt="A red barn",
        model_name="zit",
        model_family="zimage",
        ratio="4:3",
        size="s",
        width=512,
        height=384,
        seed=7,
        steps=10,
        guidance=3.0,
    )
    defaults.update(overrides)
    return ImageGenerationRequest(**defaults)


class TestBuildImageConfigPayload:
    def test_transparent_is_recorded_only_when_on(self):
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (512, 384)))

        on = build_image_config_payload(_make_image_request(transparent=True), artifacts)
        off = build_image_config_payload(_make_image_request(), artifacts)

        assert on["generation"]["transparent"] is True
        assert "transparent" not in off.get("generation", {})

    def test_a_plain_payload_holds_exactly_the_reusable_fields(self):
        request = _make_image_request(
            lora_paths=["/models/style.safetensors"],
            lora_weights=[0.7],
        )
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (512, 384)))

        payload = build_image_config_payload(request, artifacts)

        assert payload == {
            "schema": IMAGE_CONFIG_SCHEMA,
            "workflow": "txt2img",
            "prompt": "A red barn",
            "negative_prompt": None,
            "model": "zit",
            "model_family": "zimage",
            "seed": 7,
            "steps": 10,
            "guidance": 3.0,
            "scheduler": None,
            "width": 512,
            "height": 384,
            "ratio": "4:3",
            "size": "s",
            "image_path": None,
            "lora": "/models/style.safetensors:0.7",
            "generation": {"sharpen": 0.8},
        }
        json.dumps(payload)

    def test_lora_paths_are_preserved(self):
        request = _make_image_request(
            lora_paths=[r"C:\loras\style.SAFETENSORS", "owner/detail.v1.safetensors"],
            lora_weights=[0.8, 0.5],
        )
        payload = build_image_config_payload(request, ImageWorkingArtifacts(image=Image.new("RGB", (32, 32))))

        assert payload["lora"] == r"C:\loras\style.SAFETENSORS:0.8,owner/detail.v1.safetensors:0.5"

    def test_records_negative_prompt_scheduler_and_family(self):
        request = _make_image_request(negative_prompt="blurry", scheduler="pkg.BetaScheduler", scheduler_name="beta")
        payload = build_image_config_payload(request, ImageWorkingArtifacts(image=Image.new("RGB", (512, 384))))

        assert payload["negative_prompt"] == "blurry"
        assert payload["scheduler"] == "beta"
        assert payload["model_family"] == "zimage"

    def test_suppressed_negative_prompt_is_not_recorded(self):
        request = _make_image_request(negative_prompt="blurry")
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (512, 384)), metadata={"negative_suppressed": True})

        payload = build_image_config_payload(request, artifacts)

        assert payload["negative_prompt"] is None

    def test_references_are_recorded_in_order_only_when_set_and_read_back(self, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/home/me")))
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 64)))
        plain = build_image_config_payload(_make_image_request(), artifacts)
        with_refs = build_image_config_payload(_make_image_request(reference_paths=("/home/me/a.png", "/srv/b.png")), artifacts)

        assert "reference_images" not in plain
        assert with_refs["reference_images"] == ["~/a.png", "/srv/b.png"]
        assert recorded_settings(with_refs).reference_images == ("/home/me/a.png", "/srv/b.png")
        assert recorded_settings(plain).reference_images == ()

    @pytest.mark.parametrize("value", ["a.png", [1, None, ""], {"a": 1}])
    def test_malformed_recorded_references_read_back_as_none(self, value):
        assert recorded_settings({"reference_images": value}).reference_images == ()

    def test_generation_records_time_upscale_and_postprocessing(self):
        request = _make_image_request(
            upscale_factor=2,
            upscale_denoise=0.4,
            upscale_steps=3,
            sharpen=True,
            sharpen_amount_upscaled=1.2,
            contrast=True,
            contrast_amount=1.1,
            saturation=False,
        )
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (1024, 768)), generation_time=12.345, was_upscaled=True)

        payload = build_image_config_payload(request, artifacts)

        assert payload["generation"] == {
            "time": 12.3,
            "upscale": {"method": "creative", "factor": 2, "denoise": 0.4, "steps": 3, "pre_sharpen": 0.4},
            "sharpen": 1.2,
            "contrast": 1.1,
        }

    def test_generation_omits_upscale_that_did_not_run(self):
        request = _make_image_request(upscale_factor=2, upscale_denoise=0.4, sharpen=False)
        payload = build_image_config_payload(request, ImageWorkingArtifacts(image=Image.new("RGB", (512, 384))))

        assert payload["generation"] == {}

    def test_img2img_records_strength(self):
        request = _make_image_request(image_path="/tmp/ref.png", image_strength=0.6)
        payload = build_image_config_payload(request, ImageWorkingArtifacts(image=Image.new("RGB", (512, 384))))

        assert payload["image_strength"] == 0.6

    def test_upscale_of_an_img2img_image_keeps_its_reference_and_source_workflow(self):
        request = _make_image_request(upscale_source="/out/p.png", upscale_factor=2, upscale_denoise=0.4, image_path="/out/ref.png", image_strength=0.6)
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (1024, 768)), metadata={"upscale_source": {"path": "/out/p.png", "width": 512, "height": 384}})

        payload = build_image_config_payload(request, artifacts)

        assert payload["workflow"] == "upscale"
        assert payload["image_path"] == "/out/ref.png"
        assert payload["image_strength"] == 0.6
        assert payload["source"]["workflow"] == "img2img"

    def test_seedvr2_upscale_records_its_own_settings_only(self):
        request = _make_image_request(
            upscale_source="/out/p.png",
            upscale_factor=4,
            upscale_method="seedvr2",
            upscale_model="seedvr2-7b",
            upscale_quantize=8,
            upscale_softness=0.75,
            upscale_denoise=0.4,
            upscale_steps=3,
            quantize=4,
            seed=9,
            sharpen=False,
        )
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (2048, 1024)), was_upscaled=True, generation_time=3.04)

        generation = build_image_config_payload(request, artifacts)["generation"]

        assert generation["upscale"] == {"method": "seedvr2", "factor": 4, "model": "seedvr2-7b", "quantize": 8, "softness": 0.75, "seed": 9}
        # The generation-level quantize stays the source model's.
        assert generation["quantize"] == 4

    def test_seedvr2_upscale_of_a_source_without_settings_saves_null_sampling_values(self):
        request = _make_image_request(
            upscale_source="/out/p.png",
            upscale_factor=2,
            upscale_method="seedvr2",
            upscale_model="seedvr2-3b",
            upscale_quantize=8,
            upscale_softness=0.5,
            source_settings_known=False,
            scheduler_name="beta",
            seed=0,
        )
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 32)), was_upscaled=True)

        payload = build_image_config_payload(request, artifacts)

        assert (payload["seed"], payload["steps"], payload["guidance"]) == (None, None, None)
        assert payload["scheduler"] == "beta"
        assert payload["generation"]["upscale"]["seed"] == 0

    def test_seedvr2_upscale_of_a_source_without_a_family_saves_no_family(self):
        request = _make_image_request(upscale_source="/out/p.png", upscale_factor=2, upscale_method="seedvr2", upscale_model="seedvr2-3b", model_family="unknown", source_settings_known=False)
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 32)), was_upscaled=True)

        assert build_image_config_payload(request, artifacts).get("model_family") is None

    def test_seedvr2_upscale_of_a_recorded_source_keeps_its_family(self):
        request = _make_image_request(upscale_source="/out/p.png", upscale_factor=2, upscale_method="seedvr2", upscale_model="seedvr2-3b", model_family="flux")
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 32)), was_upscaled=True)

        assert build_image_config_payload(request, artifacts)["model_family"] == "flux"

    def test_seedvr2_upscale_of_a_recorded_source_keeps_its_sampling_values(self):
        request = _make_image_request(upscale_source="/out/p.png", upscale_factor=2, upscale_method="seedvr2", upscale_model="seedvr2-3b", seed=5, steps=8, guidance=1.5)
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 32)), was_upscaled=True)

        payload = build_image_config_payload(request, artifacts)

        assert (payload["seed"], payload["steps"], payload["guidance"]) == (5, 8, 1.5)

    def test_unknown_source_settings_matter_only_to_seedvr2(self):
        request = _make_image_request(source_settings_known=False, seed=5)

        assert build_image_config_payload(request, ImageWorkingArtifacts(image=Image.new("RGB", (8, 8))))["seed"] == 5

    def test_upscale_workflow_records_source(self):
        request = _make_image_request(upscale_source="/out/portrait.png", upscale_factor=2, upscale_denoise=0.4)
        source = {"path": "/out/portrait.png", "width": 512, "height": 384}
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (1024, 768)), was_upscaled=True, metadata={"upscale_source": source})

        payload = build_image_config_payload(request, artifacts)

        assert payload["workflow"] == "upscale"
        assert payload["source"] == {**source, "workflow": "txt2img"}
        assert payload["generation"]["upscale"]["factor"] == 2

    def test_workflow_is_img2img_when_image_path_set(self):
        request = _make_image_request(image_path="/tmp/ref.png")
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (512, 384)))

        payload = build_image_config_payload(request, artifacts)

        assert payload["workflow"] == "img2img"
        assert payload["image_path"] == "/tmp/ref.png"

    def test_dimensions_from_artifact_image_take_priority(self):
        request = _make_image_request(width=512, height=384)
        # Artifact image has different actual dimensions (e.g. after upscale)
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (1024, 768)))

        payload = build_image_config_payload(request, artifacts)

        assert payload["width"] == 1024
        assert payload["height"] == 768


class TestEmbedAndReadPngConfig:
    def test_round_trip_embed_and_read(self, tmp_path):
        request = _make_image_request()
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (512, 384)))
        payload = build_image_config_payload(request, artifacts)

        png_path = tmp_path / "test.png"
        img = Image.new("RGB", (512, 384), color="blue")
        pnginfo = PngInfo()
        embed_png_config(pnginfo, payload)
        img.save(str(png_path), pnginfo=pnginfo)

        result = read_png_config(png_path)

        assert result is not None
        assert result["schema"] == IMAGE_CONFIG_SCHEMA
        assert result["prompt"] == "A red barn"
        assert result["model"] == "zit"
        assert result["seed"] == 7

    def test_read_png_config_returns_none_for_missing_key(self, tmp_path):
        png_path = tmp_path / "plain.png"
        Image.new("RGB", (64, 64), color="gray").save(str(png_path))

        result = read_png_config(png_path)

        assert result is None

    def test_embed_does_not_clobber_description(self, tmp_path):
        png_path = tmp_path / "meta.png"
        img = Image.new("RGB", (64, 64), color="green")
        pnginfo = PngInfo()
        pnginfo.add_text("Description", "original prompt")
        request = _make_image_request()
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (64, 64)))
        embed_png_config(pnginfo, build_image_config_payload(request, artifacts))
        img.save(str(png_path), pnginfo=pnginfo)

        with Image.open(png_path) as saved:
            assert saved.info.get("Description") == "original prompt"
            assert saved.info.get("zvisiongenerator.config") is not None


def _make_video_request(**overrides):
    defaults = dict(
        backend=None,
        model=None,
        prompt="A sweeping landscape",
        model_name="ltx-8",
        model_family="ltx",
        width=704,
        height=448,
        num_frames=49,
        seed=42,
        steps=8,
    )
    defaults.update(overrides)
    return VideoGenerationRequest(**defaults)


class TestBuildVideoConfigPayload:
    def test_contains_all_minimal_reusable_fields(self):
        request = _make_video_request(
            lora_paths=["/models/motion.safetensors"],
            lora_weights=[0.7],
            image_path="/tmp/ref.png",
        )
        artifacts = VideoWorkingArtifacts()

        payload = build_video_config_payload(request, artifacts)

        assert payload["schema"] == VIDEO_CONFIG_SCHEMA
        assert payload["workflow"] == "img2vid"
        assert payload["prompt"] == "A sweeping landscape"
        assert payload["model"] == "ltx-8"
        assert payload["seed"] == 42
        assert payload["steps"] == 8
        assert payload["width"] == 704
        assert payload["height"] == 448
        assert payload["frame_count"] == 49
        assert payload["image_path"] == "/tmp/ref.png"
        assert payload["lora"] == "/models/motion.safetensors:0.7"
        json.dumps(payload)

    def test_generation_records_time_upscale_audio_and_format(self):
        request = _make_video_request(upscale=2, upscale_steps=3, no_audio=True)
        payload = build_video_config_payload(request, VideoWorkingArtifacts(generation_time=12.54))

        assert payload["model_family"] == "ltx"
        assert payload["generation"] == {"time": 12.5, "upscale": {"factor": 2, "steps": 3}, "audio": False, "output_format": "mp4"}

    def test_workflow_is_txt2vid_without_image_path(self):
        request = _make_video_request()
        payload = build_video_config_payload(request, VideoWorkingArtifacts())
        assert payload["workflow"] == "txt2vid"

    def test_plain_txt2vid_payload_is_unchanged_by_scene_support(self):
        """Golden: a video without a scene or enhancement embeds exactly the keys it did before scenes existed."""
        payload = build_video_config_payload(_make_video_request(), VideoWorkingArtifacts(generation_time=12.5))
        assert payload == {
            "schema": VIDEO_CONFIG_SCHEMA,
            "workflow": "txt2vid",
            "prompt": "A sweeping landscape",
            "model": "ltx-8",
            "model_family": "ltx",
            "seed": 42,
            "steps": 8,
            "width": 704,
            "height": 448,
            "ratio": None,
            "size": None,
            "frame_count": 49,
            "image_path": None,
            "lora": None,
            "generation": {"time": 12.5, "audio": True, "output_format": "mp4"},
        }

    def test_plain_img2vid_payload_is_unchanged_by_scene_support(self):
        """Golden: the same holds for image-to-video."""
        payload = build_video_config_payload(_make_video_request(image_path="/tmp/ref.png"), VideoWorkingArtifacts())
        assert payload["workflow"] == "img2vid" and payload["image_path"] == "/tmp/ref.png"
        assert set(payload) == {"schema", "workflow", "prompt", "model", "model_family", "seed", "steps", "width", "height", "ratio", "size", "frame_count", "image_path", "lora", "generation"}

    def test_last_frame_is_recorded_only_when_set_and_read_back(self):
        plain = build_video_config_payload(_make_video_request(image_path="/tmp/ref.png"), VideoWorkingArtifacts())
        both = build_video_config_payload(_make_video_request(image_path="/tmp/ref.png", end_image_path="/tmp/end.png"), VideoWorkingArtifacts())

        assert "end_image_path" not in plain
        assert both["end_image_path"] == "/tmp/end.png"
        assert recorded_settings(both).end_image_path == "/tmp/end.png"
        assert recorded_settings(plain).end_image_path is None

    def test_references_are_recorded_in_order_only_when_set_and_read_back(self):
        plain = build_video_config_payload(_make_video_request(), VideoWorkingArtifacts())
        for workflow, extra in (("txt2vid", {}), ("img2vid", {"image_path": "/tmp/first.png"})):
            payload = build_video_config_payload(_make_video_request(reference_paths=("/tmp/b.png", "/tmp/a.png"), **extra), VideoWorkingArtifacts())

            assert payload["workflow"] == workflow
            assert payload["reference_images"] == ["/tmp/b.png", "/tmp/a.png"]
            assert recorded_settings(payload).reference_images == ("/tmp/b.png", "/tmp/a.png")
        assert "reference_images" not in plain
        assert recorded_settings(plain).reference_images == ()

    def test_an_audio_track_is_recorded_with_where_its_sound_ends_and_read_back(self):
        request = _make_video_request(num_frames=81, fps=24.0, no_audio=True, audio_track=AudioTrack("/in/voice.mp3", 1.5))

        payload = build_video_config_payload(request, VideoWorkingArtifacts())

        assert (payload["audio_track_path"], payload["audio_track_start"]) == ("/in/voice.mp3", 1.5)
        assert payload["audio_track_end"] == pytest.approx(1.5 + 81 / 24)
        assert payload["generation"]["audio"] is True
        settings = recorded_settings(payload)
        assert (settings.audio_track_path, settings.audio_track_start) == ("/in/voice.mp3", 1.5)
        assert settings.audio_track_end == pytest.approx(1.5 + 81 / 24)

    def test_a_clip_without_a_track_records_none_of_it(self):
        payload = build_video_config_payload(_make_video_request(fps=24.0), VideoWorkingArtifacts())

        assert not {key for key in payload if key.startswith("audio_track")}
        settings = recorded_settings(payload)
        assert (settings.audio_track_path, settings.audio_track_start, settings.audio_track_end) == (None, None, None)

    def test_a_track_clip_with_an_unknown_frame_rate_leaves_the_end_out(self):
        payload = build_video_config_payload(_make_video_request(audio_track=AudioTrack("/in/voice.mp3", 0.0)), VideoWorkingArtifacts())

        assert "audio_track_end" not in payload
        assert payload["audio_track_start"] == 0.0

    def test_enhanced_pair_payload_records_inputs_and_the_scene_apart_from_the_prompt(self):
        """Changed on purpose: an enhanced video records the user's input beside the enhanced scene so Reuse can offer both."""
        request = _make_video_request(prompt="a knight rides in", scene="A castle.")
        artifacts = VideoWorkingArtifacts(metadata={"scene": "A castle.", "enhanced_prompt": "A knight rides in at a gallop.", "enhanced_scene": "A grey castle at dusk."})
        payload = build_video_config_payload(request, artifacts)
        assert payload["prompt"] == "A knight rides in at a gallop."
        assert payload["scene"] == "A grey castle at dusk."
        assert payload["prompt_input"] == "a knight rides in"
        assert payload["scene_input"] == "A castle."
        assert "castle" not in payload["prompt"]

    def test_scene_key_present_only_with_a_scene(self):
        request = _make_video_request()
        assert "scene" not in build_video_config_payload(request, VideoWorkingArtifacts(metadata={"scene": "   "}))
        assert build_video_config_payload(request, VideoWorkingArtifacts(metadata={"scene": "A castle."}))["scene"] == "A castle."

    def test_plain_scene_run_records_no_inputs(self):
        request = _make_video_request(scene="A castle.")
        payload = build_video_config_payload(request, VideoWorkingArtifacts(metadata={"scene": "A castle."}))
        assert payload["scene"] == "A castle."
        assert "scene_input" not in payload and "prompt_input" not in payload

    def test_enhanced_without_input_text_omits_blank_inputs(self):
        """A scene-only run that is enhanced has no prompt input, and an unscened one has no scene input."""
        scene_only = build_video_config_payload(
            _make_video_request(prompt="", scene="A castle."),
            VideoWorkingArtifacts(metadata={"enhanced_prompt": "A knight rides in.", "enhanced_scene": "A grey castle."}),
        )
        assert scene_only["scene_input"] == "A castle." and "prompt_input" not in scene_only
        unscened = build_video_config_payload(
            _make_video_request(prompt="a knight rides in a castle"),
            VideoWorkingArtifacts(metadata={"enhanced_prompt": "A knight rides in.", "enhanced_scene": "A grey castle."}),
        )
        assert unscened["prompt_input"] == "a knight rides in a castle" and "scene_input" not in unscened
        assert unscened["scene"] == "A grey castle."

    def test_inputs_given_with_the_request_are_recorded_without_enhancement(self):
        """The Web UI enhances before submit: prompt and scene already hold the rewrite, the request carries the user's text."""
        request = _make_video_request(prompt="A knight rides in.", scene="A grey castle.", scene_input="A castle.", prompt_input="a knight rides in")
        payload = build_video_config_payload(request, VideoWorkingArtifacts(metadata={"scene": "A grey castle."}))
        assert payload["prompt"] == "A knight rides in." and payload["scene"] == "A grey castle."
        assert payload["scene_input"] == "A castle." and payload["prompt_input"] == "a knight rides in"

    def test_recorded_settings_round_trip(self):
        request = _make_video_request(prompt="a knight rides in", scene="A castle.")
        artifacts = VideoWorkingArtifacts(metadata={"enhanced_prompt": "A knight rides in at a gallop.", "enhanced_scene": "A grey castle at dusk."})
        settings = recorded_settings(json.loads(json.dumps(build_video_config_payload(request, artifacts))))
        assert (settings.prompt, settings.scene) == ("A knight rides in at a gallop.", "A grey castle at dusk.")
        assert (settings.prompt_input, settings.scene_input) == ("a knight rides in", "A castle.")

    def test_next_parts_are_recorded_only_when_there_are_some(self):
        with_parts = build_video_config_payload(_make_video_request(next_parts=("one", "", "three")), VideoWorkingArtifacts())
        without = build_video_config_payload(_make_video_request(), VideoWorkingArtifacts())
        assert with_parts["next_parts"] == ["one", "", "three"]
        assert "next_parts" not in without and "next_parts_input" not in without

    def test_next_parts_input_is_recorded_only_when_the_request_has_it(self):
        payload = build_video_config_payload(_make_video_request(next_parts=("one", "two"), next_parts_input=("mine", "")), VideoWorkingArtifacts())
        assert (payload["next_parts"], payload["next_parts_input"]) == (["one", "two"], ["mine", ""])

    def test_a_chain_payload_keeps_the_next_parts(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two"), next_parts_input=("a", "b")), VideoWorkingArtifacts())
        payload = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=2)
        assert (payload["next_parts"], payload["next_parts_input"]) == (["one", "two"], ["a", "b"])

    def test_recorded_next_parts_are_read_back_and_anything_else_gives_none(self):
        settings = recorded_settings({"next_parts": ["one", "", "three"], "next_parts_input": ["a", "", ""]})
        assert (settings.next_parts, settings.next_parts_input) == (("one", "", "three"), ("a", "", ""))
        assert (recorded_settings({}).next_parts, recorded_settings({}).next_parts_input) == ((), ())
        for value in ("one", ["one", 2], {"a": "b"}, None, 3):
            settings = recorded_settings({"next_parts": value, "next_parts_input": value})
            assert (settings.next_parts, settings.next_parts_input) == ((), ())

    def test_recorded_settings_without_scene_keys_are_none(self):
        settings = recorded_settings({"schema": VIDEO_CONFIG_SCHEMA, "prompt": "a sunset"})
        assert settings.scene is None and settings.scene_input is None and settings.prompt_input is None


class TestEmbedMp4Config:
    def test_writes_hidden_staging_file_and_replaces_original(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-mp4")

        def _side_effect(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"processed")
            return MagicMock(returncode=0)

        with patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=_side_effect) as mock_run:
            embed_mp4_config(video_path, {"schema": VIDEO_CONFIG_SCHEMA})

        staged = Path(mock_run.call_args[0][0][-1])
        assert staged == tmp_path / f"{STAGING_FILE_PREFIX}out.mp4"
        assert staged.suffix == ".mp4"
        assert video_path.read_bytes() == b"processed"
        assert not staged.exists()

    def test_raises_on_ffmpeg_failure_and_cleans_tmp(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-mp4")
        payload = {"schema": VIDEO_CONFIG_SCHEMA}

        def _fail_after_partial_write(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"partial")
            raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"some error")

        with patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=_fail_after_partial_write):
            import pytest

            with pytest.raises(subprocess.CalledProcessError):
                embed_mp4_config(video_path, payload)

        assert video_path.exists()
        assert not staging_path(video_path).exists()

    @staticmethod
    def _copy_without_the_data_box(cmd, **kwargs):
        """Stand in for ``ffmpeg -c copy``: write the staging file as a fresh MP4 that has no data box."""
        Path(cmd[-1]).write_bytes(_MP4_STUB)
        return MagicMock(returncode=0)

    def test_appends_the_data_after_ffmpeg_as_the_last_box(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        append_extend_data(_write_stub(video_path), b"old")

        with patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=self._copy_without_the_data_box):
            embed_mp4_config(video_path, {"schema": VIDEO_CONFIG_SCHEMA}, extend_data=b"tail-bytes")

        assert read_extend_data(video_path) == b"tail-bytes"
        assert video_path.read_bytes().startswith(_MP4_STUB)
        assert not staging_path(video_path).exists()

    def test_without_data_the_file_gets_no_box(self, tmp_path):
        video_path = _write_stub(tmp_path / "out.mp4")

        with patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=self._copy_without_the_data_box):
            embed_mp4_config(video_path, {"schema": VIDEO_CONFIG_SCHEMA})

        assert video_path.read_bytes() == _MP4_STUB
        assert read_extend_data(video_path) is None

    def test_a_failed_append_removes_the_staging_file_and_keeps_the_original(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        original = _write_stub(video_path).read_bytes()

        with (
            patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=self._copy_without_the_data_box),
            patch("zvisiongenerator.utils.provenance.append_extend_data", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            embed_mp4_config(video_path, {"schema": VIDEO_CONFIG_SCHEMA}, extend_data=b"tail-bytes")

        assert video_path.read_bytes() == original
        assert not staging_path(video_path).exists()


class TestMp4CommandIsUnchanged:
    """The container-agnostic embed and read behave for MP4 exactly as the MP4-only functions did."""

    def test_the_mux_options_are_the_same(self):
        payload = {"prompt": "a"}

        assert mp4_config_args(payload) == ["-movflags", "+use_metadata_tags+faststart", "-metadata", 'zvisiongenerator.config={"prompt": "a"}']

    def test_embedding_asks_ffmpeg_to_put_the_index_first(self, tmp_path):
        video_path = _write_stub(tmp_path / "out.mp4")
        commands: list[list[str]] = []

        def run(cmd, **kwargs):
            commands.append(cmd)
            Path(cmd[-1]).write_bytes(_MP4_STUB)
            return MagicMock(returncode=0)

        with patch("zvisiongenerator.utils.provenance.subprocess.run", side_effect=run):
            embed_mp4_config(video_path, {"schema": VIDEO_CONFIG_SCHEMA})

        (command,) = commands
        flags = command[command.index("-movflags") + 1]
        assert {"faststart", "use_metadata_tags"} <= set(flags.split("+"))


class TestReadMp4Config:
    def test_returns_none_when_config_tag_is_missing(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-mp4")

        with patch("zvisiongenerator.utils.provenance.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=json.dumps({"format": {"tags": {"title": "demo"}}}))

            result = read_config(video_path)

        assert result is None

    def test_reads_json_payload_from_mp4_metadata(self, tmp_path):
        video_path = tmp_path / "out.mp4"
        video_path.write_bytes(b"fake-mp4")
        payload = {
            "schema": VIDEO_CONFIG_SCHEMA,
            "workflow": "txt2vid",
            "prompt": "A sweeping landscape",
            "model": "ltx-8",
            "seed": 42,
            "steps": 8,
            "frame_count": 49,
        }
        ffprobe_output = {
            "format": {
                "tags": {
                    "zvisiongenerator.config": json.dumps(payload),
                }
            }
        }

        with patch("zvisiongenerator.utils.provenance.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=json.dumps(ffprobe_output))

            result = read_config(video_path)

        assert result == payload


class TestMp4ConfigFromProbe:
    def test_reads_the_payload_from_the_format_tags(self):
        data = {"streams": [], "format": {"tags": {"zvisiongenerator.config": json.dumps({"prompt": "a sunset"})}}}

        assert config_from_probe(data) == {"prompt": "a sunset"}

    @pytest.mark.parametrize("data", [{}, {"format": {}}, {"format": {"tags": {}}}, {"format": {"tags": {"title": "x"}}}])
    def test_a_file_without_the_payload_gives_none(self, data):
        assert config_from_probe(data) is None


class TestRecordedValueHelpers:
    def test_optional_values_reject_missing_blank_bool_and_garbage(self):
        for value in (None, "", True, "abc"):
            assert optional_int(value) is None
            assert optional_float(value) is None
        assert optional_int("42") == 42
        assert optional_float("0.4") == 0.4
        assert optional_text("  beta ") == "beta"
        assert optional_text("   ") is None

    def test_image_prompt_text_reads_png_description(self, tmp_path):
        path = tmp_path / "p.png"
        info = PngInfo()
        info.add_text("Description", "a red barn")
        Image.new("RGB", (8, 8)).save(path, pnginfo=info)

        with Image.open(path) as image:
            assert image_prompt_text(image) == "a red barn"

    def test_image_prompt_text_is_none_without_a_prompt(self, tmp_path):
        path = tmp_path / "plain.png"
        Image.new("RGB", (8, 8)).save(path)

        with Image.open(path) as image:
            assert image_prompt_text(image) is None


_SEEDVR2_FULL = {"method": "seedvr2", "factor": 2, "model": "seedvr2-7b", "quantize": 8, "softness": 0.75, "seed": 0}
_VIDEO_STEPS = {"factor": 2, "steps": 8}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        # Images: a block without a known method reads as creative; an empty block stays absent.
        ({"generation": {"upscale": _SEEDVR2_FULL}}, {"upscale": _SEEDVR2_FULL}),
        ({"generation": {"upscale": {"factor": 2, "denoise": 0.4}}}, {"upscale": {"method": "creative", "factor": 2, "denoise": 0.4}}),
        ({"generation": {"upscale": {"method": "other", "factor": 2}}}, {"upscale": {"method": "creative", "factor": 2}}),
        ({"generation": {"upscale": {"method": "seedvr2"}}}, {}),
        ({"workflow": "txt2img", "generation": {"upscale": {"factor": 2, "steps": 3}}}, {"upscale": {"method": "creative", "factor": 2, "steps": 3}}),
        ({"workflow": "upscale", "generation": {"upscale": {"method": "seedvr2", "factor": 2}}}, {"upscale": {"method": "seedvr2", "factor": 2}}),
        # Videos record no method, except that the file upscales' seedvr2 and ltx are kept.
        ({"workflow": "txt2vid", "generation": {"upscale": _VIDEO_STEPS}}, {"upscale": _VIDEO_STEPS}),
        ({"frame_count": 121, "generation": {"upscale": _VIDEO_STEPS}}, {"upscale": _VIDEO_STEPS}),
        ({"workflow": "upscale", "frame_count": 97, "generation": {"upscale": {"method": "seedvr2", "factor": 2}}}, {"upscale": {"method": "seedvr2", "factor": 2}}),
        (
            {"workflow": "upscale", "frame_count": 121, "generation": {"upscale": {"method": "ltx", "factor": 2, "model": "ltx-4", "steps": 2, "seed": 7}}},
            {"upscale": {"method": "ltx", "factor": 2, "model": "ltx-4", "steps": 2, "seed": 7}},
        ),
        ({"workflow": "txt2vid", "generation": {"upscale": {"method": "creative", "factor": 2}}}, {"upscale": {"factor": 2}}),
        ({"workflow": "extend", "generation": {"upscale": _VIDEO_STEPS}}, {"upscale": _VIDEO_STEPS}),
        ({"workflow": "extend", "frame_count": 193, "generation": {"upscale": _VIDEO_STEPS}}, {"upscale": _VIDEO_STEPS}),
    ],
    ids=[
        "image-seedvr2-round-trips",
        "image-no-method-is-creative",
        "image-unknown-method-is-creative",
        "image-empty-block-is-absent",
        "old-image-is-creative",
        "image-seedvr2-keeps-its-method",
        "video-by-workflow",
        "video-by-frames",
        "video-keeps-seedvr2",
        "video-keeps-ltx",
        "video-drops-creative",
        "extend-by-workflow",
        "extend-by-frames",
    ],
)
def test_recorded_upscale_method(payload, expected):
    assert recorded_settings(payload).generation == expected


_VIDEO_UPSCALE = {"method": "seedvr2", "factor": 2, "model": "seedvr2-7b", "quantize": 8, "softness": 0.0, "seed": 42}


def _upscale_payload(source_config, **overrides):
    kwargs = dict(source_path="/media/clips/a.mp4", source_width=768, source_height=448, width=1536, height=896, frame_count=121, audio=True, upscale=_VIDEO_UPSCALE, generation_time=61.26)
    return build_video_upscale_payload(source_config, **{**kwargs, **overrides})


class TestBuildVideoUpscalePayload:
    def _source(self, **overrides):
        request = _make_video_request(prompt="a knight rides in", scene="A castle.", seed=11, steps=8, **overrides)
        return json.loads(json.dumps(build_video_config_payload(request, VideoWorkingArtifacts(generation_time=30.0, metadata={"scene": "A castle."}))))

    def test_an_app_clip_keeps_its_settings_and_records_the_upscale(self):
        source = self._source()

        payload = _upscale_payload(source)

        for key in ("prompt", "scene", "model", "model_family", "seed", "steps", "lora"):
            assert payload.get(key) == source.get(key)
        assert (payload["schema"], payload["workflow"]) == (VIDEO_CONFIG_SCHEMA, "upscale")
        assert (payload["width"], payload["height"], payload["frame_count"]) == (1536, 896, 121)
        assert payload["generation"] == {"time": 61.3, "upscale": _VIDEO_UPSCALE, "audio": True}
        assert payload["source"] == {"path": "/media/clips/a.mp4", "width": 768, "height": 448, "workflow": "txt2vid"}

    def test_the_sources_own_generation_and_source_blocks_are_not_carried_over(self):
        source = {**self._source(), "source": {"path": "/x.mp4", "width": 1, "height": 1, "workflow": "extend"}}

        payload = _upscale_payload(source, audio=False)

        assert payload["generation"] == {"time": 61.3, "upscale": _VIDEO_UPSCALE, "audio": False}
        assert payload["source"]["path"] == "/media/clips/a.mp4"

    def test_an_extension_keeps_its_source_video_and_new_frames(self, tmp_path):
        extension = ExtendSpec(source=make_extend_source(path=tmp_path / "base.mp4"), frames=48)
        source = json.loads(json.dumps(build_video_config_payload(_make_video_request(extend=extension), VideoWorkingArtifacts())))

        payload = _upscale_payload(source)

        assert payload["source"]["workflow"] == "extend"
        assert (payload["source_video"], payload["extend_frames"]) == (source["source_video"], 48)

    def test_an_upscale_of_an_upscale_points_at_its_source_and_keeps_the_originals_size_and_workflow(self):
        first = _upscale_payload(self._source())

        second = _upscale_payload(first, source_path="/media/clips/a_2x.mp4", source_width=1536, source_height=896, width=3072, height=1792)
        third = _upscale_payload(second, source_path="/media/clips/a_2x_2x.mp4", source_width=3072, source_height=1792, width=6144, height=3584)

        assert second["source"] == {"path": "/media/clips/a_2x.mp4", "width": 768, "height": 448, "workflow": "txt2vid"}
        assert third["source"] == {"path": "/media/clips/a_2x_2x.mp4", "width": 768, "height": 448, "workflow": "txt2vid"}
        assert second["prompt"] == first["prompt"]

    @pytest.mark.parametrize("source_config", [None, {}])
    def test_a_clip_with_no_settings_gets_the_minimal_payload(self, source_config):
        payload = _upscale_payload(source_config)

        assert set(payload) == {"schema", "workflow", "width", "height", "frame_count", "generation", "source"}
        assert payload["source"]["workflow"] is None

    def test_an_upscale_of_a_foreign_clip_stays_without_a_source_workflow(self):
        first = _upscale_payload(None)

        assert _upscale_payload(first, source_path="/media/clips/a_2x.mp4")["source"]["workflow"] is None

    def test_the_source_path_is_portable(self):
        from pathlib import Path

        payload = _upscale_payload(None, source_path=str(Path.home() / "clips" / "a.mp4"))

        assert payload["source"]["path"] == "~/clips/a.mp4"

    def test_the_payload_reads_back_as_an_upscaled_video(self):
        settings = recorded_settings(_upscale_payload(self._source()))

        assert settings.generation["upscale"] == _VIDEO_UPSCALE
        assert (settings.workflow, settings.frame_count, settings.source["workflow"]) == ("upscale", 121, "txt2vid")

    def test_extend_takes_the_result_as_a_source(self):
        from tests._factories import make_probe
        from zvisiongenerator.utils.video_extend import build_extend_source, extend_source_problems

        probe = make_probe(frame_count=72, duration=3.0, color_space="bt709", color_primaries="bt709", color_trc="bt709")
        recorded = recorded_settings(_upscale_payload(self._source()))

        assert extend_source_problems(probe) == []
        assert build_extend_source("clip_2x.mp4", probe, recorded).frame_count == 72

    def test_a_foreign_clips_result_still_reads_as_a_video(self):
        settings = recorded_settings(_upscale_payload(None))

        assert settings.generation["upscale"]["method"] == "seedvr2"
        assert settings.frame_count == 121


class TestRecordedSettings:
    def test_reads_top_level_settings_only(self):
        # A missing top-level value must not be filled from a nested block, e.g. the upscale's own steps.
        settings = recorded_settings({"prompt": "p", "seed": "7", "generation": {"upscale": {"factor": 2, "steps": 3}}})

        assert settings.prompt == "p"
        assert settings.seed == 7
        assert settings.steps is None
        assert settings.generation == {"upscale": {"method": "creative", "factor": 2, "steps": 3}}

    def test_reads_legacy_lora_lists(self):
        settings = recorded_settings({"lora": [{"name": "style", "weight": 0.8}, "detail"]})

        assert settings.lora == "style:0.8,detail"

    def test_keeps_transparent_and_drops_a_non_bool_value(self):
        assert recorded_settings({"generation": {"transparent": True}}).generation == {"transparent": True}
        assert recorded_settings({"generation": {"transparent": "yes"}}).generation == {}
        assert recorded_settings({"generation": {"transparent": False}}).generation == {}

    def test_a_transparent_payload_round_trips(self):
        payload = build_image_config_payload(_make_image_request(transparent=True), ImageWorkingArtifacts(image=Image.new("RGB", (512, 384))))

        assert recorded_settings(payload).generation["transparent"] is True

    def test_drops_malformed_blocks(self):
        settings = recorded_settings({"generation": "oops", "source": {"width": 3}})

        assert settings.generation == {}
        assert settings.source is None


class TestHomePathsArePortable:
    @staticmethod
    def _home(monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/home/me")))

    def test_image_payload_records_home_paths_with_tilde(self, monkeypatch):
        self._home(monkeypatch)
        request = _make_image_request(
            model_name="/home/me/.ziv/models/zit",
            image_path="/home/me/out/ref.png",
            lora_paths=["/home/me/.ziv/loras/style.safetensors"],
            lora_weights=[0.7],
            upscale_source="/home/me/out/p.png",
            upscale_factor=2,
        )
        artifacts = ImageWorkingArtifacts(image=Image.new("RGB", (8, 8)), metadata={"upscale_source": {"path": "/home/me/out/p.png", "width": 8, "height": 8}})

        payload = build_image_config_payload(request, artifacts)

        assert "/home/me" not in json.dumps(payload)
        assert payload["model"] == "~/.ziv/models/zit"
        assert payload["image_path"] == "~/out/ref.png"
        assert payload["lora"] == "~/.ziv/loras/style.safetensors:0.7"
        assert payload["source"]["path"] == "~/out/p.png"

    def test_video_payload_records_home_paths_with_tilde(self, monkeypatch):
        self._home(monkeypatch)
        request = VideoGenerationRequest(
            backend=MagicMock(),
            model=MagicMock(),
            prompt="p",
            model_name="/home/me/.ziv/models/ltx",
            image_path="/home/me/ref.png",
            end_image_path="/home/me/end.png",
            lora_paths=["/home/me/.ziv/loras/motion.safetensors"],
        )

        payload = build_video_config_payload(request, VideoWorkingArtifacts())

        assert "/home/me" not in json.dumps(payload)
        assert payload["end_image_path"] == "~/end.png"

    def test_the_audio_track_path_is_recorded_with_tilde_and_read_back_expanded(self, monkeypatch):
        self._home(monkeypatch)
        request = _make_video_request(audio_track=AudioTrack("/home/me/voice.mp3", 0.0))

        payload = build_video_config_payload(request, VideoWorkingArtifacts())

        assert payload["audio_track_path"] == "~/voice.mp3"
        assert recorded_settings(payload).audio_track_path == str(Path("/home/me")) + "/voice.mp3"

    def test_copied_from_is_recorded_with_tilde_and_read_back_expanded(self, monkeypatch):
        self._home(monkeypatch)
        config = {"workflow": "txt2img", "prompt": "p"}

        copied = with_copied_from(config, "/home/me/out/a.png")

        assert copied == {"workflow": "txt2img", "prompt": "p", "copied_from": "~/out/a.png"}
        assert config == {"workflow": "txt2img", "prompt": "p"}
        assert recorded_settings(copied).copied_from == str(Path("/home/me")) + "/out/a.png"
        assert recorded_settings(config).copied_from is None

    def test_recorded_settings_expand_tilde_paths(self, monkeypatch):
        self._home(monkeypatch)
        settings = recorded_settings(
            {
                "model": "~/.ziv/models/zit",
                "image_path": "~/out/ref.png",
                "end_image_path": "~/out/end.png",
                "lora": "~/.ziv/loras/a.safetensors:0.7,~/.ziv/loras/b.safetensors:1",
                "source": {"path": "~/out/p.png"},
            }
        )

        assert settings.model == str(Path("/home/me")) + "/.ziv/models/zit"
        assert settings.image_path == str(Path("/home/me")) + "/out/ref.png"
        assert settings.end_image_path == str(Path("/home/me")) + "/out/end.png"
        assert settings.lora == f"{Path('/home/me')}/.ziv/loras/a.safetensors:0.7,{Path('/home/me')}/.ziv/loras/b.safetensors:1"
        assert settings.source is not None and settings.source["path"] == str(Path("/home/me")) + "/out/p.png"


_make_extend_source = partial(make_extend_source, scene="A woman in a red raincoat on a rainy street at night.")


def _make_extend_request(source: ExtendSource | None = None, frames: int = 48, **overrides) -> VideoGenerationRequest:
    source = source or _make_extend_source()
    defaults: dict = dict(width=source.width, height=source.height, num_frames=25 + frames, extend=ExtendSpec(source, frames), prompt="")
    defaults.update(overrides)
    return _make_video_request(**defaults)


class TestBuildExtendConfigPayload:
    def test_plain_extend_payload_keys_and_values(self):
        request = _make_extend_request(prompt="She walks away.", scene="A woman in a red raincoat on a rainy street at night.", lora_paths=["/models/motion.safetensors"], lora_weights=[0.7])
        artifacts = VideoWorkingArtifacts(
            generation_time=30.04,
            metadata={"scene": "A woman in a red raincoat on a rainy street at night.", "prompt_sent": "She walks away."},
        )
        assert build_video_config_payload(request, artifacts) == {
            "schema": VIDEO_CONFIG_SCHEMA,
            "workflow": "extend",
            "scene": "A woman in a red raincoat on a rainy street at night.",
            "prompt": "She walks away.",
            "model": "ltx-8",
            "model_family": "ltx",
            "seed": 42,
            "steps": 8,
            "width": 512,
            "height": 256,
            "ratio": None,
            "size": None,
            "frame_count": 97,
            "image_path": None,
            "lora": "/models/motion.safetensors:0.7",
            "generation": {"time": 30.0, "audio": True, "output_format": "mp4"},
            "source_video": "/videos/clip.mp4",
            "extend_frames": 48,
        }

    def test_an_extension_from_a_point_records_the_original_and_the_snapped_point_not_the_cut(self):
        original = Path("/videos/walk.mp4")
        cut_source = _make_extend_source(path=Path("/videos/.ziv-tmp-cut-ab12/cut.mp4"), frame_count=61)
        request = _make_extend_request(cut_source, frames=48, extend=ExtendSpec(cut_source, 48, ExtendCut(keep_frames=61, seconds=2.5, original=original)))

        payload = build_video_config_payload(request, VideoWorkingArtifacts())

        assert payload["source_video"] == str(original)
        assert payload["extend_from"] == 2.5
        assert payload["frame_count"] == 61 + 48
        assert STAGING_FILE_PREFIX not in json.dumps(payload)

    def test_an_extension_from_the_end_records_no_point(self):
        assert "extend_from" not in build_video_config_payload(_make_extend_request(), VideoWorkingArtifacts())

    @pytest.mark.parametrize(("recorded", "expected"), [(2.5, 2.5), ("2.5", 2.5), (None, None), ("soon", None), ([], None)])
    def test_the_recorded_point_is_read_back_and_a_malformed_one_is_dropped(self, recorded, expected):
        assert recorded_settings({"workflow": "extend", "extend_from": recorded}).extend_from == expected

    def test_an_extension_records_where_in_the_track_its_new_part_ends(self):
        request = _make_extend_request(frames=48, audio_track=AudioTrack("/in/voice.mp3", 2.0))

        payload = build_video_config_payload(request, VideoWorkingArtifacts())

        assert (payload["audio_track_path"], payload["audio_track_start"]) == ("/in/voice.mp3", 2.0)
        assert payload["audio_track_end"] == pytest.approx(2.0 + 48 / 24)
        assert payload["generation"]["audio"] is True

    def test_a_silent_source_with_a_track_has_sound_and_one_without_stays_silent(self):
        silent = _make_extend_source(has_audio=False)

        with_track = build_video_config_payload(_make_extend_request(silent, audio_track=AudioTrack("/in/voice.mp3", 0.0)), VideoWorkingArtifacts())
        without = build_video_config_payload(_make_extend_request(silent), VideoWorkingArtifacts())

        assert with_track["generation"]["audio"] is True
        assert without["generation"]["audio"] is False

    def test_frame_count_is_the_whole_clip_not_the_window(self):
        request = _make_extend_request(frames=16)
        payload = build_video_config_payload(request, VideoWorkingArtifacts())
        assert request.num_frames == 41
        assert payload["frame_count"] == 49 + 16 and payload["extend_frames"] == 16

    def test_size_is_the_displayed_size_of_a_rotated_source(self):
        source = _make_extend_source(width=256, height=512)
        payload = build_video_config_payload(_make_extend_request(source, width=999, height=999), VideoWorkingArtifacts())
        assert (payload["width"], payload["height"]) == (256, 512)

    def test_enhanced_extend_records_the_action_alone_and_the_inputs(self):
        request = _make_extend_request(prompt="she leaves", scene="A street at night.")
        artifacts = VideoWorkingArtifacts(
            metadata={
                "scene": "A street at night.",
                "prompt_sent": "she leaves",
                "enhanced_prompt": "She turns and walks into the rain.",
                "enhanced_scene": "A street at night.",
            }
        )
        payload = build_video_config_payload(request, artifacts)
        assert payload["prompt"] == "She turns and walks into the rain."
        assert payload["scene"] == "A street at night."
        assert payload["prompt_input"] == "she leaves" and payload["scene_input"] == "A street at night."
        assert "street" not in payload["prompt"]

    @pytest.mark.parametrize("extends", [True, False], ids=["extend", "text to video"])
    def test_an_action_only_rewrite_records_the_users_scene_and_no_enhanced_scene(self, extends):
        """No ``enhanced_scene`` metadata: ``scene`` is the user's own and ``scene_input`` repeats it, which tells it from a rewrite of a blank scene."""
        make_request = _make_extend_request if extends else _make_video_request
        artifacts = VideoWorkingArtifacts(metadata={"scene": "A street at night.", "prompt_sent": "she leaves", "enhanced_prompt": "She turns and walks into the rain."})
        payload = build_video_config_payload(make_request(prompt="she leaves", scene="A street at night."), artifacts)
        assert payload["prompt"] == "She turns and walks into the rain."
        assert payload["scene"] == "A street at night." == payload["scene_input"]
        assert payload["prompt_input"] == "she leaves"

    def test_enhanced_empty_continuation_records_no_prompt_input(self):
        request = _make_extend_request(scene="A street at night.")
        artifacts = VideoWorkingArtifacts(metadata={"enhanced_prompt": "She keeps walking.", "enhanced_scene": "A street at night."})
        payload = build_video_config_payload(request, artifacts)
        assert payload["prompt"] == "She keeps walking." and "prompt_input" not in payload

    def test_legacy_stripped_action_is_recorded_as_sent(self):
        """The old dialogue was dropped before generation: the record holds what the model got, not the template."""
        request = _make_extend_request(_make_extend_source(scene=None, prompt='She says "go." Then she sighs.'), prompt='She says "go." Then she sighs.')
        artifacts = VideoWorkingArtifacts(metadata={"prompt_sent": "Then she sighs."})
        payload = build_video_config_payload(request, artifacts)
        assert payload["prompt"] == "Then she sighs." and "scene" not in payload

    def test_empty_continuation_records_an_empty_prompt(self):
        payload = build_video_config_payload(_make_extend_request(scene="A street."), VideoWorkingArtifacts(metadata={"scene": "A street.", "prompt_sent": ""}))
        assert payload["prompt"] == "" and payload["scene"] == "A street."

    @pytest.mark.parametrize(("has_audio", "no_audio", "expected"), [(True, True, False), (False, False, False)])
    def test_audio_is_what_the_joined_clip_has(self, has_audio, no_audio, expected):
        request = _make_extend_request(_make_extend_source(has_audio=has_audio), no_audio=no_audio)
        assert build_video_config_payload(request, VideoWorkingArtifacts())["generation"]["audio"] is expected

    def test_source_video_is_recorded_with_the_home_directory_as_tilde(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        request = _make_extend_request(_make_extend_source(path=tmp_path / "videos" / "clip.mp4"))
        assert build_video_config_payload(request, VideoWorkingArtifacts())["source_video"] == "~/videos/clip.mp4"
        settings = recorded_settings(build_video_config_payload(request, VideoWorkingArtifacts()))
        assert settings.source_video == str(tmp_path / "videos" / "clip.mp4")

    def test_recorded_settings_round_trip(self):
        request = _make_extend_request(prompt="She walks away.", scene="A street.")
        artifacts = VideoWorkingArtifacts(metadata={"scene": "A street.", "prompt_sent": "She walks away."})
        settings = recorded_settings(json.loads(json.dumps(build_video_config_payload(request, artifacts))))
        assert (settings.workflow, settings.scene, settings.prompt) == ("extend", "A street.", "She walks away.")
        assert (settings.source_video, settings.extend_frames, settings.frame_count) == ("/videos/clip.mp4", 48, 97)

    def test_recorded_settings_of_other_videos_have_no_extend_fields(self):
        settings = recorded_settings(build_video_config_payload(_make_video_request(), VideoWorkingArtifacts()))
        assert settings.source_video is None and settings.extend_frames is None

    def test_extend_of_extend_copies_the_scene_unchanged_and_uses_the_prompt_as_what_just_happened(self):
        first = _make_extend_request(prompt="She walks away.", scene="A street at night.")
        first_payload = build_video_config_payload(first, VideoWorkingArtifacts(metadata={"scene": "A street at night.", "prompt_sent": "She walks away."}))
        recorded = recorded_settings(first_payload)
        # The next link starts from the joined clip, pre-filled with the recorded scene, and sends it as it is.
        second_source = _make_extend_source(path=Path("/videos/clip-extended.mp4"), frame_count=first_payload["frame_count"], scene=recorded.scene, prompt=recorded.prompt)
        second = _make_extend_request(second_source, prompt="A taxi stops.", scene=recorded.scene)
        second_payload = build_video_config_payload(second, VideoWorkingArtifacts(metadata={"scene": recorded.scene, "prompt_sent": "A taxi stops."}))
        assert second_payload["scene"] == first_payload["scene"] == "A street at night."
        assert second_source.prompt == "She walks away."
        assert second_payload["frame_count"] == 97 + 48 and second_payload["source_video"] == "/videos/clip-extended.mp4"


class TestBuildVideoHdrPayload:
    def _source(self, **overrides):
        request = _make_video_request(prompt="a knight rides in", scene="A castle.", seed=11, steps=8, **overrides)
        return json.loads(json.dumps(build_video_config_payload(request, VideoWorkingArtifacts(generation_time=30.0, metadata={"scene": "A castle."}))))

    def _hdr(self, source, look="natural", **overrides):
        kwargs = dict(source_path="/media/clips/a.mp4", look=look, generation_time=4.26)
        return build_video_hdr_payload(source, **{**kwargs, **overrides})

    def test_a_copy_keeps_the_settings_of_its_source_and_adds_the_look_and_where_it_came_from(self):
        source = self._source()

        payload = self._hdr(source, "vivid")

        assert {key: value for key, value in payload.items() if key not in ("generation", "copied_from")} == {key: value for key, value in source.items() if key != "generation"}
        assert payload["generation"] == {**source["generation"], "time": 4.3, "hdr": {"look": "vivid"}}
        assert payload["copied_from"] == "/media/clips/a.mp4"

    def test_the_source_is_not_changed(self):
        source = self._source()
        before = json.dumps(source, sort_keys=True)

        self._hdr(source)

        assert json.dumps(source, sort_keys=True) == before

    def test_a_copy_of_an_upscale_keeps_the_upscale_block_and_the_originals_workflow(self):
        upscaled = _upscale_payload(self._source())

        payload = self._hdr(upscaled)

        assert (payload["workflow"], payload["source"]) == ("upscale", upscaled["source"])
        assert payload["generation"]["upscale"] == _VIDEO_UPSCALE
        assert payload["generation"]["hdr"] == {"look": "natural"}

    @pytest.mark.parametrize("source", [None, {}])
    def test_a_clip_without_settings_gets_a_copy_with_only_the_generation_and_the_origin(self, source):
        payload = self._hdr(source)

        assert payload == {"generation": {"time": 4.3, "hdr": {"look": "natural"}}, "copied_from": "/media/clips/a.mp4"}

    @pytest.mark.parametrize("look", ["natural", "vivid"])
    def test_the_look_survives_the_round_trip_through_the_file(self, look):
        settings = recorded_settings(self._hdr(self._source(), look))

        assert settings.generation["hdr"] == {"look": look}
        assert settings.copied_from is not None

    @pytest.mark.parametrize("hdr", [{"look": "strong"}, {"look": None}, {}, "vivid", 3, None])
    def test_an_unknown_look_is_not_read_back(self, hdr):
        assert "hdr" not in recorded_settings({"workflow": "txt2vid", "frame_count": 9, "generation": {"hdr": hdr}}).generation


def _new_first_payload() -> dict:
    """Part 1 of a New chain: an image clip that followed a track, enhanced, with references."""
    request = _make_video_request(
        prompt="She walks away.",
        scene="A street at night.",
        image_path="/in/start.png",
        reference_paths=("/in/ref.png",),
        audio_track=AudioTrack("/in/voice.mp3", 2.0),
        fps=24.0,
        num_frames=97,
        enhance_record={"settings": {"scene": True}, "model": "m", "tier": "t", "format": "f"},
    )
    return build_video_config_payload(request, VideoWorkingArtifacts(generation_time=30.04, metadata={"scene": "A street at night."}))


def _extend_first_payload() -> dict:
    """Part 1 of an Extend chain that continued from a point of its source and followed a track."""
    source = _make_extend_source(frame_count=61)
    original = Path("/videos/walk.mp4")
    spec = ExtendSpec(source, 48, ExtendCut(keep_frames=61, seconds=2.5, original=original))
    request = _make_extend_request(source, extend=spec, audio_track=AudioTrack("/in/voice.mp3", 2.0), prompt="She walks away.")
    return build_video_config_payload(request, VideoWorkingArtifacts(generation_time=20.0, metadata={"scene": "A woman.", "prompt_sent": "She walks away."}))


class TestChainConfigPayload:
    def test_a_new_chain_keeps_part_one_and_updates_what_the_file_holds_now(self):
        first = _new_first_payload()

        payload = chain_config_payload(first, frame_count=193, audio_track_end=10.0, generation_time=75.46, parts=3)

        assert payload["frame_count"] == 193
        assert payload["audio_track_end"] == 10.0
        assert payload["generation"]["time"] == 75.5
        assert payload["parts"] == 3
        kept = {key: value for key, value in payload.items() if key not in ("frame_count", "audio_track_end", "generation", "parts")}
        assert kept == {key: value for key, value in first.items() if key not in ("frame_count", "audio_track_end", "generation")}
        assert payload["workflow"] == "img2vid" and "source_video" not in payload and "extend_frames" not in payload
        assert payload["generation"] == {**first["generation"], "time": 75.5}

    def test_an_extend_chain_keeps_its_source_and_point_and_counts_the_new_frames(self):
        first = _extend_first_payload()

        payload = chain_config_payload(first, frame_count=61 + 96, audio_track_end=6.0, generation_time=45.0, parts=2, extend_frames=96)

        assert (payload["workflow"], payload["source_video"], payload["extend_from"]) == ("extend", first["source_video"], 2.5)
        assert (payload["frame_count"], payload["extend_frames"], payload["parts"]) == (157, 96, 2)
        assert first["extend_frames"] == 48

    def test_an_unknown_track_end_is_dropped_not_carried_from_part_one(self):
        first = _new_first_payload()
        assert "audio_track_end" in first
        assert "audio_track_end" not in chain_config_payload(first, frame_count=193, audio_track_end=None, generation_time=60.0, parts=2)

    def test_part_one_is_not_modified(self):
        first = _new_first_payload()
        snapshot = json.loads(json.dumps(first))

        chain_config_payload(first, frame_count=193, audio_track_end=10.0, generation_time=99.0, parts=2)

        assert first == snapshot

    def test_a_zero_time_leaves_no_time(self):
        assert "time" not in chain_config_payload(_new_first_payload(), frame_count=193, audio_track_end=None, generation_time=0.0, parts=2)["generation"]

    def test_the_chain_payload_round_trips_through_the_file_tag(self, tmp_path):
        payload = chain_config_payload(_extend_first_payload(), frame_count=157, audio_track_end=6.0, generation_time=45.0, parts=2, extend_frames=96)

        settings = recorded_settings(json.loads(json.dumps(payload)))

        assert (settings.parts, settings.frame_count, settings.extend_frames, settings.audio_track_end) == (2, 157, 96, 6.0)
        assert settings.workflow == "extend" and settings.generation["time"] == 45.0


class TestChainNextScenes:
    def test_the_scenes_a_review_changed_are_recorded_by_position_with_blank_ones_kept(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two")), VideoWorkingArtifacts())

        payload = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3, next_scenes=("A", ""))

        assert payload["next_scenes"] == ["A", ""]
        assert "next_scenes" not in first

    def test_without_a_change_the_payload_has_no_next_scenes_and_keeps_every_other_key(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two")), VideoWorkingArtifacts())

        plain = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3)
        none = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3, next_scenes=None)

        assert plain == none and "next_scenes" not in plain

    def test_recorded_next_scenes_are_read_back_and_anything_else_gives_none(self):
        assert recorded_settings({"next_scenes": ["", "x"]}).next_scenes == ("", "x")
        assert recorded_settings({}).next_scenes == ()
        for value in ("one", 5, {"a": 1}, None):
            assert recorded_settings({"next_scenes": value}).next_scenes == ()


class TestRetakenChainTexts:
    def test_the_texts_of_a_part_retaken_with_an_edit_replace_part_ones_lists(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two"), next_parts_input=("a", "b")), VideoWorkingArtifacts())

        payload = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3, next_parts=("edited", "two"), next_parts_input=("edited", "b"))

        assert (payload["next_parts"], payload["next_parts_input"]) == (["edited", "two"], ["edited", "b"])
        assert (first["next_parts"], first["next_parts_input"]) == (["one", "two"], ["a", "b"])

    def test_none_keeps_the_texts_part_one_recorded(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two"), next_parts_input=("a", "b")), VideoWorkingArtifacts())

        payload = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3, next_parts=None, next_parts_input=None)

        assert (payload["next_parts"], payload["next_parts_input"]) == (["one", "two"], ["a", "b"])

    def test_the_inputs_stay_out_when_only_the_texts_are_given(self):
        first = build_video_config_payload(_make_video_request(next_parts=("one", "two")), VideoWorkingArtifacts())

        payload = chain_config_payload(first, frame_count=129, audio_track_end=None, generation_time=20.0, parts=3, next_parts=("edited", "two"))

        assert payload["next_parts"] == ["edited", "two"] and "next_parts_input" not in payload


class TestRecordedLongestPart:
    def test_a_chain_made_under_a_cap_records_it_and_one_without_leaves_the_key_out(self):
        first = _new_first_payload()

        assert chain_config_payload(first, frame_count=193, audio_track_end=None, generation_time=60.0, parts=2, longest_part=15.58)["longest_part"] == 15.58
        assert "longest_part" not in chain_config_payload(first, frame_count=193, audio_track_end=None, generation_time=60.0, parts=2)
        assert "longest_part" not in first

    def test_the_cap_round_trips_through_the_file_tag(self):
        payload = chain_config_payload(_extend_first_payload(), frame_count=157, audio_track_end=6.0, generation_time=45.0, parts=2, extend_frames=96, longest_part=15.58)

        assert recorded_settings(json.loads(json.dumps(payload))).longest_part == 15.58

    @pytest.mark.parametrize(("recorded", "expected"), [(15.58, 15.58), (10, 10.0), ("10.5", 10.5), (None, None), ("long", None), (True, None)])
    def test_longest_part_is_read_as_a_top_level_number(self, recorded, expected):
        assert recorded_settings({"workflow": "txt2vid", "longest_part": recorded}).longest_part == expected

    def test_a_file_without_the_key_has_no_longest_part(self):
        assert recorded_settings(build_video_config_payload(_make_video_request(), VideoWorkingArtifacts())).longest_part is None


class TestRecordedParts:
    @pytest.mark.parametrize(("recorded", "expected"), [(3, 3), ("3", 3), (None, None), ("many", None), (True, None), ("", None)])
    def test_parts_is_read_as_a_top_level_int(self, recorded, expected):
        assert recorded_settings({"workflow": "txt2vid", "parts": recorded}).parts == expected

    def test_a_file_without_the_key_has_no_parts(self):
        assert recorded_settings(build_video_config_payload(_make_video_request(), VideoWorkingArtifacts())).parts is None

    def test_parts_in_the_generation_block_is_not_read(self):
        assert recorded_settings({"generation": {"parts": 4}}).parts is None
