"""Tests for the ``<Video 1>`` block a Mac Extend with references shows the text encoder.

The numpy preprocessing and the presentation are compared with transformers' torch video processor and with CUDA's
``tokenize_continuation``, on a tiny tokenizer and processor written to ``tmp_path``. Nothing here needs MLX.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("diffusers")
pytest.importorskip("torchvision")  # the torch video processor, which the numpy port replaces, is the reference
from PIL import Image  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3.text_encoder import TEXT_TAG, VIDEO_TAG, tokenize_continuation  # noqa: E402
from zvisiongenerator.backends.mac.h3_video_block import VideoBlock, continuation_tokens, _preprocess, video_block  # noqa: E402

_SPECIAL = ["<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
_PROMPT = "[video continuation + reference generation] a red cat walks"
# The release's video processor (FL2VA/processor/video_preprocessor_config.json).
_RELEASE_VIDEO = {"size": {"longest_edge": 25165824, "shortest_edge": 4096}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}


def _tail(height: int, width: int, frames: int = 22, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (frames, height, width, 3), dtype=np.uint8)


def _sampled(tail: np.ndarray) -> list[np.ndarray]:
    """Return the frames diffusers shows the conditioner for *tail*, as its own sampler picks them."""
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

    return MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames(tail, 24.0, 2.0, 2)[0]


def _torch_processor():
    from transformers import Qwen3VLVideoProcessor

    return Qwen3VLVideoProcessor(**_RELEASE_VIDEO)


@pytest.mark.parametrize(("height", "width"), [(64, 96), (448, 768), (1088, 1920)], ids=["tiny", "768p", "largest"])
def test_the_numpy_pixels_and_grid_equal_the_torch_processors(height, width):
    sampled = _sampled(_tail(height, width))
    expected = _torch_processor()(videos=[np.stack(sampled)], do_sample_frames=False, return_tensors="pt")

    pixels, grid = _preprocess(sampled)

    assert grid.tolist() == expected["video_grid_thw"].tolist() == [[1, height // 16, width // 16]]
    assert pixels.dtype == np.float32 and pixels.shape == tuple(expected["pixel_values_videos"].shape)
    assert float(np.abs(pixels - expected["pixel_values_videos"].numpy()).max()) < 1e-5


def test_the_block_samples_the_22_frames_at_2_fps_and_labels_the_one_merged_pair():
    tail = _tail(64, 96)
    block = video_block(tail)

    assert isinstance(block, VideoBlock)
    assert block.grid.tolist() == [[1, 4, 6]] and block.pixels.shape == (24, 3 * 2 * 16 * 16)
    assert block.timestamps == (0.25,)  # the mean of the two sampled frames' times, 0 s and 0.5 s
    assert block.tokens_per_block == 6
    np.testing.assert_array_equal(block.pixels, _preprocess(_sampled(tail))[0])


# --- the presentation, against CUDA's ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Return a tiny byte-level tokenizer and a processor with the release's patch sizes, written to disk like the release's."""
    from tokenizers import pre_tokenizers
    from transformers import Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor

    root = tmp_path_factory.mktemp("mac_h3_video_block")
    vocab = {char: index for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    Qwen2TokenizerFast(vocab=vocab, merges=[], unk_token="<|endoftext|>", pad_token="<|endoftext|>", additional_special_tokens=_SPECIAL).save_pretrained(root / "tokenizer")
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(root / "tokenizer"))
    images = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 4096, "longest_edge": 16777216})
    Qwen3VLProcessor(image_processor=images, tokenizer=tokenizer, video_processor=_torch_processor()).save_pretrained(root / "processor")
    return root, tokenizer, Qwen3VLProcessor.from_pretrained(str(root / "processor"))


def _references() -> list[Image.Image]:
    return [Image.fromarray(np.random.default_rng(5).integers(0, 256, (96, 64, 3), dtype=np.uint8)), Image.fromarray(np.random.default_rng(6).integers(0, 256, (64, 96, 3), dtype=np.uint8))]


@pytest.mark.parametrize("sound", [False, True], ids=["silent", "sound"])
@pytest.mark.parametrize(("height", "width"), [(64, 96), (448, 768)], ids=["tiny", "768p"])
def test_the_presentation_tokens_tags_and_grids_equal_cudas(tiny, sound, height, width):
    root, tokenizer, processor = tiny
    images, tail = _references(), _tail(height, width)
    cuda = tokenize_continuation(_PROMPT, root / "tokenizer", root / "processor", images, tail, sound)

    grids = processor.image_processor(images=images, return_tensors="np")["image_grid_thw"]
    block = video_block(tail)
    tokens, tags = continuation_tokens(tokenizer, _PROMPT, image_grids=grids, video=block, has_sound=sound, text_tag=TEXT_TAG, video_tag=VIDEO_TAG)

    assert tuple(tokens) == cuda.token_ids
    assert tuple(tags) == cuda.token_tags
    assert grids.tolist() == cuda.vision_inputs["image_grid_thw"].tolist()
    assert block.grid.tolist() == cuda.vision_inputs["video_grid_thw"].tolist()
    assert float(np.abs(block.pixels - cuda.vision_inputs["pixel_values_videos"].numpy()).max()) < 1e-5
