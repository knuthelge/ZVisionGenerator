"""Tests for the H3 text encoder: the cut Qwen3-VL, its filters and loader, and contracts against diffusers' encoder steps.

Everything runs on a tiny Qwen3-VL (52 decoder layers, a four-block vision tower) with a byte-level tokenizer and a
processor written to ``tmp_path``; nothing real is loaded.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("diffusers")
pytest.importorskip("torchvision")  # Qwen3-VL's processor needs it; macOS does not install it
safetensors_torch = pytest.importorskip("safetensors.torch")
PIL_Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

from zvisiongenerator.backends.cuda.video.h3 import text_encoder  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.text_encoder import (  # noqa: E402
    TEXT_TAG,
    VIDEO_TAG,
    empty_text_encoder,
    encode,
    load_text_encoder,
    tokenize_continuation,
    tokenize_presentation,
    wanted_tensor,
)

_SPECIAL = ["<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
_LAYERS = 52  # the tiny checkpoint has more layers than the 50 the encoder keeps, as the real one does
_PROMPT = "a red cat walks"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Return a tiny checkpoint: tokenizer and processor directories, the config, and a random float32 reference model."""
    from tokenizers import pre_tokenizers
    from transformers import Qwen2TokenizerFast, Qwen2VLImageProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor

    root = tmp_path_factory.mktemp("tiny_h3_te")
    vocab = {char: index for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Qwen2TokenizerFast(vocab=vocab, merges=[], unk_token="<|endoftext|>", pad_token="<|endoftext|>", additional_special_tokens=_SPECIAL)
    tokenizer.save_pretrained(root / "tokenizer")
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(root / "tokenizer"))
    images = Qwen2VLImageProcessor(patch_size=4, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 64, "longest_edge": 4096})
    processor = Qwen3VLProcessor(
        image_processor=images, tokenizer=tokenizer, video_processor=Qwen3VLVideoProcessor(patch_size=4, merge_size=2, temporal_patch_size=2, size={"shortest_edge": 64, "longest_edge": 4096})
    )
    processor.save_pretrained(root / "processor")
    ids = {token: tokenizer.convert_tokens_to_ids(token) for token in _SPECIAL}
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": _LAYERS,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        },
        vision_config={
            "depth": 4,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [1, 2, 3],
        },
        image_token_id=ids["<|image_pad|>"],
        video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"],
        vision_end_token_id=ids["<|vision_end|>"],
    )
    config.save_pretrained(root / "config")
    torch.manual_seed(0)
    reference = Qwen3VLForConditionalGeneration(config).eval()
    return types.SimpleNamespace(root=root, config=config, reference=reference, tokenizer=tokenizer, processor=processor)


def _cut_model(tiny, *, vision: bool = True):
    """Return the 50-layer encoder in float32 holding the reference model's weights."""
    model = empty_text_encoder(tiny.config, layers=50, vision=vision, dtype=torch.float32)
    state = {name[len("model.") :]: tensor for name, tensor in tiny.reference.state_dict().items() if wanted_tensor(name, 50, vision)}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _keyframes(count: int):
    colors = [(10, 200, 30), (200, 40, 90)]
    return [PIL_Image.new("RGB", (40, 24), colors[index]) for index in range(count)]


def _diffusers_step(tiny, step_class, **inputs):
    """Run diffusers' encoder step on the reference model; return its ``(prompt_embeds, text_token_tags)``."""
    from diffusers.modular_pipelines import PipelineState

    components = types.SimpleNamespace(
        text_encoder=tiny.reference,
        tokenizer=tiny.tokenizer,
        processor=tiny.processor,
        text_encoder_layer=50,
        _execution_device=torch.device("cpu"),
        text_tag=TEXT_TAG,
        video_tag=VIDEO_TAG,
        fps=24.0,
    )
    state = PipelineState()
    for name, value in inputs.items():
        state.set(name, value)
    _, state = step_class()(components, state)
    return state.get("prompt_embeds"), state.get("text_token_tags")


# --- filters -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "vision", "wanted"),
    [
        ("model.language_model.embed_tokens.weight", True, True),
        ("model.language_model.layers.49.mlp.down_proj.weight.absmax", True, True),
        ("model.language_model.layers.50.self_attn.q_proj.weight", True, False),
        ("model.language_model.norm.weight", True, False),
        ("lm_head.weight", True, False),
        ("model.visual.blocks.0.attn.qkv.weight", True, True),
        ("model.visual.blocks.0.attn.qkv.weight", False, False),
    ],
)
def test_wanted_tensor(name, vision, wanted):
    assert wanted_tensor(name, 50, vision) is wanted


# --- the cut model -----------------------------------------------------------------------------------------------


def test_empty_encoder_keeps_the_layers_with_an_identity_norm(tiny):
    model = empty_text_encoder(tiny.config, layers=50, vision=True)

    assert len(model.language_model.layers) == 50
    assert isinstance(model.language_model.norm, torch.nn.Identity)
    assert model.visual is not None
    assert {param.device.type for param in model.parameters()} == {"meta"}
    assert {param.dtype for param in model.parameters()} == {torch.bfloat16}
    assert tiny.config.text_config.num_hidden_layers == _LAYERS  # the checkpoint's config is left alone


def test_empty_encoder_without_vision_has_no_vision_tower(tiny):
    model = empty_text_encoder(tiny.config, layers=50, vision=False)

    assert model.visual is None
    assert not any(name.startswith("visual.") for name in model.state_dict())


def test_empty_encoder_refuses_a_layer_count_outside_the_checkpoint(tiny):
    with pytest.raises(ValueError, match="between 1 and 52"):
        empty_text_encoder(tiny.config, layers=_LAYERS + 1)


def test_the_tap_is_the_raw_output_of_the_last_kept_layer(tiny):
    model = _cut_model(tiny)
    captured = []
    handle = model.language_model.layers[-1].register_forward_hook(lambda _module, _args, output: captured.append(output))
    presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", [])

    result = encode(model, presentation, "cpu")
    handle.remove()

    assert torch.equal(result, captured[0])
    # With the stock final norm the last hidden state is the normalised one, which is not the conditioning.
    stock = _cut_model(tiny)
    stock.language_model.norm = torch.nn.RMSNorm(32)
    assert not torch.allclose(encode(stock, presentation, "cpu"), result)


def _old_encode(model, presentation):
    """Return what ``encode`` returned before the memory savings: every hidden state requested, the last one taken, pixels given to the model."""
    ids = torch.tensor([presentation.token_ids])
    types = torch.tensor([presentation.mm_token_type_ids])
    vision = {name: value.to(model.dtype) if name.startswith("pixel_") else value for name, value in presentation.vision_inputs.items()}
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=types, use_cache=False, output_hidden_states=True, **vision).hidden_states[-1]


def _presentations(tiny):
    """Return text-only, one-picture, three-picture and continuation (pictures plus video tail) presentations of the same prompt."""
    tokenizer, processor = tiny.root / "tokenizer", tiny.root / "processor"
    return {
        "text": tokenize_presentation(_PROMPT, tokenizer, processor, []),
        "one picture": tokenize_presentation(_PROMPT, tokenizer, processor, _keyframes(1)),
        "three pictures": tokenize_presentation(_PROMPT, tokenizer, processor, [*_keyframes(2), _keyframes(1)[0]]),
        "pictures and tail": tokenize_continuation(_PROMPT, tokenizer, processor, _keyframes(2), _tail(), True),
    }


@pytest.mark.parametrize("name", ["text", "one picture", "three pictures", "pictures and tail"])
def test_encode_is_bit_identical_to_requesting_every_hidden_state(tiny, name):
    model = _cut_model(tiny)
    presentation = _presentations(tiny)[name]

    assert torch.equal(encode(model, presentation, "cpu"), _old_encode(model, presentation))


def test_the_model_takes_the_vision_tower_output_in_place_of_pixels():
    import inspect

    from transformers import Qwen3VLModel

    # encode relies on this interface of transformers' Qwen3VLModel; re-check it after every upgrade
    assert "mm_encoder_outputs" in inspect.signature(Qwen3VLModel.forward).parameters
    assert callable(Qwen3VLModel.get_image_features) and callable(Qwen3VLModel.get_video_features)


def test_encode_asks_the_model_for_no_hidden_states(tiny):
    model = _cut_model(tiny)
    calls, outputs = [], []
    model.register_forward_pre_hook(lambda _module, _args, kwargs: calls.append(kwargs), with_kwargs=True)
    model.register_forward_hook(lambda _module, _args, output: outputs.append(output))

    encode(model, _presentations(tiny)["one picture"], "cpu")

    assert not calls[0].get("output_hidden_states")
    assert outputs[0].hidden_states is None


def test_encode_runs_the_vision_tower_before_the_layers_and_takes_it_off_the_device_first(tiny):
    model = _cut_model(tiny)
    events = []
    visual_to = model.visual.to
    model.visual.to = lambda target, *args, **kwargs: (events.append(f"visual to {target}"), visual_to(target, *args, **kwargs))[1]
    model.visual.register_forward_hook(lambda *_args: events.append("tower"))
    model.language_model.layers[0].register_forward_pre_hook(lambda *_args: events.append("layer 0"))

    encode(model, _presentations(tiny)["pictures and tail"], "cpu")

    # on, the picture tower, the video tower, off, and only then the first decoder layer
    assert events == ["visual to cpu", "tower", "tower", "visual to cpu", "layer 0"]


def test_the_vision_tower_leaves_the_device_even_when_it_fails(tiny):
    model = _cut_model(tiny)
    moves = []
    visual_to = model.visual.to
    model.visual.to = lambda target, *args, **kwargs: (moves.append(str(target)), visual_to(target, *args, **kwargs))[1]
    model.get_image_features = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("out of memory"))

    with pytest.raises(RuntimeError, match="out of memory"):
        encode(model, _presentations(tiny)["one picture"], "cpu")

    assert moves == ["cpu", "cpu"]  # on, then off again


def test_encoding_again_gives_the_same_conditioning(tiny):
    model = _cut_model(tiny)
    presentations = _presentations(tiny)
    first = encode(model, presentations["pictures and tail"], "cpu")

    encode(model, presentations["text"], "cpu")
    encode(model, presentations["one picture"], "cpu")
    again = encode(model, presentations["pictures and tail"], "cpu")

    assert torch.equal(first, again)


def test_encode_is_bit_identical_in_bfloat16_too(tiny):
    model = _cut_model(tiny).to(torch.bfloat16)
    presentation = _presentations(tiny)["pictures and tail"]

    assert torch.equal(encode(model, presentation, "cpu"), _old_encode(model, presentation))


def test_encode_does_not_touch_the_vision_tower_for_a_text_prompt(tiny):
    model = _cut_model(tiny)
    calls = []
    model.visual.to = lambda *args, **kwargs: calls.append(args)

    encode(model, _presentations(tiny)["text"], "cpu")

    assert calls == []


def test_the_embedding_lookup_runs_where_the_weights_are_and_hands_over_to_the_device():
    embedding = torch.nn.Embedding(10, 4)
    text_encoder._gather_on_cpu(embedding, "meta")

    rows = embedding(torch.tensor([[1, 2, 3]]))

    assert embedding.weight.device.type == "cpu"
    assert rows.device.type == "meta"
    assert rows.shape == (1, 3, 4)


def test_encode_refuses_keyframes_without_a_vision_tower(tiny):
    presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", _keyframes(1))

    with pytest.raises(ValueError, match="vision tower"):
        encode(_cut_model(tiny, vision=False), presentation, "cpu")


# --- contracts against diffusers' encoder steps ------------------------------------------------------------------


def test_text_only_presentation_matches_the_t2va_step(tiny):
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3TextEncoderStep

    expected, expected_tags = _diffusers_step(tiny, MiniMaxH3TextEncoderStep, prompt=_PROMPT)

    presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", [])
    embeds = encode(_cut_model(tiny), presentation, "cpu")

    assert list(presentation.token_ids) == tiny.tokenizer(_PROMPT, add_special_tokens=False)["input_ids"]
    assert torch.equal(torch.tensor(presentation.token_tags), expected_tags)
    assert not presentation.vision_inputs
    assert embeds.shape == expected.shape == (1, len(presentation.token_ids), 32)
    torch.testing.assert_close(embeds, expected, rtol=1e-5, atol=1e-6)


def test_the_t2va_presentation_does_not_read_the_processor(tiny, tmp_path):
    presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tmp_path / "missing", [])

    assert len(presentation.token_ids) == len(presentation.token_tags) > 0


def test_keyframe_presentation_matches_the_fl2va_step(tiny):
    count = 2
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3FL2VATextEncoderStep

    images = _keyframes(count)
    expected, expected_tags = _diffusers_step(tiny, MiniMaxH3FL2VATextEncoderStep, prompt=_PROMPT, keyframes=images)

    presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", images)
    embeds = encode(_cut_model(tiny), presentation, "cpu")

    assert torch.equal(torch.tensor(presentation.token_tags), expected_tags)
    assert VIDEO_TAG in presentation.token_tags
    assert list(presentation.mm_token_type_ids) == tiny.processor.create_mm_token_type_ids([list(presentation.token_ids)])[0]
    assert set(presentation.mm_token_type_ids) == {0, 1}
    pads = presentation.token_ids.count(tiny.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    assert pads == count * 15  # a 40x24 image is a 10x6 patch grid, 15 merged positions
    assert embeds.shape == expected.shape == (1, len(presentation.token_ids), 32)
    torch.testing.assert_close(embeds, expected, rtol=1e-5, atol=1e-6)


def _tail(count: int = 22):
    return np.random.default_rng(3).integers(0, 256, (count, 32, 48, 3), dtype=np.uint8)


def _text_of(tiny, presentation) -> str:
    """Return the presentation's text with every vision block collapsed to a marker."""
    ids = list(presentation.token_ids)
    start, end = (tiny.tokenizer.convert_tokens_to_ids(token) for token in ("<|vision_start|>", "<|vision_end|>"))
    out, inside = [], False
    for token in ids:
        if token == start:
            inside = True
            out.append("[vision]")
        elif token == end:
            inside = False
        elif not inside:
            out.append(tiny.tokenizer.decode([token]))
    return "".join(out)


@pytest.mark.parametrize("sound", [None, "held"], ids=["silent", "sound"])
def test_continuation_presentation_matches_the_ref2va_step(tiny, sound):
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference, MiniMaxH3VideoReference
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

    images, tail = _keyframes(2), _tail()
    references = [*(MiniMaxH3ImageReference(image=image) for image in images), MiniMaxH3VideoReference(frames=tail, fps=24.0, audio=torch.zeros(2, 8) if sound else None)]
    expected, expected_tags = _diffusers_step(tiny, MiniMaxH3Ref2VATextEncoderStep, prompt=_PROMPT, normalized_references=references)

    presentation = tokenize_continuation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", images, tail, bool(sound))
    embeds = encode(_cut_model(tiny), presentation, "cpu")

    assert torch.equal(torch.tensor(presentation.token_tags), expected_tags)
    assert set(presentation.mm_token_type_ids) == {0, 1, 2}  # text, picture, video
    assert set(presentation.vision_inputs) == {"pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"}
    assert embeds.shape == expected.shape
    torch.testing.assert_close(embeds, expected, rtol=1e-5, atol=1e-6)


def test_the_continuation_labels_run_pictures_then_audio_then_video_then_the_prompt(tiny):
    presentation = tokenize_continuation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", _keyframes(2), _tail(), True)

    text = _text_of(tiny, presentation)

    labels = ["<Picture 1>: ", "<Picture 2>: ", "<Audio 1>: ", "<Video 1>: "]
    assert [text.index(label) for label in labels] == sorted(text.index(label) for label in labels)
    assert text.endswith(f"[vision]{_PROMPT}")
    assert "<0.2 seconds>" in text  # the first merged pair of the 2 fps tail


def test_the_continuation_pictures_are_the_presentations_pictures(tiny):
    images = _keyframes(2)
    pictures = tokenize_presentation("", tiny.root / "tokenizer", tiny.root / "processor", images)

    presentation = tokenize_continuation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", images, _tail(), False)

    size = len(pictures.token_ids)
    assert presentation.token_ids[:size] == pictures.token_ids
    assert presentation.token_tags[:size] == pictures.token_tags
    assert torch.equal(presentation.vision_inputs["pixel_values"], pictures.vision_inputs["pixel_values"])
    assert torch.equal(presentation.vision_inputs["image_grid_thw"], pictures.vision_inputs["image_grid_thw"])


# --- the NF4 loader ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def packed_tensors(tiny):
    """Return the reference model's tensors as a checkpoint holds them: NF4 decoder linears, everything else bfloat16 (packed once, it is slow)."""
    from zvisiongenerator.backends.cuda import quant

    pytest.importorskip("bitsandbytes")
    tensors = {}
    for name, tensor in tiny.reference.state_dict().items():
        if name.startswith("model.language_model.layers.") and name.endswith("_proj.weight"):
            tensors.update(quant.pack_nf4(name, tensor, "cpu"))
        else:
            tensors[name] = tensor.to(torch.bfloat16)
    return {name: tensor.contiguous() for name, tensor in tensors.items()}


def _write_shards(packed, directory, *, drop=lambda _name: False):
    """Write *packed* (less the tensors *drop* accepts) as two shards in *directory*; return their paths."""
    names = sorted(name for name in packed if not drop(name))
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / "model-00001-of-00002.safetensors", directory / "model-00002-of-00002.safetensors"]
    safetensors_torch.save_file({name: packed[name] for name in names[::2]}, str(paths[0]))
    safetensors_torch.save_file({name: packed[name] for name in names[1::2]}, str(paths[1]))
    return paths


@pytest.fixture
def streaming_spies(monkeypatch):
    """Replace the block streaming (it pins memory, which needs a GPU) with recorders; return their call lists."""
    streamed, moved = [], []
    monkeypatch.setattr(text_encoder, "stream_blocks", lambda blocks, device: streamed.append((list(blocks), device)))
    monkeypatch.setattr(text_encoder, "move_outside", lambda model, blocks, device, keep=(): moved.append((model, blocks, device, list(keep))))
    return types.SimpleNamespace(streamed=streamed, moved=moved)


def test_load_builds_the_nf4_tower_and_the_vision_tower(tiny, packed_tensors, tmp_path, streaming_spies):
    from bitsandbytes.nn import Linear4bit

    paths = _write_shards(packed_tensors, tmp_path / "shards")

    model = load_text_encoder(tiny.root / "config", paths, "cpu", layers=50, vision=True)

    layers = model.language_model.layers
    assert len(layers) == 50
    assert isinstance(layers[0].self_attn.q_proj, Linear4bit)
    assert isinstance(layers[49].mlp.down_proj, Linear4bit)
    assert layers[0].self_attn.q_proj.weight.quant_state is not None
    assert not isinstance(model.visual.blocks[0].attn.qkv, Linear4bit)
    assert isinstance(model.language_model.norm, torch.nn.Identity)
    assert {param.dtype for param in model.visual.parameters()} == {torch.bfloat16}
    torch.testing.assert_close(model.language_model.embed_tokens.weight, tiny.reference.model.language_model.embed_tokens.weight.to(torch.bfloat16))
    torch.testing.assert_close(model.visual.blocks[0].attn.qkv.weight, tiny.reference.model.visual.blocks[0].attn.qkv.weight.to(torch.bfloat16))
    torch.testing.assert_close(layers[3].input_layernorm.weight, tiny.reference.model.language_model.layers[3].input_layernorm.weight.to(torch.bfloat16))
    assert not model.training


def test_load_streams_the_layers_and_keeps_the_rest_on_the_device(tiny, packed_tensors, tmp_path, streaming_spies):
    paths = _write_shards(packed_tensors, tmp_path / "shards")

    model = load_text_encoder(tiny.root / "config", paths, "cuda:7", layers=50, vision=True)

    ((blocks, streamed_device),) = streaming_spies.streamed
    assert blocks == list(model.language_model.layers)
    assert streamed_device == "cuda:7"
    ((moved_model, moved_blocks, moved_device, kept),) = streaming_spies.moved
    assert moved_model is model
    assert moved_blocks is model.language_model.layers
    assert moved_device == "cuda:7"
    assert kept == [model.language_model.embed_tokens, model.visual]  # both stay in system memory


def test_load_without_the_vision_tower_keeps_only_the_embeddings_in_system_memory(tiny, packed_tensors, tmp_path, streaming_spies):
    paths = _write_shards(packed_tensors, tmp_path / "shards")

    model = load_text_encoder(tiny.root / "config", paths, "cuda:7", layers=50, vision=False)

    ((_model, _blocks, _device, kept),) = streaming_spies.moved
    assert kept == [model.language_model.embed_tokens]


def test_a_loaded_nf4_encoder_encodes_text_and_keyframes(tiny, packed_tensors, tmp_path, streaming_spies):
    paths = _write_shards(packed_tensors, tmp_path / "shards")
    model = load_text_encoder(tiny.root / "config", paths, "cpu", layers=50, vision=True)

    for keyframes in ([], _keyframes(2)):
        presentation = tokenize_presentation(_PROMPT, tiny.root / "tokenizer", tiny.root / "processor", keyframes)
        embeds = encode(model, presentation, "cpu")
        assert embeds.shape == (1, len(presentation.token_ids), 32)
        assert embeds.dtype == torch.bfloat16
        assert torch.isfinite(embeds.float()).all()


def test_load_reads_only_what_the_cut_model_needs(tiny, packed_tensors, tmp_path, streaming_spies, monkeypatch):
    paths = _write_shards(packed_tensors, tmp_path / "shards")
    read = []
    original = text_encoder.iter_tensors

    def spy(path, wanted=None):
        for name, tensor in original(path, wanted):
            read.append(name)
            yield name, tensor

    monkeypatch.setattr(text_encoder, "iter_tensors", spy)

    model = load_text_encoder(tiny.root / "config", paths, "cpu", layers=50, vision=False)

    assert model.visual is None
    assert read
    assert not any(".layers.50." in name or ".layers.51." in name for name in read)
    assert not any(name.startswith(("lm_head.", "model.visual.", "model.language_model.norm.")) for name in read)
    assert "model.language_model.embed_tokens.weight" in read


def test_load_refuses_shards_that_miss_a_tensor_before_reading_any(tiny, packed_tensors, tmp_path, streaming_spies, monkeypatch):
    paths = _write_shards(packed_tensors, tmp_path / "shards", drop=lambda name: name == "model.language_model.layers.7.self_attn.k_proj.weight")
    monkeypatch.setattr(text_encoder, "iter_tensors", lambda *_args: pytest.fail("weights were read"))

    with pytest.raises(RuntimeError, match=r"do not hold every tensor.*layers\.7\.self_attn\.k_proj\.weight"):
        load_text_encoder(tiny.root / "config", paths, "cpu", layers=50, vision=True)


def test_load_refuses_an_incomplete_nf4_weight(tiny, packed_tensors, tmp_path, streaming_spies):
    paths = _write_shards(packed_tensors, tmp_path / "shards", drop=lambda name: name == "model.language_model.layers.2.mlp.up_proj.weight.nested_absmax")

    with pytest.raises(RuntimeError, match=r"layers\.2\.mlp\.up_proj\.weight is incomplete"):
        load_text_encoder(tiny.root / "config", paths, "cpu", layers=50, vision=True)


def test_load_refuses_layers_outside_the_checkpoint(tiny, packed_tensors, tmp_path, streaming_spies):
    paths = _write_shards(packed_tensors, tmp_path / "shards")

    with pytest.raises(ValueError, match="between 1 and 52"):
        load_text_encoder(tiny.root / "config", paths, "cpu", layers=60, vision=True)
