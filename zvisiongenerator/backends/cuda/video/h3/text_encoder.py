"""The MiniMax H3 text encoder: a 50-layer Qwen3-VL in NF4, with its vision tower for keyframe conditioning.

H3 conditions on ``hidden_states[50]`` of Qwen3-VL-32B. A tower cut to 50 layers has the layer-50 output as its *last*
hidden state, which transformers replaces with the post-norm output; swapping the final norm for ``Identity`` makes
the last hidden state the raw layer-50 output, which is the conditioning the released weights were trained against.

The presentation is what diffusers' H3 text-encoder steps build: the prompt verbatim with no chat template and no
special tokens, preceded for each keyframe by a ``"<Picture i>: "`` label and a vision block whose rows count as video.
An Extend with reference images presents the references and the carried tail as diffusers' Ref2VA text encoder does:
the ``<Picture i>`` blocks, an ``<Audio 1>`` label when sound is held, then the tail as ``<Video 1>`` with one
timestamped vision block per merged frame pair.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends.cuda import quant
from zvisiongenerator.backends.cuda.block_streaming import move_outside, stream_blocks
from zvisiongenerator.utils.safetensors_stream import iter_tensors, read_header

if TYPE_CHECKING:
    import numpy as np
    import torch

__all__ = ["TEXT_ENCODER_LAYERS", "TEXT_TAG", "VIDEO_TAG", "Presentation", "empty_text_encoder", "encode", "load_text_encoder", "tokenize_continuation", "tokenize_presentation", "wanted_tensor"]

TEXT_ENCODER_LAYERS = 50  # decoder layers kept: the conditioning is the output of the 50th
TEXT_TAG = 1  # modality tag of a text row of the packed sequence
VIDEO_TAG = 0  # modality tag of a video row; a keyframe's vision block carries it
_CHECKPOINT_PREFIX = "model."  # tensors of the Qwen3-VL checkpoint live under it, the bare ``Qwen3VLModel`` omits it
_TOWER_LAYERS = "language_model.layers."  # the decoder layers, as the bare model names them


@dataclass(frozen=True)
class Presentation:
    """One tokenized H3 prompt: what the text encoder reads.

    Attributes:
        token_ids: The token ids, keyframe labels and vision blocks first, then the prompt.
        token_tags: The modality tag of each row (``TEXT_TAG``, or ``VIDEO_TAG`` inside a vision block).
        mm_token_type_ids: Qwen3-VL's own per-token modality type (0 text, 1 image) that lays out its rotary positions.
        vision_inputs: The processed keyframes by the encoder's parameter names (``pixel_values``, ``image_grid_thw``);
            empty for a text-only prompt.
    """

    token_ids: tuple[int, ...]
    token_tags: tuple[int, ...]
    mm_token_type_ids: tuple[int, ...]
    vision_inputs: Mapping[str, torch.Tensor]

    def __post_init__(self) -> None:
        if not len(self.token_ids) == len(self.token_tags) == len(self.mm_token_type_ids):
            raise ValueError(f"A presentation needs one tag and one type per token, got {len(self.token_ids)} ids, {len(self.token_tags)} tags and {len(self.mm_token_type_ids)} types.")


def tokenize_presentation(prompt: str, tokenizer_dir: Path, processor_dir: Path, images: Sequence[Any]) -> Presentation:
    """Return the presentation of *prompt* with the keyframe *images* (PIL images, in packed order) in front of it.

    Without images the prompt is tokenized verbatim and *processor_dir* is not read. With images, each one adds a
    ``"<Picture i>: "`` label and a vision block (start, one pad per merged patch, end) whose rows are tagged as video.

    Args:
        prompt: The text prompt.
        tokenizer_dir: The directory of the Qwen2 tokenizer.
        processor_dir: The directory of the Qwen3-VL processor (image processor and tokenizer).
        images: The keyframes, already fitted to the target canvas.
    """
    from transformers import Qwen2TokenizerFast

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir))
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not images:
        return Presentation(tuple(prompt_ids), (TEXT_TAG,) * len(prompt_ids), (0,) * len(prompt_ids), {})

    from transformers import Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(str(processor_dir))
    vision = processor.image_processor(images=list(images), return_tensors="pt")
    grids = vision["image_grid_thw"]
    merge_area = processor.image_processor.merge_size**2
    start, pad, end = (tokenizer.convert_tokens_to_ids(token) for token in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
    token_ids: list[int] = []
    token_tags: list[int] = []
    for index in range(len(images)):
        label = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
        block = [start] + [pad] * (int(grids[index].prod()) // merge_area) + [end]
        token_ids += label + block
        token_tags += [TEXT_TAG] * len(label) + [VIDEO_TAG] * len(block)
    token_ids += prompt_ids
    token_tags += [TEXT_TAG] * len(prompt_ids)
    mm_token_type_ids = processor.create_mm_token_type_ids([token_ids])[0]
    return Presentation(tuple(token_ids), tuple(token_tags), tuple(mm_token_type_ids), {"pixel_values": vision["pixel_values"], "image_grid_thw": grids})


def tokenize_continuation(prompt: str, tokenizer_dir: Path, processor_dir: Path, images: Sequence[Any], tail: np.ndarray, has_sound: bool) -> Presentation:
    """Return the presentation of *prompt* for an Extend with reference *images*: the pictures, the held sound's label, the carried *tail*, then the prompt.

    The order is diffusers' Ref2VA one: a ``"<Picture i>: "`` label and vision block per image, then ``"<Audio 1>: "`` when
    *has_sound* is true, then ``"<Video 1>: "`` followed by the tail's frames sampled at 2 fps, each merged pair a
    timestamped vision block; the prompt follows verbatim.

    Args:
        prompt: The text prompt, task tag included.
        tokenizer_dir: The directory of the Qwen2 tokenizer.
        processor_dir: The directory of the Qwen3-VL processor (image and video processors, tokenizer).
        images: The reference images, in packed order, at their own size.
        tail: The carried tail ``(22, height, width, 3)`` uint8 at 24 fps.
        has_sound: Whether sound is held under the tail, which adds the ``<Audio 1>`` label; a silent source has none.
    """
    import torch
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference, MiniMaxH3VideoReference
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

    from zvisiongenerator.utils.h3_memory import H3_FPS

    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir))
    processor = Qwen3VLProcessor.from_pretrained(str(processor_dir))
    sound = torch.empty(0) if has_sound else None  # the conditioner reads only whether a soundtrack is present, never its samples
    references = [*(MiniMaxH3ImageReference(image=image) for image in images), MiniMaxH3VideoReference(frames=tail, fps=float(H3_FPS), audio=sound)]
    step = MiniMaxH3Ref2VATextEncoderStep()
    vision, image_counts, video_counts, video_stamps = step._gather_vision_features(processor, references, float(H3_FPS))
    token_ids, token_tags = step._build_presentation(tokenizer, prompt, references, image_counts, video_counts, video_stamps, text_tag=TEXT_TAG, video_tag=VIDEO_TAG)
    mm_token_type_ids = processor.create_mm_token_type_ids([token_ids])[0]
    return Presentation(tuple(token_ids), tuple(token_tags), tuple(mm_token_type_ids), dict(vision))


def empty_text_encoder(config: Any, *, layers: int = TEXT_ENCODER_LAYERS, vision: bool = True, dtype: torch.dtype | None = None) -> Any:
    """Return a ``Qwen3VLModel`` without weights (on the meta device) cut to *layers* decoder layers, its final norm an ``Identity``.

    Args:
        config: The checkpoint's ``Qwen3VLConfig``; it is not modified.
        layers: How many decoder layers to keep.
        vision: Whether to keep the vision tower (without it, ``visual`` is ``None`` and images cannot be encoded).
        dtype: The dtype of the parameters; bfloat16 by default. The rotary buffers keep their own dtype.

    Raises:
        ValueError: If *layers* is not between 1 and the checkpoint's layer count.
    """
    import torch
    from accelerate import init_empty_weights
    from transformers import Qwen3VLModel

    available = config.text_config.num_hidden_layers
    if not 1 <= layers <= available:
        raise ValueError(f"The text encoder keeps between 1 and {available} layers, got {layers}.")
    config = copy.deepcopy(config)
    config.text_config.num_hidden_layers = layers
    if getattr(config.text_config, "layer_types", None):
        config.text_config.layer_types = list(config.text_config.layer_types)[:layers]
    with init_empty_weights():
        model = Qwen3VLModel(config)
    for param in model.parameters():
        param.data = param.data.to(dtype or torch.bfloat16)
    model.language_model.norm = torch.nn.Identity()
    if not vision:
        model.visual = None
    return model


def wanted_tensor(name: str, layers: int = TEXT_ENCODER_LAYERS, vision: bool = True) -> bool:
    """Return whether the checkpoint tensor *name* belongs to the cut model: the embeddings, the first *layers* decoder layers and, with *vision*, the vision tower.

    The final norm (replaced by ``Identity``), the layers beyond *layers* and ``lm_head`` are never read.
    """
    if not name.startswith(_CHECKPOINT_PREFIX):
        return False
    bare = name[len(_CHECKPOINT_PREFIX) :]
    if bare.startswith("visual."):
        return vision
    if bare.startswith(_TOWER_LAYERS):
        return int(bare[len(_TOWER_LAYERS) :].partition(".")[0]) < layers
    return bare.startswith("language_model.") and not bare.startswith("language_model.norm.")


def load_text_encoder(config_dir: Path, shards: Sequence[Path], device: Any, *, layers: int = TEXT_ENCODER_LAYERS, vision: bool = True) -> Any:
    """Build the cut Qwen3-VL from the NF4 *shards* and return it ready for :func:`encode`.

    The decoder layers stay in system memory and stream to *device* as they run. The token embeddings and the vision
    tower stay in system memory too: the embedding lookup runs there and only the gathered rows go to *device*, and
    :func:`encode` moves the vision tower to *device* only while it encodes the keyframes. The rotary buffers and norms
    live on *device*. The linears of the decoder layers are NF4 (``Linear4bit``); everything else is bfloat16.

    Args:
        config_dir: The directory holding the checkpoint's ``config.json``.
        shards: The safetensors files with the tensors (the NF4 build's, vision tower included).
        device: The GPU.
        layers: How many decoder layers to keep.
        vision: Whether to load the vision tower (needed to encode keyframes).

    Raises:
        RuntimeError: If the shards do not hold every tensor the model needs.
        ValueError: If *layers* is out of range.
    """
    import torch
    from transformers import AutoConfig

    model = empty_text_encoder(AutoConfig.from_pretrained(str(config_dir)), layers=layers, vision=vision, dtype=torch.bfloat16)
    linears = quant.swap_in_linear4bit(model, quant.nf4_linear_names(model, prefix=_TOWER_LAYERS), torch.bfloat16)
    _check_coverage(model, shards)
    renamed = ((name[len(_CHECKPOINT_PREFIX) :], tensor) for path in shards for name, tensor in iter_tensors(path, lambda name: wanted_tensor(name, layers, vision)))
    quant.fill_weights(model, quant.place_nf4(renamed, linears), ", ".join(path.name for path in shards), skipped=linears)
    _check_nf4_placed(linears)
    model.eval()
    stream_blocks(model.language_model.layers, device)
    embeddings = model.language_model.embed_tokens
    move_outside(model, model.language_model.layers, device, keep=[embeddings, *([model.visual] if model.visual is not None else [])])
    _gather_on_cpu(embeddings, device)
    return model


def encode(model: Any, presentation: Presentation, device: Any) -> torch.Tensor:
    """Return the ``[1, N, hidden]`` hidden state after the last decoder layer of *model* for *presentation* (the conditioning).

    The keyframes go through the vision tower first, which then leaves *device* before the decoder layers run; the
    language model receives the tower's output instead of the pixels. Only the last hidden state is requested, which with
    the ``Identity`` final norm is the raw output of the last layer.

    Raises:
        ValueError: If the presentation has images but *model* was loaded without its vision tower.
    """
    import torch

    if presentation.vision_inputs and getattr(model, "visual", None) is None:
        raise ValueError("The presentation has keyframes but the text encoder was loaded without its vision tower.")
    ids = torch.tensor([presentation.token_ids], dtype=torch.long, device=device)
    types = torch.tensor([presentation.mm_token_type_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        vision = _encode_vision(model, presentation.vision_inputs, device)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=types, use_cache=False, **vision)
    return output.last_hidden_state


def _encode_vision(model: Any, inputs: Mapping[str, torch.Tensor], device: Any) -> dict[str, Any]:
    """Return the keyword arguments that hand *inputs*' keyframes to *model* as vision-tower output, or none for a text-only prompt.

    The vision tower is on *device* only for this call; the pixels on *device* are freed when it returns. The grids stay
    in the arguments, the language model reads them for its rotary positions.
    """
    import torch

    if not inputs:
        return {}
    towers = {"image": ("pixel_values", "image_grid_thw", model.get_image_features), "video": ("pixel_values_videos", "video_grid_thw", model.get_video_features)}
    grids = {name: value.to(device) for name, value in inputs.items() if name.endswith("_grid_thw")}
    outputs: dict[str, Any] = {}
    model.visual.to(device)
    try:
        for kind, (pixels, grid, run) in towers.items():
            if pixels in inputs:
                outputs[kind] = run(inputs[pixels].to(device, model.dtype), grids[grid], return_dict=True)
    finally:
        model.visual.to("cpu")
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return {"mm_encoder_outputs": outputs, **grids}


def _gather_on_cpu(embedding: Any, device: Any) -> None:
    """Make *embedding* look rows up on the CPU, where its weight stays, and return them on *device*."""
    embedding.register_forward_pre_hook(lambda _module, args: (args[0].to("cpu"), *args[1:]))
    embedding.register_forward_hook(lambda _module, _args, output: output.to(device))


def _check_coverage(model: Any, shards: Collection[Path]) -> None:
    """Raise unless the headers of *shards* together list every tensor the empty *model* needs (an NF4 linear is checked by its weight).

    Raises:
        RuntimeError: Naming how many tensors are missing, before any weight is read.
    """
    present: set[str] = set()
    for path in shards:
        present |= read_header(path)[1].keys()
    missing = sorted({f"{_CHECKPOINT_PREFIX}{name}" for name in model.state_dict()} - present)
    if missing:
        raise RuntimeError(f"The text encoder shards do not hold every tensor the model needs ({len(missing)} missing, e.g. {missing[0]}); check that all shards are listed.")


def _check_nf4_placed(linears: Mapping[str, Any]) -> None:
    """Raise unless every NF4 linear in *linears* has its packed weight and quantization state.

    Raises:
        RuntimeError: Naming the first linear left empty.
    """
    for name, layer in linears.items():
        if getattr(layer.weight, "quant_state", None) is None:
            raise RuntimeError(f"The NF4 weight {name} was not found in the text encoder shards.")
