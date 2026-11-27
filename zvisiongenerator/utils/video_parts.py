"""Split a long video job into parts: a New clip followed by Extends, or a run of Extends.

Everything here is pure. A fit check is a callable from a frame count to whether the model fits it in memory; the caller injects one per mode (part 1 judged as a
New clip, the Extends judged as Extends), and "fits" is monotonic: a longer length never fits where a shorter one does not.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from zvisiongenerator.utils.alignment import align_frames
from zvisiongenerator.utils.video_extend import CARRY_FRAMES, extend_step, window_frames

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Iterable

    from zvisiongenerator.core.video_family import VideoFamily

__all__ = ["ExtendPart", "clean_part_lines", "fewest_parts", "is_new_chain", "part_seed", "part_texts", "plan_new", "split_extension"]


@dataclass(frozen=True)
class ExtendPart:
    """One part of a chained job.

    Attributes:
        frames: The frames the part adds to the video (for a New part 1, its whole length).
        window: The frames the part generates: *frames* for a New clip, the carried frames plus *frames* for an Extend.
    """

    frames: int
    window: int


def clean_part_lines(lines: Iterable[str]) -> tuple[str, ...]:
    """Return the part texts stripped, without the blank ones at the end (blank ones between stay, they keep a part's position)."""
    cleaned = [line.strip() for line in lines]
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    return tuple(cleaned)


def part_texts(lines: tuple[str, ...], count: int) -> tuple[str, ...]:
    """Return the text of each of *count* parts: *lines* by position, blank where missing.

    The non-blank lines beyond the last part are added to it, space-joined in order.
    """
    texts = [lines[index] if index < len(lines) else "" for index in range(count - 1)]
    texts.append(" ".join(line for line in lines[count - 1 :] if line.strip()))
    return tuple(texts)


def _step_count(new_frames: int, family: VideoFamily) -> tuple[int, int]:
    """Return the family's extend step and how many of them *new_frames* holds.

    Raises:
        ValueError: If *new_frames* is not a positive multiple of the step.
    """
    step = extend_step(family)
    if new_frames < step or new_frames % step:
        raise ValueError(f"The frames to add must be a positive multiple of {step}, got {new_frames}.")
    return step, new_frames // step


def split_extension(new_frames: int, parts: int, family: VideoFamily) -> tuple[ExtendPart, ...]:
    """Split *new_frames* into *parts* Extends of whole steps, within one step of each other, the longer first.

    Args:
        new_frames: The frames to add; a positive multiple of the family's extend step.
        parts: How many Extends to split it into, from 1 to the steps *new_frames* holds.
        family: The model's family, which gives the step, the carried frames and the frame rule.

    Raises:
        ValueError: If *new_frames* is not a positive multiple of the step.
    """
    step, steps = _step_count(new_frames, family)
    each, longer = divmod(steps, parts)
    lengths = [(each + (1 if index < longer else 0)) * step for index in range(parts)]
    return tuple(ExtendPart(frames=frames, window=window_frames(frames, family)) for frames in lengths)


def _shortest_extendable(family: VideoFamily) -> int:
    """Return the shortest clip on the family's frame rule that an Extend can continue from.

    That is the carried frames, and at least the ``CARRY_FRAMES`` that ``load_extend_source`` requires of any source, rounded up (LTX 25, H3 39).
    """
    return align_frames(max(family.carry_frames, CARRY_FRAMES), replace(family.frame_rule, round="up"))


def _binary_search_last(low: int, high: int, passes: Callable[[int], bool]) -> int | None:
    """Return the largest value in ``[low, high]`` that passes, assuming passing is monotonic (true up to a point, then false); ``None`` when *low* fails."""
    if low > high or not passes(low):
        return None
    while low < high:
        middle = (low + high + 1) // 2
        if passes(middle):
            low = middle
        else:
            high = middle - 1
    return low


def _first_clip_frames(total: int, family: VideoFamily, first_fits: Callable[[int], bool]) -> int | None:
    """Return the longest clip length that passes *first_fits*, on the family's frame rule, between the shortest extendable clip and *total*.

    Args:
        total: The asked length of the whole video.
        family: The model's family, which gives the frame rule and the shortest extendable clip (LTX 25, H3 39).
        first_fits: Whether a New clip of that many frames fits.

    Returns:
        The length, or ``None`` when even the shortest clip, or no length at all, fits.
    """
    rule = family.frame_rule
    first_index = (_shortest_extendable(family) - rule.offset) // rule.alignment
    last_index = (total - rule.offset) // rule.alignment
    index = _binary_search_last(first_index, last_index, lambda k: first_fits(rule.alignment * k + rule.offset))
    return None if index is None else rule.alignment * index + rule.offset


def fewest_parts(new_frames: int, family: VideoFamily, fits: Callable[[int], bool]) -> int | None:
    """Return the fewest Extends that make *new_frames*, each window passing *fits*; ``None`` when not even one step fits.

    Args:
        new_frames: The frames to add; a positive multiple of the family's extend step.
        family: The model's family.
        fits: Whether an Extend whose window is that many frames fits.

    Raises:
        ValueError: If *new_frames* is not a positive multiple of the step.
    """
    step, steps = _step_count(new_frames, family)
    largest = _binary_search_last(1, steps, lambda count: fits(window_frames(count * step, family)))
    return None if largest is None else -(-steps // largest)


def plan_new(total: int, family: VideoFamily, first_fits: Callable[[int], bool], extend_fits: Callable[[int], bool]) -> tuple[ExtendPart, ...] | None:
    """Return the parts of a New job at its own level: the longest clip that fits, then the fewest Extends that fit; ``None`` when no plan fits.

    The job is too large as one clip, so part 1 is shorter than *total* and there are at least two parts.

    Args:
        total: The asked length of the whole video.
        family: The model's family.
        first_fits: Whether a New clip of that many frames fits (part 1 is judged only as a New clip).
        extend_fits: Whether an Extend whose window is that many frames fits (the Extends are judged only as Extends).
    """
    first = _first_clip_frames(total, family, first_fits)
    if first is None:
        return None
    extends = fewest_parts(total - first, family, extend_fits)
    if extends is None:
        return None
    return (ExtendPart(frames=first, window=first), *split_extension(total - first, extends, family))


def part_seed(seed: int, part: int, seed_min: int, seed_max: int) -> int:
    """Return the seed of part number *part* (counted from 1): ``seed + part - 1``, wrapped past *seed_max* to *seed_min*."""
    return seed_min + (seed + part - 1 - seed_min) % (seed_max - seed_min + 1)


def is_new_chain(args: argparse.Namespace) -> bool:
    """Return whether the job is a New clip made in parts, which loads its model with ``also_extend`` and needs the Extend workflow for parts 2 and on."""
    return bool(getattr(args, "video_parts", None)) and getattr(args, "extend_source", None) is None
