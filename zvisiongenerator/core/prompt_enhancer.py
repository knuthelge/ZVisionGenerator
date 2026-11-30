"""Define the prompt-enhancer protocol shared by the platform LLM adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from PIL import Image


@runtime_checkable
class PromptEnhancer(Protocol):
    """A loaded local LLM that streams a chat completion and, when its checkpoint has a vision part, describes images.

    ``sees_images`` says whether ``describe`` works; a text-only model sets it to False and ``describe`` raises.
    """

    repo: str
    revision: str | None
    sees_images: bool

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        max_tokens: int,
        temperature: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Yield generated text deltas for *messages*; stop early when *cancelled* returns True."""
        ...

    def describe(self, image: Image.Image, instruction: str, *, max_tokens: int, cancelled: Callable[[], bool] | None = None) -> str:
        """Return the text that answers *instruction* about *image*, greedy with thinking off, stopping on the model's end tokens.

        Raises:
            RuntimeError: When the model can't see images or has been released. When *cancelled* returns True the text may be
                partial (an adapter may also raise); a caller checks *cancelled* itself before it uses the text.
        """
        ...

    def close(self) -> None:
        """Drop the loaded weights and return accelerator memory."""
        ...
