/** Grow a textarea with its content; CSS `max-height` caps it, after which it scrolls. */
export function autogrow(node: HTMLTextAreaElement, _value?: unknown): { update: () => void; destroy: () => void } {
  function resize(): void {
    node.style.height = 'auto';
    node.style.height = `${node.scrollHeight}px`;
  }
  node.addEventListener('input', resize);
  queueMicrotask(resize);
  // A box measured while hidden (a closed sheet, a collapsed section) reads a height of 0, so it opens one line tall
  // however much text it holds. Measure again when its width changes: it appears, or a resize rewraps the text.
  let width = node.clientWidth;
  const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(() => {
    if (node.clientWidth === width) return;
    width = node.clientWidth;
    // Next frame: growing the box inside the callback would trigger the browser's "loop completed" error.
    if (width > 0) requestAnimationFrame(resize);
  });
  observer?.observe(node);
  return {
    // Re-measure when the bound value changes from outside (reuse, enhance, tab switch).
    update(): void { queueMicrotask(resize); },
    destroy(): void { node.removeEventListener('input', resize); observer?.disconnect(); },
  };
}
