import { scrollPane } from '../scrollPane';

/** How far below the head's edge the caret's line is kept. */
const MARGIN_PX = 6;

/** The keys that can move the caret, with or without Shift. Select-all and letters are not among them: typing is caught by `input`. */
const CARET_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown', 'Enter', 'Backspace', 'Delete']);

const MIRRORED = ['paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft', 'borderTopWidth', 'borderRightWidth', 'borderBottomWidth', 'borderLeftWidth', 'fontFamily', 'fontSize', 'fontWeight', 'fontStyle', 'letterSpacing', 'lineHeight', 'wordSpacing', 'tabSize'] as const;

/** The offset of the end of the selection that moves when it is extended: the start of a backward selection, else its end. */
function movingEnd(field: HTMLTextAreaElement): number {
  return (field.selectionDirection === 'backward' ? field.selectionStart : field.selectionEnd) ?? 0;
}

/** The viewport y of the top of the line the moving end of the selection of *field* is on: the text up to it is laid out in a hidden copy of the field. */
function caretLineTop(field: HTMLTextAreaElement): number {
  const style = getComputedStyle(field);
  const mirror = document.createElement('div');
  mirror.setAttribute('aria-hidden', 'true');
  Object.assign(mirror.style, { position: 'absolute', visibility: 'hidden', top: '0', left: '-9999px', whiteSpace: 'pre-wrap', overflowWrap: 'break-word', boxSizing: 'border-box', borderStyle: 'solid', width: `${field.getBoundingClientRect().width}px` });
  for (const key of MIRRORED) mirror.style[key] = style[key];
  mirror.textContent = field.value.slice(0, movingEnd(field));
  // A zero-width mark stands where the caret is, so its offset is the caret line's top inside the field.
  const mark = document.createElement('span');
  mark.textContent = '​';
  mirror.appendChild(mark);
  document.body.appendChild(mirror);
  const inside = mark.offsetTop;
  mirror.remove();
  return field.getBoundingClientRect().top + inside - field.scrollTop;
}

/**
 * Keep what is being typed in from sliding under a head that sticks to the top of the scrolling pane.
 *
 * The browser brings a moved caret into view at the pane's edge, which is under a stuck head, and ignores the pane's `scroll-padding` for it.
 * So one frame after a key that can move the caret, after input, and after focus arrives inside *node*, if the head is stuck and the line of the
 * moving end of the selection (or the focused control) lies under it, the pane scrolls back by the difference. A selection made with the mouse
 * or with select-all, and the user's own scrolling, are left alone: they can put the start of a selection above the head and must not pull the view.
 * The head is the element inside *node* marked `data-sticky-head`.
 */
export function keepCaretClear(node: HTMLElement): { destroy: () => void } {
  let frame = 0;

  function clear(): void {
    const focused = document.activeElement;
    const head = node.querySelector('[data-sticky-head]');
    const pane = scrollPane(node);
    if (!(focused instanceof HTMLElement) || head === null || pane === null || !node.contains(focused) || head.contains(focused)) return;
    // A head at rest covers nothing.
    if (head.getBoundingClientRect().top > pane.getBoundingClientRect().top + 1) return;
    const top = focused instanceof HTMLTextAreaElement ? caretLineTop(focused) : focused.getBoundingClientRect().top;
    const overlap = head.getBoundingClientRect().bottom + MARGIN_PX - top;
    if (overlap > 0) pane.scrollTop -= overlap;
  }

  function schedule(): void {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(clear);
  }

  function onKeyDown(event: KeyboardEvent): void {
    if (CARET_KEYS.has(event.key)) schedule();
  }

  node.addEventListener('focusin', schedule);
  node.addEventListener('input', schedule);
  node.addEventListener('keydown', onKeyDown);
  return {
    destroy() {
      cancelAnimationFrame(frame);
      node.removeEventListener('focusin', schedule);
      node.removeEventListener('input', schedule);
      node.removeEventListener('keydown', onKeyDown);
    },
  };
}
