import type { DragPress } from '$lib/actions/dragToReorder';
import type { DragFrame, DragStart } from './listDrag.svelte';

/**
 * Measure the sections for a drag of section *from* that was pressed at *press*. *blocks* are all the sections' elements in order.
 * The gap between two sections is read off their places, so it is whatever the layout makes it.
 */
export function measureDrag(blocks: readonly HTMLElement[], from: number, press: DragPress): DragStart {
  const rects = blocks.map((block) => block.getBoundingClientRect());
  return {
    from,
    heights: rects.map((rect) => rect.height),
    gap: rects.length > 1 ? rects[1].top - rects[0].bottom : 0,
    firstTop: rects[0].top,
    originTop: rects[from].top,
    press: press.y,
    originLeft: rects[from].left,
    pressX: press.x,
  };
}

/** Nothing in *box* takes its focus, caret or selection into a drag: a phone's keyboard closes, and no selection rides along. */
export function releaseFocus(box: HTMLElement): void {
  const focused = document.activeElement;
  if (focused instanceof HTMLElement && box.contains(focused) && focused.matches('textarea, input')) {
    if (focused instanceof HTMLTextAreaElement) focused.setSelectionRange(focused.selectionStart, focused.selectionStart);
    focused.blur();
  }
  getSelection()?.removeAllRanges();
}

/**
 * Where the pointer, the list and a sticky head are now. Without a pane the window is the pane.
 *
 * The list's movement is read off *box*, the root of the drag, against where its top was at the start (*boxTopAtStart*): that is the
 * pane's scroll, the pane moving (a sheet that follows the keyboard), the window scrolling and whatever above the list changes
 * size, all in one number.
 */
export function readFrame(box: HTMLElement, pane: HTMLElement | null, pointer: DragPress, boxTopAtStart: number): DragFrame {
  const bounds = pane?.getBoundingClientRect();
  const paneTop = bounds?.top ?? 0;
  const paneBottom = bounds?.bottom ?? window.innerHeight;
  // A head stuck at the pane's top covers the first rows of what scrolls under it.
  const head = box.querySelector('[data-sticky-head]')?.getBoundingClientRect();
  const stuck = head !== undefined && head.top <= paneTop + 1 && head.bottom > paneTop;
  return { x: pointer.x, y: pointer.y, scroll: boxTopAtStart - box.getBoundingClientRect().top, paneBottom, visibleTop: stuck ? head.bottom : paneTop };
}
