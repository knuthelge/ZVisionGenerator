import { scrollPane } from '$lib/scrollPane';

/** A point of the viewport: where a press or the pointer is, as its left and top. */
export interface DragPress {
  x: number;
  y: number;
}

/** A press with where it was inside the node that was pressed: the viewport point at `pointerdown`, and its offset from the node's left and top then. */
export interface DragGrab extends DragPress {
  /** How far right of the node's left the press was. */
  inX: number;
  /** How far below the node's top the press was. */
  inY: number;
}

/** Why a drag ended without a drop. */
export interface DragCancel {
  /** The node is being destroyed: the page is being drawn, so the owner cleans up without drawing anything. */
  teardown: boolean;
}

export interface DragToReorderOptions {
  /**
   * A drag began. *press* is where the pointer went down, which is not where it is when a mouse crosses the slop, and where in the
   * node that was: a caller whose page moves between the press and the lift finds the point again from the node's new place. *cancel*
   * ends the drag from outside as if the browser had taken the pointer back: `oncancel` is called, `ondrop` is not.
   */
  onstart: (press: DragGrab, cancel: () => void) => void;
  /** The pointer is at height `clientY` and `clientX` from the left, or the page scrolled under it. */
  onover: (clientY: number, clientX: number) => void;
  /** The pointer was let go during a drag. */
  ondrop: () => void;
  /** The drag was interrupted (the browser took the pointer back, or the node went away) and applies nothing. */
  oncancel: (why: DragCancel) => void;
  /** A finger or a pen starts only on this part (the grip), so a swipe elsewhere on the row still scrolls. */
  handle?: string;
  enabled?: boolean;
}

/** A mouse must move this far before a press becomes a drag, so a click stays a click. */
const MOUSE_SLOP_PX = 4;
/** A finger or a pen must move this far before a press becomes a drag, so a tap stays a tap. */
const TOUCH_SLOP_PX = 8;
/** Within this distance of a scroller's edge, a drag scrolls it. */
const EDGE_PX = 48;
/** How fast it scrolls, per frame, with the pointer at the edge or beyond; it ramps down to 1 at the zone's inner edge. */
const EDGE_SPEED_PX = 12;

/** One press, from `pointerdown` to its release. `pending` is a press that has not moved past the slop yet. */
interface Gesture {
  phase: 'pending' | 'dragging';
  pointerId: number;
  mouse: boolean;
  startX: number;
  startY: number;
  /** The press as an offset into the node, read when the pointer went down. */
  inX: number;
  inY: number;
}

/**
 * Drag an item to a new place with a mouse, a finger or a pen, and report it through callbacks.
 *
 * A finger or a pen presses on the handle (it is `touch-action: none`, so the page does not scroll) and starts after
 * it has moved a few pixels, so a tap on the handle stays a tap; a mouse starts after fewer, so a click on the row
 * still works. A press is one gesture from `pointerdown` on the node to its
 * release wherever that happens: the moves, the release and the cancel are heard on the window, so a quick flick off a
 * small grip still drags and a release off the node still ends the press. While dragging, `onover` follows the pointer
 * and is called again whenever the page or any list in it scrolls, and the list scrolls near its edges; letting go calls
 * `ondrop`. The action decides nothing about where the item lands: that is the caller's.
 *
 * The caller draws its own lifted item, so `onstart` gets the press point and a way to cancel. The action holds no pointer
 * capture, since the grip may be hidden while it is dragged, which a capture on it would not survive: the capture a finger
 * gets from `pointerdown` is let go. The caller's shield takes the click that follows a mouse drop.
 */
export function dragToReorder(
  node: HTMLElement,
  initial: DragToReorderOptions,
): { update: (next: DragToReorderOptions) => void; destroy: () => void } {
  let options = initial;
  let gesture: Gesture | null = null;
  let scroller: HTMLElement | null = null;
  let lastX = 0;
  let lastY = 0;
  let edgeFrame = 0;

  /** Remove the window listeners and the edge scroll: the gesture is over. */
  function end(): void {
    gesture = null;
    scroller = null;
    cancelAnimationFrame(edgeFrame);
    edgeFrame = 0;
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    window.removeEventListener('pointercancel', onPointerCancel);
    window.removeEventListener('scroll', onScroll, true);
  }

  /** End the gesture, and tell the caller when an item was being dragged. */
  function cancel(teardown = false): void {
    const wasDragging = gesture?.phase === 'dragging';
    end();
    if (wasDragging) options.oncancel({ teardown });
  }

  /** Start the drag; false when `onstart` cancelled it at once. */
  function begin(current: Gesture): boolean {
    current.phase = 'dragging';
    scroller = scrollPane(node);
    // A list that scrolls under a pointer at rest changes what is under it, whichever list it is.
    window.addEventListener('scroll', onScroll, { capture: true, passive: true });
    // The caller's handle ends this drag only: a drag that is over, or another one that has begun since, is not touched.
    options.onstart({ x: current.startX, y: current.startY, inX: current.inX, inY: current.inY }, () => {
      if (gesture === current) cancel();
    });
    return gesture === current;
  }

  // Near a scroller's edge the list keeps scrolling while the pointer rests there.
  function edgeScroll(): void {
    edgeFrame = 0;
    if (gesture?.phase !== 'dragging' || !scroller) return;
    const box = scroller.getBoundingClientRect();
    // How deep the pointer is in the zone of an edge, in pixels (beyond the edge counts as the whole zone).
    const above = box.top + EDGE_PX - lastY;
    const below = lastY - (box.bottom - EDGE_PX);
    const depth = Math.max(above, below);
    if (depth <= 0) return;
    const speed = Math.max(1, Math.round(EDGE_SPEED_PX * Math.min(depth / EDGE_PX, 1)));
    const step = above > 0 ? -speed : speed;
    scroller.scrollTop += step;
    edgeFrame = requestAnimationFrame(edgeScroll);
  }

  function onPointerDown(event: PointerEvent): void {
    if (gesture) {
      // Another pointer is mid-gesture. The same pointer pressing again means its release was never heard.
      if (gesture.pointerId !== event.pointerId) return;
      cancel();
    }
    if (options.enabled === false || event.button !== 0) return;
    const mouse = event.pointerType === 'mouse';
    if (!mouse && options.handle && !(event.target as Element).closest(options.handle)) return;
    if ((event.target as Element).closest('input, textarea, select, [contenteditable="true"]')) return;
    lastX = event.clientX;
    lastY = event.clientY;
    const box = node.getBoundingClientRect();
    gesture = { phase: 'pending', pointerId: event.pointerId, mouse, startX: lastX, startY: lastY, inX: lastX - box.left, inY: lastY - box.top };
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    window.addEventListener('pointercancel', onPointerCancel);
    if (!mouse) {
      event.preventDefault();
      if (node.hasPointerCapture?.(event.pointerId)) node.releasePointerCapture(event.pointerId);
    }
  }

  function onPointerMove(event: PointerEvent): void {
    if (!gesture || event.pointerId !== gesture.pointerId) return;
    // A mouse that moves with no button held was let go where nobody heard it.
    if (gesture.mouse && event.buttons === 0) {
      cancel();
      return;
    }
    if (gesture.phase === 'pending') {
      const slop = gesture.mouse ? MOUSE_SLOP_PX : TOUCH_SLOP_PX;
      if (Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) <= slop) return;
      if (!begin(gesture)) return;
    }
    event.preventDefault();
    lastX = event.clientX;
    lastY = event.clientY;
    options.onover(lastY, lastX);
    if (!edgeFrame) edgeFrame = requestAnimationFrame(edgeScroll);
  }

  function onPointerUp(event: PointerEvent): void {
    if (!gesture || event.pointerId !== gesture.pointerId) return;
    const dropped = gesture.phase === 'dragging';
    // The gesture ends first: a drop can re-render and remove the node, and `destroy` must not then see a live drag.
    end();
    if (!dropped) return;
    options.ondrop();
  }

  function onPointerCancel(event: PointerEvent): void {
    if (gesture && event.pointerId === gesture.pointerId) cancel();
  }

  function onScroll(): void {
    if (gesture?.phase !== 'dragging') return;
    options.onover(lastY, lastX);
  }

  node.addEventListener('pointerdown', onPointerDown);

  return {
    update(next: DragToReorderOptions): void {
      options = next;
    },
    destroy(): void {
      cancel(true);
      node.removeEventListener('pointerdown', onPointerDown);
    },
  };
}
