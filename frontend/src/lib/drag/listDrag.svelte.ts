/**
 * Dragging one item of a list, as numbers.
 *
 * The page measures its items once, when the drag starts, and then tells this state where the pointer is and how far the pane has
 * scrolled since. Everything else is arithmetic on that layout: which place the section would land in, and where the copy in the hand
 * is drawn. No DOM is read here. Positions are viewport heights as they were at the start; a pane that has scrolled by *scroll* shows
 * the same layout *scroll* higher, so a height now is a height at the start plus *scroll*.
 */

/** How far inside the copy's head and foot the probes that decide the landing sit, at most. */
const PROBE_INSET_PX = 16;

/** What the box measures when a drag starts. */
export interface DragStart {
  /** The index of the section in the hand. */
  from: number;
  /** The height of every section, the one in the hand included. */
  heights: readonly number[];
  /** The space between two sections. */
  gap: number;
  /** The viewport height of the first section's top. */
  firstTop: number;
  /** The viewport height of the section in the hand's top. */
  originTop: number;
  /** The viewport height of the press. */
  press: number;
  /** The viewport left of the section in the hand. */
  originLeft: number;
  /** The viewport left of the press. */
  pressX: number;
}

/** Where the pointer and the list are at one moment. */
export interface DragFrame {
  /** The pointer's viewport left. */
  x: number;
  /** The pointer's viewport height. */
  y: number;
  /** How far the list has moved up since the start, whatever moved it: the pane's scroll, the pane itself, the window. */
  scroll: number;
  /** The pane's bottom, and the top of what is visible of the list (below a stuck head or at the pane's top). */
  paneBottom: number;
  visibleTop: number;
}

interface DragStep {
  /** The final index of the section in the hand: where the slot is among the other sections. */
  landing: number;
  /** Where the copy's top and left are drawn: where the pointer puts them, so the copy stays under the point that was pressed. */
  copyTop: number;
  copyLeft: number;
}

/** The heights of the sections other than the one in the hand, in order. */
function othersOf(start: DragStart): number[] {
  return start.heights.filter((_, index) => index !== start.from);
}

/** The top of every section other than the one in the hand, as the layout at the start draws it with the slot at *landing*. */
export function itemTops(start: DragStart, landing: number): number[] {
  const size = start.heights[start.from];
  let top = start.firstTop;
  return othersOf(start).map((height, at) => {
    const own = top + (at >= landing ? size + start.gap : 0);
    top += height + start.gap;
    return own;
  });
}

/**
 * Where the copy goes and where the slot is, with the slot at *landing* now.
 *
 * The copy keeps the point that was pressed under the pointer, both up-down and sideways. The slot moves one place at a time. It goes
 * up while the head of the copy is above the middle of the section over it, and down while the foot of the copy is below the middle
 * of the section under it. Each move puts the next middle further from the copy, so holding still on a boundary changes nothing.
 * Only the heights decide: the pointer's sideways place does not count. The probes are kept inside what is visible of the list, below
 * a stuck head and above the pane's bottom.
 */
export function dragStep(start: DragStart, frame: DragFrame, landing: number): DragStep {
  const size = start.heights[start.from];
  const heights = othersOf(start);
  const copyTop = frame.y - (start.press - start.originTop);
  const copyLeft = frame.x - (start.pressX - start.originLeft);

  const inset = Math.min(PROBE_INSET_PX, size / 4);
  const low = frame.visibleTop + 1;
  const high = frame.paneBottom - 1;
  const atStart = (height: number): number => Math.max(low, Math.min(height, high)) + frame.scroll;
  const head = atStart(copyTop + inset);
  const foot = atStart(copyTop + size - inset);
  const tops = (at: number, slot: number): number => itemTops(start, slot)[at];

  let slot = landing;
  for (let guard = 0; guard <= heights.length; guard += 1) {
    if (slot > 0 && head < tops(slot - 1, slot) + heights[slot - 1] / 2) slot -= 1;
    else if (slot < heights.length && foot > tops(slot, slot) + heights[slot] / 2) slot += 1;
    else break;
  }
  return { landing: slot, copyTop, copyLeft };
}

/**
 * The state of dragging one section: which one is in the hand, the place its slot is in, and where the copy is drawn. `from` and
 * `landing` are reactive (they decide what the list draws); the copy's place is read by whoever moves the copy.
 */
export class ListDrag {
  /** The index of the section in the hand; null when nothing is. */
  from = $state<number | null>(null);
  /** The final index it would land on, which is where the slot is; null when nothing is dragged. */
  landing = $state<number | null>(null);
  /** The height of the slot. */
  size = $state(0);
  /** Where the copy is drawn. */
  copyTop = 0;
  copyLeft = 0;
  #start: DragStart | null = null;

  /** The section *start.from* is picked up: its slot opens where it was, and the copy is over it. */
  begin(start: DragStart): void {
    this.#start = start;
    this.size = start.heights[start.from];
    this.copyTop = start.originTop;
    this.copyLeft = start.originLeft;
    this.landing = start.from;
    this.from = start.from;
  }

  /** The pointer or the pane moved; true when the slot moved to another place. */
  follow(frame: DragFrame): boolean {
    if (this.#start === null || this.landing === null) return false;
    const step = dragStep(this.#start, frame, this.landing);
    this.copyTop = step.copyTop;
    this.copyLeft = step.copyLeft;
    const moved = step.landing !== this.landing;
    this.landing = step.landing;
    return moved;
  }

  /** Let go: the index the section goes to, or null when nothing was being dragged. The drag ends either way. */
  end(): number | null {
    const { from, landing } = this;
    this.cancel();
    return from !== null ? landing : null;
  }

  /** The drag is over and nothing moves. */
  cancel(): void {
    this.#start = null;
    this.from = null;
    this.landing = null;
    this.size = 0;
  }
}
