import { flushSync } from 'svelte';
import { dragToReorder, type DragCancel, type DragGrab, type DragPress, type DragToReorderOptions } from '$lib/actions/dragToReorder';
import { pushEscapeLayer } from '$lib/actions/escapeStack';
import { scrollPane } from '$lib/scrollPane';
import { swallowNextClick } from './clickGuard';
import { readFrame, releaseFocus } from './dragDom';
import { LANDED_MS, liftItem, type Lift, type LiftOptions } from './lift';
import { ListDrag, type DragStart } from './listDrag.svelte';
import { clearSlides, slideByKey, topsByKey } from './slide';

/** What a page measures of the item it lifts. */
export interface DragMeasured<Data> {
  /** The numbers for `ListDrag`: every item's height, where the first one is, where the press was. */
  start: DragStart;
  /** The item's own element: it is copied for the hand, and its `data-slide-key` is the item's key while it slides. */
  origin: HTMLElement;
  /** Whatever else the page needs again when the drag ends. */
  data: Data;
}

/** Where a drag takes place. */
export interface DragSite {
  /** The element the lists of the drag are in; the page measures and slides inside it. */
  root: HTMLElement;
  /** Nothing in here keeps its focus, caret or selection into the drag. The root when not given. */
  focusScope?: HTMLElement;
}

/** The item in the hand, as the page's callbacks see it. */
export interface DragRun<Item, Data> {
  item: Item;
  data: Data;
  /** The index of the item in its list when it was lifted. */
  from: number;
}

/** What differs between one page's drag and another's. Everything else is the controller's. */
export interface DragHooks<Item, Data, Landed> {
  /** Whether two items are the same one. `Object.is` when not given. */
  same?: (a: Item, b: Item) => boolean;
  /** A press on *grip*: do the page's own preparation, and say where the drag takes place; null refuses the drag. */
  open: (grip: HTMLElement) => DragSite | null;
  /** Measure the lists in *root* for lifting *item*, with the page drawn as it is; null when the item is not there. */
  measure: (item: Item, root: HTMLElement, press: DragPress) => DragMeasured<Data> | null;
  /** Every element in *root* that slides while an item is in the hand, each with a `data-slide-key`, in the order a transform reads best. */
  sliders: (root: HTMLElement) => HTMLElement[];
  /** Write the move of the item to index *to* among the others of its list; true when something was written. */
  write: (run: DragRun<Item, Data>, to: number) => boolean;
  /** What the dropped item is known by while it wears its ring. */
  landedAs: (run: DragRun<Item, Data>, to: number) => Landed;
  /** What the copy of *item* is made for. */
  liftOptions?: (item: Item) => LiftOptions;
  /** The page has changed under the drag, so the measures are gone: the drag ends without drawing and without writing. */
  stale?: (data: Data) => boolean;
  /** The drag is over and drawn. *to* is the item's index now: its place when it moved, *from* when it did not. */
  onfinished?: (run: DragRun<Item, Data>, to: number, moved: boolean) => void;
}

/** What a drag in progress holds besides the numbers in `ListDrag`. */
interface Run<Item, Data> extends DragRun<Item, Data> {
  root: HTMLElement;
  pane: HTMLElement | null;
  /** The slide key of the item's own element. */
  key: string | undefined;
  /** Where the root's top was when the drag started: how far it has moved since is how far the list has. */
  rootTop: number;
  lastScroll: number;
  lift: Lift;
  cancel: () => void;
  stopEscape: () => void;
}

/** Where *press* is now: found again from *grip*'s place when it says where it was inside the grip. */
function pressNow(grip: HTMLElement, press: DragPress | DragGrab): DragPress {
  if (!('inX' in press)) return press;
  const box = grip.getBoundingClientRect();
  return { x: box.left + press.inX, y: box.top + press.inY };
}

/**
 * The drag of one item of a list: the copy in the hand, the slot where it would land, the slides of what makes way, and the
 * ring of the item that has just landed. One item is in the hand at a time.
 *
 * The numbers are `ListDrag`'s, and the page supplies the rest through {@link DragHooks}: how to measure a press, what slides,
 * how to write a move. A grip binds to it with {@link dragGrip}.
 */
export class DragController<Item, Data = undefined, Landed extends string | number = number> {
  /** The item in the hand; null when nothing is. The item stays in the page, hidden, so its grip keeps the gesture. */
  held = $state.raw<Item | null>(null);
  /** The item that has just been dropped: it shows its ring for `LANDED_MS`. */
  landed = $state.raw<Landed | null>(null);
  /** Where the slot is and how tall, and where the copy is drawn. */
  readonly list = new ListDrag();
  readonly #hooks: DragHooks<Item, Data, Landed>;
  #run = $state.raw<Run<Item, Data> | null>(null);
  #landedTimer: ReturnType<typeof setTimeout> | undefined;
  #releaseClick: (() => void) | null = null;

  constructor(hooks: DragHooks<Item, Data, Landed>) {
    this.#hooks = hooks;
  }

  /** What the page measured when the item in the hand was lifted; null when nothing is in the hand. */
  get data(): Data | null {
    return this.#run === null ? null : this.#run.data;
  }

  /** Ends the drag in progress from outside, as if the browser had taken the pointer back; null when nothing is in the hand. */
  get cancelHeld(): (() => void) | null {
    return this.#run?.cancel ?? null;
  }

  /** Whether *item* is the item in the hand. */
  isHeld(item: Item): boolean {
    const { held } = this;
    return held !== null && (this.#hooks.same?.(held, item) ?? Object.is(held, item));
  }

  /**
   * *item* is picked up at *press* by *grip*: it becomes a copy in the hand and a slot of its own height opens where it was.
   * A press that says where it was inside the grip is found again from the grip's place after the page has been prepared, so a page
   * that moved between the press and the lift (an editor that closed) still has the copy under the point that was pressed.
   */
  start(item: Item, grip: HTMLElement, press: DragPress | DragGrab, cancel: () => void): void {
    // One item in the hand at a time: a second grip's drag ends before it creates anything, and the first goes on.
    const site = this.#run === null ? this.#hooks.open(grip) : null;
    if (site === null) {
      cancel();
      return;
    }
    const { root } = site;
    const pane = scrollPane(grip);
    releaseFocus(site.focusScope ?? root);
    flushSync();
    const measured = this.#hooks.measure(item, root, pressNow(grip, press));
    if (measured === null) {
      cancel();
      return;
    }
    const { origin, start, data } = measured;
    const lift = liftItem(origin, pane, this.#hooks.liftOptions?.(item));
    this.#run = { item, data, from: start.from, root, pane, key: origin.dataset.slideKey, rootTop: root.getBoundingClientRect().top, lastScroll: 0, lift, cancel, stopEscape: pushEscapeLayer(cancel) };
    this.held = item;
    this.list.begin(start);
    flushSync();
  }

  /** The pointer is at *y* and *x*, or the pane scrolled under it: the copy follows, and the slot moves to the place the copy is over. */
  over(y: number, x: number): void {
    const run = this.#run;
    if (run === null) return;
    const frame = readFrame(run.root, run.pane, { x, y }, run.rootTop);
    const was = topsByKey(this.#hooks.sliders(run.root));
    // The list slides only for the pointer's own movement: while the pane scrolls it is moving anyway.
    const scrolled = frame.scroll !== run.lastScroll;
    run.lastScroll = frame.scroll;
    const moved = this.list.follow(frame);
    run.lift.place(this.list.copyLeft, this.list.copyTop);
    if (!moved) return;
    flushSync();
    slideByKey(this.#hooks.sliders(run.root), was, !scrolled);
  }

  /**
   * End the drag. With *drop*, the item goes where its slot is, written at once, and appears there with the copy gone. Without it
   * (Escape, the browser) the item is back where it was and nothing is written. Letting go over its own slot is a drop that
   * writes nothing. A drag whose grip is being destroyed (*teardown*), or whose page has changed under it, ends without drawing.
   */
  finish(drop: boolean, teardown = false): void {
    const run = this.#run;
    if (run === null) return;
    const { root, key } = run;
    const movers = this.#hooks.sliders(root);
    const abandoned = teardown || this.#hooks.stale?.(run.data) === true;
    // Where each item is drawn now, by key: the item in the hand is drawn at its slot.
    const drawn = abandoned ? null : topsByKey(movers);
    if (drawn?.has('slot') && key !== undefined) drawn.set(key, drawn.get('slot')!);
    run.stopEscape();
    this.held = null;
    clearSlides(movers);
    this.#run = null;
    if (drawn === null) {
      run.lift.destroy();
      this.list.cancel();
      return;
    }
    // The release of a finger is followed by a click on whatever is under it, and the shield that took it is gone.
    if (drop) {
      this.#releaseClick?.();
      this.#releaseClick = swallowNextClick();
    }
    const to = drop ? this.list.end() : (this.list.cancel(), null);
    const moved = to !== null && to !== run.from && this.#hooks.write(run, to);
    flushSync();
    slideByKey(this.#hooks.sliders(root), drawn, true);
    // The new layout is in place before the page lets go of the drag, so the view is not moved by the layout changing under it.
    void root.offsetHeight;
    run.lift.destroy();
    const at = moved && to !== null ? to : run.from;
    this.#hooks.onfinished?.(run, at, moved);
    if (!moved) return;
    this.landed = this.#hooks.landedAs(run, at);
    clearTimeout(this.#landedTimer);
    this.#landedTimer = setTimeout(() => { this.landed = null; }, LANDED_MS);
  }

  /** The page is going away: drop the timer, the escape layer and the copy, whatever is in the hand. */
  dispose(): void {
    clearTimeout(this.#landedTimer);
    this.#releaseClick?.();
    this.#releaseClick = null;
    this.#run?.stopEscape();
    this.#run?.lift.destroy();
    this.#run = null;
  }
}

export interface DragGripOptions<Item, Data, Landed extends string | number> {
  drag: DragController<Item, Data, Landed>;
  /** The item this grip lifts. */
  item: NoInfer<Item>;
  /** A finger or a pen starts only on this part (the grip), so a swipe elsewhere on the row still scrolls. */
  handle?: string;
  enabled?: boolean;
}

/**
 * Drag an item by its grip with a mouse, a finger or a pen.
 *
 * Binds {@link dragToReorder} to a {@link DragController}. Each grip has its own gesture, and only the grip that holds the item in
 * the hand speaks for the drag. The callbacks read the latest options, so `update` swaps the item without re-binding.
 */
export function dragGrip<Item, Data, Landed extends string | number>(
  node: HTMLElement,
  initial: DragGripOptions<Item, Data, Landed>,
): { update: (next: DragGripOptions<Item, Data, Landed>) => void; destroy: () => void } {
  let options = initial;
  const optionsOf = (): DragToReorderOptions => {
    const { drag, item, handle, enabled } = options;
    return {
      onstart: (press, cancel) => drag.start(item, node, press, cancel),
      onover: (y, x) => { if (drag.isHeld(item)) drag.over(y, x); },
      ondrop: () => { if (drag.isHeld(item)) drag.finish(true); },
      oncancel: ({ teardown }: DragCancel) => { if (drag.isHeld(item)) drag.finish(false, teardown); },
      handle,
      enabled,
    };
  };
  const action = dragToReorder(node, optionsOf());
  return {
    update(next) {
      options = next;
      action.update(optionsOf());
    },
    destroy: action.destroy,
  };
}
