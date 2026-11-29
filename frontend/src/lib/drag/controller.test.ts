import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { escapeLayerOpen } from '$lib/actions/escapeStack';
import { firePointer } from '../../test-utils/pointer';
import { DragController, dragGrip, type DragHooks, type DragRun } from './controller.svelte';
import { LANDED_MS } from './lift';
import { measureDrag } from './dragDom';
import { slideByKey } from './slide';

vi.mock('./slide', async (importOriginal) => {
  const slide = await importOriginal<typeof import('./slide')>();
  return { ...slide, slideByKey: vi.fn(slide.slideByKey) };
});

// The controller with plain fake callbacks: a page of four rows a, b, c and d, 40px tall with 10px between, drawn by index. The
// held row stays in the page, hidden, as the real pages keep it.

const ROW = 40;
const STEP = 50;
const ids = ['a', 'b', 'c', 'd'];

const ghosts = () => document.querySelectorAll('[data-testid="drag-ghost"]');
const shields = () => document.querySelectorAll('[data-testid="drag-shield"]');

interface Page {
  /** How far the whole page is drawn below where it is laid out: a negative number moves it up. */
  layout: { shift: number };
  root: HTMLElement;
  row: (id: string) => HTMLElement;
  grip: (id: string) => HTMLElement;
  order: () => string[];
}

function makePage(): Page {
  const layout = { shift: 0 };
  const root = document.createElement('div');
  root.setAttribute('data-test-root', '');
  root.getBoundingClientRect = () => ({ left: 10, top: layout.shift, width: 200, height: ids.length * STEP, right: 210, bottom: layout.shift + ids.length * STEP, x: 10, y: layout.shift, toJSON: () => ({}) });
  for (const id of ids) {
    const row = document.createElement('div');
    row.dataset.slideKey = id;
    row.innerHTML = `<span data-grip="${id}">⠿</span><textarea></textarea>`;
    row.getBoundingClientRect = () => {
      const shown = Array.from(root.children).filter((el) => (el as HTMLElement).style.display !== 'none');
      const at = shown.indexOf(row);
      const top = (row.style.display === 'none' || at === -1 ? 0 : at * STEP) + layout.shift;
      return { left: 10, top, width: 200, height: ROW, right: 210, bottom: top + ROW, x: 10, y: top, toJSON: () => ({}) };
    };
    // The grip is the row's left 20px.
    row.querySelector<HTMLElement>('[data-grip]')!.getBoundingClientRect = () => {
      const { top, height } = row.getBoundingClientRect();
      return { left: 10, top, width: 20, height, right: 30, bottom: top + height, x: 10, y: top, toJSON: () => ({}) };
    };
    root.append(row);
  }
  document.body.append(root);
  return {
    layout,
    root,
    row: (id) => root.querySelector<HTMLElement>(`[data-slide-key="${id}"]`)!,
    grip: (id) => root.querySelector<HTMLElement>(`[data-grip="${id}"]`)!,
    order: () => Array.from(root.children).map((el) => (el as HTMLElement).dataset.slideKey!),
  };
}

type Hooks = DragHooks<string, { text: string }, string>;

/** Hooks that record what they were asked, over *page*. Each can be replaced (a replacement is not recorded unless it is a mock). */
function makeHooks(page: Page, overrides: Partial<Hooks> = {}) {
  const mocks = {
    open: vi.fn<Hooks['open']>(() => ({ root: page.root })),
    measure: vi.fn<Hooks['measure']>((id, root, press) => {
      const rows = Array.from(root.children) as HTMLElement[];
      const from = page.order().indexOf(id);
      return { origin: rows[from], start: measureDrag(rows, from, press), data: { text: 'lifted' } };
    }),
    sliders: vi.fn<Hooks['sliders']>((root) => Array.from(root.children) as HTMLElement[]),
    write: vi.fn<Hooks['write']>(() => true),
    landedAs: vi.fn<Hooks['landedAs']>((run: DragRun<string, { text: string }>) => `landed-${run.item}`),
    onfinished: vi.fn<NonNullable<Hooks['onfinished']>>(),
  } satisfies Hooks;
  return { ...mocks, ...overrides } as typeof mocks;
}

let page: Page;
const made: DragController<never, never, never>[] = [];

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = '';
  page = makePage();
});

afterEach(() => {
  made.splice(0).forEach((drag) => drag.dispose());
  document.body.innerHTML = '';
  document.documentElement.removeAttribute('data-drag-active');
  vi.useRealTimers();
});

/** A controller over *hooks*, taken down after the test with whatever it holds. */
function control<Item, Data, Landed extends string | number>(hooks: DragHooks<Item, Data, Landed>): DragController<Item, Data, Landed> {
  const drag = new DragController(hooks);
  made.push(drag as unknown as DragController<never, never, never>);
  return drag;
}

/** Pick row *id* up at its middle. Returns the cancel handed to the grip. */
function lift(drag: DragController<string, { text: string }, string>, id: string): ReturnType<typeof vi.fn> {
  const cancel = vi.fn();
  const top = page.order().indexOf(id) * STEP;
  drag.start(id, page.grip(id), { x: 20, y: top + 20 }, cancel);
  return cancel;
}

describe('DragController: lifting', () => {
  it('copies the item into the hand, opens a slot of its own height where it was, and lets Escape end the drag', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const cancel = lift(drag, 'b');
    expect(cancel).not.toHaveBeenCalled();
    expect(drag.held).toBe('b');
    expect(drag.isHeld('b')).toBe(true);
    expect(drag.isHeld('a')).toBe(false);
    expect(drag.data).toEqual({ text: 'lifted' });
    expect(drag.list.from).toBe(1);
    expect(drag.list.landing).toBe(1);
    expect(drag.list.size).toBe(ROW);
    expect(ghosts()).toHaveLength(1);
    expect(shields()).toHaveLength(1);
    expect(document.documentElement.getAttribute('data-drag-active')).toBe('true');
    expect(escapeLayerOpen()).toBe(true);
    expect(drag.cancelHeld).toBe(cancel);
  });

  it('lets go of the focus in the scope before it measures, and asks the page to measure the press it was given', () => {
    const field = page.root.querySelector('textarea')!;
    field.focus();
    expect(document.activeElement).toBe(field);
    const seen: (Element | null)[] = [];
    const hooks = makeHooks(page);
    hooks.measure.mockImplementationOnce((id, root, press) => {
      seen.push(document.activeElement);
      return { origin: root.children[1] as HTMLElement, start: measureDrag(Array.from(root.children) as HTMLElement[], 1, press), data: { text: id } };
    });
    const drag = control(hooks);
    lift(drag, 'b');
    expect(seen).toEqual([document.body]);
    expect(hooks.measure.mock.calls[0][2]).toEqual({ x: 20, y: STEP + 20 });
  });

  it('lets the page name another scope for the focus', () => {
    const outside = document.createElement('textarea');
    document.body.append(outside);
    outside.focus();
    const drag = control(makeHooks(page, { open: () => ({ root: page.root, focusScope: document.body }) }));
    lift(drag, 'a');
    expect(document.activeElement).not.toBe(outside);
  });

  it('refuses a drag the page will not host, and one whose item is not there, creating nothing', () => {
    const refused = control(makeHooks(page, { open: () => null }));
    const first = lift(refused, 'a');
    expect(first).toHaveBeenCalledTimes(1);
    expect(refused.held).toBeNull();

    const missing = control(makeHooks(page, { measure: () => null }));
    const second = lift(missing, 'a');
    expect(second).toHaveBeenCalledTimes(1);
    expect(missing.held).toBeNull();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(escapeLayerOpen()).toBe(false);
  });

  it('keeps one item in the hand: a second grip’s drag ends before it creates anything', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    const second = lift(drag, 'c');
    expect(second).toHaveBeenCalledTimes(1);
    expect(drag.held).toBe('a');
    expect(ghosts()).toHaveLength(1);
    expect(hooks.open).toHaveBeenCalledTimes(1);
  });

  it('tells the items apart with the page’s own comparison', () => {
    const drag = control<{ id: string }, undefined, string>({
      sliders: (root) => Array.from(root.children) as HTMLElement[],
      same: (a, b) => a.id === b.id,
      open: () => ({ root: page.root }),
      measure: ({ id }, root, press) => {
        const rows = Array.from(root.children) as HTMLElement[];
        return { origin: rows[ids.indexOf(id)], start: measureDrag(rows, ids.indexOf(id), press), data: undefined };
      },
      write: () => true,
      landedAs: () => 'x',
    });
    drag.start({ id: 'c' }, page.grip('c'), { x: 20, y: 120 }, vi.fn());
    expect(drag.isHeld({ id: 'c' })).toBe(true);
    expect(drag.isHeld({ id: 'd' })).toBe(false);
  });
});

describe('DragController: following', () => {
  it('draws the copy under the point that was pressed and moves the slot a place at a time with the pointer', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    const [ghost] = ghosts() as unknown as HTMLElement[];
    drag.over(20, 20);
    expect(drag.list.landing).toBe(0);
    expect(ghost.style.top).toBe('0px');

    drag.over(120, 25);
    expect(ghost.style.top).toBe('100px');
    expect(ghost.style.left).toBe('15px');
    expect(drag.list.landing).toBe(2);

    drag.over(190, 25);
    expect(drag.list.landing).toBe(3);
    drag.over(10, 25);
    expect(drag.list.landing).toBe(0);
  });

  it('reads what slides before and after the slot moves, and only once when it stays', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    hooks.sliders.mockClear();
    drag.over(22, 20);
    expect(hooks.sliders).toHaveBeenCalledTimes(1);
    hooks.sliders.mockClear();
    drag.over(190, 20);
    expect(hooks.sliders).toHaveBeenCalledTimes(2);
  });

  it('does nothing for a pointer when nothing is in the hand', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    drag.over(120, 20);
    expect(hooks.sliders).not.toHaveBeenCalled();
    expect(drag.list.landing).toBeNull();
  });
});

describe('DragController: the press when the page moves before the lift', () => {
  it('draws the copy under the point that was pressed even when the page moved between the press and the measure', () => {
    // An open editor above closes while the page is prepared: everything is 30px higher than where it was pressed.
    const hooks = makeHooks(page, { open: vi.fn(() => { page.layout.shift = -30; return { root: page.root }; }) });
    const drag = control(hooks);
    // b was drawn at 50 and is pressed 12px below its top and 5px right of its grip's left.
    drag.start('b', page.grip('b'), { x: 15, y: 62, inX: 5, inY: 12 }, vi.fn());
    expect(hooks.measure.mock.calls[0][2]).toEqual({ x: 15, y: page.row('b').getBoundingClientRect().top + 12 });
    const [ghost] = ghosts() as unknown as HTMLElement[];
    expect(ghost.style.top).toBe('20px');

    drag.over(100, 40);
    // The copy keeps the pressed point under the pointer: its top is the pointer's 100, less the 12px the press was below the item's top.
    expect(ghost.style.top).toBe('88px');
    expect(ghost.style.left).toBe('35px');
  });

  it('takes a press that does not say where it was inside the grip as it is', () => {
    const hooks = makeHooks(page, { open: vi.fn(() => { page.layout.shift = -30; return { root: page.root }; }) });
    const drag = control(hooks);
    drag.start('b', page.grip('b'), { x: 15, y: 62 }, vi.fn());
    expect(hooks.measure.mock.calls[0][2]).toEqual({ x: 15, y: 62 });
  });

  it('gets the offset from the press that dragGrip hands over', () => {
    const hooks = makeHooks(page, { open: vi.fn(() => { page.layout.shift = -30; return { root: page.root }; }) });
    const drag = control(hooks);
    const action = dragGrip(page.grip('b'), { drag, item: 'b' });
    firePointer(page.grip('b'), 'pointerdown', 'mouse', { x: 15, y: 62 });
    firePointer(window, 'pointermove', 'mouse', { x: 15, y: 100 });
    expect(hooks.measure.mock.calls[0][2]).toEqual({ x: 15, y: 32 });
    firePointer(window, 'pointerup', 'mouse', { x: 15, y: 100 });
    action.destroy();
  });
});

describe('DragController: the list moving under the drag', () => {
  /** Put the list in a pane and lift row a; the pane scrolls as far as its `scrollTop` says. */
  function liftInPane(): { drag: DragController<string, { text: string }, string>; scrollTo: (top: number) => void } {
    const pane = document.createElement('div');
    pane.style.overflowY = 'auto';
    pane.getBoundingClientRect = () => ({ left: 0, top: 0, width: 300, height: 300, right: 300, bottom: 300, x: 0, y: 0, toJSON: () => ({}) });
    let scrollTop = 0;
    Object.defineProperty(pane, 'scrollTop', { get: () => scrollTop, set: (value: number) => { scrollTop = value; } });
    document.body.append(pane);
    pane.append(page.root);
    const drag = control(makeHooks(page));
    lift(drag, 'a');
    return { drag, scrollTo: (top) => { scrollTop = top; page.layout.shift = -top; } };
  }

  it('keeps the landing under the copy when the pane scrolls', () => {
    const { drag, scrollTo } = liftInPane();
    scrollTo(100);
    drag.over(20, 20);
    // The copy is over what was row c at the start, which is at the top of the pane now.
    expect(drag.list.landing).toBe(2);
  });

  it('keeps the landing under the copy when the list moves and the pane does not scroll', () => {
    const drag = control(makeHooks(page));
    lift(drag, 'a');
    // The sheet that holds the list follows the keyboard that has just closed.
    page.layout.shift = -100;
    drag.over(20, 20);
    expect(drag.list.landing).toBe(2);
  });

  it('slides what makes way only for the pointer’s own movement, not for the list moving', () => {
    const drag = control(makeHooks(page));
    lift(drag, 'a');
    const slides = vi.mocked(slideByKey);
    slides.mockClear();
    page.layout.shift = -100;
    drag.over(20, 20);
    expect(slides).toHaveBeenCalledTimes(1);
    expect(slides.mock.calls[0][2]).toBe(false);

    slides.mockClear();
    drag.over(190, 20);
    expect(slides).toHaveBeenCalledTimes(1);
    expect(slides.mock.calls[0][2]).toBe(true);
  });
});

describe('DragController: the click after a drop', () => {
  /** The click that a pointer sends (a tap's has a click count of 1). */
  const click = (target: Element) => target.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail: 1 }));
  /** The click that a key press, a screen reader or a script sends: it has no click count. */
  const activate = (target: Element) => target.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, detail: 0 }));

  /** A finger drags row a by its grip to y 120 and lets go; returns what the row heard of clicks afterwards. */
  function touchDrop() {
    const drag = control(makeHooks(page));
    const action = dragGrip(page.grip('a'), { drag, item: 'a' });
    const clicks = vi.fn();
    page.row('a').addEventListener('click', clicks);
    firePointer(page.grip('a'), 'pointerdown', 'touch', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'touch', { x: 20, y: 120 });
    firePointer(window, 'pointerup', 'touch', { x: 20, y: 120 });
    return { drag, action, clicks };
  }

  it('does not reach the row for the click that follows the release of a finger, and only for that one', () => {
    const { action, clicks } = touchDrop();
    const first = click(page.row('a'));
    expect(first).toBe(false);
    expect(clicks).not.toHaveBeenCalled();
    click(page.row('a'));
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });

  it('lets a click that comes after the moment for it through', () => {
    const { action, clicks } = touchDrop();
    vi.advanceTimersByTime(400);
    click(page.row('a'));
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });

  it('does not swallow the Enter that opens the row after a drop', () => {
    const { action, clicks } = touchDrop();
    // A key press sends its keydown, and then the click of the activation.
    page.row('a').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    expect(activate(page.row('a'))).toBe(true);
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });

  it('is cleared by the next press', () => {
    const { action, clicks } = touchDrop();
    firePointer(page.row('c'), 'pointerdown', 'mouse', { x: 20, y: 100 });
    firePointer(window, 'pointerup', 'mouse', { x: 20, y: 100 });
    click(page.row('a'));
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });

  it('is not set for a drag that was cancelled', () => {
    const drag = control(makeHooks(page));
    const action = dragGrip(page.grip('a'), { drag, item: 'a' });
    const clicks = vi.fn();
    page.row('a').addEventListener('click', clicks);
    firePointer(page.grip('a'), 'pointerdown', 'touch', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'touch', { x: 20, y: 120 });
    firePointer(window, 'pointercancel', 'touch', { x: 20, y: 120 });
    click(page.row('a'));
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });

  it('is taken off when the controller is disposed', () => {
    const { drag, action, clicks } = touchDrop();
    drag.dispose();
    click(page.row('a'));
    expect(clicks).toHaveBeenCalledTimes(1);
    action.destroy();
  });
});

describe('DragController: dropping', () => {
  it('writes the move to the slot’s place, clears the hand, and rings the dropped item for a moment', () => {
    const hooks = makeHooks(page);
    hooks.write.mockImplementation((_run, to) => {
      const rows = page.order().filter((id) => id !== 'a');
      rows.splice(to, 0, 'a');
      rows.forEach((id) => page.root.append(page.row(id)));
      return true;
    });
    const drag = control(hooks);
    lift(drag, 'a');
    drag.over(120, 20);
    drag.finish(true);

    expect(hooks.write).toHaveBeenCalledTimes(1);
    const [run, to] = hooks.write.mock.calls[0];
    expect(run).toMatchObject({ item: 'a', from: 0, data: { text: 'lifted' } });
    expect(to).toBe(2);
    expect(page.order()).toEqual(['b', 'c', 'a', 'd']);
    expect(drag.held).toBeNull();
    expect(drag.data).toBeNull();
    expect(drag.list.from).toBeNull();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
    expect(escapeLayerOpen()).toBe(false);
    expect(hooks.onfinished).toHaveBeenCalledWith(expect.objectContaining({ item: 'a' }), 2, true);
    expect(drag.landed).toBe('landed-a');
    vi.advanceTimersByTime(LANDED_MS - 1);
    expect(drag.landed).toBe('landed-a');
    vi.advanceTimersByTime(1);
    expect(drag.landed).toBeNull();
  });

  it('writes nothing for a drop over its own slot, rings nothing, and says it did not move', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'c');
    drag.over(110, 20);
    drag.finish(true);
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).toHaveBeenCalledWith(expect.objectContaining({ item: 'c' }), 2, false);
    expect(drag.landed).toBeNull();
    expect(drag.held).toBeNull();
    expect(ghosts()).toHaveLength(0);
  });

  it('rings nothing when the page wrote nothing, and reports the item where it was', () => {
    const hooks = makeHooks(page, { write: vi.fn(() => false) });
    const drag = control(hooks);
    lift(drag, 'a');
    drag.over(190, 20);
    drag.finish(true);
    expect(hooks.write).toHaveBeenCalledTimes(1);
    expect(hooks.onfinished).toHaveBeenCalledWith(expect.objectContaining({ item: 'a' }), 0, false);
    expect(drag.landed).toBeNull();
  });

  it('restarts the ring for the next drop', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    drag.over(190, 20);
    drag.finish(true);
    vi.advanceTimersByTime(LANDED_MS - 100);
    lift(drag, 'b');
    drag.over(190, 20);
    drag.finish(true);
    expect(drag.landed).toBe('landed-b');
    vi.advanceTimersByTime(LANDED_MS - 100);
    expect(drag.landed).toBe('landed-b');
    vi.advanceTimersByTime(100);
    expect(drag.landed).toBeNull();
  });

  it('lets go of every slide at the end', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    page.row('b').style.transform = 'translateY(5px)';
    page.row('b').style.transition = 'transform 1s';
    drag.finish(true);
    expect(page.row('b').style.transform).toBe('');
    expect(page.row('b').style.transition).toBe('');
  });

  it('does nothing when nothing is in the hand', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    drag.finish(true);
    drag.finish(false, true);
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).not.toHaveBeenCalled();
  });
});

describe('DragController: cancelling', () => {
  it('puts the item back and writes nothing, and still says where the drag ended', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'b');
    drag.over(190, 20);
    drag.finish(false);
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).toHaveBeenCalledWith(expect.objectContaining({ item: 'b' }), 1, false);
    expect(drag.held).toBeNull();
    expect(drag.list.landing).toBeNull();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(escapeLayerOpen()).toBe(false);
    expect(drag.landed).toBeNull();
  });

  it('ends from Escape as a cancel', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const cancel = lift(drag, 'b');
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(cancel).toHaveBeenCalledTimes(1);
  });
});

describe('DragController: ending without drawing', () => {
  it('on teardown takes the copy, the shield and the escape layer away and touches nothing else', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'b');
    drag.over(190, 20);
    hooks.sliders.mockClear();
    drag.finish(false, true);
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).not.toHaveBeenCalled();
    expect(drag.held).toBeNull();
    expect(drag.data).toBeNull();
    expect(drag.list.from).toBeNull();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(escapeLayerOpen()).toBe(false);
    expect(drag.landed).toBeNull();
    // It read what slides once, to take the slides off.
    expect(hooks.sliders).toHaveBeenCalledTimes(1);
  });

  it('on a drop whose page changed under it writes nothing and draws nothing', () => {
    let text = 'lifted';
    const hooks = makeHooks(page, { stale: (data) => data.text !== text });
    const drag = control(hooks);
    lift(drag, 'a');
    drag.over(190, 20);
    text = 'typed since';
    drag.finish(true);
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).not.toHaveBeenCalled();
    expect(drag.held).toBeNull();
    expect(ghosts()).toHaveLength(0);
    expect(drag.landed).toBeNull();
  });

  it('is undone by dispose, which also stops the ring', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    lift(drag, 'a');
    drag.over(190, 20);
    drag.finish(true);
    lift(drag, 'b');
    drag.dispose();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(escapeLayerOpen()).toBe(false);
    expect(drag.data).toBeNull();
    vi.advanceTimersByTime(LANDED_MS);
    expect(drag.landed).toBe('landed-a');
  });
});

describe('dragGrip', () => {
  function bind(drag: DragController<string, { text: string }, string>, id: string, enabled = true) {
    return dragGrip(page.grip(id), { drag, item: id, enabled });
  }

  it('lifts on a press that moves, follows the pointer, and writes the drop', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const action = bind(drag, 'a');
    firePointer(page.grip('a'), 'pointerdown', 'mouse', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'mouse', { x: 20, y: 120 });
    expect(drag.held).toBe('a');
    expect(drag.list.landing).toBe(2);
    firePointer(window, 'pointerup', 'mouse', { x: 20, y: 120 });
    expect(hooks.write.mock.calls[0][1]).toBe(2);
    expect(drag.held).toBeNull();
    action.destroy();
  });

  it('ends as a cancel when the browser takes the pointer back', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const action = bind(drag, 'a');
    firePointer(page.grip('a'), 'pointerdown', 'touch', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'touch', { x: 20, y: 120 });
    firePointer(window, 'pointercancel', 'touch', { x: 20, y: 120 });
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).toHaveBeenCalledWith(expect.objectContaining({ item: 'a' }), 0, false);
    expect(drag.held).toBeNull();
    action.destroy();
  });

  it('ends without drawing when the grip is destroyed mid-drag', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const action = bind(drag, 'a');
    firePointer(page.grip('a'), 'pointerdown', 'mouse', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'mouse', { x: 20, y: 120 });
    action.destroy();
    expect(hooks.write).not.toHaveBeenCalled();
    expect(hooks.onfinished).not.toHaveBeenCalled();
    expect(drag.held).toBeNull();
    expect(ghosts()).toHaveLength(0);
  });

  it('lets only the grip that holds the item speak for the drag', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const first = bind(drag, 'a');
    const second = bind(drag, 'c');
    firePointer(page.grip('a'), 'pointerdown', 'mouse', { x: 20, y: 20, pointerId: 1 });
    firePointer(window, 'pointermove', 'mouse', { x: 20, y: 120, pointerId: 1 });
    firePointer(page.grip('c'), 'pointerdown', 'touch', { x: 20, y: 120, pointerId: 2 });
    firePointer(window, 'pointermove', 'touch', { x: 20, y: 160, pointerId: 2 });
    // The second grip's drag ended at once, and its release or destroy is not the first drag's.
    expect(drag.held).toBe('a');
    firePointer(window, 'pointerup', 'touch', { x: 20, y: 160, pointerId: 2 });
    second.destroy();
    expect(drag.held).toBe('a');
    expect(hooks.write).not.toHaveBeenCalled();
    firePointer(window, 'pointerup', 'mouse', { x: 20, y: 120, pointerId: 1 });
    expect(hooks.write).toHaveBeenCalledTimes(1);
    first.destroy();
  });

  it('starts nothing while disabled, and follows an update to the item', () => {
    const hooks = makeHooks(page);
    const drag = control(hooks);
    const action = bind(drag, 'a', false);
    firePointer(page.grip('a'), 'pointerdown', 'mouse', { x: 20, y: 20 });
    firePointer(window, 'pointermove', 'mouse', { x: 20, y: 120 });
    firePointer(window, 'pointerup', 'mouse', { x: 20, y: 120 });
    expect(drag.held).toBeNull();

    action.update({ drag, item: 'a', enabled: true });
    firePointer(page.grip('a'), 'pointerdown', 'mouse', { x: 20, y: 20 });
    action.update({ drag, item: 'b', enabled: true });
    firePointer(window, 'pointermove', 'mouse', { x: 20, y: 120 });
    // The grip now stands for b, but the gesture began as a's: the latest item speaks for it.
    expect(drag.held).toBe('b');
    firePointer(window, 'pointerup', 'mouse', { x: 20, y: 120 });
    action.destroy();
  });
});
