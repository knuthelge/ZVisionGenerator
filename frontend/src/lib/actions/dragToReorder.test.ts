import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { firePointer, type PointerOptions } from '../../test-utils/pointer';
import { dragToReorder, type DragToReorderOptions } from './dragToReorder';

function callbacks(overrides: Pick<DragToReorderOptions, 'handle' | 'enabled'> = {}) {
  return { onstart: vi.fn<() => void>(), onover: vi.fn<DragToReorderOptions['onover']>(), ondrop: vi.fn<() => void>(), oncancel: vi.fn<() => void>(), ...overrides };
}

/** Everything a callback set reported, to say that a gesture made no sound at all. */
function silent(cb: ReturnType<typeof callbacks>): void {
  expect(cb.onstart).not.toHaveBeenCalled();
  expect(cb.onover).not.toHaveBeenCalled();
  expect(cb.ondrop).not.toHaveBeenCalled();
  expect(cb.oncancel).not.toHaveBeenCalled();
}

describe('dragToReorder', () => {
  let row: HTMLElement;
  let grip: HTMLElement;
  let text: HTMLElement;
  let field: HTMLElement;
  let below: HTMLElement;
  let stop: (() => void) | null = null;
  const stopAction = () => stop?.();

  beforeEach(() => {
    row = document.createElement('div');
    row.innerHTML = '<span class="grip"></span><span class="text">words</span><input class="field" />';
    grip = row.querySelector('.grip')!;
    text = row.querySelector('.text')!;
    field = row.querySelector('.field')!;
    below = document.createElement('div');
    document.body.append(row, below);
  });
  afterEach(() => {
    stop?.();
    stop = null;
    row.remove();
    below.remove();
    vi.unstubAllGlobals();
  });

  function attach(options: DragToReorderOptions, node: HTMLElement = row) {
    const action = dragToReorder(node, options);
    stop = action.destroy;
    return action;
  }

  const mouse = (target: EventTarget, type: string, x: number, y: number, extra: PointerOptions = {}) =>
    firePointer(target, type, 'mouse', { x, y, ...extra });
  const touch = (target: EventTarget, type: string, x: number, y: number, extra: PointerOptions = {}) =>
    firePointer(target, type, 'touch', { x, y, ...extra });

  /** A finger presses `target` and moves 9px, one past the touch slop, so the drag begins. */
  const grab = (target: EventTarget, y = 10, extra: PointerOptions = {}) => {
    touch(target, 'pointerdown', 0, y, extra);
    touch(window, 'pointermove', 0, y + 9, extra);
  };

  /** Click `row`, count the clicks that reach the page and say how many got through. */
  function clicksThrough(): number {
    const onclick = vi.fn();
    document.body.addEventListener('click', onclick);
    row.click();
    document.body.removeEventListener('click', onclick);
    return onclick.mock.calls.length;
  }

  describe('starting', () => {
    it('T1 starts a mouse drag once the pointer is more than 4px from the press, in any direction', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 10, 10);
      mouse(row, 'pointermove', 14, 10);
      expect(cb.onstart).not.toHaveBeenCalled();
      mouse(row, 'pointermove', 10, 15);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      expect(cb.onover).toHaveBeenCalledWith(15, 10);
      mouse(row, 'pointermove', 10, 30);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
    });

    it('T2 starts a mouse drag when the first move is already off the node', () => {
      const cb = callbacks();
      attach(cb);
      mouse(grip, 'pointerdown', 0, 10);
      mouse(window, 'pointermove', 60, 90);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      expect(cb.onover).toHaveBeenCalledWith(90, 60);
      mouse(window, 'pointerup', 60, 90);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });

    it('T3 keeps a click a click: small moves and a release, on the node or off it, say nothing and swallow nothing', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 10, 10);
      mouse(row, 'pointermove', 12, 12);
      mouse(row, 'pointerup', 12, 12);
      expect(clicksThrough()).toBe(1);

      mouse(row, 'pointerdown', 10, 10);
      mouse(window, 'pointermove', 12, 12);
      mouse(window, 'pointerup', 12, 12);
      expect(clicksThrough()).toBe(1);
      silent(cb);
    });

    it('T4 forgets a press that was released off the node: a later move over it with no button starts nothing', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 10, 10);
      mouse(window, 'pointerup', 200, 200);
      mouse(row, 'pointermove', 10, 60, { buttons: 0 });
      mouse(row, 'pointermove', 10, 120, { buttons: 0 });
      silent(cb);
    });

    it('T4b forgets a press that was released off the node, even when another press then moves over it', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 10, 10);
      mouse(window, 'pointerup', 200, 200);
      // Selecting text across the grip: the button is held again, but not on the grip.
      mouse(below, 'pointerdown', 300, 300);
      mouse(row, 'pointermove', 10, 60);
      mouse(row, 'pointermove', 10, 120);
      silent(cb);
    });

    it('T5 ends a press quietly when a move shows the button is no longer held, and a later press works', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 10, 10);
      mouse(window, 'pointermove', 10, 60, { buttons: 0 });
      mouse(window, 'pointermove', 10, 90);
      silent(cb);

      mouse(row, 'pointerdown', 10, 10);
      mouse(row, 'pointermove', 10, 60);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
    });

    it.each(['touch', 'pen'])('T6 starts a %s on the handle only after more than 8px, leaves one elsewhere, and keeps dragging on a move with no buttons', (pointerType) => {
      const cb = callbacks({ handle: '.grip' });
      attach(cb);

      firePointer(text, 'pointerdown', pointerType);
      firePointer(window, 'pointermove', pointerType, { y: 50 });
      expect(cb.onstart).not.toHaveBeenCalled();

      const press = firePointer(grip, 'pointerdown', pointerType, { pointerId: 7 });
      expect(press.defaultPrevented).toBe(true);
      expect(cb.onstart).not.toHaveBeenCalled();
      firePointer(window, 'pointermove', pointerType, { y: 8, buttons: 0, pointerId: 7 });
      expect(cb.onstart).not.toHaveBeenCalled();
      expect(cb.onover).not.toHaveBeenCalled();
      firePointer(window, 'pointermove', pointerType, { y: 50, buttons: 0, pointerId: 7 });
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      firePointer(window, 'pointermove', pointerType, { y: 80, buttons: 0, pointerId: 7 });
      expect(cb.onover).toHaveBeenLastCalledWith(80, 0);
      expect(cb.oncancel).not.toHaveBeenCalled();
      firePointer(window, 'pointerup', pointerType, { y: 80, pointerId: 7 });
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });

    it.each(['touch', 'pen'])('starts a %s at 9px from the press with the press point, then follows it, and not at 8px', (pointerType) => {
      const cb = callbacks();
      attach(cb);
      firePointer(row, 'pointerdown', pointerType, { x: 20, y: 100 });
      firePointer(window, 'pointermove', pointerType, { x: 20, y: 108 });
      expect(cb.onstart).not.toHaveBeenCalled();
      firePointer(window, 'pointermove', pointerType, { x: 20, y: 109 });
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      expect(cb.onstart.mock.calls[0]).toEqual([expect.objectContaining({ x: 20, y: 100 }), expect.any(Function)]);
      expect(cb.onover).toHaveBeenCalledTimes(1);
      expect(cb.onover).toHaveBeenCalledWith(109, 20);
    });

    it('measures the touch slop in any direction', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 50, 50);
      touch(window, 'pointermove', 55, 55);
      expect(cb.onstart).not.toHaveBeenCalled();
      touch(window, 'pointermove', 56, 56);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
    });

    it('keeps a finger tap a tap: it says nothing, and swallows no click', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 0, 10);
      touch(window, 'pointermove', 2, 12);
      touch(window, 'pointerup', 2, 12);
      silent(cb);
      expect(clicksThrough()).toBe(1);

      touch(row, 'pointerdown', 0, 10);
      touch(window, 'pointercancel', 0, 10);
      silent(cb);
      expect(clicksThrough()).toBe(1);
    });

    it('still takes the press from the browser on a finger pointerdown: it prevents the default and lets go of the capture', () => {
      const cb = callbacks();
      row.hasPointerCapture = vi.fn(() => true);
      row.releasePointerCapture = vi.fn();
      row.setPointerCapture = vi.fn();
      attach(cb);
      const press = touch(row, 'pointerdown', 0, 10, { pointerId: 4 });
      expect(press.defaultPrevented).toBe(true);
      expect(row.releasePointerCapture).toHaveBeenCalledWith(4);
      expect(cb.onstart).not.toHaveBeenCalled();
      touch(window, 'pointermove', 0, 40, { pointerId: 4 });
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      expect(row.setPointerCapture).not.toHaveBeenCalled();
    });

    it('T6 lets a mouse start anywhere on the row even with a handle', () => {
      const cb = callbacks({ handle: '.grip' });
      attach(cb);
      mouse(text, 'pointerdown', 0, 10);
      mouse(row, 'pointermove', 0, 40);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
    });

    it('T7 starts nothing, and listens to nothing, when disabled, for a side button or in a text field', () => {
      const cb = callbacks({ enabled: false });
      const action = attach(cb);
      const press = (target: Element, type: 'mouse' | 'touch', extra: PointerOptions = {}) => {
        firePointer(target, 'pointerdown', type, extra);
        mouse(window, 'pointermove', 0, 90);
        touch(window, 'pointermove', 0, 90);
        mouse(window, 'pointerup', 0, 90);
      };

      press(row, 'mouse');
      press(row, 'touch');
      action.update({ ...cb, enabled: true });
      press(row, 'mouse', { button: 2 });
      press(row, 'touch', { button: 2 });
      press(field, 'mouse');
      press(field, 'touch');
      for (const markup of ['<div contenteditable="true"><b>x</b></div>', '<select></select>', '<textarea></textarea>']) {
        const holder = document.createElement('div');
        holder.innerHTML = markup;
        row.append(holder);
        const target = holder.querySelector('b') ?? holder.firstElementChild!;
        press(target, 'mouse');
        press(target, 'touch');
      }
      silent(cb);
    });

    it('T8 ignores the moves, release and cancel of another pointer during a gesture', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 0, 10, { pointerId: 1 });
      touch(row, 'pointerdown', 0, 10, { pointerId: 2 });
      touch(window, 'pointermove', 0, 50, { pointerId: 2 });
      touch(window, 'pointercancel', 0, 50, { pointerId: 2 });
      touch(window, 'pointerup', 0, 50, { pointerId: 2 });
      silent(cb);

      touch(window, 'pointermove', 0, 60, { pointerId: 1 });
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      touch(window, 'pointerup', 0, 60, { pointerId: 1 });
      expect(cb.onover).toHaveBeenCalledTimes(1);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });

    it('does not call oncancel for a press that never became a drag', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 0, 10);
      mouse(window, 'pointercancel', 0, 10);
      mouse(window, 'pointermove', 0, 60);
      silent(cb);
    });
  });

  describe('dragging', () => {
    it('T9 reports the pointer’s Y and X for moves away from the node', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 0, 10);
      touch(window, 'pointermove', 40, 300);
      expect(cb.onover).toHaveBeenCalledWith(300, 40);
      touch(row, 'pointermove', 40, 320);
      expect(cb.onover).toHaveBeenLastCalledWith(320, 40);
    });

    it('T10 drops on a release anywhere, and the next press starts a gesture of its own', () => {
      const cb = callbacks();
      attach(cb);
      grab(row);
      touch(window, 'pointerup', 0, 300);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
      expect(cb.oncancel).not.toHaveBeenCalled();

      grab(row);
      touch(window, 'pointerup', 0, 300);
      expect(cb.onstart).toHaveBeenCalledTimes(2);
      expect(cb.ondrop).toHaveBeenCalledTimes(2);
    });

    it('ends the gesture before ondrop, so a node removed by the drop is not cancelled afterwards', () => {
      const cb = callbacks();
      const action = attach({ ...cb, ondrop: vi.fn(() => action.destroy()) });
      grab(row);
      touch(window, 'pointerup', 0, 300);
      expect(cb.oncancel).not.toHaveBeenCalled();
    });

    it('T11 calls oncancel once, and not ondrop, when the browser takes the pointer back anywhere', () => {
      const cb = callbacks();
      attach(cb);
      grab(row);
      touch(window, 'pointercancel', 0, 10);
      touch(window, 'pointerup', 0, 10);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      expect(cb.ondrop).not.toHaveBeenCalled();
    });

    it('T12 cancels a mouse drag, and does not drop it, when a move shows the release was missed', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 0, 10);
      mouse(row, 'pointermove', 0, 60);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      mouse(window, 'pointermove', 0, 90, { buttons: 0 });
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      mouse(window, 'pointerup', 0, 90);
      expect(cb.ondrop).not.toHaveBeenCalled();
      expect(cb.onover).toHaveBeenCalledTimes(1);
    });

    it('T13 hears nothing after a drop or a cancel', () => {
      const cb = callbacks();
      attach(cb);
      grab(row);
      touch(window, 'pointerup', 0, 50);
      grab(row);
      touch(window, 'pointercancel', 0, 50);
      cb.onover.mockClear();
      touch(window, 'pointermove', 0, 90);
      touch(window, 'pointerup', 0, 90);
      touch(window, 'pointercancel', 0, 90);
      window.dispatchEvent(new Event('scroll'));
      expect(cb.onover).not.toHaveBeenCalled();
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
    });

    it('T14 cancels once when destroyed mid-drag, and says nothing after; a pending or idle node says nothing at all', () => {
      const cb = callbacks();
      const action = attach(cb);
      grab(row);
      action.destroy();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      cb.onover.mockClear();
      touch(window, 'pointermove', 0, 90);
      touch(window, 'pointerup', 0, 90);
      window.dispatchEvent(new Event('scroll'));
      touch(row, 'pointerdown', 0, 10);
      expect(cb.onover).not.toHaveBeenCalled();
      expect(cb.ondrop).not.toHaveBeenCalled();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      expect(cb.onstart).toHaveBeenCalledTimes(1);

      const quiet = callbacks();
      const pendingAction = dragToReorder(row, quiet);
      mouse(row, 'pointerdown', 0, 10);
      pendingAction.destroy();
      mouse(window, 'pointermove', 0, 90);
      const idleAction = dragToReorder(row, quiet);
      idleAction.destroy();
      mouse(window, 'pointermove', 0, 90);
      silent(quiet);
    });

    it('T15 hands a drop to the callbacks of the latest update, and applies enabled and handle to the next press', () => {
      const first = callbacks();
      const second = callbacks({ handle: '.grip' });
      const action = attach(first);
      grab(row);
      action.update(second);
      touch(window, 'pointerup', 0, 10);
      expect(second.ondrop).toHaveBeenCalledTimes(1);
      expect(first.ondrop).not.toHaveBeenCalled();

      grab(text);
      expect(second.onstart).not.toHaveBeenCalled();
      grab(grip);
      expect(second.onstart).toHaveBeenCalledTimes(1);
      touch(window, 'pointerup', 0, 10);

      action.update({ ...second, enabled: false });
      grab(grip);
      expect(second.onstart).toHaveBeenCalledTimes(1);
      action.update({ ...second, enabled: true });
      grab(grip);
      expect(second.onstart).toHaveBeenCalledTimes(2);
    });

    it('stops listening to the node once destroyed', () => {
      const cb = callbacks();
      const action = attach(cb);
      action.destroy();
      grab(row);
      mouse(row, 'pointerdown', 0, 10);
      mouse(window, 'pointermove', 0, 90);
      silent(cb);
    });
  });

  describe('scrolling', () => {
    let scroller: HTMLElement;
    let sibling: HTMLElement;
    let inner: HTMLElement;
    let frames: FrameRequestCallback[];

    function box(top: number, bottom: number) {
      return () => ({ top, bottom, height: bottom - top, left: 0, right: 100, width: 100, x: 0, y: top, toJSON: () => ({}) });
    }

    beforeEach(() => {
      frames = [];
      vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
      vi.stubGlobal('cancelAnimationFrame', () => {});
      scroller = document.createElement('div');
      scroller.style.overflowY = 'auto';
      Object.defineProperty(scroller, 'scrollHeight', { value: 1000 });
      Object.defineProperty(scroller, 'clientHeight', { value: 200 });
      scroller.getBoundingClientRect = box(100, 300);
      inner = document.createElement('div');
      scroller.append(inner);
      sibling = document.createElement('div');
      document.body.append(scroller, sibling);
    });
    afterEach(() => {
      scroller.remove();
      sibling.remove();
    });

    it('T16 reports a pointer at rest again when any scroller scrolls, the node own or not', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 0, 10);
      touch(window, 'pointermove', 30, 200);
      cb.onover.mockClear();

      scroller.dispatchEvent(new Event('scroll'));
      expect(cb.onover).toHaveBeenLastCalledWith(200, 30);

      sibling.dispatchEvent(new Event('scroll'));
      expect(cb.onover).toHaveBeenCalledTimes(2);
      expect(cb.onover).toHaveBeenLastCalledWith(200, 30);
    });

    it('T17 scrolls the list while the pointer rests within 48px of an edge, and nowhere else', () => {
      attach(callbacks(), inner);
      touch(inner, 'pointerdown', 0, 200);
      touch(window, 'pointermove', 0, 200);
      frames.shift()?.(0);
      expect(scroller.scrollTop).toBe(0);
      expect(frames).toHaveLength(0);

      touch(window, 'pointermove', 0, 300);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(12);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(24);
      touch(window, 'pointermove', 0, 100);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(12);
    });

    /** The distance one frame scrolls with the pointer held at *y* in a list that is already scrolled down to 500, with its box from 100 to 300. */
    function stepAt(y: number): number {
      scroller.scrollTop = 500;
      attach(callbacks(), inner);
      touch(inner, 'pointerdown', 0, 200);
      touch(window, 'pointermove', 0, y);
      frames.shift()!(0);
      const moved = scroller.scrollTop - 500;
      stopAction();
      frames.length = 0;
      return moved;
    }

    it('T17 ramps the speed with how deep the pointer is in the zone: a crawl at its inner edge, 12px a frame at the pane edge', () => {
      // The bottom zone starts at 252 and the pane's edge is 300.
      expect(stepAt(300)).toBe(12);
      expect(stepAt(276)).toBe(6);
      expect(stepAt(264)).toBe(3);
      expect(stepAt(253)).toBe(1);
      // The top zone ends at 148 and the pane's edge is 100: the same ramp, upward.
      expect(stepAt(100)).toBe(-12);
      expect(stepAt(124)).toBe(-6);
      expect(stepAt(147)).toBe(-1);
    });

    it('T17 never scrolls less than 1px a frame inside the zone, never more than 12 and gets faster with depth', () => {
      const speeds: number[] = [];
      for (let y = 252; y <= 300; y += 1) speeds.push(stepAt(y));
      expect(speeds[0]).toBe(0);
      for (let at = 1; at < speeds.length; at += 1) {
        expect(speeds[at]).toBeGreaterThanOrEqual(1);
        expect(speeds[at]).toBeLessThanOrEqual(12);
        expect(speeds[at]).toBeGreaterThanOrEqual(speeds[at - 1]);
      }
      expect(speeds.at(-1)).toBe(12);
    });

    it('T17 scrolls at the full speed for a pointer beyond the pane’s edge, such as over a bar below it', () => {
      expect(stepAt(450)).toBe(12);
      expect(stepAt(-40)).toBe(-12);
    });

    it('T17 reads the scroller box again every frame, and stops once the pointer is clear of the edge', () => {
      attach(callbacks(), inner);
      touch(inner, 'pointerdown', 0, 200);
      touch(window, 'pointermove', 0, 300);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(12);
      scroller.getBoundingClientRect = box(0, 600);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(12);
      expect(frames).toHaveLength(0);
    });

    it.each([
      ['a release', () => touch(window, 'pointerup', 0, 290)],
      ['a cancel', () => touch(window, 'pointercancel', 0, 290)],
      ['destroy', () => stopAction()],
    ])('T17 stops scrolling after %s', (_name, end) => {
      attach(callbacks(), inner);
      touch(inner, 'pointerdown', 0, 200);
      touch(window, 'pointermove', 0, 290);
      end();
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(0);
      expect(frames).toHaveLength(0);
    });

    it('T18 reports nothing for a scroll while idle or pressed but not yet dragging', () => {
      const cb = callbacks();
      attach(cb);
      scroller.dispatchEvent(new Event('scroll'));
      mouse(row, 'pointerdown', 0, 10);
      scroller.dispatchEvent(new Event('scroll'));
      silent(cb);
    });
  });

  describe('window listeners', () => {
    /** The window listeners the action holds right now, tracked the way the DOM does (same type, function and capture). */
    let held: Set<string>;
    const ids = new Map<unknown, number>();
    const key = (type: string, fn: unknown, options: unknown) => {
      if (!ids.has(fn)) ids.set(fn, ids.size);
      const capture = typeof options === 'boolean' ? options : Boolean((options as AddEventListenerOptions | undefined)?.capture);
      return `${type}#${ids.get(fn)}#${capture}`;
    };
    const watched = (type: string) => type.startsWith('pointer') || type === 'scroll';

    beforeEach(() => {
      held = new Set();
      const add = window.addEventListener.bind(window);
      const remove = window.removeEventListener.bind(window);
      vi.spyOn(window, 'addEventListener').mockImplementation((type: string, fn: EventListenerOrEventListenerObject, options?: boolean | AddEventListenerOptions) => {
        if (watched(type)) held.add(key(type, fn, options));
        add(type, fn, options);
      });
      vi.spyOn(window, 'removeEventListener').mockImplementation((type: string, fn: EventListenerOrEventListenerObject, options?: boolean | EventListenerOptions) => {
        if (watched(type)) held.delete(key(type, fn, options));
        remove(type, fn, options);
      });
      vi.stubGlobal('requestAnimationFrame', () => 1);
      vi.stubGlobal('cancelAnimationFrame', () => {});
    });
    afterEach(() => vi.restoreAllMocks());

    type Action = { update: (next: DragToReorderOptions) => void; destroy: () => void };
    const endings: [string, (action: Action, cb: ReturnType<typeof callbacks>) => void][] = [
      ['a release while pressed', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointerup', 0, 10); }],
      ['a release while dragging', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointermove', 0, 60); mouse(window, 'pointerup', 0, 60); }],
      ['a finger release', () => { grab(row); touch(window, 'pointerup', 0, 60); }],
      ['a cancel while pressed', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointercancel', 0, 10); }],
      ['a cancel while dragging', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointermove', 0, 60); mouse(window, 'pointercancel', 0, 60); }],
      ['a finger cancel', () => { grab(row); touch(window, 'pointercancel', 0, 10); }],
      ['a button-less move while pressed', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointermove', 0, 60, { buttons: 0 }); }],
      ['a button-less move while dragging', () => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointermove', 0, 60); mouse(window, 'pointermove', 0, 90, { buttons: 0 }); }],
      ['destroy while pressed', (action) => { mouse(row, 'pointerdown', 0, 10); action.destroy(); }],
      ['destroy while dragging', (action) => { mouse(row, 'pointerdown', 0, 10); mouse(window, 'pointermove', 0, 60); action.destroy(); }],
      ['destroy while a finger drags', (action) => { grab(row); action.destroy(); }],
      ['destroy while idle', (action) => { action.destroy(); }],
      ['a disabled press', (action, cb) => { action.update({ ...cb, enabled: false }); mouse(row, 'pointerdown', 0, 10); touch(row, 'pointerdown', 0, 10); }],
      ['a press in a text field', () => { mouse(field, 'pointerdown', 0, 10); touch(field, 'pointerdown', 0, 10); }],
      ['a side button', () => { mouse(row, 'pointerdown', 0, 10, { button: 2 }); }],
      ['a press off the handle', (action, cb) => { action.update({ ...cb, handle: '.grip' }); touch(text, 'pointerdown', 0, 10); }],
      ['disabling mid-drag, then a release', (action, cb) => {
        grab(row);
        action.update({ ...cb, enabled: false });
        touch(window, 'pointerup', 0, 10);
      }],
      ['disabling while pressed, then a release', (action, cb) => {
        mouse(row, 'pointerdown', 0, 10);
        action.update({ ...cb, enabled: false });
        mouse(window, 'pointerup', 0, 10);
      }],
      ['a second press by the same pointer, then its release', () => {
        mouse(row, 'pointerdown', 0, 10);
        mouse(row, 'pointerdown', 0, 10);
        mouse(window, 'pointerup', 0, 10);
      }],
      ['a second press by the same pointer while dragging, then its release', () => {
        grab(row);
        touch(row, 'pointerdown', 0, 10);
        touch(window, 'pointerup', 0, 10);
      }],
      ['a second pointer pressing, then the first releasing', () => {
        touch(row, 'pointerdown', 0, 10, { pointerId: 1 });
        touch(row, 'pointerdown', 0, 10, { pointerId: 2 });
        touch(window, 'pointerup', 0, 10, { pointerId: 1 });
      }],
    ];

    it.each(endings)('leaves no listener on the window after %s, and then says nothing', (_name, run) => {
      const cb = callbacks();
      const action = attach(cb);
      run(action, cb);
      expect([...held]).toEqual([]);

      cb.onover.mockClear();
      mouse(window, 'pointermove', 0, 200);
      touch(window, 'pointermove', 0, 200);
      mouse(window, 'pointerup', 0, 200);
      touch(window, 'pointercancel', 0, 200);
      window.dispatchEvent(new Event('scroll'));
      expect(cb.onover).not.toHaveBeenCalled();
    });

    it('holds the same listeners for every gesture however many came before it', () => {
      attach(callbacks());
      for (let i = 0; i < 3; i++) {
        mouse(row, 'pointerdown', 0, 10);
        mouse(window, 'pointermove', 0, 60);
        expect(held.size).toBe(4);
        mouse(window, 'pointerup', 0, 60);
        expect(held.size).toBe(0);
      }
    });

    it('holds the move, release and cancel listeners, but no scroll listener, while a mouse press is pending', () => {
      attach(callbacks());
      mouse(row, 'pointerdown', 0, 10);
      expect([...held].map((entry) => entry.split('#')[0]).sort()).toEqual(['pointercancel', 'pointermove', 'pointerup']);
    });

    it('lets a pointer that pressed again cancel its unheard drag once and start anew', () => {
      const cb = callbacks();
      attach(cb);
      grab(row);
      touch(row, 'pointerdown', 0, 20);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      touch(window, 'pointermove', 0, 40);
      expect(cb.onstart).toHaveBeenCalledTimes(2);
      touch(window, 'pointerup', 0, 20);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });

    it('ignores a press from another pointer during a gesture, and the first gesture still ends on its release', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 0, 10, { pointerId: 1 });
      touch(row, 'pointerdown', 0, 10, { pointerId: 2 });
      expect(cb.onstart).not.toHaveBeenCalled();
      mouse(window, 'pointermove', 0, 60, { pointerId: 1 });
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      mouse(window, 'pointerup', 0, 60, { pointerId: 1 });
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
      expect([...held]).toEqual([]);
    });
  });

  describe('callbacks that act on the action', () => {
    const noListeners = (cb: ReturnType<typeof callbacks>) => {
      cb.onover.mockClear();
      touch(window, 'pointermove', 0, 300);
      mouse(window, 'pointermove', 0, 300);
      window.dispatchEvent(new Event('scroll'));
      expect(cb.onover).not.toHaveBeenCalled();
    };

    it('lets ondrop destroy the action: one drop, no cancel, nothing heard afterwards', () => {
      const cb = callbacks();
      const action = attach({ ...cb, ondrop: vi.fn(() => action.destroy()) });
      grab(row);
      touch(window, 'pointerup', 0, 10);
      expect(cb.oncancel).not.toHaveBeenCalled();
      noListeners(cb);
    });

    it('lets ondrop start the next press on the same node', () => {
      const cb = callbacks();
      attach({ ...cb, ondrop: vi.fn(() => touch(row, 'pointerdown', 0, 50)) });
      grab(row);
      touch(window, 'pointerup', 0, 10);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      touch(window, 'pointermove', 0, 60);
      expect(cb.onstart).toHaveBeenCalledTimes(2);
      touch(window, 'pointerup', 0, 50);
      expect(cb.oncancel).not.toHaveBeenCalled();
    });

    it('lets onstart call update: the drop goes to the new callbacks', () => {
      const next = callbacks();
      const first = callbacks();
      const action = attach({ ...first, onstart: vi.fn(() => action.update(next)) });
      grab(row);
      touch(window, 'pointerup', 0, 10);
      expect(next.ondrop).toHaveBeenCalledTimes(1);
      expect(first.ondrop).not.toHaveBeenCalled();
    });

    it('lets onstart destroy the action: one cancel, nothing heard afterwards (finger)', () => {
      const cb = callbacks();
      const action = attach({ ...cb, onstart: vi.fn(() => action.destroy()) });
      grab(row);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      noListeners(cb);
      touch(window, 'pointerup', 0, 10);
      expect(cb.ondrop).not.toHaveBeenCalled();
    });

    it('lets oncancel destroy the action without a second cancel', () => {
      const cb = callbacks();
      const oncancel = vi.fn(() => action.destroy());
      const action = attach({ ...cb, oncancel });
      grab(row);
      touch(window, 'pointercancel', 0, 10);
      expect(oncancel).toHaveBeenCalledTimes(1);
      noListeners(cb);
    });

    it('still ends the gesture on release when onover throws', () => {
      const cb = callbacks();
      cb.onover.mockImplementation(() => {
        throw new Error('boom');
      });
      attach(cb);
      const swallow = (event: ErrorEvent) => event.preventDefault();
      window.addEventListener('error', swallow);
      try {
        mouse(row, 'pointerdown', 0, 10);
        mouse(window, 'pointermove', 0, 60);
        mouse(window, 'pointermove', 0, 90);
        expect(cb.onstart).toHaveBeenCalledTimes(1);
        mouse(window, 'pointerup', 0, 90);
        expect(cb.ondrop).toHaveBeenCalledTimes(1);
        noListeners(cb);
      } finally {
        window.removeEventListener('error', swallow);
      }
    });
  });
});
