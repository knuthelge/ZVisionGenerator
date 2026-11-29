import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { firePointer, type PointerOptions } from '../../test-utils/pointer';
import { dragToReorder, type DragToReorderOptions } from './dragToReorder';

// What a caller that draws its own lifted item relies on: a press point and a cancel handed to onstart, and no pointer capture.
// The second describe holds what a handed-out cancel does after the node is gone or the options changed, and the edge scroll.

function callbacks() {
  return { onstart: vi.fn<DragToReorderOptions['onstart']>(), onover: vi.fn<DragToReorderOptions['onover']>(), ondrop: vi.fn<() => void>(), oncancel: vi.fn<() => void>() };
}

describe('dragToReorder options for a caller that draws its own lifted item', () => {
  let row: HTMLElement;
  let stop: (() => void) | null = null;

  beforeEach(() => {
    row = document.createElement('div');
    document.body.append(row);
    document.elementFromPoint = () => null;
  });
  afterEach(() => {
    stop?.();
    stop = null;
    row.remove();
    vi.unstubAllGlobals();
  });

  function attach(options: DragToReorderOptions, node: HTMLElement = row) {
    const action = dragToReorder(node, options);
    stop = action.destroy;
    return action;
  }
  const mouse = (target: EventTarget, type: string, x: number, y: number, extra: PointerOptions = {}) => firePointer(target, type, 'mouse', { x, y, ...extra });
  const touch = (target: EventTarget, type: string, x: number, y: number, extra: PointerOptions = {}) => firePointer(target, type, 'touch', { x, y, ...extra });
  /** A finger presses `target` and moves 9px, one past the touch slop, so the drag begins. */
  const grab = (target: EventTarget, y = 10) => {
    touch(target, 'pointerdown', 0, y);
    touch(window, 'pointermove', 0, y + 9);
  };

  describe('the press and the cancel handed to onstart', () => {
    it('gives a mouse drag the place of the press, not the place the pointer crossed the slop', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 12, 34);
      mouse(window, 'pointermove', 40, 90);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      expect(cb.onstart.mock.calls[0][0]).toMatchObject({ x: 12, y: 34 });
      expect(cb.onover).toHaveBeenCalledWith(90, 40);
    });

    it('gives a finger the place of its press, not the place it crossed the slop', () => {
      const cb = callbacks();
      attach(cb);
      touch(row, 'pointerdown', 5, 70);
      touch(window, 'pointermove', 5, 79);
      expect(cb.onstart.mock.calls[0][0]).toMatchObject({ x: 5, y: 70 });
    });

    it('says where in the node the press was, read when the pointer went down and not when the drag began', () => {
      const cb = callbacks();
      attach(cb);
      let top = 20;
      row.getBoundingClientRect = () => ({ left: 4, top, right: 104, bottom: top + 40, width: 100, height: 40, x: 4, y: top, toJSON: () => ({}) });
      mouse(row, 'pointerdown', 12, 34);
      top = 200;
      mouse(window, 'pointermove', 40, 90);
      expect(cb.onstart.mock.calls[0][0]).toEqual({ x: 12, y: 34, inX: 8, inY: 14 });
    });

    it('ends the drag from outside: oncancel once, no ondrop, and the window is no longer heard', () => {
      const cb = callbacks();
      attach(cb);
      grab(row);
      const cancel = cb.onstart.mock.calls[0][1];
      cancel();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      cb.onover.mockClear();
      touch(window, 'pointermove', 0, 50);
      window.dispatchEvent(new Event('scroll'));
      touch(window, 'pointerup', 0, 50);
      expect(cb.onover).not.toHaveBeenCalled();
      expect(cb.ondrop).not.toHaveBeenCalled();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
    });

    it('lets oncancel destroy the node it was cancelled on, with no second cancel', () => {
      const cb = callbacks();
      const action = attach({ ...cb, oncancel: vi.fn(() => action.destroy()) });
      grab(row);
      cb.onstart.mock.calls[0][1]();
      expect(cb.oncancel).not.toHaveBeenCalled();
    });
  });
});

describe('dragToReorder options: a cancel that outlives its drag, the edge scroll and the pointer capture', () => {
  let scroller: HTMLElement;
  let row: HTMLElement;
  let frames: FrameRequestCallback[];
  let stop: (() => void) | null = null;

  beforeEach(() => {
    frames = [];
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
    vi.stubGlobal('cancelAnimationFrame', () => {});
    scroller = document.createElement('div');
    scroller.style.overflowY = 'auto';
    Object.defineProperty(scroller, 'scrollHeight', { value: 1000 });
    Object.defineProperty(scroller, 'clientHeight', { value: 200 });
    scroller.getBoundingClientRect = () => ({ top: 100, bottom: 300, height: 200, left: 0, right: 100, width: 100, x: 0, y: 100, toJSON: () => ({}) });
    row = document.createElement('div');
    scroller.append(row);
    document.body.append(scroller);
    document.elementFromPoint = () => null;
  });
  afterEach(() => {
    stop?.();
    stop = null;
    scroller.remove();
    vi.unstubAllGlobals();
  });

  function attach(options: DragToReorderOptions) {
    const action = dragToReorder(row, options);
    stop = action.destroy;
    return action;
  }
  const mouse = (target: EventTarget, type: string, y: number, extra: PointerOptions = {}) => firePointer(target, type, 'mouse', { x: 0, y, ...extra });
  const touch = (target: EventTarget, type: string, y: number, extra: PointerOptions = {}) => firePointer(target, type, 'touch', { x: 0, y, ...extra });
  /** A finger presses `target` and moves 9px, one past the touch slop, so the drag begins. */
  const grab = (target: EventTarget, y: number) => {
    touch(target, 'pointerdown', y);
    touch(window, 'pointermove', y + 9);
  };

  describe('the cancel handed to onstart', () => {
    it('does nothing once the node has been destroyed', () => {
      const cb = callbacks();
      const action = attach(cb);
      grab(row, 200);
      const cancel = cb.onstart.mock.calls[0][1];
      action.destroy();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      cancel();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
    });

    it('ends a mouse drag too, and the release that follows is not a drop', () => {
      const cb = callbacks();
      attach(cb);
      mouse(row, 'pointerdown', 200);
      mouse(window, 'pointermove', 230);
      cb.onstart.mock.calls[0][1]();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      mouse(window, 'pointerup', 230);
      expect(cb.ondrop).not.toHaveBeenCalled();
    });

    it('is a different function for every drag, and each ends only its own', () => {
      const cb = callbacks();
      attach(cb);
      grab(row, 200);
      touch(window, 'pointerup', 209);
      grab(row, 210);
      const [, first] = cb.onstart.mock.calls[0];
      const [, second] = cb.onstart.mock.calls[1];
      expect(first).not.toBe(second);
      first();
      expect(cb.oncancel).not.toHaveBeenCalled();
      second();
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
    });

    it('does not end a drag that began after a cancelled one, when the old cancel is called once more', () => {
      const cb = callbacks();
      attach(cb);
      grab(row, 200);
      const old = cb.onstart.mock.calls[0][1];
      old();
      touch(row, 'pointerdown', 210);
      touch(window, 'pointermove', 220);
      old();
      touch(window, 'pointerup', 220);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });
  });

  describe('why a drag ended', () => {
    it('says the node is being destroyed when it goes mid-drag, and not for any other end', () => {
      const cb = callbacks();
      const action = attach(cb);
      grab(row, 200);
      touch(window, 'pointercancel', 209);
      grab(row, 200);
      cb.onstart.mock.calls[1][1]();
      grab(row, 200);
      action.destroy();
      expect(cb.oncancel.mock.calls).toEqual([[{ teardown: false }], [{ teardown: false }], [{ teardown: true }]]);
    });

    it('goes on with nothing after onstart cancelled the drag at once: no onover, no edge scroll', () => {
      const cb = callbacks();
      cb.onstart.mockImplementation((_press, cancel) => cancel());
      attach(cb);
      scroller.scrollTop = 100;
      mouse(row, 'pointerdown', 290);
      mouse(window, 'pointermove', 299);
      expect(cb.oncancel).toHaveBeenCalledTimes(1);
      expect(cb.onover).not.toHaveBeenCalled();
      expect(frames).toHaveLength(0);
      mouse(window, 'pointerup', 299);
      expect(cb.ondrop).not.toHaveBeenCalled();
    });
  });

  describe('the edge scroll and the pointer capture', () => {
    it('scroll only at the edge zone, at the full speed at its edge, and hand onstart nothing it must use', () => {
      const cb = { ...callbacks(), onstart: vi.fn() };
      attach(cb);
      scroller.scrollTop = 100;
      mouse(row, 'pointerdown', 200);
      mouse(window, 'pointermove', 220);
      expect(cb.onstart).toHaveBeenCalledTimes(1);
      frames.splice(0).forEach((frame) => frame(0));
      expect(scroller.scrollTop).toBe(100);
      mouse(window, 'pointermove', 300);
      frames.shift()!(0);
      expect(scroller.scrollTop).toBe(112);
      mouse(window, 'pointerup', 300);
      expect(cb.ondrop).toHaveBeenCalledTimes(1);
    });

    it('hold nothing for a mouse drag, a finger or a drag begun again', () => {
      const captured = new Set<number>();
      row.setPointerCapture = vi.fn((id: number) => { captured.add(id); });
      row.hasPointerCapture = vi.fn((id: number) => captured.has(id));
      row.releasePointerCapture = vi.fn((id: number) => { captured.delete(id); });
      attach(callbacks());
      for (let round = 0; round < 3; round += 1) {
        mouse(row, 'pointerdown', 200);
        mouse(window, 'pointermove', 230);
        mouse(window, 'pointerup', 230);
        grab(row, 200);
        touch(window, 'pointerup', 209);
      }
      expect(row.setPointerCapture).not.toHaveBeenCalled();
    });

    it('releases a finger’s implicit capture before onstart runs', () => {
      const captured = new Set<number>([1]);
      row.hasPointerCapture = vi.fn((id: number) => captured.has(id));
      row.releasePointerCapture = vi.fn((id: number) => { captured.delete(id); });
      const seen: boolean[] = [];
      const cb = callbacks();
      cb.onstart.mockImplementation(() => { seen.push(captured.has(1)); });
      attach(cb);
      touch(row, 'pointerdown', 200);
      touch(window, 'pointermove', 209);
      expect(seen).toEqual([false]);
    });

    it('does not touch a capture it did not ask for on a press it ignores', () => {
      const captured = new Set<number>([1]);
      row.hasPointerCapture = vi.fn((id: number) => captured.has(id));
      row.releasePointerCapture = vi.fn((id: number) => { captured.delete(id); });
      const cb = callbacks();
      const action = attach({ ...cb, enabled: false });
      touch(row, 'pointerdown', 200);
      expect(row.releasePointerCapture).not.toHaveBeenCalled();
      action.update({ ...cb, handle: '.nothing' });
      touch(row, 'pointerdown', 200);
      expect(row.releasePointerCapture).not.toHaveBeenCalled();
      expect(cb.onstart).not.toHaveBeenCalled();
    });
  });
});
