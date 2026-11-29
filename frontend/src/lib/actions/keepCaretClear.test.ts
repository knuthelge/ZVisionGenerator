import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { keepCaretClear } from './keepCaretClear';

const rect = (top: number, bottom: number): DOMRect => ({ top, bottom, height: bottom - top, left: 0, right: 100, width: 100, x: 0, y: top, toJSON: () => ({}) });

describe('keepCaretClear', () => {
  let pane: HTMLElement;
  let box: HTMLElement;
  let head: HTMLElement;
  let words: HTMLTextAreaElement;
  let scrollTop = 0;
  let action: { destroy: () => void } | null = null;

  /** Lay the pane out from y 0, the head stuck at its top (40px tall), and the words box at *wordsTop*. */
  function layOut({ headTop = 0, wordsTop }: { headTop?: number; wordsTop: number }): void {
    pane.getBoundingClientRect = () => rect(0, 500);
    head.getBoundingClientRect = () => rect(headTop, headTop + 40);
    words.getBoundingClientRect = () => rect(wordsTop, wordsTop + 60);
  }

  /** Press *key* in the words box, as the browser would deliver it. */
  function press(key: string, modifiers: KeyboardEventInit = {}): void {
    words.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, ...modifiers }));
  }

  beforeEach(() => {
    // jsdom has no layout: put a measured caret mark 20px below the top of the field for each line break before it.
    vi.spyOn(HTMLElement.prototype, 'offsetTop', 'get').mockImplementation(function (this: HTMLElement) {
      return 20 * ((this.parentElement?.textContent ?? '').split('\n').length - 1);
    });
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => { callback(0); return 1; });
    vi.stubGlobal('cancelAnimationFrame', () => undefined);
    scrollTop = 200;
    pane = document.createElement('div');
    pane.style.overflowY = 'auto';
    Object.defineProperty(pane, 'scrollTop', { get: () => scrollTop, set: (value: number) => { scrollTop = value; } });
    box = document.createElement('div');
    head = document.createElement('div');
    head.setAttribute('data-sticky-head', '');
    words = document.createElement('textarea');
    box.append(head, words);
    pane.appendChild(box);
    document.body.appendChild(pane);
    action = keepCaretClear(box);
  });

  afterEach(() => {
    action?.destroy();
    pane.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('scrolls the pane back by what the caret line is under the head, plus a margin, when the field is focused', () => {
    layOut({ wordsTop: 20 });
    words.focus();
    expect(scrollTop).toBe(200 - (40 + 6 - 20));
  });

  it('does the same after a caret move and after typing', () => {
    layOut({ wordsTop: 100 });
    words.focus();
    expect(scrollTop).toBe(200);

    layOut({ wordsTop: 10 });
    press('ArrowUp');
    expect(scrollTop).toBe(200 - 36);

    scrollTop = 200;
    words.dispatchEvent(new Event('input', { bubbles: true }));
    expect(scrollTop).toBe(200 - 36);
  });

  describe('a long field with the head stuck and the view scrolled down', () => {
    // Ten lines of 20px; the field starts above the head, so line 0 is under it and line 9 is clear of it.
    const LINES = Array.from({ length: 10 }, (_, index) => `line ${index}`).join('\n');
    const lineStart = (line: number): number => LINES.split('\n').slice(0, line).join('\n').length + (line > 0 ? 1 : 0);

    /** Focus the field with the view where it is, then select *from*..*to* and let the layout settle. */
    function selectLong(from: number, to: number, direction: 'forward' | 'backward'): void {
      words.value = LINES;
      layOut({ wordsTop: -80 });
      words.focus();
      words.setSelectionRange(lineStart(from), lineStart(to), direction);
      scrollTop = 200;
    }

    it('does not scroll for a downward selection that starts above the head', () => {
      selectLong(0, 9, 'forward');
      press('ArrowDown', { shiftKey: true });
      expect(scrollTop).toBe(200);
    });

    it('does not scroll for select-all', () => {
      selectLong(0, 9, 'forward');
      press('a', { ctrlKey: true });
      press('a', { metaKey: true });
      expect(scrollTop).toBe(200);
    });

    it('does not scroll for a selection made with the mouse', () => {
      selectLong(0, 9, 'forward');
      document.dispatchEvent(new Event('selectionchange'));
      words.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
      expect(scrollTop).toBe(200);
    });

    it('scrolls clear when Shift+ArrowUp takes the moving end of a selection under the head', () => {
      selectLong(0, 9, 'backward');
      press('ArrowUp', { shiftKey: true });
      // The moving end is at line 0, whose top is at -80, under the head's bottom at 40.
      expect(scrollTop).toBe(200 - (40 + 6 - -80));
    });

    it('scrolls clear when ArrowUp puts the caret under the head', () => {
      selectLong(1, 1, 'forward');
      press('ArrowUp');
      // Line 1's top is at -60.
      expect(scrollTop).toBe(200 - (40 + 6 - -60));
    });
  });

  it('leaves the pane alone when the caret line is already below the head', () => {
    layOut({ wordsTop: 80 });
    words.focus();
    expect(scrollTop).toBe(200);
  });

  it('leaves the pane alone while the head is not stuck, because it covers nothing', () => {
    layOut({ headTop: 30, wordsTop: 20 });
    words.focus();
    expect(scrollTop).toBe(200);
  });

  it('does not run when the pane scrolls, so the user\'s own scrolling is left alone', () => {
    layOut({ wordsTop: 100 });
    words.focus();
    layOut({ wordsTop: 5 });
    pane.dispatchEvent(new Event('scroll'));
    expect(scrollTop).toBe(200);
  });

  it('ignores a caret move in a field outside the box, and focus on the head itself', () => {
    const outside = document.createElement('textarea');
    document.body.appendChild(outside);
    layOut({ wordsTop: 5 });
    outside.focus();
    outside.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true }));
    expect(scrollTop).toBe(200);
    outside.remove();

    const control = document.createElement('button');
    head.appendChild(control);
    control.focus();
    expect(scrollTop).toBe(200);
  });

  it('keeps a focused control under the head clear too, from its top edge', () => {
    const button = document.createElement('button');
    box.appendChild(button);
    layOut({ wordsTop: 100 });
    button.getBoundingClientRect = () => rect(15, 35);
    button.focus();
    expect(scrollTop).toBe(200 - (40 + 6 - 15));
  });

  describe('what it listens to and when it works', () => {
    let frames: Map<number, FrameRequestCallback>;
    let nextFrame: number;
    const runFrames = (): void => {
      const due = Array.from(frames.values());
      frames.clear();
      for (const callback of due) callback(0);
    };

    beforeEach(() => {
      // Frames wait until the test runs them, as in a browser.
      frames = new Map();
      nextFrame = 1;
      vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => { frames.set(nextFrame, callback); return nextFrame++; });
      vi.stubGlobal('cancelAnimationFrame', (id: number) => { frames.delete(id); });
    });

    it('does its work one frame later, and once for a burst of events', () => {
      layOut({ wordsTop: 5 });
      words.focus();
      press('ArrowUp');
      words.dispatchEvent(new Event('input', { bubbles: true }));
      expect(scrollTop).toBe(200);
      expect(frames.size).toBe(1);

      runFrames();
      expect(scrollTop).toBe(200 - (40 + 6 - 5));
    });

    it('leaves no measuring copy of the field in the page after it has measured', () => {
      layOut({ wordsTop: 5 });
      const before = document.body.querySelectorAll('div[aria-hidden="true"]').length;
      words.focus();
      runFrames();
      expect(document.body.querySelectorAll('div[aria-hidden="true"]')).toHaveLength(before);
    });

    it('leaves no frame behind when it is destroyed with one waiting', () => {
      layOut({ wordsTop: 5 });
      words.focus();
      expect(frames.size).toBe(1);
      action?.destroy();
      action = null;
      expect(frames.size).toBe(0);
      runFrames();
      expect(scrollTop).toBe(200);
    });

    it('asks for no frame for a selection change, select-all or a key that does not move the caret', () => {
      words.focus();
      frames.clear();
      document.dispatchEvent(new Event('selectionchange'));
      press('a');
      press('a', { ctrlKey: true });
      press('Shift');
      expect(frames.size).toBe(0);
    });

    it('asks for a frame after each key that can move the caret, with or without Shift', () => {
      words.focus();
      for (const key of ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown', 'Enter', 'Backspace', 'Delete']) {
        for (const shiftKey of [false, true]) {
          frames.clear();
          press(key, { shiftKey });
          expect(frames.size, `${key} shift=${shiftKey}`).toBe(1);
        }
      }
    });

    it('listens to focus changes, input and caret keys only, never to scrolling or selection changes, and takes each listener away when destroyed', () => {
      action?.destroy();
      const targets = [box, document, pane, window];
      const added = targets.map((node) => vi.spyOn(node, 'addEventListener'));
      const removed = targets.map((node) => vi.spyOn(node, 'removeEventListener'));
      action = keepCaretClear(box);
      const heard = added.flatMap((spy) => spy.mock.calls.map((call) => call[0]));
      expect([...heard].sort()).toEqual(['focusin', 'input', 'keydown']);

      action.destroy();
      action = null;
      const dropped = removed.flatMap((spy) => spy.mock.calls.map((call) => call[0]));
      expect([...dropped].sort()).toEqual([...heard].sort());
    });
  });

  it('stops listening when it is destroyed', () => {
    action?.destroy();
    action = null;
    layOut({ wordsTop: 5 });
    words.focus();
    expect(scrollTop).toBe(200);
  });
});
