import { afterEach, describe, expect, it, vi } from 'vitest';
import { autogrow } from './autogrow';

describe('autogrow', () => {
  const observers: { callback: () => void; disconnect: ReturnType<typeof vi.fn> }[] = [];

  afterEach(() => {
    vi.unstubAllGlobals();
    observers.length = 0;
  });

  const frame = (): void => { vi.stubGlobal('requestAnimationFrame', (cb: () => void) => { cb(); return 0; }); };

  function setup(): { node: HTMLTextAreaElement; setWidth: (w: number) => void; setScroll: (h: number) => void } {
    frame();
    vi.stubGlobal('ResizeObserver', class {
      callback: () => void;
      disconnect = vi.fn();
      constructor(callback: () => void) { this.callback = callback; observers.push(this); }
      observe(): void {}
    });
    const node = document.createElement('textarea');
    let width = 0;
    let scroll = 0;
    Object.defineProperty(node, 'clientWidth', { get: () => width });
    Object.defineProperty(node, 'scrollHeight', { get: () => scroll, configurable: true });
    return { node, setWidth: (w) => { width = w; }, setScroll: (h) => { scroll = h; } };
  }

  it('grows to its content on input', () => {
    const { node, setScroll } = setup();
    autogrow(node);
    setScroll(96);
    node.dispatchEvent(new Event('input'));
    expect(node.style.height).toBe('96px');
  });

  it('measures again when a box that was hidden while it was measured appears', async () => {
    const { node, setWidth, setScroll } = setup();
    autogrow(node);
    await Promise.resolve();
    expect(node.style.height).toBe('0px');

    setWidth(300);
    setScroll(138);
    observers[0].callback();
    expect(node.style.height).toBe('138px');
  });

  it('does not measure while it stays hidden, nor when only its height changed', () => {
    const { node, setWidth, setScroll } = setup();
    setWidth(300);
    autogrow(node);
    node.style.height = '40px';
    setScroll(80);
    observers[0].callback();
    expect(node.style.height).toBe('40px');

    setWidth(0);
    observers[0].callback();
    expect(node.style.height).toBe('40px');
  });

  it('keeps every scrolling ancestor where it was while it measures', () => {
    const { node } = setup();
    const pane = document.createElement('div');
    const wrap = document.createElement('div');
    wrap.append(node);
    pane.append(wrap);
    let top = 240;
    // A real browser clamps the scroll of the ancestors to the page the collapsed box leaves behind; stub that geometry.
    Object.defineProperty(pane, 'scrollTop', { get: () => top, set: (v: number) => { top = v; }, configurable: true });
    Object.defineProperty(node, 'scrollHeight', { get: () => { if (node.style.height === 'auto') top = Math.min(top, 100); return 400; }, configurable: true });
    autogrow(node);
    node.dispatchEvent(new Event('input'));
    expect(node.style.height).toBe('400px');
    expect(top).toBe(240);
  });

  it('stops watching when the element goes away', () => {
    const { node } = setup();
    autogrow(node).destroy();
    expect(observers[0].disconnect).toHaveBeenCalled();
  });
});
