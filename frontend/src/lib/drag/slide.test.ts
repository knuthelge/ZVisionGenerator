import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { clearSlides, slideByKey, topsByKey } from './slide';

/** An element with a slide key, drawn at *top*. */
function keyed(key: string | undefined, top: number): HTMLElement {
  const el = document.createElement('div');
  if (key !== undefined) el.dataset.slideKey = key;
  el.getBoundingClientRect = () => ({ top, bottom: top + 40, left: 0, right: 100, width: 100, height: 40, x: 0, y: top, toJSON: () => ({}) });
  document.body.append(el);
  return el;
}

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  document.body.innerHTML = '';
  vi.useRealTimers();
});

describe('topsByKey', () => {
  it('reads where each element is drawn, by its slide key', () => {
    const tops = topsByKey([keyed('a', 0), keyed('slot', 50), keyed('b', 100)]);
    expect(Object.fromEntries(tops)).toEqual({ a: 0, slot: 50, b: 100 });
  });
});

describe('slideByKey', () => {
  it('slides each element from where its key was drawn to where it is now', () => {
    const a = keyed('a', 100);
    const b = keyed('b', 0);
    slideByKey([a, b], new Map([['a', 0], ['b', 100]]), true);
    expect(a.style.transition).toContain('transform');
    expect(b.style.transition).toContain('transform');
    clearSlides([a, b]);
  });

  it('leaves an element that did not move, and one whose key was not there before, where it is', () => {
    const same = keyed('same', 40);
    const opened = keyed('opened', 80);
    slideByKey([same, opened], new Map([['same', 40]]), true);
    expect(same.style.transition).toBe('');
    expect(opened.style.transition).toBe('');
    expect(opened.style.transform).toBe('');
  });

  it('takes the places at once without animating', () => {
    const a = keyed('a', 100);
    slideByKey([a], new Map([['a', 0]]), false);
    expect(a.style.transition).toBe('');
    expect(a.style.transform).toBe('');
  });
});
