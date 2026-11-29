import { afterEach, describe, expect, it } from 'vitest';
import { readFrame } from './dragDom';

/** An element whose rect has the given top and bottom. */
function boxed(top: number, bottom: number, parent: HTMLElement = document.body): HTMLElement {
  const el = document.createElement('div');
  el.getBoundingClientRect = () => ({ top, bottom, left: 0, right: 100, width: 100, height: bottom - top, x: 0, y: top, toJSON: () => ({}) });
  parent.append(el);
  return el;
}

afterEach(() => {
  document.body.innerHTML = '';
});

describe('readFrame', () => {
  it('reads how far the root has moved up since the start as the scroll', () => {
    const root = boxed(40, 400);
    expect(readFrame(root, null, { x: 5, y: 60 }, 40)).toMatchObject({ x: 5, y: 60, scroll: 0 });
    const moved = boxed(-60, 300);
    expect(readFrame(moved, null, { x: 5, y: 60 }, 40).scroll).toBe(100);
  });

  it('reads a root that moved down as a negative scroll', () => {
    expect(readFrame(boxed(90, 450), null, { x: 0, y: 0 }, 40).scroll).toBe(-50);
  });

  it('bounds what is visible by the pane, or by the window without one', () => {
    const pane = boxed(20, 320);
    const root = boxed(20, 600, pane);
    expect(readFrame(root, pane, { x: 0, y: 0 }, 20)).toMatchObject({ visibleTop: 20, paneBottom: 320 });
    expect(readFrame(root, null, { x: 0, y: 0 }, 20)).toMatchObject({ visibleTop: 0, paneBottom: window.innerHeight });
  });

  it('puts the top of what is visible below a head stuck at the pane’s top, and not below one that is not', () => {
    const pane = boxed(20, 320);
    const root = boxed(0, 600, pane);
    const head = boxed(20, 70, root);
    head.setAttribute('data-sticky-head', '');
    expect(readFrame(root, pane, { x: 0, y: 0 }, 0).visibleTop).toBe(70);

    head.getBoundingClientRect = () => ({ top: 120, bottom: 170, left: 0, right: 100, width: 100, height: 50, x: 0, y: 120, toJSON: () => ({}) });
    expect(readFrame(root, pane, { x: 0, y: 0 }, 0).visibleTop).toBe(20);
  });
});
