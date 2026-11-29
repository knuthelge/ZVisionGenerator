import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { liftItem } from './lift';

const ghosts = () => document.querySelectorAll<HTMLElement>('[data-testid="drag-ghost"]');
const shields = () => document.querySelectorAll<HTMLElement>('[data-testid="drag-shield"]');
const marked = () => document.documentElement.hasAttribute('data-drag-active');

/** An item with everything the copy has to treat: ids, test ids, an alert, data and aria attributes, a part to leave out and some fields. */
function makeOrigin(): HTMLElement {
  const origin = document.createElement('section');
  origin.className = 'card special';
  origin.id = 'the-card';
  origin.setAttribute('data-testid', 'card');
  origin.setAttribute('data-held', 'true');
  origin.setAttribute('data-landed', 'true');
  origin.setAttribute('aria-busy', 'true');
  origin.setAttribute('aria-label', 'Card');
  origin.setAttribute('style', 'background: red; box-shadow: 0 0 1px red; animation: pulse 1s; transform: translateY(8px); transition: all 1s; margin: 9px');
  origin.innerHTML = `
    <div data-drag-omit data-testid="band"><textarea>skipped</textarea></div>
    <label id="name-label" data-testid="label" data-keep="yes" aria-live="polite">Name</label>
    <p role="alert" id="problem">A problem</p>
    <textarea id="first">typed since the clone</textarea>
    <textarea id="second">more</textarea>`;
  document.body.append(origin);
  // The fields were typed into after the page drew them.
  origin.querySelectorAll('textarea').forEach((field) => { field.value = `${field.value}!`; field.textContent = 'first text'; });
  origin.getBoundingClientRect = () => ({ left: 12, top: 34, width: 300, height: 90, right: 312, bottom: 124, x: 12, y: 34, toJSON: () => ({}) });
  return origin;
}

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = '';
});

afterEach(() => {
  document.body.innerHTML = '';
  document.documentElement.removeAttribute('data-drag-active');
  vi.useRealTimers();
});

describe('liftItem', () => {
  it('puts a copy where the item is, at its full size, and marks the page', () => {
    const origin = makeOrigin();
    liftItem(origin, null);
    const [ghost] = ghosts();
    expect(ghosts()).toHaveLength(1);
    expect(ghost.style.left).toBe('12px');
    expect(ghost.style.top).toBe('34px');
    expect(ghost.style.width).toBe('300px');
    expect(ghost.style.height).toBe('90px');
    expect(ghost.getAttribute('aria-hidden')).toBe('true');
    expect(ghost.hasAttribute('inert')).toBe(true);
    expect(shields()).toHaveLength(1);
    expect(marked()).toBe(true);
  });

  it('draws a tall item at its full height, with nothing cut', () => {
    const origin = makeOrigin();
    origin.getBoundingClientRect = () => ({ left: 12, top: 34, width: 300, height: 640, right: 312, bottom: 674, x: 12, y: 34, toJSON: () => ({}) });
    liftItem(origin, null);
    expect(ghosts()[0].style.height).toBe('640px');
  });

  it('wraps a clone that keeps its own classes', () => {
    liftItem(makeOrigin(), null);
    const clone = ghosts()[0].firstElementChild as HTMLElement;
    expect(ghosts()[0].children).toHaveLength(1);
    expect(clone.tagName).toBe('SECTION');
    expect(clone.classList.contains('card')).toBe(true);
    expect(clone.classList.contains('special')).toBe(true);
  });

  it('leaves out what is marked to be left out', () => {
    liftItem(makeOrigin(), null);
    expect(ghosts()[0].querySelector('[data-drag-omit]')).toBeNull();
    expect(ghosts()[0].textContent).not.toContain('skipped');
    expect(ghosts()[0].textContent).toContain('Name');
  });

  it('strips ids and test ids from every element and the alert role from the ones that have it', () => {
    liftItem(makeOrigin(), null);
    const all = [ghosts()[0].firstElementChild as HTMLElement, ...ghosts()[0].firstElementChild!.querySelectorAll('*')];
    expect(all.length).toBeGreaterThan(3);
    for (const el of all) {
      expect(el.hasAttribute('id')).toBe(false);
      expect(el.hasAttribute('data-testid')).toBe(false);
      expect(el.getAttribute('role')).not.toBe('alert');
    }
    expect(ghosts()[0].querySelector('p')?.textContent).toBe('A problem');
  });

  it('strips every data and aria attribute from the root of the clone, and only from the root', () => {
    liftItem(makeOrigin(), null);
    const clone = ghosts()[0].firstElementChild as HTMLElement;
    expect(clone.getAttributeNames().filter((name) => name.startsWith('data-') || name.startsWith('aria-'))).toEqual([]);
    const label = clone.querySelector('label') as HTMLElement;
    expect(label.getAttribute('data-keep')).toBe('yes');
    expect(label.getAttribute('aria-live')).toBe('polite');
  });

  it('makes the root of the clone plain, so the wrapper alone draws the lifted surface', () => {
    liftItem(makeOrigin(), null);
    const { style } = ghosts()[0].firstElementChild as HTMLElement;
    expect(style.getPropertyValue('margin')).toBe('0px');
    expect(style.getPropertyValue('background')).toMatch(/none/);
    expect(style.getPropertyValue('box-shadow')).toBe('none');
    expect(style.getPropertyValue('animation')).toMatch(/none/);
    expect(style.getPropertyValue('transform')).toBe('none');
    expect(style.getPropertyValue('transition')).toMatch(/none/);
  });

  it('copies what is in the fields now, also past a field that is left out', () => {
    liftItem(makeOrigin(), null);
    const fields = [...ghosts()[0].querySelectorAll('textarea')];
    expect(fields.map((field) => field.value)).toEqual(['typed since the clone!', 'more!']);
  });

  it('does not touch the item', () => {
    const origin = makeOrigin();
    liftItem(origin, null);
    expect(origin.id).toBe('the-card');
    expect(origin.getAttribute('data-held')).toBe('true');
    expect(origin.querySelector('[data-drag-omit]')).not.toBeNull();
  });

  it('is a container for its parts only when asked', () => {
    liftItem(makeOrigin(), null);
    expect(ghosts()[0].style.getPropertyValue('container-name')).toBe('');
    expect(ghosts()[0].style.getPropertyValue('container-type')).toBe('');
    document.querySelectorAll('[data-testid^="drag-"]').forEach((node) => node.remove());
    liftItem(makeOrigin(), null, { container: 'prompt-sets' });
    expect(ghosts()[0].style.getPropertyValue('container-name')).toBe('prompt-sets');
    expect(ghosts()[0].style.getPropertyValue('container-type')).toBe('inline-size');
  });

  it('draws the copy exactly over its item, with no rise and no scaling', () => {
    liftItem(makeOrigin(), null);
    vi.advanceTimersByTime(1000);
    const [ghost] = ghosts();
    expect([ghost.style.left, ghost.style.top, ghost.style.width, ghost.style.height]).toEqual(['12px', '34px', '300px', '90px']);
    expect(ghost.style.transform).toBe('');
  });

  it('moves the copy with place(), sideways as well as up and down', () => {
    const lift = liftItem(makeOrigin(), null);
    lift.place(250, 210);
    expect(ghosts()[0].style.left).toBe('250px');
    expect(ghosts()[0].style.top).toBe('210px');
    lift.place(8, -20);
    expect(ghosts()[0].style.left).toBe('8px');
    expect(ghosts()[0].style.top).toBe('-20px');
    expect(ghosts()[0].style.height).toBe('90px');
  });

  it('passes the wheel through the shield to the pane', () => {
    const pane = document.createElement('div');
    document.body.append(pane);
    liftItem(makeOrigin(), pane);
    const wheel = new WheelEvent('wheel', { deltaY: 120, cancelable: true });
    shields()[0].dispatchEvent(wheel);
    expect(pane.scrollTop).toBe(120);
    expect(wheel.defaultPrevented).toBe(true);
  });

  it('leaves nothing behind after destroy()', () => {
    liftItem(makeOrigin(), null).destroy();
    expect(ghosts()).toHaveLength(0);
    expect(shields()).toHaveLength(0);
    expect(marked()).toBe(false);
  });

  it('goes at once on destroy(), with no glide', () => {
    const lift = liftItem(makeOrigin(), null);
    lift.place(40, 300);
    lift.destroy();
    expect(ghosts()).toHaveLength(0);
  });
});
