import { afterEach, describe, expect, it, vi } from 'vitest';
import { publishChildHeight } from './publishChildHeight';

describe('publishChildHeight', () => {
  const observers: { callback: () => void; disconnect: ReturnType<typeof vi.fn> }[] = [];

  afterEach(() => {
    vi.unstubAllGlobals();
    observers.length = 0;
  });

  function setup(height: () => number): HTMLElement {
    vi.stubGlobal('ResizeObserver', class {
      callback: () => void;
      disconnect = vi.fn();
      constructor(callback: () => void) { this.callback = callback; observers.push(this); }
      observe(): void {}
    });
    const node = document.createElement('div');
    const child = document.createElement('div');
    child.setAttribute('data-head', '');
    child.getBoundingClientRect = () => ({ height: height() }) as DOMRect;
    node.appendChild(child);
    return node;
  }

  it('sets the child\'s height on the node at once and again whenever it changes', () => {
    let height = 33.4;
    const node = setup(() => height);
    publishChildHeight(node, { selector: '[data-head]', name: '--head-h' });
    expect(node.style.getPropertyValue('--head-h')).toBe('34px');

    height = 45;
    observers[0].callback();
    expect(node.style.getPropertyValue('--head-h')).toBe('45px');
  });

  it('watches that one child only, through one observer', () => {
    const observe = vi.fn();
    vi.stubGlobal('ResizeObserver', class {
      disconnect = vi.fn();
      observe = observe;
    });
    const node = document.createElement('div');
    const child = document.createElement('div');
    child.setAttribute('data-head', '');
    child.getBoundingClientRect = () => ({ height: 20 }) as DOMRect;
    node.appendChild(child);
    publishChildHeight(node, { selector: '[data-head]', name: '--head-h' });
    expect(observe).toHaveBeenCalledExactlyOnceWith(child);
  });

  it('still publishes the height once where there is no ResizeObserver', () => {
    const node = setup(() => 40);
    vi.stubGlobal('ResizeObserver', undefined);
    const action = publishChildHeight(node, { selector: '[data-head]', name: '--head-h' });
    expect(node.style.getPropertyValue('--head-h')).toBe('40px');
    expect(() => action.destroy()).not.toThrow();
    expect(node.style.getPropertyValue('--head-h')).toBe('');
  });

  it('leaves a property of another name alone when it goes away', () => {
    const node = setup(() => 40);
    node.style.setProperty('--other', '1px');
    const action = publishChildHeight(node, { selector: '[data-head]', name: '--head-h' });
    action.destroy();
    expect(node.style.getPropertyValue('--other')).toBe('1px');
  });

  it('removes the property and stops watching when the node goes away', () => {
    const node = setup(() => 40);
    const action = publishChildHeight(node, { selector: '[data-head]', name: '--head-h' });
    action.destroy();
    expect(node.style.getPropertyValue('--head-h')).toBe('');
    expect(observers[0].disconnect).toHaveBeenCalled();
  });

  it('does nothing when no child matches', () => {
    const node = setup(() => 40);
    const action = publishChildHeight(node, { selector: '[data-nothing]', name: '--head-h' });
    expect(node.style.getPropertyValue('--head-h')).toBe('');
    expect(() => action.destroy()).not.toThrow();
  });
});
