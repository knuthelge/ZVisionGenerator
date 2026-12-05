import { afterEach, describe, expect, it } from 'vitest';
import { trapTab } from './trapTab';

function mountLayer(html: string): { root: HTMLElement; destroy: () => void } {
  const root = document.createElement('div');
  root.tabIndex = -1;
  root.innerHTML = html;
  document.body.appendChild(root);
  const action = trapTab(root);
  return {
    root,
    destroy: () => {
      action.destroy();
      root.remove();
    },
  };
}

function press(target: HTMLElement, init: KeyboardEventInit = {}): KeyboardEvent {
  const event = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true, ...init });
  target.dispatchEvent(event);
  return event;
}

const byId = (id: string) => document.getElementById(id) as HTMLElement;

describe('trapTab', () => {
  let layer: ReturnType<typeof mountLayer> | null = null;
  afterEach(() => {
    layer?.destroy();
    layer = null;
  });

  it('wraps Tab from the last control to the first', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button><button id="c">C</button>');
    byId('c').focus();
    const event = press(byId('c'));
    expect(event.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(byId('a'));
  });

  it('wraps Shift+Tab from the first control to the last', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button><button id="c">C</button>');
    byId('a').focus();
    const event = press(byId('a'), { shiftKey: true });
    expect(event.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(byId('c'));
  });

  it('leaves Tab between controls in the middle to the browser', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button><button id="c">C</button>');
    byId('b').focus();
    expect(press(byId('b')).defaultPrevented).toBe(false);
    expect(press(byId('b'), { shiftKey: true }).defaultPrevented).toBe(false);
    expect(document.activeElement).toBe(byId('b'));
  });

  it('enters the layer from its own frame', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button>');
    layer.root.focus();
    press(layer.root);
    expect(document.activeElement).toBe(byId('a'));
    layer.root.focus();
    press(layer.root, { shiftKey: true });
    expect(document.activeElement).toBe(byId('b'));
  });

  it('skips disabled, inert and hidden controls', () => {
    layer = mountLayer(
      '<button id="a">A</button><button id="b">B</button><button id="off" disabled>off</button>' +
        '<div inert><button id="inert">inert</button></div><div hidden><button id="hid">hidden</button></div>',
    );
    byId('b').focus();
    press(byId('b'));
    expect(document.activeElement).toBe(byId('a'));
    press(byId('a'), { shiftKey: true });
    expect(document.activeElement).toBe(byId('b'));
  });

  it('keeps Tab in a layer with nothing to focus', () => {
    layer = mountLayer('<span>nothing here</span>');
    layer.root.focus();
    expect(press(layer.root).defaultPrevented).toBe(true);
  });

  it('ignores a key press that is already handled', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button>');
    byId('b').focus();
    const handled = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true });
    handled.preventDefault();
    byId('b').dispatchEvent(handled);
    expect(document.activeElement).toBe(byId('b'));
  });

  it('ignores other keys', () => {
    layer = mountLayer('<button id="a">A</button><button id="b">B</button>');
    byId('b').focus();
    press(byId('b'), { key: 'Enter' });
    expect(document.activeElement).toBe(byId('b'));
  });

  it('stops trapping once destroyed', () => {
    const root = document.createElement('div');
    root.innerHTML = '<button id="a">A</button><button id="b">B</button>';
    document.body.appendChild(root);
    trapTab(root).destroy();
    byId('b').focus();
    expect(press(byId('b')).defaultPrevented).toBe(false);
    root.remove();
  });
});
