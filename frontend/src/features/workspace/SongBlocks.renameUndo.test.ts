// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import SongBlocks from './SongBlocks.svelte';

// Ctrl and ⌘ with Z while a section's name is being typed ("Other name…"): the field keeps its own undo, and the box's does not step in.

const probe = vi.hoisted(() => ({ coarse: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return { ...actual, layout: { mode: 'wide', compact: false, short: false, get coarse() { return probe.coarse; } } };
});

const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

let target: HTMLDivElement;
let app: Record<string, unknown> | null = null;
let props: { value: string; busy?: number | 'song' | null; oninput: (text: string) => void };

beforeEach(() => {
  Element.prototype.animate = vi.fn(() => ({ cancel: vi.fn(), finished: Promise.resolve(), onfinish: null })) as unknown as Element['animate'];
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(async () => {
  if (app) {
    await unmount(app);
    app = null;
  }
  target.remove();
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

const settle = async (): Promise<void> => {
  await Promise.resolve();
  flushSync();
  await new Promise((resolve) => setTimeout(resolve, 0));
  flushSync();
};

async function mountSong(oninput: (text: string) => void): Promise<void> {
  props = reactiveProps({
    value: THREE,
    placeholder: 'Lyrics',
    asText: false,
    onastext: () => undefined,
    oninput: (text: string) => { oninput(text); props.value = text; },
  });
  app = mount(SongBlocks, { target, props });
  await settle();
}

async function click(node: Element | null): Promise<void> {
  (node as HTMLElement).click();
  await settle();
}
const choose = async (button: string, action: string) => {
  await click(document.getElementById(button));
  await click(document.querySelector(`[data-action="${action}"]`));
};
const undoButton = () => document.getElementById('ws-lyrics-undo') as HTMLButtonElement;
const press = (node: Element, init: KeyboardEventInit): KeyboardEvent => {
  const event = new KeyboardEvent('keydown', { key: 'z', bubbles: true, cancelable: true, ...init });
  node.dispatchEvent(event);
  return event;
};

describe('SongBlocks: Ctrl and ⌘ with Z in the field of Other name…', () => {
  async function openField(): Promise<{ input: HTMLInputElement; written: string; oninput: ReturnType<typeof vi.fn> }> {
    const oninput = vi.fn();
    await mountSong(oninput);
    await choose('ws-lyrics-actions-2', 'song-duplicate');
    const written = props.value;
    oninput.mockClear();
    await choose('ws-lyrics-type-0', 'song-section-custom');
    const input = document.getElementById('ws-lyrics-name-0') as HTMLInputElement;
    expect(document.activeElement).toBe(input);
    return { input, written, oninput };
  }

  it.each([['Ctrl', { ctrlKey: true }], ['⌘', { metaKey: true }]])('is left to the field with %s: not prevented, the typed name is kept, nothing is written or renamed', async (_name, init) => {
    const { input, written, oninput } = await openField();
    input.value = 'Hook';
    const event = press(input, init);
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(event.defaultPrevented).toBe(false);
    expect(oninput).not.toHaveBeenCalled();
    expect(props.value).toBe(written);
    expect(document.getElementById('ws-lyrics-name-0')).toBe(input);
    expect(input.value).toBe('Hook');
    expect(document.activeElement).toBe(input);
    expect(undoButton().disabled).toBe(false);
  });

  it('still names the section with Enter after the key, and the rename then replaces the pending edit', async () => {
    const { input, oninput } = await openField();
    input.value = 'Hook';
    press(input, { ctrlKey: true });
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(oninput).toHaveBeenCalledTimes(1);
    expect(props.value).toContain('[Hook]');
    expect(undoButton().getAttribute('data-kind')).toBe('rename');
  });

  it('takes the key again as soon as the field is closed with Escape: the pending edit is taken back', async () => {
    const { input, written } = await openField();
    input.value = 'Hook';
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(document.getElementById('ws-lyrics-name-0')).toBeNull();
    expect(props.value).toBe(written);
    const button = document.getElementById('ws-lyrics-type-0') as HTMLElement;
    button.focus();
    const event = press(button, { ctrlKey: true });
    await settle();
    expect(event.defaultPrevented).toBe(true);
    expect(props.value).toBe(THREE);
  });

  it('is not special to any other field: the words of a section still give the key to the pending edit', async () => {
    const { input } = await openField();
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 20));
    const words = document.getElementById('ws-lyrics-block-1') as HTMLElement;
    words.focus();
    const event = press(words, { metaKey: true });
    await settle();
    expect(event.defaultPrevented).toBe(true);
    expect(props.value).toBe(THREE);
  });
});
