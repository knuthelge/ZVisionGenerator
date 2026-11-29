// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { firePointer } from '../../test-utils/pointer';
import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import SongBlocks from './SongBlocks.svelte';
import { undoLabel, type SongEditKind } from './songEdit';

const probe = vi.hoisted(() => ({ coarse: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return { ...actual, layout: { mode: 'wide', compact: false, short: false, get coarse() { return probe.coarse; } } };
});

let target: HTMLDivElement;
let app: Record<string, unknown> | null = null;
let props: { value: string; asText?: boolean; busy?: number | 'song' | null; oninput: (text: string) => void };

beforeEach(() => {
  // jsdom has no Web Animations API, which the menu's enter transition calls.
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
  probe.coarse = false;
  vi.useRealTimers();
  vi.restoreAllMocks();
});

const settle = async (): Promise<void> => {
  await Promise.resolve();
  flushSync();
  await new Promise((resolve) => setTimeout(resolve, 0));
  flushSync();
};

/** Mount the box with its text held in reactive props, so what it writes through `oninput` comes back in as `value`. */
async function mountSong(options: { value: string; asText?: boolean; busy?: number | 'song' | null; oninput?: (text: string) => void }): Promise<void> {
  const { oninput, ...rest } = options;
  props = reactiveProps({
    placeholder: 'Lyrics',
    asText: false,
    onastext: () => undefined,
    ...rest,
    oninput: (text: string) => { oninput?.(text); props.value = text; },
  });
  app = mount(SongBlocks, { target, props });
  await settle();
}

const focusedId = async (): Promise<string | undefined> => {
  await new Promise((resolve) => setTimeout(resolve, 5));
  return document.activeElement?.id;
};
const gripAt = (index: number) => document.getElementById(`ws-lyrics-grip-${index}`) as HTMLButtonElement;
const blockNames = () => Array.from(target.querySelectorAll('[data-testid="song-block"]')).map((node) => node.getAttribute('data-section'));
const undoButton = () => document.getElementById('ws-lyrics-undo') as HTMLButtonElement | null;
/** An edit is pending: the Undo button is on. */
const undoOffered = () => undoButton() !== null && !undoButton()!.disabled;
/** What the list draws while a block is in the hand: the sections' names in order, with 'slot' where the section would land. */
const drawn = () =>
  Array.from(target.querySelectorAll('[data-testid="song-block"]:not([data-dragging]), [data-testid="drag-slot"]'), (node) =>
    node.getAttribute('data-testid') === 'drag-slot' ? 'slot' : node.getAttribute('data-section'));
const landing = () => target.querySelector('[data-testid="song-blocks"]')?.getAttribute('data-landing') ?? null;
const strips = () => target.querySelectorAll('[data-testid="song-gap"]').length;

function pointer(node: EventTarget, type: string, pointerType: string, y: number): void {
  firePointer(node, type, pointerType, { x: 5, y });
  flushSync();
}

/** Lay the blocks out 100px apart and 40px tall (middles at 20, 120, 220, …), as the drag measures them when it starts. */
function layOut(): void {
  target.querySelectorAll('[data-testid="song-block"]').forEach((block, index) => {
    block.getBoundingClientRect = () => ({ top: index * 100, height: 40, bottom: index * 100 + 40, left: 0, right: 200, width: 200, x: 0, y: index * 100, toJSON: () => ({}) });
  });
  // jsdom has no hit testing; the drag asks the page what is under the pointer, and nothing here depends on the answer.
  document.elementFromPoint = () => null;
}

async function click(node: Element | null): Promise<void> {
  (node as HTMLElement).click();
  await settle();
}
const press = (node: Element, init: KeyboardEventInit): KeyboardEvent => {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
  node.dispatchEvent(event);
  return event;
};
const choose = async (button: string, action: string) => {
  await click(document.getElementById(button));
  await click(document.querySelector(`[data-action="${action}"]`));
};

// Untitled lead words, gaps of different sizes, trailing blank lines, tags with spaces, instrumental blocks anywhere.
const SONGS = [
  'Lead words\n\n[Verse]\nla\n\n\n[Chorus]\nhey\n[Bridge]\nb\n\n[Outro]\n\n\n',
  '[ Verse 1 ]\nla\n\n[Chorus]\n\n\n[Bridge]\nb',
  'lead\n[A]\na\n[B]\nb',
  '[A]\n[B]\n[C]',
  '[Verse]\nla\n',
  '[Intro]\n\n[Verse]\nla la\nlo\n\n[Outro]',
];

describe.each(SONGS)('SongBlocks: Undo restores the text byte for byte after %j', (song) => {
  const count = song.split('\n').filter((line) => /^\s*\[.*\]\s*$/.test(line)).length;
  /** After an edit, either nothing happened (Undo is off) or Undo brings the exact original back and forgets the edit. */
  const undoesExactly = async (): Promise<boolean> => {
    if (!undoOffered()) {
      expect(props.value).toBe(song);
      return false;
    }
    await click(undoButton());
    expect(props.value).toBe(song);
    expect(undoOffered()).toBe(false);
    return true;
  };

  it('after a move by the keys, to every side of every block', async () => {
    await mountSong({ value: song });
    let edits = 0;
    for (let index = 0; index < count; index += 1) {
      for (const direction of ['ArrowUp', 'ArrowDown']) {
        gripAt(index).focus();
        press(gripAt(index), { key: direction });
        await settle();
        if (await undoesExactly()) edits += 1;
      }
    }
    expect(edits).toBe(count < 2 ? 0 : 2 * (count - 1));
  });

  it('after a drag from every block to every landing index', async () => {
    await mountSong({ value: song });
    let edits = 0;
    for (let from = 0; from < count; from += 1) {
      for (let to = 0; to < count; to += 1) {
        if (to === from) continue;
        layOut();
        // Exactly `to` of the other blocks have their middle above this height.
        const others = Array.from({ length: count }, (_, index) => index * 100 + 20).filter((_, index) => index !== from);
        const y = to === 0 ? -30 : others[to - 1] + 5;
        pointer(gripAt(from), 'pointerdown', 'touch', from * 100 + 20);
        pointer(gripAt(from), 'pointermove', 'touch', y);
        pointer(gripAt(from), 'pointerup', 'touch', y);
        await settle();
        if (await undoesExactly()) edits += 1;
      }
    }
    expect(edits).toBe(count * (count - 1));
  });

  it('after a move, a copy or a removal from the ⋯ menu of every block', async () => {
    await mountSong({ value: song });
    for (let index = 0; index < count; index += 1) {
      for (const action of ['song-move-up', 'song-move-down', 'song-duplicate', 'song-remove']) {
        await click(document.getElementById(`ws-lyrics-actions-${index}`));
        const item = document.querySelector(`[data-action="${action}"]`) as HTMLElement;
        // A greyed item (up on the first block, down on the last) explains itself and leaves the menu open.
        if (item.getAttribute('aria-disabled') === 'true' || (item as HTMLButtonElement).disabled) {
          press(item, { key: 'Escape' });
          await settle();
          expect(props.value).toBe(song);
          continue;
        }
        await click(item);
        expect(await undoesExactly()).toBe(true);
      }
    }
  });

  it('after an added section from the Add row, its More menu, and every ⋯', async () => {
    await mountSong({ value: song });
    await click(target.querySelector('[data-action="song-add-chorus"]'));
    expect(await undoesExactly()).toBe(true);
    await choose('ws-lyrics-add-more', 'song-section-solo');
    expect(await undoesExactly()).toBe(true);
    for (let index = 0; index < count; index += 1) {
      await click(document.getElementById(`ws-lyrics-actions-${index}`));
      await click(document.querySelector('[data-action="song-add-below"]'));
      await click(document.querySelector('[data-action="song-section-solo"]'));
      expect(await undoesExactly()).toBe(true);
    }
    await click(document.getElementById('ws-lyrics-actions-0'));
    await click(document.querySelector('[data-action="song-add-above"]'));
    await click(document.querySelector('[data-action="song-above-intro"]'));
    expect(await undoesExactly()).toBe(true);
  });

  it('after a rename from the name menu or Other name…', async () => {
    await mountSong({ value: song });
    for (let index = 0; index < count; index += 1) {
      await choose(`ws-lyrics-type-${index}`, 'song-section-solo');
      expect(await undoesExactly()).toBe(true);

      await choose(`ws-lyrics-type-${index}`, 'song-section-custom');
      const input = document.getElementById(`ws-lyrics-name-${index}`) as HTMLInputElement;
      input.value = 'Coda';
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      await settle();
      expect(await undoesExactly()).toBe(true);
    }
  });
});

describe('SongBlocks: the landing place at the edges of the box', () => {
  const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

  it('lands above the first block and below the last, wherever the pointer is', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(1), 'pointerdown', 'touch', 120);
    pointer(gripAt(1), 'pointermove', 'touch', 120 + 9);
    expect(drawn()).toEqual(['Verse', 'slot', 'Outro']);
    pointer(gripAt(1), 'pointermove', 'touch', -500);
    expect(landing()).toBe('0');
    expect(drawn()).toEqual(['slot', 'Verse', 'Outro']);
    pointer(gripAt(1), 'pointermove', 'touch', 5000);
    expect(landing()).toBe('2');
    expect(drawn()).toEqual(['Verse', 'Outro', 'slot']);
    pointer(gripAt(1), 'pointerup', 'touch', 5000);
    await settle();
    expect(blockNames()).toEqual(['Verse', 'Outro', 'Chorus']);
  });

  it('puts the first block last and the last block first', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 5000);
    pointer(gripAt(0), 'pointerup', 'touch', 5000);
    await settle();
    expect(blockNames()).toEqual(['Chorus', 'Outro', 'Verse']);
    await click(undoButton());

    layOut();
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', -5000);
    pointer(gripAt(2), 'pointerup', 'touch', -5000);
    await settle();
    expect(blockNames()).toEqual(['Outro', 'Verse', 'Chorus']);
  });

  it('keeps a place for the slot when the foot of the block in the hand is exactly on the middle of the next block, and passes it a pixel below', async () => {
    await mountSong({ value: THREE });
    layOut();
    // Pressed at the block's 20, the foot probe (10px inside its foot) is the pointer plus 10; the next block's middle is 120.
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 110);
    expect(landing()).toBe('0');
    pointer(gripAt(0), 'pointermove', 'touch', 111);
    expect(landing()).toBe('1');
    // And it stays there while the pointer goes back over the boundary by a pixel.
    pointer(gripAt(0), 'pointermove', 'touch', 110);
    expect(landing()).toBe('1');
    pointer(gripAt(0), 'pointercancel', 'touch', 110);
    await settle();
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-dragging]')).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
  });

  it('keeps the landing place when the pointer leaves the column or the window, and goes on from there', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 250);
    expect(landing()).toBe('2');
    document.elementFromPoint = () => document.body;
    firePointer(window, 'pointermove', 'touch', { x: 5000, y: 260 });
    expect(landing()).toBe('2');
    document.elementFromPoint = () => null;
    firePointer(window, 'pointermove', 'touch', { x: -300, y: 100 });
    expect(landing()).toBe('1');
    firePointer(window, 'pointermove', 'touch', { x: 5, y: 270 });
    expect(landing()).toBe('2');
    pointer(gripAt(0), 'pointercancel', 'touch', 270);
  });

  it('lands correctly right after an edit that Undo could take back', async () => {
    await mountSong({ value: THREE });
    gripAt(0).focus();
    press(gripAt(0), { key: 'ArrowDown' });
    await settle();
    expect(undoOffered()).toBe(true);
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    expect(drawn()).toEqual(['Verse', 'slot', 'Outro']);
    pointer(gripAt(0), 'pointermove', 'touch', 270);
    expect(drawn()).toEqual(['Verse', 'Outro', 'slot']);
    pointer(gripAt(0), 'pointercancel', 'touch', 380);
  });
});

describe('SongBlocks: Undo takes back one edit only', () => {
  const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

  it('undoes only the later of two edits in a row, and then offers nothing', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    const afterFirst = props.value;
    await choose('ws-lyrics-actions-0', 'song-remove');
    await click(undoButton());
    expect(props.value).toBe(afterFirst);
    expect(undoOffered()).toBe(false);
  });

  it('is not undone twice by a second click', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    const button = undoButton()!;
    button.click();
    button.click();
    await settle();
    expect(props.value).toBe(THREE);
    expect(oninput).toHaveBeenCalledTimes(2);
  });
});

describe('SongBlocks: the Undo button for every kind of edit', () => {
  const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

  it('is of its kind, names the section, and gives the focus back to where the edit began', async () => {
    const cases: [() => Promise<void>, SongEditKind, string, string][] = [
      [async () => { gripAt(1).focus(); press(gripAt(1), { key: 'ArrowDown' }); await settle(); }, 'move', 'Chorus', 'ws-lyrics-grip-1'],
      [async () => choose('ws-lyrics-actions-2', 'song-duplicate'), 'duplicate', 'Outro', 'ws-lyrics-actions-2'],
      [async () => click(target.querySelector('[data-action="song-add-bridge"]')), 'add', 'Bridge', 'ws-lyrics-add-more'],
      [async () => choose('ws-lyrics-actions-0', 'song-remove'), 'remove', 'Verse', 'ws-lyrics-actions-0'],
      [async () => choose('ws-lyrics-type-2', 'song-section-bridge'), 'rename', 'Outro', 'ws-lyrics-type-2'],
    ];
    await mountSong({ value: THREE });
    for (const [edit, kind, name, focus] of cases) {
      await edit();
      expect(undoButton()?.getAttribute('data-kind')).toBe(kind);
      expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind, name }));
      await click(undoButton());
      expect(props.value).toBe(THREE);
      expect(await focusedId()).toBe(focus);
    }
  });
});

describe('SongBlocks: a drag or a run that meets a change from outside', () => {
  const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

  it('writes nothing when the helper starts while a block is being dragged, and ends the drag', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 250);
    expect(landing()).toBe('2');
    props.busy = 'song';
    await settle();
    // The drag is over at once: the slot and the copy are gone, and the release that follows is heard by no one.
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
    expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
    pointer(gripAt(0), 'pointerup', 'touch', 250);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(props.value).toBe(THREE);
    expect(target.querySelector('[data-dragging]')).toBeNull();
    props.busy = null;
    await settle();
    expect(strips()).toBe(3);
    expect(target.querySelector('[aria-busy]')).toBeNull();
    expect(target.querySelector('[data-quiet]')).toBeNull();
  });

  it('writes nothing from a menu, a rename or the Undo that was open when the helper started', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    oninput.mockClear();
    const written = props.value;

    await click(document.getElementById('ws-lyrics-actions-1'));
    await click(document.getElementById('ws-lyrics-type-2'));
    props.busy = 'song';
    await settle();
    for (const action of ['song-remove', 'song-duplicate', 'song-move-up', 'song-section-solo']) {
      const item = document.querySelector(`[data-action="${action}"]`) as HTMLElement | null;
      item?.click();
      await settle();
    }
    undoButton()?.click();
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(props.value).toBe(written);
  });

  it('writes nothing from a rename input that was open when the helper started', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    await choose('ws-lyrics-type-1', 'song-section-custom');
    const input = document.getElementById('ws-lyrics-name-1') as HTMLInputElement;
    input.value = 'Coda';
    props.busy = 1;
    await settle();
    input.blur();
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(props.value).toBe(THREE);
    expect(document.getElementById('ws-lyrics-name-1')).toBeNull();
  });
});
