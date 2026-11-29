// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { escapeLayerOpen } from '$lib/actions/escapeStack';
import { move, parseSong, serializeSong } from '$lib/state/songBlocks';
import { firePointer } from '../../test-utils/pointer';
import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import SongBlocks from './SongBlocks.svelte';
import { notMovedMessage, placedMessage } from './songEdit';
import { dragStep, type DragStart } from '$lib/drag/listDrag.svelte';

// Every way a section drag can end, and what each leaves behind; what a drag writes; and a drag that meets another gesture.

const probe = vi.hoisted(() => ({ coarse: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return { ...actual, layout: { mode: 'wide', compact: false, short: false, get coarse() { return probe.coarse; } } };
});

const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';
const FIVE = '[Intro]\ni\n\n[Verse]\nla\n\n[Chorus]\nhey\n\n[Bridge]\nb\n\n[Outro]\nbye';

let target: HTMLDivElement;
let app: Record<string, unknown> | null = null;
let props: { value: string; busy?: number | 'song' | null; oninput: (text: string) => void };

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
  document.documentElement.removeAttribute('data-drag-active');
  probe.coarse = false;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const settle = async (): Promise<void> => {
  await Promise.resolve();
  flushSync();
  await new Promise((resolve) => setTimeout(resolve, 0));
  flushSync();
};
const nap = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** Mount the box with its text held in reactive props, so what it writes through `oninput` comes back in as `value`. */
async function mountSong(options: { value: string; busy?: number | 'song' | null; oninput?: (text: string) => void }): Promise<void> {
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

const gripAt = (index: number) => document.getElementById(`ws-lyrics-grip-${index}`) as HTMLButtonElement;
const blockNames = () => Array.from(target.querySelectorAll('[data-testid="song-block"]')).map((node) => node.getAttribute('data-section'));
const undoButton = () => document.getElementById('ws-lyrics-undo') as HTMLButtonElement | null;
const undoOffered = () => undoButton() !== null && !undoButton()!.disabled;
const boxEl = () => target.querySelector('[data-testid="song-blocks"]') as HTMLElement;
const landing = () => boxEl().getAttribute('data-landing');
const said = async (): Promise<string> => {
  await nap(60);
  return (target.querySelector('[data-testid="song-announcer"]') as HTMLElement).textContent ?? '';
};
const escape = () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));

function touch(node: EventTarget, type: string, y: number, extra: { pointerId?: number } = {}): void {
  firePointer(node, type, 'touch', { x: 5, y, ...extra });
  flushSync();
}
function mouse(node: EventTarget, type: string, y: number, extra: { buttons?: number } = {}): void {
  firePointer(node, type, 'mouse', { x: 5, y, ...extra });
  flushSync();
}

/**
 * Lay the sections out the way a column does: every section 40px tall, 100px apart in the order the list draws them, the hole of a
 * hidden section closed and the slot in its place. Positions follow the DOM, so a slide after a drop has something to slide from.
 */
function liveLayout(): void {
  document.elementFromPoint = () => null;
  const items = '[data-testid="song-block"], [data-testid="drag-slot"]';
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    let top = 0;
    if (this.matches(items) && this.parentElement !== null) {
      const shown = Array.from(this.parentElement.children).filter((child) => child.matches(items) && !child.hasAttribute('data-dragging'));
      top = shown.indexOf(this) * 100;
    }
    const height = this.matches(items) ? 40 : 0;
    return { top, bottom: top + height, left: 0, right: 200, width: 200, height, x: 0, y: top, toJSON: () => ({}) };
  });
}

/**
 * A pointer height that puts the slot at index *to* for a section pressed at the 20px of its place, found by walking the pointer from
 * the press the way a hand does (list of *count* sections, 40px tall and 100px apart).
 */
function yFor(from: number, to: number, count: number): number {
  const start: DragStart = { from, heights: Array.from({ length: count }, () => 40), gap: 60, firstTop: 0, originTop: from * 100, press: from * 100 + 20, originLeft: 0, pressX: 5 };
  const direction = to < from ? -1 : 1;
  let landing = from;
  for (let y = start.press; Math.abs(y - start.press) < 5000; y += direction) {
    landing = dragStep(start, { x: 5, y, scroll: 0, paneBottom: 1e6, visibleTop: -1e6 }, landing).landing;
    if (landing === to) return y + direction * 3;
  }
  throw new Error(`no height lands ${from} on ${to}`);
}

/** Everything a drag puts in the page or on the sections, found by what the page can be asked. */
function expectNothingLeftOfADrag(): void {
  expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
  expect(document.querySelectorAll('[data-testid="drag-shield"]')).toHaveLength(0);
  expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
  expect(boxEl().hasAttribute('data-landing')).toBe(false);
  expect(target.querySelectorAll('[data-testid="drag-slot"]')).toHaveLength(0);
  expect(target.querySelectorAll('[data-dragging]')).toHaveLength(0);
  expect(target.querySelectorAll('[data-quiet]')).toHaveLength(0);
  for (const block of target.querySelectorAll<HTMLElement>('[data-testid="song-block"]')) {
    expect(block.style.transform).toBe('');
    expect(block.style.transition).toBe('');
  }
  expect(escapeLayerOpen()).toBe(false);
}

describe('SongBlocks: what every end of a drag leaves behind', () => {
  /** The window listeners of the pointer and the scroll, as the DOM counts them (same type, function and capture). */
  let held: Set<string>;
  const ids = new Map<unknown, number>();
  const key = (type: string, fn: unknown, options: unknown) => {
    if (!ids.has(fn)) ids.set(fn, ids.size);
    const capture = typeof options === 'boolean' ? options : Boolean((options as AddEventListenerOptions | undefined)?.capture);
    return `${type}#${ids.get(fn)}#${capture}`;
  };
  const watched = (type: string) => type.startsWith('pointer') || type === 'scroll';

  beforeEach(() => {
    held = new Set();
    const add = window.addEventListener.bind(window);
    const remove = window.removeEventListener.bind(window);
    vi.spyOn(window, 'addEventListener').mockImplementation((type: string, fn: EventListenerOrEventListenerObject, options?: boolean | AddEventListenerOptions) => {
      if (watched(type)) held.add(key(type, fn, options));
      add(type, fn, options);
    });
    vi.spyOn(window, 'removeEventListener').mockImplementation((type: string, fn: EventListenerOrEventListenerObject, options?: boolean | EventListenerOptions) => {
      if (watched(type)) held.delete(key(type, fn, options));
      remove(type, fn, options);
    });
  });

  const endings: [string, number, (from: number) => Promise<void>][] = [
    ['a drop on another place', 1, async (from) => { touch(gripAt(from), 'pointerup', yFor(from, 2, 3)); }],
    ['a release on its own slot', 0, async (from) => {
      touch(gripAt(from), 'pointermove', from * 100 + 25);
      touch(gripAt(from), 'pointerup', from * 100 + 25);
    }],
    ['Escape', 0, async () => { escape(); }],
    ['a pointer cancel', 0, async (from) => { touch(gripAt(from), 'pointercancel', yFor(from, 2, 3)); }],
    ['the helper starting', 0, async () => { props.busy = 'song'; await settle(); }],
    ['a section run starting', 0, async () => { props.busy = 0; await settle(); }],
    ['the text changing to another song of the same size', 0, async () => { props.value = '[A]\n1\n\n[B]\n2\n\n[C]\n3'; await settle(); }],
    ['the text changing to a song that still has the section in the hand', 0, async () => { props.value = '[A]\na\n\n[B]\nb\n\n[C]\nc\n\n[D]\nd'; await settle(); }],
    ['the text changing to nothing', 0, async () => { props.value = ''; await settle(); }],
  ];

  it.each(endings)('leaves nothing of a finger drag after %s, writes as often as it should, and holds no listener', async (_name, writes, end) => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    const before = new Set(held);
    // The last section: the one the text changes under hardest.
    const from = 2;
    touch(gripAt(from), 'pointerdown', from * 100 + 20);
    touch(gripAt(from), 'pointermove', yFor(from, 0, 3));
    expect(landing()).toBe('0');
    // The sections slid out of the slot's way: the slide is on them for a moment, and gone after the drag.
    expect(Array.from(target.querySelectorAll<HTMLElement>('[data-testid="song-block"]')).some((block) => block.style.transition !== '')).toBe(true);
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(1);
    expect(document.querySelectorAll('[data-testid="drag-shield"]')).toHaveLength(1);
    expect(held.size).toBeGreaterThan(before.size);
    // The ending that is a drop goes back to the first place.
    if (_name === 'a drop on another place') touch(gripAt(from), 'pointermove', yFor(from, 0, 3));

    await end(from);
    await settle();
    await nap(300);
    flushSync();

    expect(oninput).toHaveBeenCalledTimes(writes);
    expectNothingLeftOfADrag();
    expect([...held].sort()).toEqual([...before].sort());
    // The press that follows the ending is heard by no one.
    const calls = oninput.mock.calls.length;
    touch(gripAt(from) ?? target, 'pointerup', 0);
    touch(window, 'pointermove', 50);
    await settle();
    expect(oninput.mock.calls.length).toBe(calls);
  });

  const mouseEndings: [string, number, () => void][] = [
    ['a drop on another place', 1, () => mouse(window, 'pointerup', yFor(0, 2, 3))],
    ['a release on its own slot', 0, () => { mouse(window, 'pointermove', 22); mouse(window, 'pointerup', 22); }],
    ['Escape', 0, () => escape()],
    ['a pointer cancel', 0, () => mouse(window, 'pointercancel', 100)],
  ];

  it.each(mouseEndings)('leaves nothing of a mouse drag after %s', async (_name, writes, end) => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    const before = new Set(held);
    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointermove', 24);
    mouse(window, 'pointermove', yFor(0, 2, 3));
    expect(landing()).toBe('2');
    end();
    await settle();
    await nap(300);
    flushSync();
    expect(oninput).toHaveBeenCalledTimes(writes);
    expectNothingLeftOfADrag();
    expect([...held].sort()).toEqual([...before].sort());
  });

  it('leaves nothing of a mouse drag whose release was missed (a move with no button held)', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    const before = new Set(held);
    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointermove', 150);
    mouse(window, 'pointermove', 160, { buttons: 0 });
    await settle();
    await nap(300);
    expect(oninput).not.toHaveBeenCalled();
    expectNothingLeftOfADrag();
    expect([...held].sort()).toEqual([...before].sort());
  });

  it('leaves nothing of a drag when the box goes away in the middle of it', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    const before = new Set(held);
    touch(gripAt(1), 'pointerdown', 120);
    touch(gripAt(1), 'pointermove', 5000);
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(1);
    await unmount(app!);
    app = null;
    await nap(300);
    expect(oninput).not.toHaveBeenCalled();
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
    expect(document.querySelectorAll('[data-testid="drag-shield"]')).toHaveLength(0);
    expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
    expect(escapeLayerOpen()).toBe(false);
    expect([...held].sort()).toEqual([...before].sort());
    // The release and a later Escape reach nothing.
    touch(window, 'pointerup', 5000);
    escape();
  });

  it('leaves nothing of a drag when the box goes away right after a drop', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 2, 3));
    touch(gripAt(0), 'pointerup', yFor(0, 2, 3));
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
    await unmount(app!);
    app = null;
    await nap(300);
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
    expect(escapeLayerOpen()).toBe(false);
  });

  it.each([['Escape'], ['a drop'], ['a pointer cancel']])('gives the next Escape to what is underneath after %s: an open menu closes', async (way) => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 1, 3));
    if (way === 'Escape') escape();
    else if (way === 'a drop') touch(gripAt(0), 'pointerup', yFor(0, 1, 3));
    else touch(gripAt(0), 'pointercancel', yFor(0, 1, 3));
    await settle();
    (document.getElementById('ws-lyrics-actions-1') as HTMLElement).click();
    await settle();
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    escape();
    await settle();
    expect(document.querySelector('[role="menu"]')).toBeNull();
  });

  it('ends at the Escape of the drag and not at the one of a menu that was closed by the lift', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    (document.getElementById('ws-lyrics-actions-2') as HTMLElement).click();
    await settle();
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', 20 + 9);
    await settle();
    expect(document.querySelector('[role="menu"]')).toBeNull();
    expect(landing()).toBe('0');
    escape();
    await settle();
    expect(landing()).toBeNull();
    expect(escapeLayerOpen()).toBe(false);
  });
});

describe('SongBlocks: a drag whose own section the new text no longer has', () => {
  it('draws the new text and leaves no slot behind', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(2), 'pointerdown', 220);
    touch(gripAt(2), 'pointermove', yFor(2, 0, 3));
    props.value = '[A]\na\n\n[B]\nb';
    await settle();
    await nap(300);
    expect(blockNames()).toEqual(['A', 'B']);
    expectNothingLeftOfADrag();
  });

  it.each([
    ['no sections at all', 'only words', []],
    ['more sections', '[A]\na\n\n[B]\nb\n\n[C]\nc\n\n[D]\nd', ['A', 'B', 'C', 'D']],
    ['the same number of sections', '[X]\nx\n\n[Y]\ny\n\n[Z]\nz', ['X', 'Y', 'Z']],
  ])('draws the new text, with nothing left of the drag, when the text becomes %s', async (_name, text, names) => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    touch(gripAt(1), 'pointerdown', 120);
    touch(gripAt(1), 'pointermove', yFor(1, 0, 3));
    props.value = text;
    await settle();
    await nap(300);
    expect(blockNames()).toEqual(names);
    expect(oninput).not.toHaveBeenCalled();
    expectNothingLeftOfADrag();
    // The release that follows writes nothing either.
    touch(window, 'pointerup', 10);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('draws the new text when the helper locks the box in the same update', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(2), 'pointerdown', 220);
    touch(gripAt(2), 'pointermove', yFor(2, 0, 3));
    props.value = '[A]\na';
    props.busy = 'song';
    await settle();
    await nap(300);
    expect(blockNames()).toEqual(['A']);
    expectNothingLeftOfADrag();
  });

  it('leaves nothing behind when the box goes away mid-drag', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(2), 'pointerdown', 220);
    touch(gripAt(2), 'pointermove', yFor(2, 0, 3));
    await unmount(app!);
    app = null;
    await nap(300);
    expect(document.querySelectorAll('[data-testid="drag-ghost"], [data-testid="drag-shield"]')).toHaveLength(0);
    expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
    expect(escapeLayerOpen()).toBe(false);
  });
});

describe('SongBlocks: what a drag writes', () => {
  // Untitled lead words, uneven blank lines, an empty section, trailing blank lines, tags with spaces.
  const AWKWARD = [
    'Lead words\n\n[Verse]\nla\n\n\n[Chorus]\nhey\n[Bridge]\nb\n\n[Outro]\n\n\n',
    '[ Verse 1 ]\nla\n\n[Chorus]\n\n\n[Bridge]\nb',
    'lead\n[A]\na\n[B]\nb',
    '[A]\n[B]\n[C]',
    '[Verse]\nla\n',
    '[Intro]\n\n[Verse]\nla la\nlo\n\n[Outro]',
    FIVE,
  ];

  it.each(AWKWARD)('is the move of the parsed song, written once, and Undo gives the text back byte for byte: %j', async (song) => {
    const count = parseSong(song).blocks.length;
    const oninput = vi.fn();
    await mountSong({ value: song, oninput });
    for (let from = 0; from < count; from += 1) {
      for (let to = 0; to < count; to += 1) {
        if (to === from) continue;
        liveLayout();
        const expected = serializeSong(move(parseSong(song), from, to));
        oninput.mockClear();
        touch(gripAt(from), 'pointerdown', from * 100 + 20);
        touch(gripAt(from), 'pointermove', yFor(from, to, count));
        expect(`${from}->${to}: ${landing()}`).toBe(`${from}->${to}: ${to}`);
        touch(gripAt(from), 'pointerup', yFor(from, to, count));
        await settle();
        if (expected === song) {
          // Sections that read the same: moving one changes no text, so nothing is written.
          expect(oninput).not.toHaveBeenCalled();
        } else {
          expect(oninput).toHaveBeenCalledTimes(1);
          expect(oninput).toHaveBeenCalledWith(expected);
          expect(props.value).toBe(expected);
          expect(undoOffered()).toBe(true);
          (undoButton() as HTMLButtonElement).click();
          await settle();
          expect(props.value).toBe(song);
          expect(undoOffered()).toBe(false);
        }
      }
    }
  });
});

describe('SongBlocks: a drag that meets another gesture', () => {
  it('lets a second drag start straight after a drop, with one copy in the page and nothing left at the end', async () => {
    await mountSong({ value: FIVE });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 4, 5));
    touch(gripAt(0), 'pointerup', yFor(0, 4, 5));
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
    expect(blockNames()).toEqual(['Verse', 'Chorus', 'Bridge', 'Outro', 'Intro']);

    touch(gripAt(1), 'pointerdown', 120);
    touch(gripAt(1), 'pointermove', 120 + 9);
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(1);
    expect(document.querySelectorAll('[data-testid="drag-shield"]')).toHaveLength(1);
    expect(landing()).toBe('1');
    touch(gripAt(1), 'pointermove', yFor(1, 3, 5));
    touch(gripAt(1), 'pointerup', yFor(1, 3, 5));
    await settle();
    expect(blockNames()).toEqual(['Verse', 'Bridge', 'Outro', 'Chorus', 'Intro']);
    await nap(300);
    expectNothingLeftOfADrag();
  });

  it('writes two moves in quick succession on different sections, and Undo takes back the last one only', async () => {
    const oninput = vi.fn();
    await mountSong({ value: FIVE, oninput });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 1, 5));
    touch(gripAt(0), 'pointerup', yFor(0, 1, 5));
    const first = props.value;
    touch(gripAt(3), 'pointerdown', 320);
    touch(gripAt(3), 'pointermove', yFor(3, 0, 5));
    touch(gripAt(3), 'pointerup', yFor(3, 0, 5));
    await settle();
    expect(oninput).toHaveBeenCalledTimes(2);
    expect(blockNames()).toEqual(['Bridge', 'Verse', 'Intro', 'Chorus', 'Outro']);
    (undoButton() as HTMLButtonElement).click();
    await settle();
    expect(props.value).toBe(first);
    expect(undoOffered()).toBe(false);
  });

  it('opens the + menu of a gap right after a drop, and a section added there is written once', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 2, 3));
    touch(gripAt(0), 'pointerup', yFor(0, 2, 3));
    expect(document.querySelectorAll('[data-testid="drag-ghost"]')).toHaveLength(0);
    oninput.mockClear();
    (document.getElementById('ws-lyrics-insert-1') as HTMLElement).click();
    await settle();
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    (document.querySelector('[data-action="song-section-bridge"]') as HTMLElement).click();
    await settle();
    expect(oninput).toHaveBeenCalledTimes(1);
    expect(blockNames()).toEqual(['Chorus', 'Bridge', 'Outro', 'Verse']);
    await nap(300);
    expectNothingLeftOfADrag();
  });

  it('writes nothing for a drop that comes back to where it started after moving away', async () => {
    const oninput = vi.fn();
    await mountSong({ value: FIVE, oninput });
    liveLayout();
    touch(gripAt(2), 'pointerdown', 220);
    touch(gripAt(2), 'pointermove', yFor(2, 4, 5));
    expect(landing()).toBe('4');
    touch(gripAt(2), 'pointermove', yFor(2, 0, 5));
    expect(landing()).toBe('0');
    touch(gripAt(2), 'pointermove', 220);
    // Back over its own place, where the hysteresis may still hold the slot a place away: walk on to the middle of its own slot.
    touch(gripAt(2), 'pointermove', 195);
    expect(landing()).toBe('2');
    touch(gripAt(2), 'pointerup', 195);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(undoOffered()).toBe(false);
    expect(await said()).toBe(notMovedMessage('Chorus'));
    expect(document.activeElement).toBe(gripAt(2));
    expect(target.querySelector('[data-landed]')).toBeNull();
    await nap(300);
    expectNothingLeftOfADrag();
  });

  it('keeps the edit that was pending when a later drag is let go on its own slot', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    gripAt(0).focus();
    gripAt(0).dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
    await settle();
    expect(undoButton()?.getAttribute('data-kind')).toBe('move');
    const written = props.value;
    touch(gripAt(2), 'pointerdown', 220);
    touch(gripAt(2), 'pointermove', 220 + 9);
    touch(gripAt(2), 'pointerup', 220);
    await settle();
    expect(undoOffered()).toBe(true);
    (undoButton() as HTMLButtonElement).click();
    await settle();
    expect(props.value).toBe(THREE);
    expect(written).not.toBe(THREE);
  });

  it('copes with a second finger on another grip while the first drags: nothing is left behind, the page is not covered', async () => {
    await mountSong({ value: FIVE });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20, { pointerId: 1 });
    touch(gripAt(0), 'pointermove', yFor(0, 2, 5), { pointerId: 1 });
    touch(gripAt(3), 'pointerdown', 320, { pointerId: 2 });
    touch(gripAt(3), 'pointerup', 320, { pointerId: 2 });
    touch(gripAt(0), 'pointerup', yFor(0, 2, 5), { pointerId: 1 });
    await settle();
    await nap(300);
    expectNothingLeftOfADrag();
  });
});

describe('SongBlocks: around a drag', () => {
  it('has a + on every boundary, quiet during the drag and as it was after each way it ends, and takes no press meanwhile', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    const gaps = () => Array.from(document.querySelectorAll<HTMLButtonElement>('[data-testid="song-gap"]'));
    for (const way of ['drop', 'escape', 'cancel']) {
      touch(gripAt(0), 'pointerdown', 20);
      touch(gripAt(0), 'pointermove', yFor(0, 1, 3));
      expect(gaps()).toHaveLength(3);
      expect(gaps().every((gap) => gap.getAttribute('data-quiet') === 'true')).toBe(true);
      gaps()[1].click();
      await settle();
      expect(document.querySelector('[role="menu"]')).toBeNull();
      if (way === 'drop') touch(gripAt(0), 'pointerup', yFor(0, 1, 3));
      else if (way === 'escape') escape();
      else touch(gripAt(0), 'pointercancel', 100);
      await settle();
      expect(gaps()).toHaveLength(3);
      expect(gaps().some((gap) => gap.hasAttribute('data-quiet'))).toBe(false);
      await nap(250);
      if (way === 'drop') (undoButton() as HTMLButtonElement).click();
      await settle();
    }
  });

  it('keeps the arrow keys on a grip working after a drag, a cancelled drag and a mouse drag', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    const press = (node: Element, init: KeyboardEventInit) => node.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }));
    // A finger drag that is dropped.
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 1, 3));
    touch(gripAt(0), 'pointerup', yFor(0, 1, 3));
    await settle();
    expect(blockNames()).toEqual(['Chorus', 'Verse', 'Outro']);
    // A drag that Escape ends.
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 2, 3));
    escape();
    await settle();
    // A mouse drag that is dropped.
    mouse(gripAt(2), 'pointerdown', 220);
    mouse(window, 'pointermove', 224);
    mouse(window, 'pointermove', yFor(2, 1, 3));
    mouse(window, 'pointerup', yFor(2, 1, 3));
    await settle();
    expect(blockNames()).toEqual(['Chorus', 'Outro', 'Verse']);
    await nap(300);

    gripAt(0).focus();
    press(gripAt(0), { key: 'ArrowDown' });
    await settle();
    expect(blockNames()).toEqual(['Outro', 'Chorus', 'Verse']);
    expect(document.activeElement).toBe(gripAt(1));
    press(gripAt(1), { key: 'ArrowUp' });
    await settle();
    expect(blockNames()).toEqual(['Chorus', 'Outro', 'Verse']);
    expect(undoButton()?.getAttribute('data-kind')).toBe('move');
  });

  it('gives no drag to a grip while the helper writes, for a finger or a mouse, and again after', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput, busy: 'song' });
    liveLayout();
    expect(Array.from(target.querySelectorAll<HTMLButtonElement>('[id^="ws-lyrics-grip-"]')).every((grip) => grip.disabled)).toBe(true);
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', 250);
    expect(landing()).toBeNull();
    touch(gripAt(0), 'pointerup', 250);
    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointermove', 24);
    mouse(window, 'pointermove', 250);
    expect(landing()).toBeNull();
    mouse(window, 'pointerup', 250);
    await settle();
    expect(document.querySelector('[data-testid="drag-ghost"]')).toBeNull();
    expect(document.documentElement.hasAttribute('data-drag-active')).toBe(false);
    expect(oninput).not.toHaveBeenCalled();

    props.busy = null;
    await settle();
    expect(Array.from(target.querySelectorAll<HTMLButtonElement>('[id^="ws-lyrics-grip-"]')).some((grip) => grip.disabled)).toBe(false);
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', 20 + 9);
    expect(landing()).toBe('0');
    touch(gripAt(0), 'pointercancel', 20);
  });

  it('ends a drag in progress when the helper locks the box for one section only', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', 250);
    props.busy = 2;
    await settle();
    touch(gripAt(0), 'pointerup', 250);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(landing()).toBeNull();
    await nap(300);
    expect(document.querySelector('[data-testid="drag-ghost"]')).toBeNull();
  });

  it('wears the ring of a dropped section for a moment only', async () => {
    await mountSong({ value: THREE });
    liveLayout();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', yFor(0, 2, 3));
    touch(gripAt(0), 'pointerup', yFor(0, 2, 3));
    await settle();
    expect(target.querySelectorAll('[data-landed]')).toHaveLength(1);
    expect(target.querySelector('[data-landed]')?.getAttribute('data-section')).toBe('Verse');
    await nap(1000);
    flushSync();
    expect(target.querySelector('[data-landed]')).toBeNull();
  });

  it('focuses the grip of the section that moved, with one Undo and the words of the move for a screen reader', async () => {
    await mountSong({ value: FIVE });
    liveLayout();
    touch(gripAt(4), 'pointerdown', 420);
    touch(gripAt(4), 'pointermove', yFor(4, 1, 5));
    touch(gripAt(4), 'pointerup', yFor(4, 1, 5));
    await settle();
    expect(blockNames()).toEqual(['Intro', 'Outro', 'Verse', 'Chorus', 'Bridge']);
    expect(document.activeElement).toBe(gripAt(1));
    expect(undoButton()?.getAttribute('data-kind')).toBe('move');
    expect(await said()).toBe(placedMessage('Outro', 'moved', 1, 5));
  });
});
