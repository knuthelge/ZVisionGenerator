// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { firePointer } from '../../test-utils/pointer';
import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import SongBlocks from './SongBlocks.svelte';
import { namedWordsMessage, notMovedMessage, placedMessage, removedMessage, renamedMessage, undidMessage, undoLabel } from './songEdit';

const probe = vi.hoisted(() => ({ coarse: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return { ...actual, layout: { mode: 'wide', compact: false, short: false, get coarse() { return probe.coarse; } } };
});

const SONG = '[Verse]\nla la\n\n[Chorus]\nhey';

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
async function mountSong(options: { value?: string; asText?: boolean; busy?: number | 'song' | null; onastext?: (on: boolean) => void; oninput?: (text: string) => void } = {}): Promise<void> {
  const { oninput, ...rest } = options;
  props = reactiveProps({
    value: SONG,
    placeholder: 'Lyrics',
    asText: false,
    onastext: () => undefined,
    ...rest,
    oninput: (text: string) => { oninput?.(text); props.value = text; },
  });
  app = mount(SongBlocks, { target, props });
  await settle();
}

async function remount(options: Parameters<typeof mountSong>[0]): Promise<void> {
  await unmount(app!);
  app = null;
  target.innerHTML = '';
  await mountSong(options);
}

const box = () => target.querySelector('[data-testid="song-blocks"]') as HTMLElement;
const switchButton = () => document.getElementById('ws-lyrics-as-text') as HTMLButtonElement;

describe('SongBlocks', () => {
  it('shows the section blocks while asText is off', async () => {
    await mountSong({ asText: false });
    expect(box().getAttribute('data-view')).toBe('blocks');
    expect(switchButton().getAttribute('aria-pressed')).toBe('false');
    expect(target.querySelector('[data-testid="song-block"]')).not.toBeNull();
  });

  it('shows the whole text in one textarea while asText is on', async () => {
    await mountSong({ asText: true });
    expect(box().getAttribute('data-view')).toBe('text');
    expect(switchButton().getAttribute('aria-pressed')).toBe('true');
    expect(target.querySelector('[data-testid="song-block"]')).toBeNull();
    expect((target.querySelector('textarea#ws-lyrics') as HTMLTextAreaElement).value).toBe(SONG);
  });

  it('asks for the other view when Edit as text is pressed, and leaves the choice to its owner', async () => {
    const onastext = vi.fn();
    await mountSong({ asText: false, onastext });
    switchButton().click();
    await settle();
    expect(onastext).toHaveBeenCalledExactlyOnceWith(true);
    expect(box().getAttribute('data-view')).toBe('blocks');

    onastext.mockClear();
    await remount({ asText: true, onastext });
    switchButton().click();
    await settle();
    expect(onastext).toHaveBeenCalledExactlyOnceWith(false);
    expect(box().getAttribute('data-view')).toBe('text');
  });

  it('lists Move up first in a section menu, with no Improve or Write item', async () => {
    await mountSong();
    (document.getElementById('ws-lyrics-actions-0') as HTMLButtonElement).click();
    await settle();
    const actions = Array.from(document.querySelectorAll('[role="menu"] [data-action]')).map((item) => item.getAttribute('data-action'));
    expect(actions[0]).toBe('song-move-up');
    expect(actions).not.toContain('song-help');
  });

  it('lists no Improve or Write item in the menu of an empty section either', async () => {
    await mountSong({ value: '[Verse]\n\n[Chorus]\nhey' });
    (document.getElementById('ws-lyrics-actions-0') as HTMLButtonElement).click();
    await settle();
    expect(document.querySelector('[data-action="song-help"]')).toBeNull();
    expect(document.querySelector('[data-action="song-move-up"]')).not.toBeNull();
  });

  describe('adding a section between two others', () => {
    const gaps = () => Array.from(target.querySelectorAll<HTMLElement>('[data-testid="song-gap"]'));
    const plus = (gap: number) => document.getElementById(`ws-lyrics-insert-${gap}`) as HTMLButtonElement | null;
    const lyrics = () => props.value;

    async function click(node: Element | null): Promise<void> {
      (node as HTMLElement).click();
      await settle();
    }
    /** Open the section list of gap *gap* from its +. */
    async function openInsert(gap: number): Promise<void> {
      await click(plus(gap));
    }
    const menuActions = () => Array.from(document.querySelectorAll('[role="menu"] [data-action]')).map((item) => item.getAttribute('data-action'));

    it('puts one + above every block, and none below the last', async () => {
      await mountSong();
      expect(gaps().map((gap) => gap.getAttribute('data-gap'))).toEqual(['0', '1']);
      for (const gap of gaps()) expect(gap.closest('[data-testid="song-block"]')).not.toBeNull();
    });

    it('puts a strip above the first block when words come before it, and none on the words', async () => {
      await mountSong({ value: 'Words before\n\n[Verse]\nla la' });
      expect(gaps().map((gap) => gap.getAttribute('data-gap'))).toEqual(['0']);
      expect(target.querySelector('[data-testid="song-lead"] [data-testid="song-gap"]')).toBeNull();
    });

    it('has no + with no block or in the text view', async () => {
      await mountSong({ value: '' });
      expect(gaps()).toEqual([]);

      await remount({ asText: true });
      expect(gaps()).toEqual([]);
    });

    it('has a + on every boundary on a touch screen too, each one working', async () => {
      probe.coarse = true;
      await mountSong({ value: THREE });
      expect(gaps().map((gap) => gap.getAttribute('data-gap'))).toEqual(['0', '1', '2']);

      await openInsert(1);
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('true');
      await click(document.querySelector('[data-action="song-section-bridge"]'));
      expect(lyrics()).toBe('[Verse]\nla\n\n[Bridge]\n\n[Chorus]\nhey\n\n[Outro]\nbye');
      // A finger gets no caret in the new words, so no keyboard rises.
      expect(document.activeElement?.tagName).not.toBe('TEXTAREA');
    });

    it('has one + on every boundary, as a button of its own, and none of them is a Tab stop', async () => {
      await mountSong({ value: THREE });
      expect(document.querySelectorAll('[id^="ws-lyrics-insert-"]')).toHaveLength(3);
      for (const gap of gaps()) {
        expect(gap.tagName).toBe('BUTTON');
        expect(gap.id).toBe(`ws-lyrics-insert-${gap.getAttribute('data-gap')}`);
        expect(gap.getAttribute('tabindex')).toBe('-1');
      }
      // The focus moving through the words leaves them as they were.
      document.getElementById('ws-lyrics-block-1')?.focus();
      await settle();
      expect(plus(1)?.getAttribute('tabindex')).toBe('-1');
    });

    it('names the two sections it goes between for a screen reader, and says when its menu is open', async () => {
      await mountSong();
      expect(plus(0)?.getAttribute('aria-label')).toContain('Verse');
      const between = plus(1)!.getAttribute('aria-label')!;
      expect(between).toContain('Verse');
      expect(between).toContain('Chorus');
      expect(plus(1)?.getAttribute('aria-haspopup')).toBe('menu');
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('false');

      await openInsert(1);
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('true');
      expect(plus(0)?.getAttribute('aria-expanded')).toBe('false');

      await click(document.querySelector('[data-action="song-section-bridge"]'));
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('false');
    });

    it('lists the section names, and a pick adds an empty section at that gap and nothing else', async () => {
      await mountSong();
      await openInsert(1);
      expect(menuActions()).toEqual(['Intro', 'Verse', 'Pre-Chorus', 'Chorus', 'Post-Chorus', 'Bridge', 'Solo', 'Instrumental', 'Outro'].map((name) => `song-section-${name.toLowerCase()}`));

      await click(document.querySelector('[data-action="song-section-bridge"]'));
      expect(lyrics()).toBe('[Verse]\nla la\n\n[Bridge]\n\n[Chorus]\nhey');
    });

    it('adds above the first block, below the words that come before it', async () => {
      await mountSong({ value: 'Words before\n\n[Verse]\nla la' });
      await openInsert(0);
      await click(document.querySelector('[data-action="song-section-intro"]'));
      expect(lyrics()).toBe('Words before\n\n[Intro]\n\n[Verse]\nla la');
    });

    it('adds a section at every gap of a song, keeping the blank lines it had, with or without words before the first tag', async () => {
      const three = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye\n\n';
      const expected = [
        '[Intro]\n\n[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye\n\n',
        '[Verse]\nla\n\n[Intro]\n\n[Chorus]\nhey\n\n[Outro]\nbye\n\n',
        '[Verse]\nla\n\n[Chorus]\nhey\n\n[Intro]\n\n[Outro]\nbye\n\n',
      ];
      for (const [gap, text] of expected.entries()) {
        await remount({ value: three });
        await openInsert(gap);
        await click(document.querySelector('[data-action="song-section-intro"]'));
        expect(lyrics()).toBe(text);
      }

      await remount({ value: 'Words before\n\n[Verse]\nla\n\n[Chorus]\nhey' });
      await openInsert(1);
      await click(document.querySelector('[data-action="song-section-intro"]'));
      expect(lyrics()).toBe('Words before\n\n[Verse]\nla\n\n[Intro]\n\n[Chorus]\nhey');
    });

    it('closes the section list after a pick and puts the caret in the new words', async () => {
      await mountSong();
      await openInsert(0);
      expect(document.querySelector('[role="menu"]')).not.toBeNull();
      await click(document.querySelector('[data-action="song-section-intro"]'));
      expect(document.querySelector('[role="menu"]')).toBeNull();
      expect(document.activeElement?.id).toBe('ws-lyrics-block-0');
      expect(lyrics()).toBe('[Intro]\n\n[Verse]\nla la\n\n[Chorus]\nhey');
    });

    it('opens the list of one strip only', async () => {
      await mountSong({ value: THREE });
      await openInsert(1);
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('true');
      expect(plus(0)?.getAttribute('aria-expanded')).toBe('false');
      expect(plus(2)?.getAttribute('aria-expanded')).toBe('false');
      expect(document.querySelectorAll('[role="menu"]')).toHaveLength(1);
    });

    it('closes the list by a second press of its +, writing nothing', async () => {
      const oninput = vi.fn();
      await mountSong({ oninput });
      await openInsert(1);
      await openInsert(1);
      expect(document.querySelector('[role="menu"]')).toBeNull();
      expect(plus(1)?.getAttribute('aria-expanded')).toBe('false');
      expect(oninput).not.toHaveBeenCalled();
    });

    it('keeps every + while a block is dragged, quiet and taking no press, and as they were after', async () => {
      await mountSong({ value: THREE });
      layOut();
      pointer(gripAt(0), 'pointerdown', 'touch', 20);
      pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
      expect(gaps()).toHaveLength(3);
      for (const gap of gaps()) expect(gap.getAttribute('data-quiet')).toBe('true');
      pointer(gripAt(0), 'pointercancel', 'touch', 20);
      await settle();
      expect(gaps()).toHaveLength(3);
      for (const gap of gaps()) expect(gap.hasAttribute('data-quiet')).toBe(false);
    });

    it('keeps every + in place, disabled, while the helper writes, and opens nothing from one', async () => {
      await mountSong({ value: THREE });
      props.busy = 'song';
      await settle();
      expect(gaps()).toHaveLength(3);
      for (const gap of gaps()) expect((gap as HTMLButtonElement).disabled).toBe(true);
      await click(plus(1));
      expect(document.querySelector('[role="menu"]')).toBeNull();

      props.busy = null;
      await settle();
      for (const gap of gaps()) expect((gap as HTMLButtonElement).disabled).toBe(false);
    });

    it('brings the new section into view and puts the caret in its words with a mouse', async () => {
      const scrollIntoView = vi.spyOn(Element.prototype, 'scrollIntoView');
      await mountSong();
      await openInsert(1);
      await click(document.querySelector('[data-action="song-section-bridge"]'));

      expect(scrollIntoView).toHaveBeenLastCalledWith({ block: 'nearest' });
      const added = document.getElementById('ws-lyrics-block-1')!.closest('[data-testid="song-block"]');
      expect(added?.getAttribute('data-section')).toBe('Bridge');
      expect(scrollIntoView.mock.contexts.at(-1)).toBe(added);
      expect(document.activeElement?.id).toBe('ws-lyrics-block-1');
    });

    it('brings a section added from the Add row into view too', async () => {
      const scrollIntoView = vi.spyOn(Element.prototype, 'scrollIntoView');
      await mountSong();
      await click(document.querySelector('[data-action="song-add-outro"]'));

      expect(lyrics()).toBe('[Verse]\nla la\n\n[Chorus]\nhey\n\n[Outro]');
      expect(scrollIntoView.mock.contexts.at(-1)).toBe(document.getElementById('ws-lyrics-block-2')!.closest('[data-testid="song-block"]'));
    });

    describe('from a section menu', () => {
      const openActions = async (index: number) => click(document.getElementById(`ws-lyrics-actions-${index}`));
      const group = (id: string) => document.querySelector(`[data-action="${id}"]`);

      it('has Add a section below, closed, on every block with a mouse', async () => {
        await mountSong();
        for (const index of [0, 1]) {
          await openActions(index);
          expect(group('song-add-below')?.getAttribute('aria-expanded')).toBe('false');
          await click(document.getElementById(`ws-lyrics-actions-${index}`));
        }
      });

      it('has Add a section below open on a touch screen', async () => {
        probe.coarse = true;
        await mountSong();
        await openActions(1);
        expect(group('song-add-below')?.getAttribute('aria-expanded')).toBe('true');
        expect(document.querySelector('[data-action="song-section-bridge"]')).not.toBeNull();
      });

      it('has Add a section above on the first block only, closed, before the one below', async () => {
        await mountSong();
        await openActions(0);
        const order = Array.from(document.querySelectorAll('[role="menu"] [data-action]')).map((item) => item.getAttribute('data-action'));
        expect(order.indexOf('song-add-above')).toBeGreaterThan(-1);
        expect(order.indexOf('song-add-above')).toBeLessThan(order.indexOf('song-add-below'));
        expect(group('song-add-above')?.getAttribute('aria-expanded')).toBe('false');
        await click(document.getElementById('ws-lyrics-actions-0'));

        await openActions(1);
        expect(group('song-add-above')).toBeNull();
      });

      it('has Add a section above on the first block on a touch screen too, still closed', async () => {
        probe.coarse = true;
        await mountSong();
        await openActions(0);
        expect(group('song-add-above')?.getAttribute('aria-expanded')).toBe('false');
        expect(group('song-add-below')?.getAttribute('aria-expanded')).toBe('true');
      });

      it('adds a section at index 0 from Add a section above, with its own item ids', async () => {
        await mountSong();
        await openActions(0);
        await click(group('song-add-above'));
        expect(document.querySelector('[data-action="song-above-bridge"]')).not.toBeNull();
        expect(document.querySelector('[data-action="song-section-bridge"]')).toBeNull();
        await click(document.querySelector('[data-action="song-above-bridge"]'));
        expect(lyrics()).toBe('[Bridge]\n\n[Verse]\nla la\n\n[Chorus]\nhey');
      });

      it('adds a section after the block from Add a section below, and leaves a finger without a raised keyboard', async () => {
        const scrollIntoView = vi.spyOn(Element.prototype, 'scrollIntoView');
        probe.coarse = true;
        await mountSong();
        await openActions(0);
        await click(document.querySelector('[data-action="song-section-bridge"]'));

        expect(lyrics()).toBe('[Verse]\nla la\n\n[Bridge]\n\n[Chorus]\nhey');
        expect(scrollIntoView.mock.contexts.at(-1)).toBe(document.getElementById('ws-lyrics-block-1')!.closest('[data-testid="song-block"]'));
        expect(document.activeElement?.tagName).not.toBe('TEXTAREA');
      });
    });
  });
});

const THREE = '[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye';

/** The id of the element with the focus once the box has handed it on (a menu gives it back to its button first). */
const focusedId = async (): Promise<string | undefined> => {
  await new Promise((resolve) => setTimeout(resolve, 5));
  return document.activeElement?.id;
};

const gripAt = (index: number) => document.getElementById(`ws-lyrics-grip-${index}`) as HTMLButtonElement;
const blockNames = () => Array.from(target.querySelectorAll('[data-testid="song-block"]')).map((node) => node.getAttribute('data-section'));
const undoButton = () => document.getElementById('ws-lyrics-undo') as HTMLButtonElement | null;
/** The kind of edit the Undo button takes back; null while none is pending (or the box is locked). */
const undoKind = () => undoButton()?.getAttribute('data-kind') ?? null;
/** An edit is pending: the Undo button is on. */
const undoOffered = () => undoButton() !== null && !undoButton()!.disabled;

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

/** What the list draws while a block is in the hand: the sections' names in order, with 'slot' where the section would land. */
const drawn = () =>
  Array.from(target.querySelectorAll('[data-testid="song-block"]:not([data-dragging]), [data-testid="drag-slot"]'), (node) =>
    node.getAttribute('data-testid') === 'drag-slot' ? 'slot' : node.getAttribute('data-section'));
/** The final index the block in the hand would land on; null when none is in the hand. */
const landing = () => box().getAttribute('data-landing');

async function click(node: Element | null): Promise<void> {
  (node as HTMLElement).click();
  await settle();
}

describe('SongBlocks: dragging a section by its grip', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    document.documentElement.removeAttribute('data-drag-active');
    document.querySelectorAll('[data-testid="drag-ghost"]').forEach((node) => node.remove());
  });

  /**
   * Lay the list out live, the way a browser does: from 0, one section under another with *gap* between, each as tall as *heights* says
   * for its name, a slot as tall as its own height, and a hidden section taking no room. Every rect is worked out from the page as it
   * is when it is asked for, so the list grows and shrinks the way the real one would.
   */
  function liveLayout(heights: Record<string, number>, gap = 60): void {
    const original = Element.prototype.getBoundingClientRect;
    const rect = (top: number, height: number): DOMRect => ({ top, height, bottom: top + height, left: 0, right: 200, width: 200, x: 0, y: top, toJSON: () => ({}) });
    vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
      const parent = target.querySelector('[data-testid="song-block"], [data-testid="drag-slot"]')?.parentElement;
      if (!parent) return original.call(this);
      let top = 0;
      for (const child of Array.from(parent.children)) {
        const hidden = child.hasAttribute('data-dragging');
        const height = hidden ? 0 : child.getAttribute('data-testid') === 'drag-slot' ? Number.parseFloat((child as HTMLElement).style.height) : heights[child.getAttribute('data-section')!];
        if (child === this) return rect(hidden ? 0 : top, height);
        if (!hidden) top += height + gap;
      }
      return this === parent ? rect(0, top - gap) : original.call(this);
    });
    document.elementFromPoint = () => null;
  }

  const escape = () => document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
  const nap = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const said = async (): Promise<string> => {
    await nap(60);
    return (target.querySelector('[data-testid="song-announcer"]') as HTMLElement).textContent ?? '';
  };
  const mouse = (node: EventTarget, type: string, y: number, extra: { buttons?: number } = {}) => {
    firePointer(node, type, 'mouse', { x: 5, y, ...extra });
    flushSync();
  };
  const list = () => target.querySelector('[data-testid="song-block"]')!.parentElement as HTMLElement;
  const dragging = () => document.documentElement.hasAttribute('data-drag-active');
  const ghosts = () => document.querySelectorAll('[data-testid="drag-ghost"]');

  /** Make the box scroll in *target*, between *top* and *bottom*: the pane a drag scrolls and keeps its copy inside. */
  function stubPane(top: number, bottom: number): { scrollTop: number } {
    const pane = { scrollTop: 0 };
    target.style.overflowY = 'auto';
    Object.defineProperty(target, 'scrollTop', { configurable: true, get: () => pane.scrollTop, set: (value: number) => { pane.scrollTop = value; } });
    Object.defineProperty(target, 'scrollHeight', { configurable: true, value: 5000 });
    Object.defineProperty(target, 'clientHeight', { configurable: true, value: bottom - top });
    target.getBoundingClientRect = () => ({ top, bottom, height: bottom - top, left: 0, right: 300, width: 300, x: 0, y: top, toJSON: () => ({}) });
    // The box in the pane moves up as the pane scrolls, as it does in a browser.
    box().getBoundingClientRect = () => ({ top: top - pane.scrollTop, bottom: bottom - pane.scrollTop, height: bottom - top, left: 0, right: 300, width: 300, x: 0, y: top - pane.scrollTop, toJSON: () => ({}) });
    return pane;
  }

  it('gives each block a grip that only it drags by, and that the sheet leaves its own drag to', async () => {
    await mountSong({ value: THREE });
    const grip = gripAt(1);
    expect(grip.closest('[data-testid="song-block"]')?.getAttribute('data-section')).toBe('Chorus');
    expect(grip.hasAttribute('data-own-drag')).toBe(true);
    expect(grip.getAttribute('aria-label')).toContain('Chorus');
    expect(grip.getAttribute('aria-label')).toContain('2');
    expect(grip.getAttribute('aria-keyshortcuts')).toBe('ArrowUp ArrowDown');
    expect(target.querySelectorAll('[id^="ws-lyrics-grip-"]')).toHaveLength(3);
  });

  it('starts a finger drag once it moves past the slop: a slot where the block was, a copy in the hand, and the page marked as dragging', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    expect(landing()).toBeNull();
    expect(dragging()).toBe(false);

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 8);
    expect(landing()).toBeNull();
    expect(dragging()).toBe(false);
    expect(ghosts()).toHaveLength(0);

    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    expect(landing()).toBe('0');
    expect(drawn()).toEqual(['slot', 'Chorus', 'Outro']);
    expect(target.querySelector('[data-section="Verse"]')?.getAttribute('data-dragging')).toBe('true');
    expect(target.querySelectorAll('[data-testid="drag-slot"]')).toHaveLength(1);
    expect(dragging()).toBe(true);
    expect(ghosts()).toHaveLength(1);
    expect(oninput).not.toHaveBeenCalled();
    pointer(gripAt(0), 'pointercancel', 'touch', 20);
  });

  it('opens one slot at the landing place as the pointer moves, and writes the move once on letting go', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    // Over the dragged block's own place the slot stays where the block was.
    pointer(gripAt(0), 'pointermove', 'touch', 30);
    expect(landing()).toBe('0');
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    expect(landing()).toBe('1');
    expect(drawn()).toEqual(['Chorus', 'slot', 'Outro']);
    expect(target.querySelectorAll('[data-testid="drag-slot"]')).toHaveLength(1);
    expect(oninput).not.toHaveBeenCalled();

    pointer(gripAt(0), 'pointerup', 'touch', 150);
    await settle();
    expect(oninput).toHaveBeenCalledExactlyOnceWith('[Chorus]\nhey\n\n[Verse]\nla\n\n[Outro]\nbye');
    expect(blockNames()).toEqual(['Chorus', 'Verse', 'Outro']);
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-dragging]')).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
    expect(dragging()).toBe(false);
  });

  it('lands a block dragged up in front of the one it passed', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', 10);
    expect(landing()).toBe('0');
    expect(drawn()).toEqual(['slot', 'Verse', 'Chorus']);
    pointer(gripAt(2), 'pointerup', 'touch', 10);
    await settle();
    expect(props.value).toBe('[Outro]\nbye\n\n[Verse]\nla\n\n[Chorus]\nhey');
  });

  it('puts the moved block into focus on its grip, with an Undo that takes the drag back, and says where it went', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 250);
    pointer(gripAt(0), 'pointerup', 'touch', 250);
    await settle();
    expect(blockNames()).toEqual(['Chorus', 'Outro', 'Verse']);
    expect(document.activeElement).toBe(gripAt(2));
    expect(target.querySelector('[data-section="Verse"]')?.getAttribute('data-landed')).toBe('true');
    expect(undoKind()).toBe('move');
    expect(await said()).toBe(placedMessage('Verse', 'moved', 2, 3));

    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-grip-0');
  });

  it('starts a mouse drag after 4px, and the move that crosses it is applied: a flick of one event lands', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();

    mouse(gripAt(0), 'pointerdown', 20);
    expect(landing()).toBeNull();
    mouse(window, 'pointermove', 24);
    expect(landing()).toBeNull();
    mouse(window, 'pointermove', 150);
    expect(landing()).toBe('1');
    expect(target.querySelector('[data-section="Verse"]')?.getAttribute('data-dragging')).toBe('true');
    mouse(window, 'pointerup', 150);
    await settle();
    expect(oninput).toHaveBeenCalledOnce();
    expect(blockNames()).toEqual(['Chorus', 'Verse', 'Outro']);
  });

  it('keeps a still click a click: it focuses the grip for the arrow keys and moves nothing', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointerup', 20);
    gripAt(0).click();
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(undoOffered()).toBe(false);
    expect(landing()).toBeNull();
    expect(ghosts()).toHaveLength(0);
  });

  it('picks nothing up when a grip was pressed and let go elsewhere, and the mouse then passes over it', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();

    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointerup', 400);
    mouse(gripAt(0), 'pointermove', 60, { buttons: 0 });
    mouse(gripAt(0), 'pointermove', 150, { buttons: 0 });
    await settle();
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-dragging]')).toBeNull();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('follows the list when it scrolls under a pointer at rest', async () => {
    await mountSong({ value: THREE });
    layOut();
    const pane = stubPane(-1000, 1000);

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 60);
    expect(landing()).toBe('0');

    // The list scrolls 100px under the pointer: the pointer is that much further down the list.
    pane.scrollTop = 100;
    target.dispatchEvent(new Event('scroll'));
    flushSync();
    expect(landing()).toBe('1');
    pane.scrollTop = 300;
    target.dispatchEvent(new Event('scroll'));
    flushSync();
    expect(landing()).toBe('2');
    expect(target.querySelectorAll('[data-testid="drag-slot"]')).toHaveLength(1);
    pointer(gripAt(0), 'pointercancel', 'touch', 60);
  });

  it('scrolls the pane with the wheel through the shield, with the slot keeping up', async () => {
    await mountSong({ value: THREE });
    layOut();
    const pane = stubPane(-1000, 1000);
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 60);
    const shield = document.querySelector('[data-testid="drag-shield"]') as HTMLElement;
    expect(shield).not.toBeNull();

    const wheel = new WheelEvent('wheel', { deltaY: 100, deltaMode: 0, bubbles: true, cancelable: true });
    shield.dispatchEvent(wheel);
    expect(wheel.defaultPrevented).toBe(true);
    expect(pane.scrollTop).toBe(100);
    // The scroll event of the pane follows the wheel in a browser.
    target.dispatchEvent(new Event('scroll'));
    flushSync();
    expect(landing()).toBe('1');
    const lines = new WheelEvent('wheel', { deltaY: 2, deltaMode: 1, bubbles: true, cancelable: true });
    shield.dispatchEvent(lines);
    expect(pane.scrollTop).toBe(132);
    pointer(gripAt(0), 'pointercancel', 'touch', 60);
    expect(document.querySelector('[data-testid="drag-shield"]')).toBeNull();
  });

  it('scrolls the list only where the pointer is in an edge zone of the pane, faster the deeper it is, and the landing still follows', async () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
    vi.stubGlobal('cancelAnimationFrame', () => undefined);
    await mountSong({ value: THREE });
    layOut();
    const pane = stubPane(0, 600);
    pane.scrollTop = 100;

    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    // Near the top the list scrolls up, slowly at the zone's inner edge (48px) and at 12px a frame at the pane's edge.
    pointer(gripAt(2), 'pointermove', 'touch', 47);
    expect(landing()).toBe('1');
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBe(99);
    pointer(gripAt(2), 'pointermove', 'touch', 0);
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBe(87);

    // Out of the zone the scrolling stops.
    pointer(gripAt(2), 'pointermove', 'touch', 300);
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBe(87);
    pointer(gripAt(2), 'pointercancel', 'touch', 300);
  });

  it('does not scroll the list whatever the pointer does in the middle of the pane', async () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
    vi.stubGlobal('cancelAnimationFrame', () => undefined);
    await mountSong({ value: THREE });
    layOut();
    const pane = stubPane(0, 600);
    pane.scrollTop = 100;
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 300);
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBe(100);
    pointer(gripAt(0), 'pointercancel', 'touch', 300);
  });

  it('changes nothing when let go where the block already is, or when the browser cancels', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();

    pointer(gripAt(1), 'pointerdown', 'touch', 120);
    pointer(gripAt(1), 'pointermove', 'touch', 132);
    expect(landing()).toBe('1');
    pointer(gripAt(1), 'pointerup', 'touch', 132);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(await said()).toBe(notMovedMessage('Chorus'));
    expect(document.activeElement).toBe(gripAt(1));

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 250);
    expect(landing()).toBe('2');
    pointer(gripAt(0), 'pointercancel', 'touch', 250);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-dragging]')).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
    expect(dragging()).toBe(false);
    expect(undoOffered()).toBe(false);
  });

  it('puts the block back on Escape, with nothing written and the focus on its grip', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 250);
    expect(landing()).toBe('2');

    escape();
    await settle();
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
    expect(blockNames()).toEqual(['Verse', 'Chorus', 'Outro']);
    expect(dragging()).toBe(false);
    expect(document.activeElement).toBe(gripAt(0));
    expect(await said()).toBe(notMovedMessage('Verse'));
    // The release that follows is the end of a drag that is over.
    pointer(gripAt(0), 'pointerup', 'touch', 250);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(undoOffered()).toBe(false);
  });

  it('answers Escape to a drag only while one is going: a later Escape is left for the page', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    pointer(gripAt(0), 'pointerup', 'touch', 20);
    await settle();
    const later = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    document.dispatchEvent(later);
    expect(later.defaultPrevented).toBe(false);
  });

  it('puts the block back, writing nothing, when a mouse is let go unheard', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    mouse(gripAt(0), 'pointerdown', 20);
    mouse(window, 'pointermove', 150);
    expect(landing()).toBe('1');
    mouse(window, 'pointermove', 160, { buttons: 0 });
    await settle();
    expect(landing()).toBeNull();
    expect(oninput).not.toHaveBeenCalled();
    expect(dragging()).toBe(false);
  });

  it('puts a shield over the page while a section is in the hand, so the click that ends a drag lands on it', async () => {
    await mountSong({ value: THREE });
    layOut();
    const onclick = vi.fn();
    target.addEventListener('click', onclick);
    const grip = gripAt(0);
    pointer(grip, 'pointerdown', 'mouse', 20);
    pointer(grip, 'pointermove', 'mouse', 150);
    const shield = document.querySelector<HTMLElement>('[data-testid="drag-shield"]')!;
    shield.click();
    expect(onclick).not.toHaveBeenCalled();
    pointer(window, 'pointerup', 'mouse', 150);
    expect(document.querySelector('[data-testid="drag-shield"]')).toBeNull();
    target.removeEventListener('click', onclick);
  });

  it('blurs the words being typed in when a drag starts, collapses their selection, and closes an open menu', async () => {
    await mountSong({ value: THREE });
    layOut();
    const words = document.getElementById('ws-lyrics-block-1') as HTMLTextAreaElement;
    words.focus();
    expect(document.activeElement).toBe(words);
    await click(document.getElementById('ws-lyrics-actions-2'));
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    words.focus();
    words.setSelectionRange(0, 3);

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    await settle();
    expect(document.activeElement).not.toBe(words);
    expect(words.selectionStart).toBe(words.selectionEnd);
    expect(document.querySelector('[role="menu"]')).toBeNull();
    pointer(gripAt(0), 'pointercancel', 'touch', 20);
  });

  it('commits a rename in progress before the move, and the move still happens', async () => {
    await mountSong({ value: THREE });
    layOut();
    await click(document.getElementById('ws-lyrics-type-2'));
    await click(document.querySelector('[data-action="song-section-custom"]'));
    const input = document.getElementById('ws-lyrics-name-2') as HTMLInputElement;
    expect(document.activeElement).toBe(input);
    input.value = 'Coda';

    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    await settle();
    expect(props.value).toBe('[Verse]\nla\n\n[Chorus]\nhey\n\n[Coda]\nbye');
    expect(landing()).toBe('0');
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    pointer(gripAt(0), 'pointerup', 'touch', 150);
    await settle();
    expect(props.value).toBe('[Chorus]\nhey\n\n[Verse]\nla\n\n[Coda]\nbye');
  });

  it('has a grip and nothing to land beside with one block', async () => {
    const oninput = vi.fn();
    await mountSong({ value: '[Verse]\nla', oninput });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    expect(landing()).toBe('0');
    expect(drawn()).toEqual(['slot']);
    pointer(gripAt(0), 'pointerup', 'touch', 150);
    await settle();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('never opens the slot above the untitled words: it is the first of the sections', async () => {
    await mountSong({ value: `Words\n\n${THREE}` });
    layOut();
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', -5000);
    expect(landing()).toBe('0');
    const lead = target.querySelector('[data-testid="song-lead"]') as HTMLElement;
    const slot = target.querySelector('[data-testid="drag-slot"]') as HTMLElement;
    expect(slot.parentElement).toBe(list());
    expect(list().firstElementChild).toBe(slot);
    expect(lead.compareDocumentPosition(slot) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(lead.nextElementSibling).toBe(list());
    pointer(gripAt(2), 'pointerup', 'touch', -5000);
    await settle();
    expect(props.value).toBe('Words\n\n[Outro]\nbye\n\n[Verse]\nla\n\n[Chorus]\nhey');
  });

  it('makes the slot and the copy as tall as the section, however tall it is', async () => {
    await mountSong({ value: THREE });
    liveLayout({ Verse: 640, Chorus: 40, Outro: 40 });
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    const slot = target.querySelector('[data-testid="drag-slot"]') as HTMLElement;
    const ghost = ghosts()[0] as HTMLElement;
    expect(slot.style.height).toBe('640px');
    expect(ghost.style.height).toBe('640px');
    pointer(gripAt(0), 'pointercancel', 'touch', 20);
  });

  it('draws the copy where the section was pressed, at its full height, and moves it with the pointer both ways', async () => {
    await mountSong({ value: THREE });
    layOut();
    // The second section is 100 down, 200 wide and 40 tall, and is pressed 15 in from its left and 25 down.
    const press = { x: 15, y: 125 };
    firePointer(gripAt(1), 'pointerdown', 'touch', press);
    flushSync();
    firePointer(gripAt(1), 'pointermove', 'touch', { x: press.x, y: press.y + 9 });
    flushSync();
    const ghost = ghosts()[0] as HTMLElement;
    // Nothing lifts it above the finger and nothing scales it: it is over the section, 9px further down with the pointer.
    expect([ghost.style.left, ghost.style.top, ghost.style.width, ghost.style.height]).toEqual(['0px', '109px', '200px', '40px']);
    expect(ghost.style.transform).toBe('');

    firePointer(gripAt(1), 'pointermove', 'touch', { x: 95, y: 320 });
    flushSync();
    expect(ghost.style.left).toBe('80px');
    expect(ghost.style.top).toBe('295px');
    firePointer(gripAt(1), 'pointermove', 'touch', { x: -40, y: 5 });
    flushSync();
    expect(ghost.style.left).toBe('-55px');
    expect(ghost.style.top).toBe('-20px');
    pointer(gripAt(1), 'pointercancel', 'touch', 5);
  });

  it('lands by the heights alone, wherever the pointer is sideways', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    firePointer(gripAt(0), 'pointermove', 'touch', { x: 900, y: 150 });
    flushSync();
    expect(landing()).toBe('1');
    firePointer(gripAt(0), 'pointermove', 'touch', { x: -400, y: 150 });
    flushSync();
    expect(landing()).toBe('1');
    pointer(gripAt(0), 'pointercancel', 'touch', 150);
  });

  it('holds no height for the list during the drag: the slot is as tall as the section, so the list is as tall with it as without', async () => {
    await mountSong({ value: THREE });
    liveLayout({ Verse: 300, Chorus: 40, Outro: 40 });
    const before = list().getBoundingClientRect().height;
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    expect(list().getBoundingClientRect().height).toBe(before);
    pointer(gripAt(0), 'pointermove', 'touch', 400);
    expect(landing()).toBe('2');
    expect(list().getBoundingClientRect().height).toBe(before);
    pointer(gripAt(0), 'pointercancel', 'touch', 400);
    await settle();
    expect(list().getBoundingClientRect().height).toBe(before);
  });

  it('puts the dropped section exactly where its slot was, and the list is as tall as it was', async () => {
    await mountSong({ value: THREE });
    liveLayout({ Verse: 300, Chorus: 40, Outro: 40 });
    const before = list().getBoundingClientRect().height;
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 400);
    expect(drawn()).toEqual(['Chorus', 'Outro', 'slot']);
    const slotTop = (target.querySelector('[data-testid="drag-slot"]') as HTMLElement).getBoundingClientRect().top;
    pointer(gripAt(0), 'pointerup', 'touch', 400);
    await settle();
    const moved = target.querySelector('[data-section="Verse"]') as HTMLElement;
    expect(Array.from(target.querySelectorAll('[data-testid="song-block"]'), (node) => node.getAttribute('data-section'))).toEqual(['Chorus', 'Outro', 'Verse']);
    expect(moved.getBoundingClientRect().top).toBe(slotTop);
    expect(list().getBoundingClientRect().height).toBe(before);
    expect(ghosts()).toHaveLength(0);
  });

  it('draws a copy that is hidden from a screen reader and takes no input, with the words and nothing that is duplicated', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    const ghost = ghosts()[0] as HTMLElement;
    expect(ghost.parentElement).toBe(document.body);
    expect(ghost.getAttribute('aria-hidden')).toBe('true');
    expect(ghost.hasAttribute('inert')).toBe(true);
    expect((ghost.querySelector('textarea') as HTMLTextAreaElement).value).toBe('la');
    expect(ghost.querySelectorAll('[id]')).toHaveLength(0);
    expect(ghost.querySelector('[data-testid]')).toBeNull();
    expect(document.querySelectorAll('[id="ws-lyrics-grip-0"]')).toHaveLength(1);
    expect(document.querySelectorAll('[data-testid="song-block"]')).toHaveLength(3);
    pointer(gripAt(0), 'pointercancel', 'touch', 20);
  });

  it('keeps every + in its place during a drag, quiet and taking no press', async () => {
    await mountSong({ value: THREE });
    layOut();
    const gaps = () => Array.from(document.querySelectorAll<HTMLButtonElement>('[data-testid="song-gap"]'));
    expect(gaps().map((gap) => gap.getAttribute('data-quiet'))).toEqual([null, null, null]);
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    expect(gaps()).toHaveLength(3);
    expect(gaps().map((gap) => gap.getAttribute('data-quiet'))).toEqual(['true', 'true', 'true']);
    gaps()[1].click();
    await settle();
    expect(document.querySelector('[role="menu"]')).toBeNull();
    pointer(gripAt(0), 'pointercancel', 'touch', 20);
    await settle();
    expect(gaps()).toHaveLength(3);
    expect(gaps().map((gap) => gap.getAttribute('data-quiet'))).toEqual([null, null, null]);
  });

  it('leaves a page that acts at once after a drop: a press on a + or a grip needs no wait', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    pointer(gripAt(0), 'pointerup', 'touch', 150);
    expect(ghosts()).toHaveLength(0);
    expect(dragging()).toBe(false);
    await settle();

    await click(document.getElementById('ws-lyrics-insert-1'));
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await settle();

    // A new drag starts at once, with its own copy and nothing of the last one.
    layOut();
    pointer(gripAt(1), 'pointerdown', 'touch', 120);
    pointer(gripAt(1), 'pointermove', 'touch', 120 + 9);
    expect(ghosts()).toHaveLength(1);
    expect(landing()).toBe('1');
    pointer(gripAt(1), 'pointercancel', 'touch', 120);
    expect(ghosts()).toHaveLength(0);
  });

  it('takes the copy away at the drop itself, with no glide', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    pointer(gripAt(0), 'pointerup', 'touch', 150);
    expect(ghosts()).toHaveLength(0);
    expect(document.querySelector('[data-testid="drag-shield"]')).toBeNull();
  });

  it('ends the drag when the text changes under it, with nothing written by the drag', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    props.value = '[Solo]\nx';
    await settle();
    expect(landing()).toBeNull();
    expect(target.querySelector('[data-testid="drag-slot"]')).toBeNull();
    expect(dragging()).toBe(false);
    expect(oninput).not.toHaveBeenCalled();
  });

  it('puts the page back when the box goes away mid-drag', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    expect(dragging()).toBe(true);
    await unmount(app!);
    app = null;
    expect(dragging()).toBe(false);
    expect(ghosts()).toHaveLength(0);
  });
});

describe('SongBlocks: moving a section with the keys on its grip', () => {
  const key = (node: Element, init: KeyboardEventInit): KeyboardEvent => {
    const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init });
    node.dispatchEvent(event);
    return event;
  };

  it('moves the block one place down or up, and the focus follows its grip', async () => {
    await mountSong({ value: THREE });
    gripAt(0).focus();
    const down = key(gripAt(0), { key: 'ArrowDown' });
    await settle();
    expect(down.defaultPrevented).toBe(true);
    expect(blockNames()).toEqual(['Chorus', 'Verse', 'Outro']);
    expect(await focusedId()).toBe('ws-lyrics-grip-1');

    key(gripAt(1), { key: 'ArrowUp' });
    await settle();
    expect(blockNames()).toEqual(['Verse', 'Chorus', 'Outro']);
    expect(await focusedId()).toBe('ws-lyrics-grip-0');
  });

  it('does nothing at the first or last block', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    key(gripAt(0), { key: 'ArrowUp' });
    key(gripAt(2), { key: 'ArrowDown' });
    await settle();
    expect(oninput).not.toHaveBeenCalled();
    expect(undoOffered()).toBe(false);
  });

  it('leaves the arrow keys with a modifier, other keys, and the words of a block alone', async () => {
    const oninput = vi.fn();
    await mountSong({ value: `Words\n\n${THREE}`, oninput });
    for (const init of [{ key: 'ArrowDown', altKey: true }, { key: 'ArrowDown', shiftKey: true }, { key: 'ArrowDown', ctrlKey: true }, { key: 'ArrowDown', metaKey: true }, { key: 'Enter' }]) {
      expect(key(gripAt(0), init).defaultPrevented).toBe(false);
    }
    for (const words of [document.getElementById('ws-lyrics-block-1')!, document.getElementById('ws-lyrics')!]) {
      for (const init of [{ key: 'ArrowUp', altKey: true }, { key: 'ArrowDown', altKey: true }, { key: 'ArrowUp' }, { key: 'ArrowDown' }]) key(words, init);
    }
    await settle();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('keeps Move up and Move down in the ⋯ menu', async () => {
    await mountSong({ value: THREE });
    await click(document.getElementById('ws-lyrics-actions-1'));
    await click(document.querySelector('[data-action="song-move-down"]'));
    expect(blockNames()).toEqual(['Verse', 'Outro', 'Chorus']);
  });
});

describe('SongBlocks: Undo after a structural edit', () => {
  const key = (node: Element, init: KeyboardEventInit): void => {
    node.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }));
  };
  const choose = async (button: string, action: string) => {
    await click(document.getElementById(button));
    await click(document.querySelector(`[data-action="${action}"]`));
  };

  it('takes back a key move from the Lyrics head, and names the section it moved', async () => {
    await mountSong({ value: THREE });
    gripAt(0).focus();
    key(gripAt(0), { key: 'ArrowDown' });
    await settle();

    expect(undoKind()).toBe('move');
    expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'move', name: 'Verse' }));

    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(undoOffered()).toBe(false);
    expect(await focusedId()).toBe('ws-lyrics-grip-0');
  });

  it('takes back a drag, and gives the focus back to the grip it was dragged by', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', 10);
    pointer(gripAt(2), 'pointerup', 'touch', 10);
    await settle();
    expect(undoKind()).toBe('move');

    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-grip-2');
  });

  it('takes back a move from the ⋯ menu, and gives the focus back to that ⋯', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-1', 'song-move-up');
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-actions-1');
  });

  it('takes back a copy, and gives the focus back to the ⋯ it was made from', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-1', 'song-duplicate');
    expect(blockNames()).toEqual(['Verse', 'Chorus', 'Chorus', 'Outro']);
    expect(undoKind()).toBe('duplicate');
    expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'duplicate', name: 'Chorus' }));
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-actions-1');
  });

  it('takes back an added section, from the Add row or a menu, with the focus back where each started', async () => {
    await mountSong({ value: THREE });
    await click(target.querySelector('[data-action="song-add-bridge"]'));
    expect(blockNames()).toEqual(['Verse', 'Chorus', 'Outro', 'Bridge']);
    expect(undoKind()).toBe('add');
    expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'add', name: 'Bridge' }));
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-add-more');

    await choose('ws-lyrics-actions-0', 'song-add-below');
    await click(document.querySelector('[data-action="song-section-solo"]'));
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-actions-0');

    await click(document.getElementById('ws-lyrics-actions-0'));
    await click(document.querySelector('[data-action="song-add-above"]'));
    await click(document.querySelector('[data-action="song-above-intro"]'));
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-actions-0');

    await click(document.getElementById('ws-lyrics-add-more'));
    await click(document.querySelector('[data-action="song-section-solo"]'));
    await click(undoButton());
    expect(await focusedId()).toBe('ws-lyrics-add-more');
  });

  it('takes back a section added at a gap, and Undo focuses the + it was added from', async () => {
    await mountSong({ value: THREE });
    await click(document.getElementById('ws-lyrics-insert-2'));
    await click(document.querySelector('[data-action="song-section-bridge"]'));

    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-insert-2');
  });

  it('takes back a removed section, with or without words, with the focus on its ⋯', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-1', 'song-remove');
    expect(blockNames()).toEqual(['Verse', 'Outro']);
    expect(undoKind()).toBe('remove');
    expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'remove', name: 'Chorus' }));
    await click(undoButton());
    expect(props.value).toBe(THREE);
    expect(await focusedId()).toBe('ws-lyrics-actions-1');

    await remount({ value: '[Verse]\nla\n\n[Chorus]\n\n[Outro]\nbye' });
    await choose('ws-lyrics-actions-1', 'song-remove');
    expect(undoKind()).toBe('remove');
    await click(undoButton());
    expect(props.value).toBe('[Verse]\nla\n\n[Chorus]\n\n[Outro]\nbye');
  });

  it('takes back the last block removed, and after the last block of all the focus is on the empty lyrics field', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-2', 'song-remove');
    await click(undoButton());
    expect(props.value).toBe(THREE);

    await remount({ value: '[Verse]\nla' });
    await choose('ws-lyrics-actions-0', 'song-remove');
    expect(props.value).toBe('');
    expect(await focusedId()).toBe('ws-lyrics');
    expect(undoOffered()).toBe(true);

    await click(undoButton());
    expect(props.value).toBe('[Verse]\nla');
    expect(await focusedId()).toBe('ws-lyrics-actions-0');
  });

  it('takes back one edit at a time: a new edit replaces the one before', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    await choose('ws-lyrics-actions-2', 'song-move-down');
    expect(undoKind()).toBe('move');
  });

  it('is forgotten on the first text that differs, and never comes back with the same text', async () => {
    await mountSong({ value: THREE });
    gripAt(0).focus();
    key(gripAt(0), { key: 'ArrowDown' });
    await settle();
    const moved = props.value;
    expect(undoOffered()).toBe(true);

    // Typing, from anywhere, ends it; so does a text that arrives from outside (a version step, a helper's result).
    props.value = `${moved}!`;
    await settle();
    expect(undoOffered()).toBe(false);
    props.value = moved;
    await settle();
    expect(undoOffered()).toBe(false);
  });

  it('is forgotten when the words of a block are typed in', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    const words = document.getElementById('ws-lyrics-block-0') as HTMLTextAreaElement;
    words.value = 'la la';
    words.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    expect(undoOffered()).toBe(false);
  });

  it('is forgotten by a text that arrives from outside', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    expect(undoOffered()).toBe(true);
    props.value = '[Other]\nwords';
    await settle();
    expect(undoOffered()).toBe(false);
  });

  describe('after a rename', () => {
    it('takes back a rename from the name menu, giving the name back with the focus on its name button', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-type-1', 'song-section-bridge');
      expect(props.value).toBe('[Verse]\nla\n\n[Bridge]\nhey\n\n[Outro]\nbye');
      expect(undoKind()).toBe('rename');
      expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'rename', name: 'Chorus' }));

      await click(undoButton());
      expect(props.value).toBe(THREE);
      expect(undoOffered()).toBe(false);
      expect(await focusedId()).toBe('ws-lyrics-type-1');
    });

    it('does the same after "Other name…", and replaces an earlier edit', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      expect(undoKind()).toBe('duplicate');

      await choose('ws-lyrics-type-2', 'song-section-custom');
      const input = document.getElementById('ws-lyrics-name-2') as HTMLInputElement;
      input.value = 'Hook';
      input.dispatchEvent(new Event('blur'));
      await settle();
      expect(undoKind()).toBe('rename');

      await click(undoButton());
      expect(props.value).toBe('[Verse]\nla\n\n[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye');
      expect(await focusedId()).toBe('ws-lyrics-type-2');
    });

    it('records nothing for the same name, an empty name or Escape, and leaves an earlier edit as it was', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-type-1', 'song-section-chorus');
      expect(undoOffered()).toBe(false);

      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const label = undoButton()?.getAttribute('aria-label');
      await choose('ws-lyrics-type-2', 'song-section-chorus');
      expect(undoKind()).toBe('duplicate');
      expect(undoButton()?.getAttribute('aria-label')).toBe(label);

      await choose('ws-lyrics-type-2', 'song-section-custom');
      let input = document.getElementById('ws-lyrics-name-2') as HTMLInputElement;
      input.value = '  ';
      input.dispatchEvent(new Event('blur'));
      await settle();
      expect(undoButton()?.getAttribute('aria-label')).toBe(label);

      await choose('ws-lyrics-type-2', 'song-section-custom');
      input = document.getElementById('ws-lyrics-name-2') as HTMLInputElement;
      input.value = 'Hook';
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await settle();
      expect(undoButton()?.getAttribute('aria-label')).toBe(label);
    });

    it('cannot be undone while the helper writes', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-type-1', 'song-section-bridge');
      props.busy = 'song';
      await settle();
      expect(undoButton()?.disabled).toBe(true);
    });
  });

  describe('where the focus goes after a rename', () => {
    const openRename = async (index: number) => {
      await click(document.getElementById(`ws-lyrics-type-${index}`));
      await click(document.querySelector('[data-action="song-section-custom"]'));
      return document.getElementById(`ws-lyrics-name-${index}`) as HTMLInputElement;
    };

    it('stays on the name button after a pick from the menu, whether or not the name changed', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-type-1', 'song-section-bridge');
      expect(props.value).toBe('[Verse]\nla\n\n[Bridge]\nhey\n\n[Outro]\nbye');
      expect(await focusedId()).toBe('ws-lyrics-type-1');

      document.getElementById('ws-lyrics-add-more')?.focus();
      await choose('ws-lyrics-type-1', 'song-section-bridge');
      expect(props.value).toBe('[Verse]\nla\n\n[Bridge]\nhey\n\n[Outro]\nbye');
      expect(await focusedId()).toBe('ws-lyrics-type-1');
    });

    it('gives the name button the focus when Enter or Escape ends Other name…', async () => {
      await mountSong({ value: THREE });
      let input = await openRename(1);
      input.value = 'Hook';
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      await settle();
      expect(props.value).toBe('[Verse]\nla\n\n[Hook]\nhey\n\n[Outro]\nbye');
      expect(await focusedId()).toBe('ws-lyrics-type-1');

      input = await openRename(2);
      input.value = 'Coda';
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await settle();
      expect(props.value).toBe('[Verse]\nla\n\n[Hook]\nhey\n\n[Outro]\nbye');
      expect(await focusedId()).toBe('ws-lyrics-type-2');
    });

    it.each([
      ['the words of a section', 'ws-lyrics-block-0'],
      ['another control', 'ws-lyrics-add-more'],
    ])('leaves the focus where a click or Tab took it, in %s, and still renames', async (_name, id) => {
      await mountSong({ value: THREE });
      const input = await openRename(1);
      expect(document.activeElement).toBe(input);
      input.value = 'Hook';
      document.getElementById(id)?.focus();
      await settle();
      await new Promise((resolve) => setTimeout(resolve, 5));
      expect(props.value).toBe('[Verse]\nla\n\n[Hook]\nhey\n\n[Outro]\nbye');
      expect(document.activeElement?.id).toBe(id);
    });
  });

  it('keeps the pending edit across the view switch, writing nothing; typing in the text view forgets it', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, oninput });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    oninput.mockClear();
    props.asText = true;
    await settle();
    expect(undoButton()).not.toBeNull();
    props.asText = false;
    await settle();
    expect(undoOffered()).toBe(true);
    expect(oninput).not.toHaveBeenCalled();

    props.asText = true;
    await settle();
    const text = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
    text.value = `${props.value}\nmore`;
    text.dispatchEvent(new Event('input', { bubbles: true }));
    props.asText = false;
    await settle();
    expect(undoOffered()).toBe(false);
  });

  it('puts nothing between the blocks to report an edit, and shows no message', async () => {
    await mountSong({ value: THREE });
    const sections = () => target.querySelector('[data-testid="song-block"]')!.parentElement!;
    const childrenOfList = () => Array.from(sections().children, (node) => node.getAttribute('data-testid'));
    const before = childrenOfList();
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    expect(childrenOfList()).toEqual(['song-block', 'song-block', 'song-block', 'song-block']);
    expect(before).toEqual(['song-block', 'song-block', 'song-block']);
    expect(sections().nextElementSibling?.getAttribute('data-testid')).toBe('song-add-row');
    expect(target.querySelector('[role="status"], [role="alert"]')).toBeNull();
    await click(undoButton());
    expect(childrenOfList()).toEqual(before);
  });

  describe('the Undo button in the Lyrics head', () => {
    it('is the first control of the head, before Edit as text, with the id it always had', async () => {
      await mountSong({ value: THREE });
      const button = undoButton()!;
      expect(button.closest('[data-sticky-head]')).not.toBeNull();
      expect(button.nextElementSibling).toBe(switchButton());
      expect(button.getAttribute('aria-keyshortcuts')).toMatch(/^(Control|Meta)\+Z$/);
    });

    it('is there but off with nothing to undo, and names what it would undo once there is something', async () => {
      await mountSong({ value: THREE });
      expect(undoButton()?.disabled).toBe(true);
      expect(undoKind()).toBeNull();

      await choose('ws-lyrics-actions-1', 'song-move-down');
      expect(undoButton()?.disabled).toBe(false);
      expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'move', name: 'Chorus' }));
      expect(undoKind()).toBe('move');

      await click(undoButton());
      expect(undoButton()?.disabled).toBe(true);
      expect(undoKind()).toBeNull();
    });

    it('goes off the moment the helper starts, with the plain label, and comes back if it stops without writing', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-1', 'song-move-down');
      props.busy = 'song';
      await settle();
      expect(undoButton()?.disabled).toBe(true);
      expect(undoKind()).toBeNull();

      props.busy = null;
      await settle();
      expect(undoButton()?.disabled).toBe(false);
      expect(undoKind()).toBe('move');
      expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'move', name: 'Chorus' }));
    });

    it('sits in a head that is marked as the one that sticks, and only one, whose height the box publishes for its sections to stay clear of', async () => {
      await mountSong({ value: THREE });
      expect(target.querySelectorAll('[data-sticky-head]')).toHaveLength(1);
      expect(box().style.getPropertyValue('--song-head-h')).toMatch(/^\d+px$/);
    });
  });

  describe('Ctrl and ⌘ with Z', () => {
    const press = (node: Element, init: KeyboardEventInit = {}): KeyboardEvent => {
      const event = new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, bubbles: true, cancelable: true, ...init });
      node.dispatchEvent(event);
      return event;
    };
    const words = () => document.getElementById('ws-lyrics-block-0') as HTMLTextAreaElement;

    it('takes back the pending edit from a field, a button or the head, and keeps the browser from also undoing', async () => {
      for (const from of [() => words(), () => gripAt(1), () => switchButton()]) {
        await remount({ value: THREE });
        await choose('ws-lyrics-actions-0', 'song-duplicate');
        const event = press(from());
        await settle();
        expect(event.defaultPrevented).toBe(true);
        expect(props.value).toBe(THREE);
        expect(undoOffered()).toBe(false);
      }
    });

    it('takes ⌘ with Z as well', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      expect(press(words(), { ctrlKey: false, metaKey: true }).defaultPrevented).toBe(true);
      await settle();
      expect(props.value).toBe(THREE);
    });

    it('gives the focus back to where the edit was made', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-1', 'song-duplicate');
      press(words());
      expect(await focusedId()).toBe('ws-lyrics-actions-1');
    });

    it('leaves the key alone with nothing pending, so a field keeps its own undo', async () => {
      await mountSong({ value: THREE });
      const event = press(words());
      await settle();
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(THREE);
    });

    it('leaves the key alone after typing, which ends the pending edit', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const area = words();
      area.value = 'la la';
      area.dispatchEvent(new Event('input', { bubbles: true }));
      await settle();
      const typed = props.value;

      const event = press(words());
      await settle();
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(typed);
    });

    it('leaves Shift, Alt and other keys alone', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const edited = props.value;
      for (const init of [{ shiftKey: true }, { altKey: true }, { ctrlKey: false }, { key: 'y' }]) {
        expect(press(words(), init).defaultPrevented).toBe(false);
      }
      await settle();
      expect(props.value).toBe(edited);
      expect(undoOffered()).toBe(true);
    });

    it('leaves the key alone outside the Lyrics box', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const edited = props.value;
      const outside = document.createElement('textarea');
      document.body.appendChild(outside);
      expect(press(outside).defaultPrevented).toBe(false);
      expect(press(document.body).defaultPrevented).toBe(false);
      await settle();
      expect(props.value).toBe(edited);
    });

    it('leaves the key alone while the helper writes', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const edited = props.value;
      props.busy = 'song';
      await settle();
      const event = press(words());
      await settle();
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(edited);
    });

    it('does nothing in the text view with nothing pending', async () => {
      await mountSong({ value: THREE, asText: true });
      expect(press(document.getElementById('ws-lyrics')!).defaultPrevented).toBe(false);
    });
  });

  describe('the announcement of an edit', () => {
    const announcer = () => target.querySelector('[data-testid="song-announcer"]') as HTMLElement;
    const said = async (): Promise<string> => {
      await new Promise((resolve) => setTimeout(resolve, 60));
      return announcer().textContent ?? '';
    };

    it('is one polite region that is in the box from the start and empty', async () => {
      await mountSong({ value: THREE });
      expect(target.querySelectorAll('[data-testid="song-announcer"]')).toHaveLength(1);
      expect(announcer().getAttribute('aria-live')).toBe('polite');
      expect(box().contains(announcer())).toBe(true);
      expect(announcer().textContent).toBe('');
    });

    it('says where a moved, added or copied section is, and what a removal or a rename did', async () => {
      await mountSong({ value: THREE });
      gripAt(0).focus();
      key(gripAt(0), { key: 'ArrowDown' });
      await settle();
      expect(await said()).toBe(placedMessage('Verse', 'moved', 1, 3));

      await choose('ws-lyrics-actions-0', 'song-duplicate');
      expect(await said()).toBe(placedMessage('Chorus', 'duplicated', 1, 4));

      await click(document.getElementById('ws-lyrics-insert-1'));
      await click(document.querySelector('[data-action="song-section-bridge"]'));
      expect(await said()).toBe(placedMessage('Bridge', 'added', 1, 5));

      await choose('ws-lyrics-actions-1', 'song-remove');
      expect(await said()).toBe(removedMessage('Bridge'));

      await choose('ws-lyrics-type-0', 'song-section-intro');
      expect(await said()).toBe(renamedMessage('Chorus', 'Intro'));
    });

    it('says what Undo took back, and says the same words again for a repeat', async () => {
      await mountSong({ value: THREE });
      await choose('ws-lyrics-actions-1', 'song-move-down');
      await click(undoButton());
      expect(await said()).toBe(undidMessage({ kind: 'move', name: 'Chorus' }));

      await choose('ws-lyrics-actions-1', 'song-move-down');
      await click(undoButton());
      expect(await said()).toBe(undidMessage({ kind: 'move', name: 'Chorus' }));
    });

    it('says nothing for an edit that wrote nothing', async () => {
      await mountSong({ value: THREE });
      gripAt(0).focus();
      key(gripAt(0), { key: 'ArrowUp' });
      await settle();
      expect(await said()).toBe('');
    });
  });
});

describe('SongBlocks: read-only while the lyrics helper writes', () => {
  const controls = () => ['ws-lyrics-as-text', 'ws-lyrics-grip-0', 'ws-lyrics-type-0', 'ws-lyrics-actions-0', 'ws-lyrics-add-more'].map((id) => document.getElementById(id) as HTMLButtonElement);
  const textareas = () => Array.from(target.querySelectorAll('textarea'));

  it('holds nothing still while idle', async () => {
    await mountSong({ value: `Words\n\n${THREE}` });
    expect(target.querySelector('[aria-busy]')).toBeNull();
    expect(textareas().some((area) => area.readOnly)).toBe(false);
    expect(controls().some((control) => control.disabled)).toBe(false);
  });

  it('locks the whole box for a whole-song run, and marks every block and the untitled words busy', async () => {
    await mountSong({ value: `Words\n\n${THREE}`, busy: 'song' });
    expect(textareas().every((area) => area.readOnly)).toBe(true);
    expect(controls().every((control) => control.disabled)).toBe(true);
    for (const button of target.querySelectorAll<HTMLButtonElement>('[data-action^="song-add-"]')) expect(button.disabled).toBe(true);
    expect(target.querySelector('[data-testid="song-lead"]')?.getAttribute('aria-busy')).toBe('true');
    expect(Array.from(target.querySelectorAll('[data-testid="song-block"]')).every((block) => block.getAttribute('aria-busy') === 'true')).toBe(true);
    const plusses = Array.from(target.querySelectorAll<HTMLButtonElement>('[data-testid="song-gap"]'));
    expect(plusses).toHaveLength(3);
    expect(plusses.every((plus) => plus.disabled)).toBe(true);
  });

  it('marks only the section a section run writes, and locks the rest of the box all the same', async () => {
    await mountSong({ value: `Words\n\n${THREE}`, busy: 1 });
    const marked = Array.from(target.querySelectorAll('[data-testid="song-block"]')).map((block) => block.getAttribute('aria-busy'));
    expect(marked).toEqual([null, 'true', null]);
    expect(target.querySelector('[data-testid="song-lead"]')?.hasAttribute('aria-busy')).toBe(false);
    expect(textareas().every((area) => area.readOnly)).toBe(true);
    expect(controls().every((control) => control.disabled)).toBe(true);
  });

  it('locks the text view and marks it busy', async () => {
    await mountSong({ value: THREE, asText: true, busy: 1 });
    const text = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
    expect(text.readOnly).toBe(true);
    expect(text.getAttribute('aria-busy')).toBe('true');
    expect((document.getElementById('ws-lyrics-as-text') as HTMLButtonElement).disabled).toBe(true);
  });

  it('is free again, with no busy mark left, when the run ends', async () => {
    await mountSong({ value: THREE, busy: 'song' });
    props.busy = null;
    await settle();
    expect(target.querySelector('[aria-busy]')).toBeNull();
    expect(textareas().some((area) => area.readOnly)).toBe(false);
    expect(controls().some((control) => control.disabled)).toBe(false);
    expect(target.querySelectorAll('[data-testid="song-gap"]')).toHaveLength(3);
  });

  it('writes nothing from a dispatched input event, in a block, in the untitled words or in the text view', async () => {
    const oninput = vi.fn();
    await mountSong({ value: `Words\n\n${THREE}`, busy: 'song', oninput });
    for (const area of textareas()) {
      area.value = `${area.value}!`;
      area.dispatchEvent(new Event('input', { bubbles: true }));
    }
    await settle();
    expect(oninput).not.toHaveBeenCalled();

    await remount({ value: THREE, asText: true, busy: 'song', oninput });
    const text = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
    text.value = 'changed';
    text.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('lets no drag start, and no key move a block', async () => {
    const oninput = vi.fn();
    await mountSong({ value: THREE, busy: 0, oninput });
    layOut();
    pointer(gripAt(0), 'pointerdown', 'touch', 20);
    pointer(gripAt(0), 'pointermove', 'touch', 20 + 9);
    expect(target.querySelector('[data-dragging]')).toBeNull();
    pointer(gripAt(0), 'pointermove', 'touch', 150);
    pointer(gripAt(0), 'pointerup', 'touch', 150);
    gripAt(0).dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
    await settle();
    expect(oninput).not.toHaveBeenCalled();
  });

  it('disables Undo while the helper writes, and ends the edit when its answer lands', async () => {
    await mountSong({ value: THREE });
    await click(document.getElementById('ws-lyrics-actions-0'));
    await click(document.querySelector('[data-action="song-duplicate"]'));
    expect(undoButton()?.disabled).toBe(false);

    props.busy = 'song';
    await settle();
    expect(undoButton()?.disabled).toBe(true);
    const before = props.value;
    undoButton()?.click();
    await settle();
    expect(props.value).toBe(before);

    props.value = '[Verse]\nthe answer';
    props.busy = null;
    await settle();
    expect(undoOffered()).toBe(false);
  });
});

describe('SongBlocks: naming the untitled words', () => {
  const nameButton = () => document.getElementById('ws-lyrics-name-lead') as HTMLButtonElement | null;
  const nameOptions = () => Array.from(document.querySelectorAll('[role="menu"] [data-action]')).map((item) => item.getAttribute('data-action'));

  it('gives untitled words a Name this section button, and the empty box and the words of a tagged song none', async () => {
    await mountSong({ value: 'la la\n\n[Chorus]\nhey' });
    expect(nameButton()).not.toBeNull();
    expect(nameButton()?.getAttribute('aria-haspopup')).toBe('menu');
    expect(nameButton()?.getAttribute('aria-expanded')).toBe('false');
    expect(target.querySelector('[data-testid="song-lead"]')?.contains(nameButton())).toBe(true);

    await remount({ value: '' });
    expect(target.querySelector('[data-testid="song-lead"]')).not.toBeNull();
    expect(nameButton()).toBeNull();

    await remount({ value: THREE });
    expect(target.querySelector('[data-testid="song-lead"]')).toBeNull();
    expect(nameButton()).toBeNull();
  });

  it('has none in the text view', async () => {
    await mountSong({ value: 'la la', asText: true });
    expect(nameButton()).toBeNull();
  });

  it('opens the standard section names only', async () => {
    await mountSong({ value: 'la la' });
    await click(nameButton());
    expect(nameButton()?.getAttribute('aria-expanded')).toBe('true');
    expect(nameOptions()).toEqual(['Intro', 'Verse', 'Pre-Chorus', 'Chorus', 'Post-Chorus', 'Bridge', 'Solo', 'Instrumental', 'Outro'].map((name) => `song-section-${name.toLowerCase()}`));
    expect(document.querySelector('[data-action="song-section-custom"]')).toBeNull();
  });

  it('writes one tag line above the words, focuses the new name, and offers Undo', async () => {
    const oninput = vi.fn();
    await mountSong({ value: 'la la\n\n[Chorus]\nhey', oninput });
    await click(nameButton());
    await click(document.querySelector('[data-action="song-section-verse"]'));
    expect(oninput).toHaveBeenCalledExactlyOnceWith('[Verse]\nla la\n\n[Chorus]\nhey');
    expect(blockNames()).toEqual(['Verse', 'Chorus']);
    expect(target.querySelector('[data-testid="song-lead"]')).toBeNull();
    expect(await focusedId()).toBe('ws-lyrics-type-0');
    expect(undoKind()).toBe('name');
    expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'name', name: 'Verse' }));
  });

  it('names the only block when the words had no section after them', async () => {
    await mountSong({ value: 'la la' });
    await click(nameButton());
    await click(document.querySelector('[data-action="song-section-chorus"]'));
    expect(props.value).toBe('[Chorus]\nla la');
  });

  it('takes the naming back with Undo, brings the untitled words back and focuses Name this section', async () => {
    const text = 'la la\n\n\n[Chorus]\nhey\n\n';
    await mountSong({ value: text });
    await click(nameButton());
    await click(document.querySelector('[data-action="song-section-bridge"]'));
    await click(undoButton());
    expect(props.value).toBe(text);
    expect(undoOffered()).toBe(false);
    expect(target.querySelector('[data-testid="song-lead"]')).not.toBeNull();
    expect(await focusedId()).toBe('ws-lyrics-name-lead');
  });

  it('forgets the edit on the first different text', async () => {
    await mountSong({ value: 'la la' });
    await click(nameButton());
    await click(document.querySelector('[data-action="song-section-verse"]'));
    expect(undoOffered()).toBe(true);
    props.value = '[Verse]\nsomething else';
    await settle();
    expect(undoOffered()).toBe(false);
  });

  it('is disabled while the helper writes and writes nothing then', async () => {
    const oninput = vi.fn();
    await mountSong({ value: 'la la\n\n[Chorus]\nhey', busy: 'song', oninput });
    expect(nameButton()?.disabled).toBe(true);
    nameButton()?.click();
    await settle();
    expect(document.querySelector('[role="menu"]')).toBeNull();
    expect(oninput).not.toHaveBeenCalled();

    props.busy = null;
    await settle();
    expect(nameButton()?.disabled).toBe(false);
  });

  describe('byte for byte', () => {
    const pick = async (name: string) => {
      await click(nameButton());
      await click(document.querySelector(`[data-action="song-section-${name.toLowerCase()}"]`));
    };

    it.each([
      ['no blank line before the first tag', 'la\n[Chorus]\nhey'],
      ['several blank lines before the first tag', 'la\n\n\n\n[Chorus]\nhey\n\n'],
      ['paragraphs inside the words', 'one\n\ntwo\n\n[Chorus]\nhey'],
      ['words only, with a trailing newline', 'la la\n'],
      ['words only, without one', 'la la'],
      ['CRLF line ends', 'la\r\nla\r\n\r\n[Chorus]\r\nhey\r\n'],
    ])('writes the text with one tag line above it and Undo writes the original back: %s', async (_name, text) => {
      const written: string[] = [];
      await mountSong({ value: text, oninput: (next) => written.push(next) });
      await pick('Verse');
      expect(written).toEqual([`[Verse]\n${text.replace(/\r\n/g, '\n')}`]);
      expect(undoKind()).toBe('name');

      await click(undoButton());
      expect(written).toHaveLength(2);
      expect(written[1]).toBe(text);
      expect(props.value).toBe(text);
      expect(target.querySelector('[data-testid="song-lead"]')).not.toBeNull();
      expect(nameButton()).not.toBeNull();
    });

    it('can name the same words again after Undo, and the head is back each time', async () => {
      await mountSong({ value: 'la\n\n[Chorus]\nhey' });
      await pick('Verse');
      await click(undoButton());
      await pick('Bridge');
      expect(props.value).toBe('[Bridge]\nla\n\n[Chorus]\nhey');
      expect(undoKind()).toBe('name');
      expect(undoButton()?.getAttribute('aria-label')).toBe(undoLabel({ kind: 'name', name: 'Bridge' }));
      await click(undoButton());
      expect(props.value).toBe('la\n\n[Chorus]\nhey');
      expect(nameButton()).not.toBeNull();
    });
  });

  describe('beside the + marks and the Undo button', () => {
    const gaps = () => Array.from(target.querySelectorAll<HTMLElement>('[data-testid="song-gap"]'));

    it('has a + above the first block while untitled words stand above it, and after naming too', async () => {
      await mountSong({ value: 'la\n\n[Chorus]\nhey\n\n[Outro]\nbye' });
      expect(gaps().map((gap) => gap.getAttribute('data-gap'))).toEqual(['0', '1']);
      expect(target.querySelector('[data-testid="song-lead"] [data-testid="song-gap"]')).toBeNull();

      await click(nameButton());
      await click(document.querySelector('[data-action="song-section-verse"]'));
      expect(blockNames()).toEqual(['Verse', 'Chorus', 'Outro']);
      expect(gaps().map((gap) => gap.getAttribute('data-gap'))).toEqual(['0', '1', '2']);
    });

    it('lets the named block move, be copied and be removed like any other, each replacing the pending edit', async () => {
      await mountSong({ value: 'la\n\n[Chorus]\nhey\n\n[Outro]\nbye' });
      await click(nameButton());
      await click(document.querySelector('[data-action="song-section-verse"]'));

      await click(document.getElementById('ws-lyrics-actions-0'));
      await click(document.querySelector('[data-action="song-move-down"]'));
      expect(blockNames()).toEqual(['Chorus', 'Verse', 'Outro']);
      expect(undoKind()).toBe('move');

      await click(undoButton());
      expect(props.value).toBe('[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye');

      await click(document.getElementById('ws-lyrics-actions-0'));
      await click(document.querySelector('[data-action="song-duplicate"]'));
      expect(blockNames()).toEqual(['Verse', 'Verse', 'Chorus', 'Outro']);
      expect(undoKind()).toBe('duplicate');
      await click(undoButton());

      await click(document.getElementById('ws-lyrics-actions-0'));
      await click(document.querySelector('[data-action="song-remove"]'));
      expect(blockNames()).toEqual(['Chorus', 'Outro']);
      expect(undoKind()).toBe('remove');
      expect(target.querySelector('[data-testid="song-lead"]')).toBeNull();
      await click(undoButton());
      expect(props.value).toBe('[Verse]\nla\n\n[Chorus]\nhey\n\n[Outro]\nbye');
    });

    it('shows the head again on the way back after Undo', async () => {
      await mountSong({ value: 'la\n\n[Chorus]\nhey' });
      await click(nameButton());
      await click(document.querySelector('[data-action="song-section-verse"]'));
      await click(undoButton());
      expect(undoOffered()).toBe(false);
      expect(nameButton()).not.toBeNull();
      props.asText = true;
      await settle();
      expect(nameButton()).toBeNull();
      props.asText = false;
      await settle();
      expect(nameButton()).not.toBeNull();
    });
  });

  describe('with the menu open', () => {
    it('writes nothing for a pick that is made once the helper has started to write', async () => {
      const oninput = vi.fn();
      await mountSong({ value: 'la\n\n[Chorus]\nhey', oninput });
      await click(nameButton());
      expect(document.querySelector('[role="menu"]')).not.toBeNull();

      props.busy = 'song';
      await settle();
      document.querySelector<HTMLElement>('[data-action="song-section-verse"]')?.click();
      await settle();
      expect(oninput).not.toHaveBeenCalled();
      expect(props.value).toBe('la\n\n[Chorus]\nhey');
      expect(undoOffered()).toBe(false);
      expect(target.querySelector('[data-testid="song-lead"]')).not.toBeNull();
    });

    it('does the same for a section run, which locks the box all the same', async () => {
      const oninput = vi.fn();
      await mountSong({ value: 'la\n\n[Chorus]\nhey', oninput });
      await click(nameButton());
      props.busy = 1;
      await settle();
      document.querySelector<HTMLElement>('[data-action="song-section-verse"]')?.click();
      await settle();
      expect(oninput).not.toHaveBeenCalled();
      expect(undoOffered()).toBe(false);
    });

    it('moves the focus into the names when it opens, closes with Escape and gives the focus back to the button', async () => {
      await mountSong({ value: 'la\n\n[Chorus]\nhey' });
      nameButton()?.focus();
      await click(nameButton());
      expect(document.querySelector('[role="menu"]')?.contains(document.activeElement)).toBe(true);
      document.activeElement?.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true }));
      await settle();
      expect(document.activeElement?.getAttribute('data-action')).toBe('song-section-verse');

      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await settle();
      expect(document.querySelector('[role="menu"]')).toBeNull();
      expect(await focusedId()).toBe('ws-lyrics-name-lead');
      expect(props.value).toBe('la\n\n[Chorus]\nhey');
      expect(undoOffered()).toBe(false);
    });

    it('closes by a second press of the button, writing nothing', async () => {
      const oninput = vi.fn();
      await mountSong({ value: 'la', oninput });
      await click(nameButton());
      await click(nameButton());
      expect(document.querySelector('[role="menu"]')).toBeNull();
      expect(nameButton()?.getAttribute('aria-expanded')).toBe('false');
      expect(oninput).not.toHaveBeenCalled();
    });
  });
});

describe('SongBlocks: Undo and Ctrl/⌘+Z on an awkward song', () => {
  /** Untitled words, uneven blank lines, an empty section in the middle, and blank lines at the very end. */
  const AWKWARD = 'la la\n\n\n[Verse]\none\n\n\n\n[Chorus]\n\n[Outro]\nbye\n\n\n';
  const press = (node: Element, init: KeyboardEventInit = {}): KeyboardEvent => {
    const event = new KeyboardEvent('keydown', { key: 'z', ctrlKey: true, bubbles: true, cancelable: true, ...init });
    node.dispatchEvent(event);
    return event;
  };
  const choose = async (button: string, action: string) => {
    await click(document.getElementById(button));
    await click(document.querySelector(`[data-action="${action}"]`));
  };
  const menuPick = (name: string) => click(document.querySelector(`[data-action="song-section-${name}"]`));

  /** Every kind of structural edit, with the control the focus goes back to when it is taken back. */
  const EDITS: [string, string, () => Promise<void>][] = [
    ['a key move', 'ws-lyrics-grip-0', async () => { gripAt(0).focus(); gripAt(0).dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true })); await settle(); }],
    ['a drag', 'ws-lyrics-grip-2', async () => {
      layOut();
      pointer(gripAt(2), 'pointerdown', 'touch', 220);
      pointer(gripAt(2), 'pointermove', 'touch', 10);
      pointer(gripAt(2), 'pointerup', 'touch', 10);
      await settle();
    }],
    ['a move up from the menu', 'ws-lyrics-actions-1', () => choose('ws-lyrics-actions-1', 'song-move-up')],
    ['a move down from the menu', 'ws-lyrics-actions-0', () => choose('ws-lyrics-actions-0', 'song-move-down')],
    ['a copy of a section with words', 'ws-lyrics-actions-0', () => choose('ws-lyrics-actions-0', 'song-duplicate')],
    ['a copy of the empty section', 'ws-lyrics-actions-1', () => choose('ws-lyrics-actions-1', 'song-duplicate')],
    ['an add from the + above the first section', 'ws-lyrics-insert-0', async () => { await click(document.getElementById('ws-lyrics-insert-0')); await menuPick('bridge'); }],
    ['an add from the + in the middle', 'ws-lyrics-insert-1', async () => { await click(document.getElementById('ws-lyrics-insert-1')); await menuPick('bridge'); }],
    ['an add from the + above the last section', 'ws-lyrics-insert-2', async () => { await click(document.getElementById('ws-lyrics-insert-2')); await menuPick('bridge'); }],
    ['an add from the Add row', 'ws-lyrics-add-more', () => click(target.querySelector('[data-action="song-add-bridge"]'))],
    ['an add from the Add row\'s More menu', 'ws-lyrics-add-more', async () => { await click(document.getElementById('ws-lyrics-add-more')); await menuPick('solo'); }],
    ['an add below the last section from its ⋯', 'ws-lyrics-actions-2', async () => { await click(document.getElementById('ws-lyrics-actions-2')); await click(document.querySelector('[data-action="song-add-below"]')); await menuPick('bridge'); }],
    ['an add above the first section from its ⋯', 'ws-lyrics-actions-0', async () => { await click(document.getElementById('ws-lyrics-actions-0')); await click(document.querySelector('[data-action="song-add-above"]')); await click(document.querySelector('[data-action="song-above-intro"]')); }],
    ['a rename from the menu', 'ws-lyrics-type-1', () => choose('ws-lyrics-type-1', 'song-section-bridge')],
    ['a rename by Other name…', 'ws-lyrics-type-0', async () => {
      await choose('ws-lyrics-type-0', 'song-section-custom');
      const input = document.getElementById('ws-lyrics-name-0') as HTMLInputElement;
      input.value = 'Hook';
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      await settle();
    }],
    ['the removal of a section with words', 'ws-lyrics-actions-0', () => choose('ws-lyrics-actions-0', 'song-remove')],
    ['the removal of the empty section', 'ws-lyrics-actions-1', () => choose('ws-lyrics-actions-1', 'song-remove')],
    ['the removal of the last section, with blank lines after it', 'ws-lyrics-actions-2', () => choose('ws-lyrics-actions-2', 'song-remove')],
    ['the naming of the untitled words', 'ws-lyrics-name-lead', async () => { await click(document.getElementById('ws-lyrics-name-lead')); await menuPick('intro'); }],
  ];

  it.each(EDITS)('writes the text back byte for byte through the button, once, with the focus back where it was made: %s', async (_name, returnTo, edit) => {
    const written: string[] = [];
    await mountSong({ value: AWKWARD, oninput: (text) => written.push(text) });
    await edit();
    expect(props.value).not.toBe(AWKWARD);
    expect(undoOffered()).toBe(true);

    await click(undoButton());
    expect(props.value).toBe(AWKWARD);
    expect(undoOffered()).toBe(false);
    expect(await focusedId()).toBe(returnTo);

    // One step only: the button is off and a second press of the key leaves the field its own undo.
    const writes = written.length;
    await click(undoButton());
    const event = press(document.getElementById('ws-lyrics-block-0')!);
    await settle();
    expect(event.defaultPrevented).toBe(false);
    expect(written).toHaveLength(writes);
    expect(props.value).toBe(AWKWARD);
  });

  it.each(EDITS)('does the same through Ctrl+Z, from the words of a section: %s', async (_name, returnTo, edit) => {
    await mountSong({ value: AWKWARD });
    await edit();
    expect(props.value).not.toBe(AWKWARD);

    const event = press(document.getElementById('ws-lyrics-block-0')!);
    await settle();
    expect(event.defaultPrevented).toBe(true);
    expect(props.value).toBe(AWKWARD);
    expect(await focusedId()).toBe(returnTo);

    const again = press(document.getElementById('ws-lyrics-block-0')!);
    expect(again.defaultPrevented).toBe(false);
  });

  it('holds one edit only: after a second edit Undo gives back that one, and the first is not offered again', async () => {
    await mountSong({ value: AWKWARD });
    await choose('ws-lyrics-actions-0', 'song-duplicate');
    const afterCopy = props.value;
    await choose('ws-lyrics-actions-1', 'song-remove');
    press(document.getElementById('ws-lyrics-block-0')!);
    await settle();
    expect(props.value).toBe(afterCopy);
    // The copy is not offered back: only the last edit is held.
    expect(undoOffered()).toBe(false);
  });

  describe('Ctrl+Z from every place in the box that can take the focus', () => {
    const places: [string, string][] = [
      ['the Name this section button', 'ws-lyrics-name-lead'],
      ['the untitled words', 'ws-lyrics'],
      ['a grip', 'ws-lyrics-grip-1'],
      ['a section name', 'ws-lyrics-type-1'],
      ['a ⋯ button', 'ws-lyrics-actions-1'],
      ['the words of a section', 'ws-lyrics-block-1'],
      ['a + (focused from code)', 'ws-lyrics-insert-1'],
      ['the Add row\'s More', 'ws-lyrics-add-more'],
      ['Edit as text', 'ws-lyrics-as-text'],
      ['the Undo button', 'ws-lyrics-undo'],
    ];

    it.each(places)('takes back the pending edit from %s', async (_name, id) => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const from = document.getElementById(id) as HTMLElement;
      from.focus();
      const event = press(document.activeElement ?? from);
      await settle();
      expect(event.defaultPrevented).toBe(true);
      expect(props.value).toBe(AWKWARD);
    });

    it('takes back the pending edit from a button of the Add row', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const quick = target.querySelector('[data-action="song-add-verse"]') as HTMLElement;
      quick.focus();
      expect(press(quick).defaultPrevented).toBe(true);
      await settle();
      expect(props.value).toBe(AWKWARD);
    });

    it('leaves the key to the Other name… field: it keeps its own undo, the pending edit stays, and nothing is renamed', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-2', 'song-duplicate');
      const written = props.value;
      await choose('ws-lyrics-type-0', 'song-section-custom');
      const input = document.getElementById('ws-lyrics-name-0') as HTMLInputElement;
      input.value = 'Hook';
      const event = press(input);
      await settle();
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(written);
      expect(props.value).not.toContain('[Hook]');
      expect(undoOffered()).toBe(true);
      expect(document.getElementById('ws-lyrics-name-0')).toBe(input);
      expect(document.activeElement).toBe(input);
    });

    it('takes back the pending edit from the text view, which keeps it across the switch', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      props.asText = true;
      await settle();
      const text = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
      text.focus();
      const event = press(text);
      await settle();
      expect(event.defaultPrevented).toBe(true);
      expect(props.value).toBe(AWKWARD);
      expect(text.value).toBe(AWKWARD);
    });
  });

  describe('never takes a keystroke it should not', () => {
    it.each([
      ['the untitled words', 'ws-lyrics'],
      ['the words of a section', 'ws-lyrics-block-1'],
    ])('leaves the key to %s after one character was typed there', async (_name, id) => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const field = document.getElementById(id) as HTMLTextAreaElement;
      field.focus();
      field.value = `${field.value}!`;
      field.dispatchEvent(new Event('input', { bubbles: true }));
      await settle();
      const typed = props.value;
      expect(undoOffered()).toBe(false);

      const event = press(field);
      await settle();
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(typed);
    });

    it('leaves the key to the text view after one character was typed there', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      props.asText = true;
      await settle();
      const text = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
      text.value = `${text.value}!`;
      text.dispatchEvent(new Event('input', { bubbles: true }));
      await settle();
      const typed = props.value;

      const event = press(text);
      await settle();
      expect(event.defaultPrevented).toBe(false);
      expect(props.value).toBe(typed);
    });

    it('leaves the key to every other box and to the page, whatever is pending', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const edited = props.value;
      for (const tag of ['textarea', 'input', 'button']) {
        const outside = document.createElement(tag);
        document.body.appendChild(outside);
        outside.focus();
        expect(press(outside).defaultPrevented).toBe(false);
        expect(press(outside, { metaKey: true, ctrlKey: false }).defaultPrevented).toBe(false);
      }
      await settle();
      expect(props.value).toBe(edited);
      expect(undoOffered()).toBe(true);
    });

    it('leaves the key alone with Shift or Alt, and does not take Ctrl+Y, from a grip too', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      for (const init of [{ shiftKey: true }, { altKey: true }, { key: 'y' }, { ctrlKey: false }]) {
        expect(press(gripAt(1), init).defaultPrevented).toBe(false);
      }
      expect(undoOffered()).toBe(true);
    });

    it('does not take the key while locked from any place in the box, and takes it again when the helper ends without writing', async () => {
      await mountSong({ value: AWKWARD });
      await choose('ws-lyrics-actions-0', 'song-duplicate');
      const edited = props.value;
      props.busy = 'song';
      await settle();
      for (const id of ['ws-lyrics-block-0', 'ws-lyrics-grip-0', 'ws-lyrics-insert-1', 'ws-lyrics-as-text']) {
        expect(press(document.getElementById(id)!).defaultPrevented).toBe(false);
      }
      expect(props.value).toBe(edited);

      props.busy = null;
      await settle();
      expect(press(document.getElementById('ws-lyrics-block-0')!).defaultPrevented).toBe(true);
      await settle();
      expect(props.value).toBe(AWKWARD);
    });
  });
});

describe('SongBlocks: the + between sections, more', () => {
  const plus = (gap: number) => document.getElementById(`ws-lyrics-insert-${gap}`) as HTMLButtonElement | null;
  const WITH_WORDS = 'la\n\n[Verse]\na\n\n[Chorus]\nb\n\n[Outro]\nc';

  it.each([
    [0, 'la\n\n[Bridge]\n\n[Verse]\na\n\n[Chorus]\nb\n\n[Outro]\nc'],
    [1, 'la\n\n[Verse]\na\n\n[Bridge]\n\n[Chorus]\nb\n\n[Outro]\nc'],
    [2, 'la\n\n[Verse]\na\n\n[Chorus]\nb\n\n[Bridge]\n\n[Outro]\nc'],
  ])('inserts at exactly the place of + %i when words come before the first tag', async (gap, expected) => {
    await mountSong({ value: WITH_WORDS });
    expect(document.querySelectorAll('[data-testid="song-gap"]')).toHaveLength(3);
    await click(plus(gap));
    await click(document.querySelector('[data-action="song-section-bridge"]'));
    expect(props.value).toBe(expected);
  });

  it('is operable once focused from code, and gives the focus back to itself when its list is closed with Escape', async () => {
    await mountSong({ value: WITH_WORDS });
    plus(1)!.focus();
    await click(plus(1));
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await settle();
    expect(document.querySelector('[role="menu"]')).toBeNull();
    expect(await focusedId()).toBe('ws-lyrics-insert-1');
    expect(props.value).toBe(WITH_WORDS);
  });

  it('raises no keyboard after a pick on a touch screen, and Undo gives the focus to the + the section was added from', async () => {
    probe.coarse = true;
    await mountSong({ value: WITH_WORDS });
    await click(plus(2));
    await click(document.querySelector('[data-action="song-section-bridge"]'));
    expect(['TEXTAREA', 'INPUT']).not.toContain(document.activeElement?.tagName);
    document.getElementById('ws-lyrics-add-more')?.focus();

    await click(document.getElementById('ws-lyrics-undo'));
    expect(props.value).toBe(WITH_WORDS);
    expect(await focusedId()).toBe('ws-lyrics-insert-2');
  });

  it('is off and inert while the helper writes: a click writes nothing and opens no list, and it works again after', async () => {
    const oninput = vi.fn();
    await mountSong({ value: WITH_WORDS, oninput });
    props.busy = 'song';
    await settle();
    for (const gap of [0, 1, 2]) {
      expect(plus(gap)?.disabled).toBe(true);
      await click(plus(gap));
    }
    expect(document.querySelector('[role="menu"]')).toBeNull();
    expect(oninput).not.toHaveBeenCalled();

    props.busy = null;
    await settle();
    await click(plus(0));
    expect(document.querySelector('[role="menu"]')).not.toBeNull();
  });

  it('is quiet on every boundary while a block is held, and as it was on every one after the drop', async () => {
    await mountSong({ value: THREE });
    layOut();
    const quiet = () => Array.from(document.querySelectorAll('[data-testid="song-gap"]'), (gap) => gap.getAttribute('data-quiet'));
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', 10);
    expect(quiet()).toEqual(['true', 'true', 'true']);
    pointer(gripAt(2), 'pointerup', 'touch', 10);
    await settle();
    expect(quiet()).toEqual([null, null, null]);
  });

  it('has none after the last section, with one section or with untitled words alone', async () => {
    await mountSong({ value: '[Verse]\nla' });
    expect(Array.from(document.querySelectorAll('[data-testid="song-gap"]'), (gap) => gap.getAttribute('data-gap'))).toEqual(['0']);
    await remount({ value: 'only words' });
    expect(document.querySelectorAll('[data-testid="song-gap"]')).toHaveLength(0);
  });
});

describe('SongBlocks: what is said for each edit', () => {
  const announcer = () => target.querySelector('[data-testid="song-announcer"]') as HTMLElement;
  const said = async (): Promise<string> => {
    await new Promise((resolve) => setTimeout(resolve, 60));
    return announcer().textContent ?? '';
  };
  const choose = async (button: string, action: string) => {
    await click(document.getElementById(button));
    await click(document.querySelector(`[data-action="${action}"]`));
  };

  it('says the new name of a rename by Other name…, and naming the untitled words', async () => {
    await mountSong({ value: 'la\n\n[Verse]\nx\n\n[Chorus]\ny' });
    await choose('ws-lyrics-type-0', 'song-section-custom');
    const input = document.getElementById('ws-lyrics-name-0') as HTMLInputElement;
    input.value = 'Hook';
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    await settle();
    expect(await said()).toBe(renamedMessage('Verse', 'Hook'));

    await choose('ws-lyrics-name-lead', 'song-section-intro');
    expect(await said()).toBe(namedWordsMessage('Intro'));
  });

  it('says a drag, and says the Undo of each kind of edit', async () => {
    await mountSong({ value: THREE });
    layOut();
    pointer(gripAt(2), 'pointerdown', 'touch', 220);
    pointer(gripAt(2), 'pointermove', 'touch', 10);
    pointer(gripAt(2), 'pointerup', 'touch', 10);
    await settle();
    expect(await said()).toBe(placedMessage('Outro', 'moved', 0, 3));
    await click(undoButton());
    expect(await said()).toBe(undidMessage({ kind: 'move', name: 'Outro' }));

    await choose('ws-lyrics-actions-1', 'song-duplicate');
    await click(undoButton());
    expect(await said()).toBe(undidMessage({ kind: 'duplicate', name: 'Chorus' }));
    await choose('ws-lyrics-actions-1', 'song-remove');
    await click(undoButton());
    expect(await said()).toBe(undidMessage({ kind: 'remove', name: 'Chorus' }));
    await choose('ws-lyrics-type-1', 'song-section-bridge');
    await click(undoButton());
    expect(await said()).toBe(undidMessage({ kind: 'rename', name: 'Chorus' }));
    await click(document.querySelector('[data-action="song-add-bridge"]'));
    await click(undoButton());
    expect(await said()).toBe(undidMessage({ kind: 'add', name: 'Bridge' }));
  });

  it('says the same words again for a repeated edit, not only for a repeated Undo', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-move-down');
    expect(await said()).toBe(placedMessage('Verse', 'moved', 1, 3));
    await click(undoButton());
    await choose('ws-lyrics-actions-0', 'song-move-down');
    // The region was emptied in between, so the same words are a change a screen reader reads.
    expect(announcer().textContent).toBe('');
    expect(await said()).toBe(placedMessage('Verse', 'moved', 1, 3));
  });

  it('has no region and no pending timer left once the box is gone', async () => {
    await mountSong({ value: THREE });
    await choose('ws-lyrics-actions-0', 'song-move-down');
    await unmount(app!);
    app = null;
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(target.querySelector('[data-testid="song-announcer"]')).toBeNull();
  });
});
