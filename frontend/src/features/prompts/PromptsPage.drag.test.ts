import { flushSync, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { draft } from '$lib/state/draft.svelte';
import { router } from '$lib/state/router.svelte';
import type { PromptDocument, PromptDocumentLoad, PromptDocumentPreview, PromptDocumentSaved } from '$lib/types';
import { firePointer } from '../../test-utils/pointer';

const api = vi.hoisted(() => ({
  loadPromptDocument: vi.fn(),
  savePromptDocument: vi.fn(),
  previewPromptDocument: vi.fn(),
  writePromptFile: vi.fn(),
  createPromptFile: vi.fn(),
}));

vi.mock('$lib/api/promptFiles', () => api);
vi.mock('$lib/state/toasts.svelte', () => ({ addToast: vi.fn() }));

import PromptsPage from './PromptsPage.svelte';
import { mountComponent, settle } from '../../test-utils/mount';

const PATH = '/prompts/portraits.yaml';
const NAMES = ['one', 'two', 'three'];

function sample(): PromptDocument {
  return {
    snippets: [],
    sets: NAMES.map((name, at) => ({
      id: `s${at}`,
      name,
      entries: [{ id: `s${at}.e0`, prompt: { kind: 'text', text: `${name} prompt` }, scene: null, negative: null, active: true, enhance: null }],
    })),
  };
}

const PREVIEW: PromptDocumentPreview = { entries: {}, problems: [], snippet_uses: {}, rolled: null };

let target: HTMLElement;
let app: Record<string, unknown> | null;

/** Sets alpha (a1 a2 a3), beta (b1 b2), gamma (empty) and delta (d1): entries to carry between sets of every kind. */
function wide(): PromptDocument {
  const entry = (id: string) => ({ id, prompt: { kind: 'text', text: `${id} text` }, scene: null, negative: null, active: true, enhance: null });
  const set = (id: string, name: string, ids: string[]) => ({ id, name, entries: ids.map(entry) });
  return { snippets: [], sets: [set('A', 'alpha', ['a1', 'a2', 'a3']), set('B', 'beta', ['b1', 'b2']), set('C', 'gamma', []), set('D', 'delta', ['d1'])] } as PromptDocument;
}

async function mountPage(document: PromptDocument = sample()): Promise<void> {
  api.loadPromptDocument.mockResolvedValue({
    path: PATH,
    revision: 'r1',
    raw_text: 'x',
    document,
    enhance_matrix: { axes: [], defaults: {} },
  } as unknown as PromptDocumentLoad);
  const mounted = mountComponent(PromptsPage);
  target = mounted.target;
  app = mounted.app;
  await settle();
}

const nap = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
/** The element the sets are dragged in, and the one the snippets are dragged in: each page list that holds a drag marks its root. */
const setsRoot = () => target.querySelector<HTMLElement>('[aria-label="Prompt sets"] [data-drag-root]')!;
const snippetsRoot = () => target.querySelector<HTMLElement>('[aria-label="Snippets"][data-drag-root]')!;
/** The scrolling column of the sets, which holds the drag root. */
const setsColumn = () => target.querySelector<HTMLElement>('[aria-label="Prompt sets"]')!;
const nameOf = (section: Element) => section.querySelector<HTMLInputElement>('[aria-label="Set name"]')!.value;
const sets = () => Array.from(target.querySelectorAll<HTMLElement>('[data-set-id]'));
const order = () => sets().map(nameOf);
/** What the Sets column draws, top to bottom: each set's name and the slot, with the hidden held set left out. */
const drawn = () =>
  Array.from(setsRoot().children)
    .filter((node) => !(node as HTMLElement).hasAttribute('data-held'))
    .map((node) => (node.matches('[data-testid="drag-slot"]') ? 'slot' : node.matches('[data-set-id]') ? nameOf(node) : 'new-set'));
const gripOf = (name: string) => sets()[order().indexOf(name)].querySelector<HTMLElement>('[aria-label="Drag to reorder sets"]')!;
const slots = () => target.querySelectorAll('[data-testid="drag-slot"]');
const ghosts = () => document.querySelectorAll('[data-testid="drag-ghost"]');
const dragging = () => document.documentElement.hasAttribute('data-drag-active');
const status = () => target.querySelector('[data-testid="save-status"]')?.textContent?.trim();
const landed = () => sets().filter((section) => section.getAttribute('data-landed') === 'true').map(nameOf);
const undo = () => {
  document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', metaKey: true, bubbles: true, cancelable: true }));
  flushSync();
};
const escape = () => {
  document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
  flushSync();
};

function pointer(node: EventTarget, type: string, kind: 'mouse' | 'touch', y: number, extra: { pointerId?: number } = {}): void {
  firePointer(node, type, kind, { x: 5, y, ...extra });
  flushSync();
}

/** Lay the sets out 100px apart and 80px tall (a 20px gap), as the drag measures them when it starts. */
function layOut(): void {
  sets().forEach((section, at) => {
    section.getBoundingClientRect = () => ({ top: at * 100, height: 80, bottom: at * 100 + 80, left: 0, right: 300, width: 300, x: 0, y: at * 100, toJSON: () => ({}) });
  });
  setsRoot().getBoundingClientRect = () => ({ top: 0, height: 280, bottom: 280, left: 0, right: 300, width: 300, x: 0, y: 0, toJSON: () => ({}) });
  document.elementFromPoint = () => null;
}

/** Drag *name*'s grip from *from* to *to* and let go. */
function dragTo(name: string, kind: 'mouse' | 'touch', from: number, to: number): void {
  const grip = gripOf(name);
  pointer(grip, 'pointerdown', kind, from);
  pointer(grip, 'pointermove', kind, to);
  pointer(grip, 'pointerup', kind, to);
}

beforeEach(() => {
  localStorage.clear();
  draft.reset();
  for (const mock of Object.values(api)) mock.mockReset();
  api.previewPromptDocument.mockResolvedValue(PREVIEW);
  router.replace('prompts', { path: PATH });
});

afterEach(() => {
  vi.unstubAllGlobals();
  document.documentElement.removeAttribute('data-drag-active');
  document.querySelectorAll('[data-testid="drag-ghost"], [data-testid="drag-shield"]').forEach((node) => node.remove());
});

describe('PromptsPage: dragging a set by its grip', () => {
  it('lifts a set into a copy and opens one slot where it was, with the page marked as dragging', async () => {
    await mountPage();
    layOut();
    expect(dragging()).toBe(false);

    pointer(gripOf('one'), 'pointerdown', 'mouse', 10);
    pointer(gripOf('one'), 'pointermove', 'mouse', 20);

    expect(dragging()).toBe(true);
    expect(ghosts()).toHaveLength(1);
    expect(slots()).toHaveLength(1);
    expect(slots()[0].parentElement).toBe(setsRoot());
    expect(drawn()).toEqual(['slot', 'two', 'three', 'new-set']);
    expect(sets()[0].getAttribute('data-held')).toBe('true');
    expect(status()).toBe('Saved');
    pointer(gripOf('one'), 'pointercancel', 'mouse', 20);
  });

  it('moves set 1 below set 3 with one undo step, rings it, and takes the copy away at the drop', async () => {
    await mountPage();
    layOut();

    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 250);
    expect(drawn()).toEqual(['two', 'three', 'slot', 'new-set']);
    pointer(grip, 'pointerup', 'mouse', 250);
    await settle();

    expect(order()).toEqual(['two', 'three', 'one']);
    expect(landed()).toEqual(['one']);
    expect(slots()).toHaveLength(0);
    expect(dragging()).toBe(false);
    expect(status()).toBe('Unsaved changes');
    expect(ghosts()).toHaveLength(0);

    undo();
    expect(order()).toEqual(['one', 'two', 'three']);
    undo();
    expect(order()).toEqual(['one', 'two', 'three']);
  });

  it('lets the ring go after it has played', async () => {
    vi.useFakeTimers();
    try {
      await mountPage();
      layOut();
      dragTo('one', 'mouse', 10, 250);
      await settle(0);
      expect(landed()).toEqual(['one']);
      await vi.advanceTimersByTimeAsync(1000);
      expect(landed()).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('moves a set above the first, with a finger', async () => {
    await mountPage();
    layOut();
    dragTo('three', 'touch', 210, 10);
    await settle();
    expect(order()).toEqual(['three', 'one', 'two']);
    expect(landed()).toEqual(['three']);
  });

  it('keeps the slot above the button that adds a set when the set is carried below the last one', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('two');
    pointer(grip, 'pointerdown', 'mouse', 110);
    pointer(grip, 'pointermove', 'mouse', 400);
    const children = Array.from(setsRoot().children);
    expect(children.at(-1)?.getAttribute('data-slide-key')).toBe('new-set');
    expect(children.at(-2)).toBe(slots()[0]);
    pointer(grip, 'pointerup', 'mouse', 400);
    await settle();
    expect(order()).toEqual(['one', 'three', 'two']);
    expect(setsRoot().lastElementChild?.getAttribute('data-slide-key')).toBe('new-set');
  });

  it('moves a set to the middle', async () => {
    await mountPage();
    layOut();
    dragTo('three', 'mouse', 210, 90);
    await settle();
    expect(order()).toEqual(['one', 'three', 'two']);
  });

  it('keeps every set at its own place in the document while a slot is open, so Move up and Move down hold', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    // One slides past two: the slot now sits before three, which is still the last set of the document.
    pointer(grip, 'pointermove', 'mouse', 150);
    expect(drawn()).toEqual(['two', 'slot', 'three', 'new-set']);

    sets()[2].querySelector<HTMLButtonElement>('[aria-label="Set actions"]')!.click();
    await settle();
    const item = (label: string) => Array.from(document.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')).find((node) => node.textContent?.trim() === label)!;
    expect(item('Move down').getAttribute('aria-disabled')).toBe('true');
    expect(item('Move up').getAttribute('aria-disabled')).toBeNull();
    pointer(grip, 'pointercancel', 'mouse', 150);
  });

  it('shows no slot in any set', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 150);
    expect(slots()).toHaveLength(1);
    expect(target.querySelectorAll('[data-set-id] [data-testid="drag-slot"]')).toHaveLength(0);
    pointer(grip, 'pointercancel', 'mouse', 150);
  });

  it.each(['mouse', 'touch'] as const)('writes nothing for a %s let go over its own slot', async (kind) => {
    await mountPage();
    layOut();
    const grip = gripOf('two');
    pointer(grip, 'pointerdown', kind, 110);
    pointer(grip, 'pointermove', kind, 125);
    expect(drawn()).toEqual(['one', 'slot', 'three', 'new-set']);
    pointer(grip, 'pointerup', kind, 125);
    await settle();

    expect(order()).toEqual(['one', 'two', 'three']);
    expect(status()).toBe('Saved');
    expect(landed()).toEqual([]);
    undo();
    expect(order()).toEqual(['one', 'two', 'three']);
    expect(status()).toBe('Saved');
  });

  it('does not lift a set for a finger that has moved no more than 8px', async () => {
    await mountPage();
    layOut();
    pointer(gripOf('one'), 'pointerdown', 'touch', 10);
    pointer(gripOf('one'), 'pointermove', 'touch', 18);
    expect(dragging()).toBe(false);
    expect(slots()).toHaveLength(0);
    pointer(gripOf('one'), 'pointerup', 'touch', 18);
    expect(order()).toEqual(['one', 'two', 'three']);
  });

  it('puts the set back on Escape: the order is kept, nothing is written and nothing rings', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 250);
    expect(drawn()).toEqual(['two', 'three', 'slot', 'new-set']);
    escape();
    await settle();

    expect(order()).toEqual(['one', 'two', 'three']);
    expect(slots()).toHaveLength(0);
    expect(dragging()).toBe(false);
    expect(status()).toBe('Saved');
    expect(landed()).toEqual([]);
    expect(sets()[0].hasAttribute('data-held')).toBe(false);
  });

  it('lets go of every slide when the drag is over', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 150);
    sets().forEach((section) => { section.style.transform = 'translateY(5px)'; });
    pointer(grip, 'pointerup', 'mouse', 150);
    expect(sets().every((section) => section.style.transform === '')).toBe(true);

    await nap(250);
    pointer(gripOf('three'), 'pointerdown', 'mouse', 210);
    pointer(gripOf('three'), 'pointermove', 'mouse', 150);
    escape();
    expect(slots()).toHaveLength(0);
  });

  it('makes the slot and the copy as tall as the set, however tall it is', async () => {
    await mountPage();
    layOut();
    sets()[0].getBoundingClientRect = () => ({ top: 0, height: 640, bottom: 640, left: 0, right: 300, width: 300, x: 0, y: 0, toJSON: () => ({}) });
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 20);
    expect((slots()[0] as HTMLElement).style.height).toBe('640px');
    expect((ghosts()[0] as HTMLElement).style.height).toBe('640px');
    pointer(grip, 'pointercancel', 'mouse', 20);
  });

  it('draws the copy where the set was pressed, with no lift, and moves it with the pointer both ways', async () => {
    await mountPage();
    layOut();
    // The second set is 100 down and 300 wide; it is pressed 5px in from its left and 15px down.
    const grip = gripOf('two');
    firePointer(grip, 'pointerdown', 'touch', { x: 5, y: 115 });
    flushSync();
    firePointer(grip, 'pointermove', 'touch', { x: 5, y: 124 });
    flushSync();
    const ghost = ghosts()[0] as HTMLElement;
    expect([ghost.style.left, ghost.style.top, ghost.style.width, ghost.style.height]).toEqual(['0px', '109px', '300px', '80px']);
    expect(ghost.style.transform).toBe('');

    firePointer(grip, 'pointermove', 'touch', { x: 85, y: 200 });
    flushSync();
    expect(ghost.style.left).toBe('80px');
    expect(ghost.style.top).toBe('185px');
    firePointer(grip, 'pointermove', 'touch', { x: -30, y: 40 });
    flushSync();
    expect(ghost.style.left).toBe('-35px');
    expect(ghost.style.top).toBe('25px');
    pointer(grip, 'pointercancel', 'touch', 40);
  });

  it('keys everything in the Sets column that slides', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 150);
    const keys = Array.from(setsRoot().children).map((node) => node.getAttribute('data-slide-key'));
    expect(keys).toEqual(['set:s0', 'set:s1', 'slot', 'set:s2', 'new-set']);
    pointer(grip, 'pointercancel', 'mouse', 150);
  });

  it('measures the scroll from where the pane was when the drag began', async () => {
    await mountPage();
    layOut();
    const pane = stubColumn(0, 600);
    pane.scrollTop = 100;

    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 20);
    // The pane has not moved since the start, so the set is still over its own place.
    expect(drawn()).toEqual(['slot', 'two', 'three', 'new-set']);
    pointer(grip, 'pointercancel', 'mouse', 20);
  });

  it('follows the pane when it scrolls under a pointer at rest', async () => {
    await mountPage();
    layOut();
    const pane = stubColumn(0, 600);

    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 20);
    expect(drawn()).toEqual(['slot', 'two', 'three', 'new-set']);
    pane.scrollTop = 250;
    window.dispatchEvent(new Event('scroll'));
    flushSync();
    expect(drawn()).toEqual(['two', 'three', 'slot', 'new-set']);
    pointer(grip, 'pointercancel', 'mouse', 20);
  });

  it('ignores a second grip while a set is in the hand', async () => {
    await mountPage();
    layOut();
    const first = gripOf('one');
    pointer(first, 'pointerdown', 'mouse', 10);
    pointer(first, 'pointermove', 'mouse', 150);
    expect(drawn()).toEqual(['two', 'slot', 'three', 'new-set']);

    const second = gripOf('three');
    pointer(second, 'pointerdown', 'touch', 210, { pointerId: 2 });
    pointer(second, 'pointermove', 'touch', 100, { pointerId: 2 });
    expect(ghosts()).toHaveLength(1);
    expect(drawn()).toEqual(['two', 'slot', 'three', 'new-set']);
    expect(sets()[2].hasAttribute('data-held')).toBe(false);
    pointer(first, 'pointercancel', 'mouse', 150);
    expect(slots()).toHaveLength(0);
  });

  it('puts the page back, with nothing written, when the grip goes away mid-drag', async () => {
    await mountPage();
    layOut();
    const grip = gripOf('one');
    pointer(grip, 'pointerdown', 'mouse', 10);
    pointer(grip, 'pointermove', 'mouse', 250);
    expect(dragging()).toBe(true);
    await unmount(app!);
    app = null;
    expect(dragging()).toBe(false);
    expect(ghosts()).toHaveLength(0);
    expect(document.querySelectorAll('[data-testid="drag-shield"]')).toHaveLength(0);
    expect(api.savePromptDocument).not.toHaveBeenCalled();
  });

  it('keeps the card layout on the copy: a container for the cards\' narrow layout', async () => {
    await mountPage();
    layOut();
    pointer(gripOf('one'), 'pointerdown', 'mouse', 10);
    pointer(gripOf('one'), 'pointermove', 'mouse', 20);
    expect((ghosts()[0] as HTMLElement).style.getPropertyValue('container-name')).toBe('prompt-sets');
    pointer(gripOf('one'), 'pointercancel', 'mouse', 20);
  });
});

const rectOf = (top: number, height: number) => ({ top, height, bottom: top + height, left: 0, right: 300, width: 300, x: 0, y: top, toJSON: () => ({}) });

/**
 * Lay the sets out as the entry drag measures them: a 40px head, 50px cards, a 30px "+ Add prompt" row and a 10px gap. A folded set is
 * only its head. The sets of the default document start at 0, 130 and 260; the sets of `wide()` at 0, 230, 410 and 490.
 */
function layOutEntries(): void {
  let top = 0;
  for (const section of sets()) {
    const area = section.querySelector<HTMLElement>('[data-set-entries]');
    const areaTop = top + 40;
    const cards = area ? Array.from(area.querySelectorAll<HTMLElement>(':scope > [data-entry-id]')) : [];
    cards.forEach((card, at) => { card.getBoundingClientRect = () => rectOf(areaTop + at * 50, 50); });
    const bottom = area ? areaTop + cards.length * 50 + 30 : areaTop;
    if (area) area.getBoundingClientRect = () => rectOf(areaTop, bottom - areaTop);
    const from = top;
    section.getBoundingClientRect = () => rectOf(from, bottom - from);
    top = bottom + 10;
  }
  const total = top;
  setsRoot().getBoundingClientRect = () => rectOf(0, total);
  document.elementFromPoint = () => null;
}

const setNamed = (name: string) => sets().find((section) => nameOf(section) === name)!;
const cardOf = (id: string) => target.querySelector<HTMLElement>(`[data-entry-id="${id}"]`)!;
const entryGrip = (id: string) => cardOf(id).querySelector<HTMLElement>('[aria-label="Drag to reorder or move to another set"]')!;
/** The cards of a set in the document, the held one included. */
const cardsIn = (name: string) => Array.from(setNamed(name).querySelectorAll<HTMLElement>('[data-set-entries] > [data-entry-id]')).map((card) => card.dataset.entryId!);
/** What a set draws, top to bottom: its cards, the slot and the add row, with the hidden held card left out. */
const drawnIn = (name: string) =>
  Array.from(setNamed(name).querySelectorAll<HTMLElement>('[data-set-entries] > *'))
    .filter((node) => !node.hasAttribute('data-held'))
    .map((node) => (node.matches('[data-testid="drag-slot"]') ? 'slot' : node.dataset.entryId ?? 'add'));
const entryLanded = () => Array.from(target.querySelectorAll<HTMLElement>('[data-entry-id][data-landed="true"]')).map((card) => card.dataset.entryId);
const previewName = () => target.querySelector('[data-testid="preview-name"]')?.textContent?.trim();

/** Carry entry *id* with its grip from 10px into the card to where a slot with its top at *slotTop* sits, and let go. */
function carry(id: string, kind: 'mouse' | 'touch', slotTop: number): void {
  const grip = entryGrip(id);
  const top = cardOf(id).getBoundingClientRect().top;
  pointer(grip, 'pointerdown', kind, top + 10);
  pointer(grip, 'pointermove', kind, slotTop + 10);
  pointer(grip, 'pointerup', kind, slotTop + 10);
}

describe('PromptsPage: dragging an entry by its grip', () => {
  it('lifts the card into a copy and opens one slot where it was, with the card still in the set, hidden', async () => {
    await mountPage(wide());
    layOutEntries();
    pointer(entryGrip('a2'), 'pointerdown', 'mouse', 100);
    pointer(entryGrip('a2'), 'pointermove', 'mouse', 110);

    expect(dragging()).toBe(true);
    expect(ghosts()).toHaveLength(1);
    expect(slots()).toHaveLength(1);
    expect(cardOf('a2').getAttribute('data-held')).toBe('true');
    expect(drawnIn('alpha')).toEqual(['a1', 'slot', 'a3', 'add']);
    expect(status()).toBe('Saved');
    pointer(entryGrip('a2'), 'pointercancel', 'mouse', 110);
    expect(drawnIn('alpha')).toEqual(['a1', 'a2', 'a3', 'add']);
  });

  it('keeps the container of the cards on the copy, so a narrow column keeps its stacked layout', async () => {
    await mountPage(wide());
    layOutEntries();
    pointer(entryGrip('a1'), 'pointerdown', 'mouse', 50);
    pointer(entryGrip('a1'), 'pointermove', 'mouse', 60);
    const ghost = ghosts()[0] as HTMLElement;
    expect(ghost.style.getPropertyValue('container-name')).toBe('prompt-sets');
    expect(ghost.querySelector('[data-entry-id]')).toBeNull();
    pointer(entryGrip('a1'), 'pointercancel', 'mouse', 60);
  });

  it('moves an entry within its set, with one undo step, the card selected and ringed, and the copy gone at the drop', async () => {
    await mountPage(wide());
    layOutEntries();
    carry('a1', 'mouse', 140);
    await settle();

    expect(cardsIn('alpha')).toEqual(['a2', 'a3', 'a1']);
    expect(entryLanded()).toEqual(['a1']);
    expect(previewName()).toBe('alpha #3');
    expect(slots()).toHaveLength(0);
    expect(dragging()).toBe(false);
    expect(status()).toBe('Unsaved changes');
    expect(ghosts()).toHaveLength(0);

    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
  });

  it.each(['mouse', 'touch'] as const)('moves an entry first into another set, with a %s', async (kind) => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', kind, 50);
    pointer(grip, 'pointermove', kind, 230);
    expect(drawnIn('alpha')).toEqual(['a2', 'a3', 'add']);
    expect(drawnIn('beta')).toEqual(['slot', 'b1', 'b2', 'add']);
    pointer(grip, 'pointerup', kind, 230);
    await settle();

    expect(cardsIn('alpha')).toEqual(['a2', 'a3']);
    expect(cardsIn('beta')).toEqual(['a1', 'b1', 'b2']);
    expect(entryLanded()).toEqual(['a1']);
    expect(previewName()).toBe('beta #1');
    expect(status()).toBe('Unsaved changes');
    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(cardsIn('beta')).toEqual(['b1', 'b2']);
    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
  });

  it('moves an entry between two entries of another set', async () => {
    await mountPage(wide());
    layOutEntries();
    carry('a1', 'mouse', 270);
    await settle();
    expect(cardsIn('beta')).toEqual(['b1', 'a1', 'b2']);
    expect(entryLanded()).toEqual(['a1']);
  });

  it('moves an entry last into another set, above "+ Add prompt"', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 330);
    expect(drawnIn('beta')).toEqual(['b1', 'b2', 'slot', 'add']);
    pointer(grip, 'pointerup', 'mouse', 330);
    await settle();
    expect(cardsIn('beta')).toEqual(['b1', 'b2', 'a1']);
  });

  it('moves an entry into an empty set, under its head', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 410);
    expect(drawnIn('gamma')).toEqual(['slot', 'add']);
    pointer(grip, 'pointerup', 'mouse', 410);
    await settle();
    expect(cardsIn('gamma')).toEqual(['a1']);
    expect(cardsIn('alpha')).toEqual(['a2', 'a3']);
    expect(entryLanded()).toEqual(['a1']);
  });

  it('puts an entry first in a folded set that has entries, and opens the set', async () => {
    await mountPage(wide());
    setNamed('delta').querySelector<HTMLButtonElement>('[aria-label="Collapse set"]')!.click();
    flushSync();
    expect(setNamed('delta').querySelector('[data-set-entries]')).toBeNull();
    layOutEntries();

    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 490);
    // The slot sits right under the head of the folded set, and no other set shows one.
    expect(setNamed('delta').querySelector(':scope > [data-testid="drag-slot"]')).not.toBeNull();
    expect(slots()).toHaveLength(1);
    pointer(grip, 'pointerup', 'mouse', 490);
    await settle();

    expect(setNamed('delta').querySelector('[aria-label="Collapse set"]')).not.toBeNull();
    expect(cardsIn('delta')).toEqual(['a1', 'd1']);
    expect(entryLanded()).toEqual(['a1']);
    expect(previewName()).toBe('delta #1');
    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(cardsIn('delta')).toEqual(['d1']);
  });

  it('leaves a folded set shut when the entry is put back by Escape', async () => {
    await mountPage(wide());
    setNamed('delta').querySelector<HTMLButtonElement>('[aria-label="Collapse set"]')!.click();
    flushSync();
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 490);
    expect(setNamed('delta').querySelector(':scope > [data-testid="drag-slot"]')).not.toBeNull();
    escape();
    await settle();
    expect(setNamed('delta').querySelector('[aria-label="Expand set"]')).not.toBeNull();
    expect(setNamed('delta').querySelector(':scope > [data-testid="drag-slot"]')).toBeNull();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
  });

  it('moves the only entry of a set to another set, and leaves the first with its head and "+ Add prompt"', async () => {
    await mountPage();
    layOutEntries();
    const grip = entryGrip('s0.e0');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 310);
    expect(drawnIn('one')).toEqual(['add']);
    expect(drawnIn('three')).toEqual(['s2.e0', 'slot', 'add']);
    pointer(grip, 'pointerup', 'mouse', 310);
    await settle();

    expect(cardsIn('one')).toEqual([]);
    expect(cardsIn('three')).toEqual(['s2.e0', 's0.e0']);
    expect(entryLanded()).toEqual(['s0.e0']);
    undo();
    expect(cardsIn('one')).toEqual(['s0.e0']);
  });

  it.each(['mouse', 'touch'] as const)('writes nothing for a %s let go over its own slot', async (kind) => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a2');
    pointer(grip, 'pointerdown', kind, 100);
    pointer(grip, 'pointermove', kind, 112);
    expect(drawnIn('alpha')).toEqual(['a1', 'slot', 'a3', 'add']);
    pointer(grip, 'pointerup', kind, 112);
    await settle();

    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(status()).toBe('Saved');
    expect(entryLanded()).toEqual([]);
    undo();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(status()).toBe('Saved');
  });

  it('puts the card back on Escape: nothing is written and nothing rings', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 230);
    expect(drawnIn('beta')[0]).toBe('slot');
    escape();
    await settle();

    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(cardsIn('beta')).toEqual(['b1', 'b2']);
    expect(slots()).toHaveLength(0);
    expect(dragging()).toBe(false);
    expect(status()).toBe('Saved');
    expect(entryLanded()).toEqual([]);
    expect(cardOf('a1').hasAttribute('data-held')).toBe(false);
  });

  it('keeps the numbers, the labels and Move up/down of every card while a slot is open', async () => {
    await mountPage(wide());
    layOutEntries();
    const labels = () => ['a2', 'a3', 'b1', 'b2'].map((id) => [cardOf(id).getAttribute('aria-label'), cardOf(id).querySelector('[data-testid="entry-ordinal"]')?.textContent]);
    const before = labels();
    expect(before).toEqual([['alpha #2', '2'], ['alpha #3', '3'], ['beta #1', '1'], ['beta #2', '2']]);

    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    // Carried to the end of beta: beta's last card is still the second of the document.
    pointer(grip, 'pointermove', 'mouse', 330);
    expect(drawnIn('beta')).toEqual(['b1', 'b2', 'slot', 'add']);
    expect(labels()).toEqual(before);

    cardOf('b2').querySelector<HTMLButtonElement>('[aria-label="Prompt actions"]')!.click();
    await settle();
    const item = (label: string) => Array.from(document.querySelectorAll<HTMLButtonElement>('[role="menuitem"]')).find((node) => node.textContent?.trim() === label)!;
    expect(item('Move down').getAttribute('aria-disabled')).toBe('true');
    expect(item('Move up').getAttribute('aria-disabled')).toBeNull();
    pointer(grip, 'pointercancel', 'mouse', 330);
  });

  it('keys every card, the slot and each "+ Add prompt" that slides, among the sets too', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 270);
    const keys = (node: Element) => Array.from(node.children).map((child) => child.getAttribute('data-slide-key'));
    expect(keys(setNamed('beta').querySelector('[data-set-entries]')!)).toEqual(['entry:b1', 'slot', 'entry:b2', 'add:B']);
    expect(keys(setNamed('alpha').querySelector('[data-set-entries]')!)).toEqual(['entry:a1', 'entry:a2', 'entry:a3', 'add:A']);
    expect(keys(setsRoot())).toEqual(['set:A', 'set:B', 'set:C', 'set:D', 'new-set']);
    pointer(grip, 'pointercancel', 'mouse', 270);
  });

  it('lets go of every slide when the drag is over', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 230);
    cardOf('b1').style.transform = 'translateY(5px)';
    pointer(grip, 'pointerup', 'mouse', 230);
    expect(cardOf('b1').style.transform).toBe('');
  });

  it('draws the copy of a card at its full size where it was pressed, sideways too', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a2');
    // The second card of alpha is at 90 and 50 tall; it is pressed 20px down.
    firePointer(grip, 'pointerdown', 'touch', { x: 12, y: 110 });
    flushSync();
    firePointer(grip, 'pointermove', 'touch', { x: 12, y: 119 });
    flushSync();
    const ghost = ghosts()[0] as HTMLElement;
    expect(ghost.style.height).toBe('50px');
    expect(ghost.style.top).toBe('99px');
    firePointer(grip, 'pointermove', 'touch', { x: 62, y: 119 });
    flushSync();
    expect(ghost.style.top).toBe('99px');
    expect(ghost.style.left).toBe('50px');
    pointer(grip, 'pointercancel', 'touch', 119);
  });

  it('does not lift a card for a finger that has moved no more than 8px', async () => {
    await mountPage(wide());
    layOutEntries();
    pointer(entryGrip('a1'), 'pointerdown', 'touch', 50);
    pointer(entryGrip('a1'), 'pointermove', 'touch', 58);
    expect(dragging()).toBe(false);
    expect(slots()).toHaveLength(0);
    pointer(entryGrip('a1'), 'pointerup', 'touch', 58);
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
  });

  it('puts the page back, with nothing written, when the grip goes away mid-drag', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 230);
    expect(dragging()).toBe(true);
    await unmount(app!);
    app = null;
    expect(dragging()).toBe(false);
    expect(ghosts()).toHaveLength(0);
    expect(api.savePromptDocument).not.toHaveBeenCalled();
  });
});

/** Make the Sets column a pane that scrolls, between *top* and *bottom*: the pane a drag scrolls and keeps its copy inside. */
function stubColumn(top: number, bottom: number): { scrollTop: number } {
  const column = setsColumn();
  const pane = { scrollTop: 0 };
  column.style.overflowY = 'auto';
  Object.defineProperty(column, 'scrollTop', { configurable: true, get: () => pane.scrollTop, set: (value: number) => { pane.scrollTop = value; } });
  Object.defineProperty(column, 'scrollHeight', { configurable: true, value: 5000 });
  Object.defineProperty(column, 'clientHeight', { configurable: true, value: bottom - top });
  column.getBoundingClientRect = () => rectOf(top, bottom - top);
  // The list in the column moves up as the column scrolls, as it does in a browser.
  const root = setsRoot();
  const laidOut = root.getBoundingClientRect;
  root.getBoundingClientRect = () => {
    const box = laidOut.call(root);
    return { ...box, top: box.top - pane.scrollTop, bottom: box.bottom - pane.scrollTop, y: box.y - pane.scrollTop };
  };
  return pane;
}

// The feel every drag shares (a set, a prompt, a snippet) is built in one place; it is shown once here, on a prompt.
describe('PromptsPage: what every drag has in common, shown on a prompt', () => {
  it('marks the page while a prompt is in the hand, and unmarks it after a release and after Escape', async () => {
    await mountPage(wide());
    layOutEntries();
    expect(dragging()).toBe(false);

    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 230);
    expect(dragging()).toBe(true);
    pointer(grip, 'pointerup', 'mouse', 230);
    await settle();
    expect(dragging()).toBe(false);

    // The prompt now leads beta: lift it again from there.
    layOutEntries();
    const again = entryGrip('a1');
    const top = cardOf('a1').getBoundingClientRect().top;
    pointer(again, 'pointerdown', 'mouse', top + 10);
    pointer(again, 'pointermove', 'mouse', top + 120);
    expect(dragging()).toBe(true);
    escape();
    await settle();
    expect(dragging()).toBe(false);
  });

  it('puts a prompt back on Escape: the order is kept, nothing is dirty, the undo has nothing to take back and nothing rings', async () => {
    await mountPage(wide());
    layOutEntries();
    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 230);
    escape();
    await settle();

    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(cardsIn('beta')).toEqual(['b1', 'b2']);
    expect(status()).toBe('Saved');
    undo();
    await settle();
    expect(cardsIn('alpha')).toEqual(['a1', 'a2', 'a3']);
    expect(cardsIn('beta')).toEqual(['b1', 'b2']);
    expect(status()).toBe('Saved');
    expect(entryLanded()).toEqual([]);
  });

  it('scrolls the column while a prompt is held near its bottom edge, and stops when the pointer leaves the edge', async () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
    vi.stubGlobal('cancelAnimationFrame', () => undefined);
    await mountPage(wide());
    layOutEntries();
    const pane = stubColumn(0, 600);

    const grip = entryGrip('a1');
    pointer(grip, 'pointerdown', 'mouse', 50);
    pointer(grip, 'pointermove', 'mouse', 590);
    expect(pane.scrollTop).toBe(0);
    frames.splice(0).forEach((frame) => frame(0));
    const first = pane.scrollTop;
    expect(first).toBeGreaterThan(0);
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBeGreaterThan(first);

    // Away from the edge the column rests.
    pointer(grip, 'pointermove', 'mouse', 300);
    frames.splice(0).forEach((frame) => frame(0));
    const rested = pane.scrollTop;
    frames.splice(0).forEach((frame) => frame(0));
    expect(pane.scrollTop).toBe(rested);
    pointer(grip, 'pointercancel', 'mouse', 300);
  });

  it('lets the ring of a dropped prompt go after it has played', async () => {
    vi.useFakeTimers();
    try {
      await mountPage(wide());
      layOutEntries();
      carry('a1', 'mouse', 140);
      await settle(0);
      expect(entryLanded()).toEqual(['a1']);
      await vi.advanceTimersByTimeAsync(1000);
      expect(entryLanded()).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });
});

/** The default sets and three snippets, $a, $b and $c, to carry within their column. */
function withSnippets(): PromptDocument {
  const value = (text: string) => ({ kind: 'text', text }) as const;
  return { ...sample(), snippets: [{ id: 'n0', name: 'a', value: value('first') }, { id: 'n1', name: 'b', value: value('second') }, { id: 'n2', name: 'c', value: value('third') }] };
}

const snippetRows = () => Array.from(snippetsRoot().querySelectorAll<HTMLElement>(':scope > [data-snippet-id]'));
const SNIPPET_IDS: Record<string, string> = { a: 'n0', b: 'n1', c: 'n2' };
const nameOfSnippet = (id: string | undefined) => `$${Object.keys(SNIPPET_IDS).find((name) => SNIPPET_IDS[name] === id)}`;
const snippetOrder = () => snippetRows().map((row) => nameOfSnippet(row.dataset.snippetId));
const snippetRow = (name: string) => snippetsRoot().querySelector<HTMLElement>(`:scope > [data-snippet-id="${SNIPPET_IDS[name]}"]`)!;
const snippetGrip = (name: string) => snippetRow(name).querySelector<HTMLElement>('[data-testid="snippet-grip"]')!;
const snippetLanded = () => snippetRows().filter((row) => row.getAttribute('data-landed') === 'true').map((row) => row.dataset.snippetId);
const snippetOpen = () => target.querySelector('[aria-label="Snippet name"]') !== null;

/** Lay the snippets out 50px tall, one under another from 0, as the drag measures them. */
function layOutSnippets(): void {
  snippetRows().forEach((row, at) => { row.getBoundingClientRect = () => rectOf(at * 50, 50); });
  snippetsRoot()!.getBoundingClientRect = () => rectOf(0, snippetRows().length * 50);
  document.elementFromPoint = () => null;
}

describe('PromptsPage: dragging a snippet', () => {
  it('lifts a snippet into a copy and opens one slot where it was, keyed with the rows that slide', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 60);

    expect(dragging()).toBe(true);
    expect(ghosts()).toHaveLength(1);
    expect(slots()).toHaveLength(1);
    expect(slots()[0].parentElement).toBe(snippetsRoot());
    expect(snippetRow('a').getAttribute('data-held')).toBe('true');
    const keys = Array.from(snippetsRoot()!.children).map((node) => node.getAttribute('data-slide-key'));
    expect(keys).toEqual(['snippet:n0', 'snippet:n1', 'slot', 'snippet:n2']);
    pointer(snippetRow('a'), 'pointercancel', 'mouse', 60);
    expect(dragging()).toBe(false);
  });

  it('moves a snippet last with a mouse by its row, with one undo step and a ring', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 145);
    pointer(snippetRow('a'), 'pointerup', 'mouse', 145);
    await settle();

    expect(snippetOrder()).toEqual(['$b', '$c', '$a']);
    expect(snippetLanded()).toEqual(['n0']);
    expect(slots()).toHaveLength(0);
    expect(dragging()).toBe(false);
    expect(status()).toBe('Unsaved changes');
    expect(snippetOpen()).toBe(false);
    undo();
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
    undo();
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
  });

  it('moves a snippet first, with a finger on its grip', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetGrip('c'), 'pointerdown', 'touch', 110);
    pointer(snippetGrip('c'), 'pointermove', 'touch', 5);
    pointer(snippetGrip('c'), 'pointerup', 'touch', 5);
    await settle();
    expect(snippetOrder()).toEqual(['$c', '$a', '$b']);
    expect(snippetLanded()).toEqual(['n2']);
  });

  it('moves a snippet to the middle', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 70);
    pointer(snippetRow('a'), 'pointerup', 'mouse', 70);
    await settle();
    expect(snippetOrder()).toEqual(['$b', '$a', '$c']);
  });

  it.each(['mouse', 'touch'] as const)('writes nothing when a snippet is let go over its own slot, with a %s', async (kind) => {
    await mountPage(withSnippets());
    layOutSnippets();
    const hold = kind === 'mouse' ? snippetRow('b') : snippetGrip('b');
    pointer(hold, 'pointerdown', kind, 60);
    pointer(hold, 'pointermove', kind, 75);
    expect(slots()).toHaveLength(1);
    pointer(hold, 'pointerup', kind, 75);
    await settle();

    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
    expect(snippetLanded()).toEqual([]);
    expect(status()).toBe('Saved');
    expect(snippetOpen()).toBe(false);
    undo();
    expect(status()).toBe('Saved');
  });

  it('puts a snippet back on Escape: nothing is written and nothing rings', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 145);
    escape();
    expect(dragging()).toBe(false);
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
    expect(snippetLanded()).toEqual([]);
    expect(status()).toBe('Saved');
  });

  it('opens a snippet on a click with a mouse', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    const button = snippetRow('a').querySelector<HTMLElement>('[aria-label^="Edit snippet"]')!;
    pointer(button, 'pointerdown', 'mouse', 10);
    pointer(button, 'pointerup', 'mouse', 10);
    button.click();
    flushSync();
    expect(snippetOpen()).toBe(true);
  });

  it('does not open a snippet that a mouse has dragged more than a few pixels', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    const button = snippetRow('a').querySelector<HTMLElement>('[aria-label^="Edit snippet"]')!;
    pointer(button, 'pointerdown', 'mouse', 10);
    pointer(button, 'pointermove', 'mouse', 145);
    pointer(button, 'pointerup', 'mouse', 145);
    await settle();
    expect(snippetOrder()).toEqual(['$b', '$c', '$a']);
    expect(snippetOpen()).toBe(false);
  });

  it('does not lift a snippet for a finger on its words, and lets the tap open it', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    const words = snippetRow('a').querySelector<HTMLElement>('[aria-label^="Edit snippet"]')!;
    pointer(words, 'pointerdown', 'touch', 10);
    pointer(words, 'pointermove', 'touch', 145);
    expect(dragging()).toBe(false);
    expect(slots()).toHaveLength(0);
    pointer(words, 'pointerup', 'touch', 145);
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
    words.click();
    flushSync();
    expect(snippetOpen()).toBe(true);
  });

  it('lifts a snippet for a finger on the grip only after more than 8px, and a tap on the grip opens it', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    const grip = snippetGrip('a');
    pointer(grip, 'pointerdown', 'touch', 10);
    pointer(grip, 'pointermove', 'touch', 18);
    expect(dragging()).toBe(false);
    pointer(grip, 'pointerup', 'touch', 18);
    grip.click();
    flushSync();
    expect(snippetOpen()).toBe(true);
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);

    // Another snippet: a finger that moves further lifts it.
    pointer(snippetGrip('b'), 'pointerdown', 'touch', 60);
    pointer(snippetGrip('b'), 'pointermove', 'touch', 75);
    expect(dragging()).toBe(true);
    pointer(snippetGrip('b'), 'pointercancel', 'touch', 75);
  });

  it('does not drag an open snippet', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    snippetRow('a').querySelector<HTMLElement>('[aria-label^="Edit snippet"]')!.click();
    flushSync();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 145);
    expect(dragging()).toBe(false);
    expect(slots()).toHaveLength(0);
    pointer(snippetRow('a'), 'pointerup', 'mouse', 145);
    expect(snippetOrder()).toEqual(['$a', '$b', '$c']);
  });

  it('keeps a snippet carried over the Sets column in the Snippets list, and changes no prompt', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    const entries = setsRoot().textContent;
    const hold = snippetRow('a');
    document.elementFromPoint = () => target.querySelector('[data-entry-id]');
    firePointer(hold, 'pointerdown', 'mouse', { x: 5, y: 10 });
    flushSync();
    firePointer(hold, 'pointermove', 'mouse', { x: 900, y: 145 });
    flushSync();
    expect(slots()).toHaveLength(1);
    expect(slots()[0].parentElement).toBe(snippetsRoot());
    firePointer(hold, 'pointerup', 'mouse', { x: 900, y: 145 });
    await settle();

    expect(snippetOrder()).toEqual(['$b', '$c', '$a']);
    expect(setsRoot().textContent).toBe(entries);
    expect(order()).toEqual(['one', 'two', 'three']);
  });

  it('shows no slot in the Sets column while a snippet is in the hand', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 60);
    expect(setsRoot().querySelectorAll('[data-testid="drag-slot"]')).toHaveLength(0);
    pointer(snippetRow('a'), 'pointercancel', 'mouse', 60);
  });

  it('puts the page back, with nothing written, when the row goes away mid-drag', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    pointer(snippetRow('a'), 'pointerdown', 'mouse', 10);
    pointer(snippetRow('a'), 'pointermove', 'mouse', 145);
    expect(dragging()).toBe(true);
    await unmount(app!);
    app = null;
    expect(dragging()).toBe(false);
    expect(ghosts()).toHaveLength(0);
    expect(api.savePromptDocument).not.toHaveBeenCalled();
  });
});

/** What the server answers to a save: the document with every id replaced by its position in the file, and the map from the old ids to the new. */
function savedByPosition(document: PromptDocument): PromptDocumentSaved {
  const ids: Record<string, string> = {};
  const renumbered: PromptDocument = {
    snippets: document.snippets.map((snippet, at) => {
      ids[snippet.id] = `n${at}`;
      return { ...snippet, id: `n${at}` };
    }),
    sets: document.sets.map((set, at) => {
      ids[set.id] = `s${at}`;
      const entries = set.entries.map((entry, index) => {
        ids[entry.id] = `s${at}.e${index}`;
        return { ...entry, id: `s${at}.e${index}` };
      });
      return { ...set, id: `s${at}`, entries };
    }),
  };
  return { path: PATH, revision: 'r2', raw_text: 'saved', document: renumbered, ids, option_id_map: {}, warnings: [] };
}

const save = async () => {
  document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 's', metaKey: true, bubbles: true }));
  await settle();
};

describe('PromptsPage: what is kept of an item through a save, which numbers the items again by their place', () => {
  beforeEach(() => {
    api.savePromptDocument.mockImplementation(async ({ document }: { document: PromptDocument }) => savedByPosition(document));
  });

  it('keeps a folded set folded, and no other, after the sets were reordered and saved', async () => {
    await mountPage(wide());
    layOut();
    setNamed('beta').querySelector<HTMLButtonElement>('[aria-label="Collapse set"]')!.click();
    await settle();
    expect(setNamed('beta').querySelector('[data-set-entries]')).toBeNull();

    dragTo('gamma', 'mouse', 210, 10);
    await settle();
    expect(order()).toEqual(['gamma', 'alpha', 'beta', 'delta']);
    await save();

    expect(api.savePromptDocument).toHaveBeenCalledTimes(1);
    expect(status()).toBe('Saved');
    expect(setNamed('beta').querySelector('[data-set-entries]')).toBeNull();
    expect(setNamed('alpha').querySelector('[data-set-entries]')).not.toBeNull();
    expect(setNamed('delta').querySelector('[data-set-entries]')).not.toBeNull();
  });

  it('keeps the same snippet open after the snippets were reordered and saved', async () => {
    await mountPage(withSnippets());
    layOutSnippets();
    snippetRow('b').querySelector<HTMLButtonElement>('[aria-label^="Edit snippet"]')!.click();
    await settle();
    const openName = () => target.querySelector<HTMLInputElement>('[aria-label="Snippet name"]')?.value;
    expect(openName()).toBe('b');

    layOutSnippets();
    pointer(snippetRow('c'), 'pointerdown', 'mouse', 110);
    pointer(snippetRow('c'), 'pointermove', 'mouse', 5);
    pointer(snippetRow('c'), 'pointerup', 'mouse', 5);
    await settle();
    expect(snippetRows().map((row) => row.dataset.snippetId)).toEqual(['n2', 'n0', 'n1']);
    await save();

    expect(api.savePromptDocument).toHaveBeenCalledTimes(1);
    expect(status()).toBe('Saved');
    expect(snippetRows().map((row) => row.dataset.snippetId)).toEqual(['n0', 'n1', 'n2']);
    expect(openName()).toBe('b');
  });
});
