// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { firePointer } from '../../test-utils/pointer';
import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import SongBlocks from './SongBlocks.svelte';

// Every section keeps its own fields through the edits the box makes, so no field ever holds another section's height.

const probe = vi.hoisted(() => ({ coarse: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return { ...actual, layout: { mode: 'wide', compact: false, short: false, get coarse() { return probe.coarse; } } };
});

const THREE = '[Verse]\nla la la la\n\n[Chorus]\nhey\n\n[Outro]\nbye bye';

let target: HTMLDivElement;
let app: Record<string, unknown> | null = null;
let props: { value: string; asText?: boolean; oninput: (text: string) => void };

beforeEach(() => {
  // jsdom has no Web Animations API, which the menu's enter transition calls.
  Element.prototype.animate = vi.fn(() => ({ cancel: vi.fn(), finished: Promise.resolve(), onfinish: null })) as unknown as Element['animate'];
  // jsdom lays nothing out: a field's content is as tall as its text is long, so a height is right only for the words it holds.
  vi.spyOn(HTMLTextAreaElement.prototype, 'scrollHeight', 'get').mockImplementation(function (this: HTMLTextAreaElement) { return this.value.length * 10; });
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
  vi.useRealTimers();
  vi.restoreAllMocks();
});

const settle = async (): Promise<void> => {
  await Promise.resolve();
  flushSync();
  await new Promise((resolve) => setTimeout(resolve, 0));
  flushSync();
};

async function mountSong(value: string): Promise<void> {
  props = reactiveProps({
    value,
    placeholder: 'Lyrics',
    asText: false,
    onastext: () => undefined,
    oninput: (text: string) => { props.value = text; },
  });
  app = mount(SongBlocks, { target, props });
  await settle();
}

const fields = () => Array.from(target.querySelectorAll<HTMLTextAreaElement>('textarea.blk-text'));
const fieldAt = (index: number) => document.getElementById(`ws-lyrics-block-${index}`) as HTMLTextAreaElement;
const gripAt = (index: number) => document.getElementById(`ws-lyrics-grip-${index}`) as HTMLButtonElement;
const words = () => fields().map((field) => field.value);
/** The field that holds *text*, wherever it is now. */
const holding = (text: string): HTMLTextAreaElement => fields().find((field) => field.value === text)!;
/** The id of the focused element, once the focus has reached *expected* (it moves a timer after the render) or the wait runs out. */
const focusedId = async (expected: string): Promise<string | undefined> => {
  await vi.waitFor(() => expect(document.activeElement?.id).toBe(expected), { timeout: 2000 }).catch(() => undefined);
  return document.activeElement?.id;
};
const press = (index: number, key: string) => gripAt(index).dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
const type = (field: HTMLTextAreaElement, text: string) => {
  field.value = text;
  field.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
};

/** Every field is as tall as its own words, as autogrow leaves it once it has measured. */
function expectOwnHeights(): void {
  for (const field of fields()) expect(field.style.height).toBe(`${field.value.length * 10}px`);
}

/** Let autogrow measure every field, as it does after a render. */
const measured = async (): Promise<void> => {
  await settle();
  expectOwnHeights();
};

function touch(node: EventTarget, kind: string, y: number): void {
  firePointer(node, kind, 'touch', { x: 5, y });
  flushSync();
}

/** Lay the blocks out 100px apart and 40px tall, as the drag measures them when it starts. */
function layOut(): void {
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

describe('SongBlocks: each section keeps its own fields', () => {
  it('moves a dropped section\'s field with it, and every field is as tall as its own words at once', async () => {
    await mountSong(THREE);
    await measured();
    layOut();
    const [verse, chorus, outro] = fields();
    touch(gripAt(0), 'pointerdown', 20);
    touch(gripAt(0), 'pointermove', 400);
    touch(gripAt(0), 'pointerup', 400);
    // Autogrow has not run yet: no field may hold another section's height in the meantime.
    expect(words()).toEqual(['hey', 'bye bye', 'la la la la']);
    expect(fields()).toEqual([chorus, outro, verse]);
    expectOwnHeights();
    await measured();
    expect(fieldAt(2)).toBe(verse);
  });

  it('keeps every field with its section after a key move, with the focus on the moved grip', async () => {
    await mountSong(THREE);
    await measured();
    const [verse, chorus, outro] = fields();
    gripAt(0).focus();
    press(0, 'ArrowDown');
    flushSync();
    expect(fields()).toEqual([chorus, verse, outro]);
    expectOwnHeights();
    expect(await focusedId('ws-lyrics-grip-1')).toBe('ws-lyrics-grip-1');
    await measured();
    expect(words()).toEqual(['hey', 'la la la la', 'bye bye']);
  });

  it('keeps every field with its section after Move up from the menu, with the focus on its ⋯', async () => {
    await mountSong(THREE);
    await measured();
    const [verse, chorus, outro] = fields();
    (document.getElementById('ws-lyrics-actions-2') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-move-up"]') as HTMLElement).click();
    flushSync();
    expect(fields()).toEqual([verse, outro, chorus]);
    expectOwnHeights();
    expect(await focusedId('ws-lyrics-actions-1')).toBe('ws-lyrics-actions-1');
  });

  it('keeps the other sections\' fields when one is added, copied or removed', async () => {
    await mountSong(THREE);
    await measured();
    const [verse, chorus, outro] = fields();
    (document.querySelector('[data-action="song-add-bridge"]') as HTMLButtonElement).click();
    await settle();
    expect(words()).toEqual(['la la la la', 'hey', 'bye bye', '']);
    expect(fields().slice(0, 3)).toEqual([verse, chorus, outro]);
    (document.getElementById('ws-lyrics-actions-0') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-duplicate"]') as HTMLElement).click();
    await settle();
    expect(words()).toEqual(['la la la la', 'la la la la', 'hey', 'bye bye', '']);
    expect(fieldAt(0)).toBe(verse);
    expect(fieldAt(2)).toBe(chorus);
    expect(fieldAt(3)).toBe(outro);
    (document.getElementById('ws-lyrics-actions-1') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-remove"]') as HTMLElement).click();
    await measured();
    expect(words()).toEqual(['la la la la', 'hey', 'bye bye', '']);
    expect(fieldAt(0)).toBe(verse);
    expect(fieldAt(1)).toBe(chorus);
    expect(fieldAt(2)).toBe(outro);
  });

  it('keeps the fields through a rename', async () => {
    await mountSong(THREE);
    await measured();
    const before = fields();
    (document.getElementById('ws-lyrics-type-1') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-section-bridge"]') as HTMLElement).click();
    await settle();
    expect(props.value).toContain('[Bridge]');
    expect(fields()).toEqual(before);
  });

  it('keeps the field being typed in, and its focus, however long the typing goes, also after a move', async () => {
    await mountSong(THREE);
    await measured();
    gripAt(0).focus();
    press(0, 'ArrowDown');
    await settle();
    const verse = holding('la la la la');
    const before = fields();
    verse.focus();
    for (const text of ['la la la la!', 'la la la la!!', 'la la la la!!\nmore']) {
      type(verse, text);
      expect(document.activeElement).toBe(verse);
      expect(fields()).toEqual(before);
    }
    await measured();
    expect(holding('la la la la!!\nmore')).toBe(verse);
  });

  it('keeps the field of the untitled words, and the focus in it, while typing', async () => {
    await mountSong('words first\n\n[Verse]\nla');
    await measured();
    const lead = document.getElementById('ws-lyrics') as HTMLTextAreaElement;
    lead.focus();
    type(lead, 'words first!');
    expect(document.getElementById('ws-lyrics')).toBe(lead);
    expect(document.activeElement).toBe(lead);
  });

  it('keeps the sections\' fields when the untitled words are given a name', async () => {
    await mountSong('words first\n\n[Verse]\nla');
    await measured();
    const verse = holding('la');
    (document.getElementById('ws-lyrics-name-lead') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-section-intro"]') as HTMLElement).click();
    await measured();
    expect(words()).toEqual(['words first', 'la']);
    expect(holding('la')).toBe(verse);
  });
});

describe('SongBlocks: a text the box did not write is read by place', () => {
  it('shows the right words, at their own heights, after a tag typed by hand splits a block', async () => {
    await mountSong(THREE);
    await measured();
    const field = fieldAt(0);
    field.focus();
    type(field, 'la la\n[Bridge]\nla la');
    await measured();
    expect(words()).toEqual(['la la', 'la la', 'hey', 'bye bye']);
    expect(await focusedId('ws-lyrics-block-1')).toBe('ws-lyrics-block-1');
  });

  it('shows the right words after Edit as text, a helper result and a version step', async () => {
    await mountSong(THREE);
    await measured();
    props.asText = true;
    await settle();
    expect((document.getElementById('ws-lyrics') as HTMLTextAreaElement).value).toBe(THREE);
    props.value = '[Verse]\nsung by hand';
    props.asText = false;
    await measured();
    expect(words()).toEqual(['sung by hand']);
    props.value = '[Chorus]\nfrom the helper\n\n[Verse]\nsecond\n\n[Bridge]\nthird';
    await measured();
    expect(words()).toEqual(['from the helper', 'second', 'third']);
    props.value = THREE;
    await measured();
    expect(words()).toEqual(['la la la la', 'hey', 'bye bye']);
  });

  it('shows the right words after Undo of a move, after more than one edit, in the fields it had', async () => {
    await mountSong(THREE);
    await measured();
    const [verse, chorus, outro] = fields();
    press(0, 'ArrowDown');
    await settle();
    press(1, 'ArrowDown');
    await measured();
    expect(fields()).toEqual([chorus, outro, verse]);
    (document.getElementById('ws-lyrics-undo') as HTMLButtonElement).click();
    flushSync();
    // Autogrow has not run yet: the fields are the ones the sections had, so none holds another section's height.
    expect(words()).toEqual(['hey', 'la la la la', 'bye bye']);
    expect(fields()).toEqual([chorus, verse, outro]);
    expectOwnHeights();
    await measured();
  });

  it('gives a restored section its own key when a removal is undone, in the field it had', async () => {
    await mountSong(THREE);
    await measured();
    // An earlier edit, so the sections carry keys of their own.
    press(0, 'ArrowDown');
    await settle();
    const [chorus, verse, outro] = fields();
    (document.getElementById('ws-lyrics-actions-1') as HTMLButtonElement).click();
    await settle();
    (document.querySelector('[data-action="song-remove"]') as HTMLElement).click();
    await measured();
    expect(fields()).toEqual([chorus, outro]);
    (document.getElementById('ws-lyrics-undo') as HTMLButtonElement).click();
    await measured();
    expect(words()).toEqual(['hey', 'la la la la', 'bye bye']);
    expect(fields()[0]).toBe(chorus);
    expect(fields()[2]).toBe(outro);
    expect(new Set(fields()).size).toBe(3);
    // The restored section is a field of its own, and typing in each keeps its words apart.
    const restored = fieldAt(1);
    expect(restored).not.toBe(verse);
    type(restored, 'la la!');
    expect(words()).toEqual(['hey', 'la la!', 'bye bye']);
    expect(fields()[0]).toBe(chorus);
    expect(fields()[2]).toBe(outro);
  });

  it('shows the right words after the text goes empty', async () => {
    await mountSong(THREE);
    await measured();
    props.value = '';
    await settle();
    expect(target.querySelectorAll('[data-testid="song-block"]')).toHaveLength(0);
  });
});
