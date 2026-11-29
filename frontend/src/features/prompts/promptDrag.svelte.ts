import type { SvelteSet } from 'svelte/reactivity';
import type { DragPress } from '$lib/actions/dragToReorder';
import { DragController, type DragMeasured, type DragRun } from '$lib/drag/controller.svelte';
import { measureDrag } from '$lib/drag/dragDom';
import type { DragStart, ListDrag } from '$lib/drag/listDrag.svelte';
import type { DropPosition, PromptBuilder } from './builder.svelte';
import { entryItems, entryPlace, type SetBox } from './dragPlaces';

export type DragKind = 'set' | 'entry' | 'snippet';

/** An item of the page that can be lifted. */
export interface PromptItem {
  kind: DragKind;
  id: string;
}

/** The container the copy of a set or an entry carries, so a clone in `<body>` keeps the narrow layout of the cards (see `.sets` in `PromptsPage.svelte`). */
const SETS_CONTAINER = 'prompt-sets';

/** For an entry: the entries and the bands between the sets as `ListDrag` sees them, and the id of each set in that order. */
interface Places {
  ids: (string | null)[];
  setIds: string[];
}

/** What is measured of a lift besides the numbers for `ListDrag`: for an entry, how the sets are laid out. */
interface PromptData {
  places: Places | null;
}

type Measured = DragMeasured<PromptData> | null;

/**
 * Everything in *root* that slides while an item is in the hand: each child that carries a `data-slide-key`.
 * The sections come before any cards inside them, so a card's shift is read after its set's transform.
 */
function sliders(root: HTMLElement): HTMLElement[] {
  const keyed = (els: Iterable<Element>): HTMLElement[] => Array.from(els).filter((el): el is HTMLElement => el instanceof HTMLElement && el.dataset.slideKey !== undefined);
  const sections = Array.from(root.querySelectorAll<HTMLElement>(':scope > [data-set-id]'));
  const inside = sections.flatMap((section) => keyed(section.querySelectorAll(':scope > [data-slide-key], :scope > [data-set-entries] > [data-slide-key]')));
  return [...keyed(root.children), ...inside];
}

/** Measure the sets of *root* for lifting set *id*. */
function measureSets(root: HTMLElement, id: string, press: DragPress): Measured {
  const items = Array.from(root.querySelectorAll<HTMLElement>(':scope > [data-set-id]'));
  const from = items.findIndex((item) => item.dataset.setId === id);
  return from === -1 ? null : { origin: items[from], start: measureDrag(items, from, press), data: { places: null } };
}

/**
 * Measure the entries of every set in *root* for lifting entry *id*, with its card still shown: the entries and the bands between the
 * sets are one list of gap 0. A folded or empty set shows no entries, so it is a band of its own.
 */
function measureEntries(root: HTMLElement, id: string, press: DragPress): Measured {
  const sections = Array.from(root.querySelectorAll<HTMLElement>(':scope > [data-set-id]'));
  const cards: HTMLElement[] = [];
  const boxes: SetBox[] = sections.map((section) => {
    const area = section.querySelector<HTMLElement>(':scope > [data-set-entries]');
    const shown = area === null ? [] : Array.from(area.querySelectorAll<HTMLElement>(':scope > [data-entry-id]'));
    cards.push(...shown);
    return {
      areaTop: area === null ? section.getBoundingClientRect().bottom : area.getBoundingClientRect().top,
      entries: shown.map((card) => {
        const rect = card.getBoundingClientRect();
        return { id: card.dataset.entryId!, top: rect.top, height: rect.height };
      }),
    };
  });
  const { ids, heights, firstTop } = entryItems(boxes);
  const from = ids.indexOf(id);
  const origin = cards.find((card) => card.dataset.entryId === id);
  if (from === -1 || origin === undefined) return null;
  const originRect = origin.getBoundingClientRect();
  const start: DragStart = { from, heights, gap: 0, firstTop, originTop: originRect.top, press: press.y, originLeft: originRect.left, pressX: press.x };
  return { origin, start, data: { places: { ids, setIds: sections.map((section) => section.dataset.setId!) } } };
}

/** Measure the snippets of *root* for lifting snippet *id*: one list of gap 0, with its card still shown. */
function measureSnippets(root: HTMLElement, id: string, press: DragPress): Measured {
  const items = Array.from(root.querySelectorAll<HTMLElement>(':scope > [data-snippet-id]'));
  const from = items.findIndex((item) => item.dataset.snippetId === id);
  return from === -1 ? null : { origin: items[from], start: { ...measureDrag(items, from, press), gap: 0 }, data: { places: null } };
}

/** Move *id* to index *to* among the others of *ids*, through *move*; false when *id* is not in the list or has no other to go by. */
function moveAmong(ids: readonly string[], id: string, to: number, move: (id: string, ref: string, position: DropPosition) => void): boolean {
  if (!ids.includes(id)) return false;
  const others = ids.filter((other) => other !== id);
  const ref = others[to];
  if (ref !== undefined) move(id, ref, 'before');
  else if (others.length > 0) move(id, others[others.length - 1], 'after');
  else return false;
  return true;
}

/**
 * Drag-to-arrange state for the prompt builder: one item at a time is lifted as a copy, a dashed slot opens where it would land, and
 * letting go writes one builder move. The lift, the slides and the landing are the {@link DragController}'s; this class measures the
 * page and maps the landing to a builder call. A set is dragged among the sets, an entry among the entries of every set, a snippet
 * among the snippets.
 */
export class PromptDrag {
  /** The drag the grips bind to (`dragGrip`). */
  readonly controller: DragController<PromptItem, PromptData, string>;
  readonly #builder: PromptBuilder;
  readonly #folded: SvelteSet<string>;

  constructor(builder: PromptBuilder, folded: SvelteSet<string>) {
    this.#builder = builder;
    this.#folded = folded;
    this.controller = new DragController<PromptItem, PromptData, string>({
      same: (a, b) => a.kind === b.kind && a.id === b.id,
      open: (grip) => {
        const root = grip.closest<HTMLElement>('[data-drag-root]');
        if (root === null) return null;
        this.#builder.endTyping();
        return { root, focusScope: document.body };
      },
      measure: ({ kind, id }, root, press) => (kind === 'set' ? measureSets : kind === 'snippet' ? measureSnippets : measureEntries)(root, id, press),
      sliders,
      write: (run, to) => this.#write(run, to),
      landedAs: (run) => run.item.id,
      liftOptions: ({ kind }) => (kind === 'snippet' ? {} : { container: SETS_CONTAINER }),
    });
  }

  /** Where the slot is and how tall, and where the copy is drawn. */
  get list(): ListDrag {
    return this.controller.list;
  }

  /** The item that has just been dropped: it shows its ring for a moment. */
  get landed(): string | null {
    return this.controller.landed;
  }

  /** Whether *kind* *id* is the item in the hand. */
  isHeld(kind: DragKind, id: string): boolean {
    return this.controller.isHeld({ kind, id });
  }

  /**
   * Where the slot is drawn in list *key* (`'sets'`, `'snippets'` or a set's id): before the item with the returned id, last for null,
   * or not in this list for undefined.
   */
  slotIn(key: string): string | null | undefined {
    const { held, data } = this.controller;
    const landing = this.list.landing;
    if (held === null || data === null || landing === null) return undefined;
    const flat = key === 'sets' ? 'set' : key === 'snippets' ? 'snippet' : null;
    if (flat !== null && held.kind === flat) return this.#flat(flat).ids.filter((id) => id !== held.id)[landing] ?? null;
    const { places } = data;
    if (held.kind !== 'entry' || !places) return undefined;
    const place = entryPlace(places.ids, held.id, landing);
    if (places.setIds[place.set] !== key) return undefined;
    const rest = (this.#builder.doc.sets.find((set) => set.id === key)?.entries ?? []).filter((entry) => entry.id !== held.id);
    return rest[place.index]?.id ?? null;
  }

  /** The ids of the sets or the snippets in their one list, and how to move one of them. */
  #flat(kind: 'set' | 'snippet'): { ids: string[]; move: (id: string, ref: string, position: DropPosition) => void } {
    const builder = this.#builder;
    return kind === 'set'
      ? { ids: builder.doc.sets.map((set) => set.id), move: (id, ref, position) => builder.moveSet(id, ref, position) }
      : { ids: builder.doc.snippets.map((snippet) => snippet.id), move: (id, ref, position) => builder.moveSnippet(id, ref, position) };
  }

  /** Write the move of the item of *run* to index *to* among the others of its list; true when it was written. */
  #write(run: DragRun<PromptItem, PromptData>, to: number): boolean {
    const { kind, id } = run.item;
    if (kind === 'entry') return this.#writeEntry(id, run.data.places, to);
    const { ids, move } = this.#flat(kind);
    return moveAmong(ids, id, to, move);
  }

  /** An entry goes into the set and place its slot was in; a folded set opens, with the entry first in it. */
  #writeEntry(id: string, places: Places | null, to: number): boolean {
    const { sets } = this.#builder.doc;
    if (places === null || !sets.some((set) => set.entries.some((entry) => entry.id === id))) return false;
    const place = entryPlace(places.ids, id, to);
    const target = sets.find((set) => set.id === places.setIds[place.set]);
    if (target === undefined) return false;
    const ref = target.entries.filter((entry) => entry.id !== id)[place.index];
    this.#builder.moveEntry(id, target.id, ref?.id ?? null, ref === undefined ? 'after' : 'before');
    this.#folded.delete(target.id);
    return true;
  }
}
