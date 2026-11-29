/** An item row carries its place in the source list, so numbers, labels and Move up/down do not shift while a slot is open. */
export type Row = { key: string; id: string; index: number } | { key: 'slot' };

/**
 * The rows of a list: every item (the held one stays, hidden), with the slot before *beforeId*, last for null, or none for undefined.
 * An id that is not in *ids* puts the slot last.
 */
export function withSlot(ids: readonly string[], beforeId: string | null | undefined): Row[] {
  const rows: Row[] = ids.map((id, index) => ({ key: id, id, index }));
  if (beforeId === undefined) return rows;
  const at = beforeId === null ? -1 : ids.indexOf(beforeId);
  rows.splice(at === -1 ? rows.length : at, 0, { key: 'slot' });
  return rows;
}

/** What the page measures of one set before an entry is lifted. */
export interface SetBox {
  /** The viewport height where the set's entries start: the top of its entry area, or the bottom of the set when it is folded. */
  areaTop: number;
  /** The entries the set shows, in order; none for an empty or a folded set. */
  entries: { id: string; top: number; height: number }[];
}

/** The entries of all sets as one list for `ListDrag`: each shown entry, and a band (id null) between the entry areas of two sets. */
export interface EntryItems {
  ids: (string | null)[];
  heights: number[];
  firstTop: number;
}

/**
 * Lay the entries of *sets* out as one list: the first set's entries, a band, the second set's entries, and so on. A band is everything
 * between the last entry of a set (or the start of its area when it shows none) and the start of the next set's area: the "+ Add
 * prompt" row, the gap, the next head. The list has no gap of its own, so the heights alone make the layout.
 */
export function entryItems(sets: readonly SetBox[]): EntryItems {
  const ids: (string | null)[] = [];
  const heights: number[] = [];
  sets.forEach((set, at) => {
    for (const entry of set.entries) {
      ids.push(entry.id);
      heights.push(entry.height);
    }
    const next = sets[at + 1];
    if (next === undefined) return;
    const last = set.entries.at(-1);
    ids.push(null);
    heights.push(next.areaTop - (last === undefined ? set.areaTop : last.top + last.height));
  });
  return { ids, heights, firstTop: sets[0]?.areaTop ?? 0 };
}

/**
 * Which set and which place in it the slot is in, when it sits before item *landing* of the list without *held*. The bands before it
 * count the sets, and the entries since the last band give the place. Just before a band is the end of the set above it, just after
 * a band the start of the set below, and between two bands an empty or a folded set.
 */
export function entryPlace(ids: readonly (string | null)[], held: string, landing: number): { set: number; index: number } {
  let set = 0;
  let index = 0;
  for (const id of ids.filter((item) => item !== held).slice(0, landing)) {
    if (id === null) {
      set += 1;
      index = 0;
    } else {
      index += 1;
    }
  }
  return { set, index };
}
