import { describe, expect, it } from 'vitest';
import { entryItems, entryPlace, withSlot, type SetBox } from './dragPlaces';

const shown = (rows: ReturnType<typeof withSlot>): string[] => rows.map((row) => ('id' in row ? row.id : 'slot'));

describe('withSlot', () => {
  const ids = ['a', 'b', 'c'];

  it('opens the slot before an id', () => {
    expect(shown(withSlot(ids, 'a'))).toEqual(['slot', 'a', 'b', 'c']);
    expect(shown(withSlot(ids, 'c'))).toEqual(['a', 'b', 'slot', 'c']);
  });

  it('opens the slot last for null, and not at all for undefined', () => {
    expect(shown(withSlot(ids, null))).toEqual(['a', 'b', 'c', 'slot']);
    expect(shown(withSlot(ids, undefined))).toEqual(['a', 'b', 'c']);
  });

  it('opens the slot last when the id is not in the list', () => {
    expect(shown(withSlot(ids, 'gone'))).toEqual(['a', 'b', 'c', 'slot']);
  });

  it('gives a slot in an empty list its own row', () => {
    expect(shown(withSlot([], null))).toEqual(['slot']);
    expect(withSlot([], undefined)).toEqual([]);
  });

  it('keeps every item, and each one its place in the source list, whatever the slot does', () => {
    for (const before of ['a', 'b', 'c', null, undefined]) {
      const items = withSlot(ids, before).filter((row) => 'id' in row);
      expect(items).toEqual([
        { key: 'a', id: 'a', index: 0 },
        { key: 'b', id: 'b', index: 1 },
        { key: 'c', id: 'c', index: 2 },
      ]);
    }
  });

  it('keys the slot as slot', () => {
    expect(withSlot(ids, 'b')[1]).toEqual({ key: 'slot' });
  });
});

/** A set whose entries start at *areaTop*, each *height* tall and touching the one before. */
function box(areaTop: number, ids: string[], height = 50): SetBox {
  return { areaTop, entries: ids.map((id, at) => ({ id, top: areaTop + at * height, height })) };
}

describe('entryItems', () => {
  it('puts a band between the entries of two sets, as tall as everything between the last entry and the next area', () => {
    // Set one: entries at 40 and 90 (ends at 140). Set two's entries start at 220.
    const items = entryItems([box(40, ['a1', 'a2']), box(220, ['b1'])]);
    expect(items.ids).toEqual(['a1', 'a2', null, 'b1']);
    expect(items.heights).toEqual([50, 50, 80, 50]);
    expect(items.firstTop).toBe(40);
  });

  it('measures the band of an empty or a folded set from the start of its own area', () => {
    const items = entryItems([box(40, ['a1']), box(130, []), box(220, ['c1'])]);
    expect(items.ids).toEqual(['a1', null, null, 'c1']);
    expect(items.heights).toEqual([50, 40, 90, 50]);
  });

  it('starts with a band when the first set shows nothing, and ends with one when the last does', () => {
    expect(entryItems([box(40, []), box(130, ['b1'])]).ids).toEqual([null, 'b1']);
    expect(entryItems([box(40, ['a1']), box(130, [])]).ids).toEqual(['a1', null]);
    expect(entryItems([box(40, []), box(130, [])])).toEqual({ ids: [null], heights: [90], firstTop: 40 });
  });

  it('has no band for one set', () => {
    expect(entryItems([box(40, ['a1', 'a2'])])).toEqual({ ids: ['a1', 'a2'], heights: [50, 50], firstTop: 40 });
  });
});

describe('entryPlace', () => {
  // Three sets: [a1 a2 a3] [] [c1 c2], with the entry held taken out of the list by the caller's id.
  const ids = ['a1', 'a2', 'a3', null, null, 'c1', 'c2'];

  it('counts the entries in a set to give the place', () => {
    expect(entryPlace(ids, 'c2', 0)).toEqual({ set: 0, index: 0 });
    expect(entryPlace(ids, 'c2', 1)).toEqual({ set: 0, index: 1 });
    expect(entryPlace(ids, 'c2', 3)).toEqual({ set: 0, index: 3 });
  });

  it('puts a slot just before a band at the end of the set above, and just after it at the start of the set below', () => {
    // Without c2 the list is a1 a2 a3 | | c1: before the first band is the end of set 0.
    expect(entryPlace(ids, 'c2', 3)).toEqual({ set: 0, index: 3 });
    expect(entryPlace(ids, 'c2', 4)).toEqual({ set: 1, index: 0 });
    expect(entryPlace(ids, 'c2', 5)).toEqual({ set: 2, index: 0 });
    expect(entryPlace(ids, 'c2', 6)).toEqual({ set: 2, index: 1 });
  });

  it('puts a slot between two bands in the empty or folded set', () => {
    // Without a1 the list is | | c1: between the two bands is the middle set.
    expect(entryPlace(['a1', null, null, 'c1'], 'a1', 1)).toEqual({ set: 1, index: 0 });
    expect(entryPlace(['a1', null, null, 'c1'], 'a1', 2)).toEqual({ set: 2, index: 0 });
    expect(entryPlace(['a1', null, null, 'c1'], 'c1', 2)).toEqual({ set: 1, index: 0 });
  });

  it('leaves the held entry out of the count', () => {
    expect(entryPlace(ids, 'a2', 2)).toEqual({ set: 0, index: 2 });
    expect(entryPlace(ids, 'a2', 3)).toEqual({ set: 1, index: 0 });
  });

  it('gives the entry its own place at its own index', () => {
    const own = { a1: { set: 0, index: 0 }, a2: { set: 0, index: 1 }, a3: { set: 0, index: 2 }, c1: { set: 2, index: 0 }, c2: { set: 2, index: 1 } };
    for (const [id, place] of Object.entries(own)) expect(entryPlace(ids, id, ids.indexOf(id))).toEqual(place);
  });

  it('starts an empty list in the first set', () => {
    expect(entryPlace([], 'x', 0)).toEqual({ set: 0, index: 0 });
    expect(entryPlace(['a1'], 'a1', 0)).toEqual({ set: 0, index: 0 });
  });
});
