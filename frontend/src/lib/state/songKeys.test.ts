import { describe, expect, it } from 'vitest';

import { move, parseSong } from './songBlocks';
import { insertKey, moveKey, positionKey, positionKeys, removeKey } from './songKeys';

describe('songKeys', () => {
  it('keys a song by place, one key per section and none twice', () => {
    expect(positionKeys(3)).toEqual([positionKey(0), positionKey(1), positionKey(2)]);
    expect(new Set(positionKeys(5)).size).toBe(5);
    expect(positionKeys(0)).toEqual([]);
  });

  it('moves a key the way move moves the section, in both directions', () => {
    const song = parseSong('[A]\na\n\n[B]\nb\n\n[C]\nc\n\n[D]\nd');
    const keys = ['a', 'b', 'c', 'd'];
    for (const [from, to] of [[0, 3], [3, 0], [1, 2], [2, 1], [0, 1]] as const) {
      const moved = move(song, from, to).blocks.map((block) => block.tag.slice(1, -1).toLowerCase());
      expect(moveKey(keys, from, to)).toEqual(moved);
    }
  });

  it('inserts and removes a key without touching the others, and never changes its input', () => {
    const keys = ['a', 'b', 'c'];
    expect(insertKey(keys, 0, 'x')).toEqual(['x', 'a', 'b', 'c']);
    expect(insertKey(keys, 2, 'x')).toEqual(['a', 'b', 'x', 'c']);
    expect(insertKey(keys, 3, 'x')).toEqual(['a', 'b', 'c', 'x']);
    expect(removeKey(keys, 1)).toEqual(['a', 'c']);
    expect(keys).toEqual(['a', 'b', 'c']);
  });
});
