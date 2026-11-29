/**
 * Keys for the sections of a song, kept apart from the text. The text has no identity of its own (every change parses it again),
 * so the box carries one key per section and maps the keys the way each structural edit maps the sections. A key that stays with
 * its section lets the page keep that section's elements when the section moves.
 */

/** The key of the section at *index* when nothing says where the section came from: its place. */
export function positionKey(index: number): string {
  return `at-${index}`;
}

/** The keys of a song of *count* sections, by place. */
export function positionKeys(count: number): string[] {
  return Array.from({ length: count }, (_, index) => positionKey(index));
}

/** *keys* with the key at *from* moved to the final index *to*, the keys between shifting by one: the same mapping as `move` in `songBlocks`. */
export function moveKey(keys: readonly string[], from: number, to: number): string[] {
  const next = [...keys];
  const [key] = next.splice(from, 1);
  next.splice(to, 0, key);
  return next;
}

/** *keys* with *key* inserted at *index*. */
export function insertKey(keys: readonly string[], index: number, key: string): string[] {
  return [...keys.slice(0, index), key, ...keys.slice(index)];
}

/** *keys* without the key at *index*. */
export function removeKey(keys: readonly string[], index: number): string[] {
  return keys.filter((_, at) => at !== index);
}
