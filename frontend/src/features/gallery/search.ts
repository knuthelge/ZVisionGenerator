/** How long typing in the Gallery search pauses before the search runs, in milliseconds. */
export const SEARCH_DEBOUNCE_MS = 250;

/** The longest search, in characters, that Select mode's line quotes in full. */
const QUOTED_QUERY_MAX = 24;

/** A count of files as the search shows it: `1 file`, `12 files`. */
export function fileCount(count: number): string {
  return `${count.toLocaleString()} file${count === 1 ? '' : 's'}`;
}

/** A search in typographic quotes, cut at 24 characters with an ellipsis so a count after it stays in view. */
export function quotedQuery(query: string): string {
  const letters = Array.from(query.trim());
  const text = letters.length > QUOTED_QUERY_MAX ? `${letters.slice(0, QUOTED_QUERY_MAX).join('').trimEnd()}…` : letters.join('');
  return `“${text}”`;
}
