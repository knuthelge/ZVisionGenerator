import type { ChainPlan } from './videoParts';

/** Whether the Parts group shows (and its boxes are sent): a video's Scene and Action boxes, typed, in a job Auto chain makes in parts. An idea has neither. */
export function partsShown(caps: { showScene: boolean; showPromptInline: boolean; promptFileMode: boolean; ideaMode?: boolean }, plan: Pick<ChainPlan, 'chaining'>): boolean {
  return caps.showScene && caps.showPromptInline && !caps.promptFileMode && !caps.ideaMode && plan.chaining;
}

const QUOTE_MARKS = /["“”]/;
const SENTENCE_END = new Set(['.', '!', '?', '…']);
const CLOSING_QUOTES = new Set(['"', '”']);
const ABBREVIATIONS = new Set(['mr.', 'mrs.', 'ms.', 'dr.', 'st.', 'prof.', 'jr.', 'sr.', 'vs.', 'e.g.', 'i.e.']);

/** Whether *text* holds a double quote, straight or curly. */
export function hasQuote(text: string): boolean {
  return QUOTE_MARKS.test(text);
}

/** Whether the last word of *text* (which ends in a period) is a common abbreviation such as `Dr.`. */
function endsWithAbbreviation(text: string): boolean {
  const word = (text.trimEnd().split(/\s+/).pop() ?? '').toLowerCase().replace(/^["“'([]+/, '');
  return ABBREVIATIONS.has(word);
}

/** Whether the terminator at *index* ends a sentence, given the quote state. */
function endsSentence(text: string, index: number, inQuote: boolean): boolean {
  if (text[index] === '.' && endsWithAbbreviation(text.slice(0, index + 1))) return false;
  const after = index + 1;
  if (!inQuote) return after >= text.length || /\s/.test(text[after]);
  if (after >= text.length || !CLOSING_QUOTES.has(text[after])) return false;
  const rest = text.slice(after + 1);
  if (rest !== '' && !/\s/.test(rest[0])) return false;
  const following = rest.trimStart();
  return following === '' || !/^\p{Ll}/u.test(following);
}

/** Split *text* into trimmed sentences, each with whether it holds a double quote. A port of `_split_sentences` (`utils/prompt_compose.py`). */
function splitSentences(text: string): { sentence: string; quoted: boolean }[] {
  const sentences: { sentence: string; quoted: boolean }[] = [];
  let buffer = '';
  let quoted = false;
  let inQuote = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    buffer += char;
    if (char === '"' || char === '“' || char === '”') {
      quoted = true;
      inQuote = char === '"' ? !inQuote : char === '“';
    } else if (SENTENCE_END.has(char) && endsSentence(text, index, inQuote)) {
      if (inQuote) {
        index += 1;
        buffer += text[index];
        inQuote = false;
      }
      sentences.push({ sentence: buffer.trim(), quoted });
      buffer = '';
      quoted = false;
    }
  }
  sentences.push({ sentence: buffer.trim(), quoted });
  return sentences;
}

/**
 * Split *text* into what is spoken and what is not: every sentence with a double quote goes to `quoted`, the others to `rest`, each
 * joined by single spaces. Text without a quote is `rest` as it is. The sentence rules are the server's (`strip_quoted_lines`).
 */
export function splitQuoted(text: string): { rest: string; quoted: string } {
  if (!hasQuote(text)) return { rest: text, quoted: '' };
  const sentences = splitSentences(text).filter(({ sentence }) => sentence !== '');
  return {
    rest: sentences.filter(({ quoted }) => !quoted).map(({ sentence }) => sentence).join(' '),
    quoted: sentences.filter(({ quoted }) => quoted).map(({ sentence }) => sentence).join(' '),
  };
}

/** *lines* with box *index* (0-based) set to *value*, the list padded with blanks as far as it needs. */
export function setLine(lines: readonly string[], index: number, value: string): string[] {
  const next = Array.from({ length: Math.max(lines.length, index + 1) }, (_, at) => lines[at] ?? '');
  next[index] = value;
  return next;
}

/** *added* after box *index*'s text, one space between; a blank box takes it as it is. */
export function addToLine(lines: readonly string[], index: number, added: string): string[] {
  const current = (lines[index] ?? '').trimEnd();
  return setLine(lines, index, current === '' ? added : `${current} ${added}`);
}

/** The lines Generate sends: each trimmed, the blanks at the end dropped (a blank between two filled boxes keeps its place). */
export function sentPartLines(lines: readonly string[]): string[] {
  const trimmed = lines.map((line) => line.trim());
  while (trimmed.length > 0 && trimmed[trimmed.length - 1] === '') trimmed.pop();
  return trimmed;
}

export interface PartRow {
  /** The part's number, from 1. */
  index: number;
  /** `Part 3`. */
  label: string;
  /** Where the part sits in the finished video: `10–15 s`. */
  span: string;
  /** What its box holds. */
  text: string;
  /** The last row only: what to tell about the text of the boxes beyond the last part, which is added to it; null when there is none. */
  carried: string | null;
}

/** A number of seconds as a span edge writes it: one decimal, none when it is whole (`5.04` is `5`, `4.5` stays). */
function edge(seconds: number): string {
  return String(Number(seconds.toFixed(1)));
}

function blank(text: string | undefined): boolean {
  return (text ?? '').trim() === '';
}

/** `4`, `4 and 5`, `4, 5 and 6`. */
function numberList(numbers: readonly number[]): string {
  return numbers.length < 2 ? numbers.join('') : `${numbers.slice(0, -1).join(', ')} and ${numbers[numbers.length - 1]}`;
}

/** The note under the last part about the boxes beyond it, whose text it takes. */
function carriedNote(parts: number, carried: readonly number[]): string {
  return carried.length === 1 ? `Part ${carried[0]}’s text is added to Part ${parts}.` : `The text of Parts ${numberList(carried)} is added to Part ${parts}.`;
}

/**
 * The rows of the Parts group: one per part, with its span in the finished video (*offset* seconds in, for an extension) and its box text.
 * A box beyond the last part is no row: its text goes to the last row, which names it, as the server sends it to that part.
 *
 * @param lines What the boxes hold.
 * @param partSeconds Each part's length; the part count is its length.
 * @param offset Where the first part starts in the finished video.
 */
export function partRows(lines: readonly string[], partSeconds: readonly number[], offset: number): PartRow[] {
  const parts = partSeconds.length;
  const carriedAt = lines.map((line, at) => (at >= parts && !blank(line) ? at + 1 : 0)).filter(Boolean);
  let start = offset;
  return partSeconds.map((seconds, at) => {
    const last = at === parts - 1;
    const span = `${edge(start)}–${edge(start + seconds)} s`;
    start += seconds;
    return {
      index: at + 1,
      label: `Part ${at + 1}`,
      span,
      text: lines[at] ?? '',
      carried: last && carriedAt.length > 0 ? carriedNote(parts, carriedAt) : null,
    };
  });
}
