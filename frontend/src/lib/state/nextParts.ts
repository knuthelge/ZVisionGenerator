import type { DraftState } from '$lib/types';
import { submittedNextParts, submittedPair } from './promptEnhance';
import type { ChainPlan } from './videoParts';

/** What a video's boxes hold before and while it is made in parts (Auto chain). */
export interface PartsCaps {
  showScene: boolean;
  showPromptInline: boolean;
  promptFileMode: boolean;
  ideaMode?: boolean;
}

/** Whether the list of parts shows: a video's Scene and Part 1 boxes, typed, in a job Auto chain makes in parts. An idea has neither. */
export function partsShown(caps: PartsCaps, plan: Pick<ChainPlan, 'chaining'>): boolean {
  return caps.showScene && caps.showPromptInline && !caps.promptFileMode && !caps.ideaMode && plan.chaining;
}

/** Whether Generate sends the later boxes: a typed video pair with Auto chain shown and on, whether or not the memory answer has made a plan. The server makes the plan and ignores them when the job runs as one clip. */
export function nextPartsSent(caps: PartsCaps & { showAutoChain: boolean }, state: Pick<DraftState, 'autoChain'>): boolean {
  return caps.showScene && caps.showPromptInline && !caps.promptFileMode && !caps.ideaMode && caps.showAutoChain && state.autoChain;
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

/** *added* after *text*, one space between; a blank *text* becomes *added* as it is. */
export function appendText(text: string, added: string): string {
  const current = text.trimEnd();
  return current === '' ? added : `${current} ${added}`;
}

/** The later boxes Generate sends: each trimmed, the blanks at the end dropped (a blank between two filled boxes keeps its place). */
export function sentNextParts(boxes: readonly string[]): string[] {
  const trimmed = boxes.map((box) => box.trim());
  while (trimmed.length > 0 && trimmed[trimmed.length - 1] === '') trimmed.pop();
  return trimmed;
}

/** The texts Generate sends for a video in parts: the Scene, Part 1 and each later box, each Enhanced where Generate sends that, else yours. */
export interface SentTexts {
  scene: string;
  action: string;
  nextParts: string[];
}

/** What Generate sends as the Scene, Part 1 and the later parts. The one place the notes, Triggers and the form read. */
export function sentTexts(state: DraftState): SentTexts {
  const pair = submittedPair(state);
  return { scene: pair.scene, action: pair.prompt, nextParts: sentNextParts(submittedNextParts(state)) };
}

/** How the boxes are read (mirrors `parts_reading`): `scene` when only the Scene may hold text, `story` for a lone Part 1, `parts` when any later box has text. */
export type BoxReading = 'scene' | 'story' | 'parts';

export function boxReading(action: string, nextParts: readonly string[]): BoxReading {
  if (nextParts.some((box) => !blank(box))) return 'parts';
  return blank(action) ? 'scene' : 'story';
}

/** Part 1's placeholder: what the whole video does while it stands alone, what happens in its seconds once later boxes are filled. */
export function actionPlaceholder(reading: BoxReading): string {
  return reading === 'parts' ? 'What happens' : 'What happens in the video';
}

/** The placeholder of a box from Part 2 on. */
export const NEXT_PART_PLACEHOLDER = 'What happens next';

/** The placeholder of a blank Enhanced box: Generate sends yours. */
export const BLANK_ENHANCED_PART = 'Not rewritten. Generate sends yours.';

/**
 * The one muted line above Generate, worked out from the texts it sends, or null for none. One line at a time: the lone-Part-1 and Scene-only
 * lines come first, then the missing Scene. Later boxes that are partly filled need no line (the empty ones already read "What happens next").
 *
 * @param parts The part count.
 * @param enhanceAuto Whether Enhance each image when generating is on: the job writes the parts, so the lines about parts that get only the Scene do not apply.
 */
export function partsNote(sent: SentTexts, parts: number, enhanceAuto = false): string | null {
  const later = sent.nextParts.some((box) => !blank(box));
  const hasScene = !blank(sent.scene);
  const hasAction = !blank(sent.action);
  if (!enhanceAuto && !later && hasAction && parts >= 2) {
    return parts === 2 ? 'Part 2 gets only the Scene. Enhance spreads Part 1 over both parts.' : `Parts 2–${parts} get only the Scene. Enhance spreads Part 1 over all parts.`;
  }
  if (!enhanceAuto && !later && !hasAction && hasScene) return 'Every part gets only the Scene. Enhance writes what happens.';
  if (!hasScene && (hasAction || later)) return 'Without a Scene, people and places may change between parts.';
  return null;
}

/** The note for the form as it stands: none unless the list of parts shows. */
export function shownPartsNote(caps: PartsCaps, state: DraftState, plan: Pick<ChainPlan, 'chaining' | 'parts'>): string | null {
  return partsShown(caps, plan) ? partsNote(sentTexts(state), plan.parts ?? 0, state.enhanceAuto) : null;
}

export interface PartRow {
  /** The part's number, from 2. */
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

/** A span as the part's label shows it: `7.3–13.7 s`. */
function span(start: number, seconds: number): string {
  return `${edge(start)}–${edge(start + seconds)} s`;
}

/** Part 1's span in the finished video (*offset* seconds in, for an extension): `0–7.3 s`. Empty before the plan has a part. */
export function actionSpan(partSeconds: readonly number[], offset: number): string {
  return partSeconds.length === 0 ? '' : span(offset, partSeconds[0]);
}

/**
 * The rows after Part 1: one per part from Part 2, with its span in the finished video (*offset* seconds in, for an extension) and its box text.
 * A box beyond the last part is no row: its text goes to the last row, which names it, as the server sends it to that part.
 *
 * @param nextParts What the boxes hold; box 0 is Part 2.
 * @param partSeconds Each part's length; the part count is its length.
 * @param offset Where the first part starts in the finished video.
 */
export function partRows(nextParts: readonly string[], partSeconds: readonly number[], offset: number): PartRow[] {
  const parts = partSeconds.length;
  const carriedAt = nextParts.map((box, at) => (at >= parts - 1 && !blank(box) ? at + 2 : 0)).filter(Boolean);
  let start = offset + (partSeconds[0] ?? 0);
  return partSeconds.slice(1).map((seconds, at) => {
    const last = at === parts - 2;
    const row = {
      index: at + 2,
      label: `Part ${at + 2}`,
      span: span(start, seconds),
      text: nextParts[at] ?? '',
      carried: last && carriedAt.length > 0 ? carriedNote(parts, carriedAt) : null,
    };
    start += seconds;
    return row;
  });
}
