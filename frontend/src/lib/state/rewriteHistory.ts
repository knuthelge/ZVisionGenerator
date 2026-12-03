import type { DraftState, EnhancedRewrite, EnhancedSource } from '$lib/types';
import { sameBoxes } from './promptEnhance';
import { editedHistory, pushVersion, scratchedPosition, shownPosition, versionStepper, withoutRecord, type StepperState, type VersionReader } from './versions';

/** What an Image or Video version holds: the prompt, the scene, and the later boxes of a video made in parts. */
interface Shown {
  prompt: string;
  scene: string;
  nextParts: string[];
}

/** Two versions are the same text when the prompt, the scene and the boxes are equal. */
const READER: VersionReader<Shown, EnhancedRewrite> = {
  valueOf: ({ prompt, scene, nextParts }) => ({ prompt, scene, nextParts: nextParts ?? [] }),
  same: (a, b) => a.prompt === b.prompt && a.scene === b.scene && sameBoxes(a.nextParts, b.nextParts),
};

/** The draft fields the Enhanced text and its versions live in. */
type EnhancedState = Pick<DraftState, 'enhancedPrompt' | 'enhancedScene' | 'enhancedNextParts' | 'enhancedFrom' | 'enhancedHistory' | 'enhancedScratched'>;

/** What the draft's Enhanced text shows. */
function shownPair(state: Pick<EnhancedState, 'enhancedPrompt' | 'enhancedScene' | 'enhancedNextParts'>): Shown {
  return { prompt: state.enhancedPrompt, scene: state.enhancedScene, nextParts: state.enhancedNextParts };
}

/** The fields to set to show *entry*, or nothing shown: the versions stay, and none is scratched. */
function showing(entry: Shown, from: EnhancedSource | null): Pick<EnhancedState, 'enhancedPrompt' | 'enhancedScene' | 'enhancedNextParts' | 'enhancedFrom' | 'enhancedScratched'> {
  return { enhancedPrompt: entry.prompt, enhancedScene: entry.scene, enhancedNextParts: entry.nextParts, enhancedFrom: from, enhancedScratched: null };
}

/** Whether the draft has Enhanced text in the prompt, the scene or a later box. */
function hasEnhanced(state: Pick<EnhancedState, 'enhancedPrompt' | 'enhancedScene' | 'enhancedNextParts'>): boolean {
  return state.enhancedPrompt.trim() !== '' || state.enhancedScene.trim() !== '' || state.enhancedNextParts.some((box) => box.trim() !== '');
}

/** Add *rewrite* as the newest version, keeping the earlier ones (whatever text they were made from) up to `VERSION_LIMIT`. */
export function pushRewrite(history: readonly EnhancedRewrite[], rewrite: EnhancedRewrite): EnhancedRewrite[] {
  return pushVersion(history, rewrite, READER);
}

/** The fields an Enhance result sets: the result is shown and is the newest version. */
export function rewriteResultPatch(state: Pick<EnhancedState, 'enhancedHistory'>, rewrite: EnhancedRewrite): Partial<DraftState> {
  return { ...showing(READER.valueOf(rewrite), rewrite.from), enhancedHistory: pushRewrite(state.enhancedHistory, rewrite) };
}

/** What the stepper shows for the draft, or null for none (it is hidden then); see `versionStepper`. Hidden while *running* and when auto-enhance is on. */
export function rewriteStepper(state: DraftState, running = false): StepperState | null {
  if (running || state.enhanceAuto) return null;
  return versionStepper(state.enhancedHistory.length, hasEnhanced(state), shownPosition(state.enhancedHistory, shownPair(state), READER), state.enhancedScratched);
}

/** The fields to set to show version *index* (1-based); an index outside the versions changes nothing. */
export function stepRewritePatch(state: Pick<EnhancedState, 'enhancedHistory'>, index: number): Partial<DraftState> {
  const entry = state.enhancedHistory[index - 1];
  return entry === undefined ? {} : showing(READER.valueOf(entry), entry.from);
}

/** The fields to set to empty the Enhanced text, so Generate sends your text; the versions stay and ‹ brings back the one that was emptied. */
export function scratchRewritePatch(state: EnhancedState): Partial<DraftState> {
  return { enhancedPrompt: '', enhancedScene: '', enhancedNextParts: [], enhancedFrom: null, enhancedScratched: scratchedPosition(state.enhancedHistory, shownPair(state), hasEnhanced(state), READER) };
}

/** The fields to set to drop every version and the Enhanced text: what a recent-prompt pick does. */
export function clearRewritesPatch(): Partial<DraftState> {
  return { enhancedPrompt: '', enhancedScene: '', enhancedNextParts: [], enhancedFrom: null, enhancedHistory: [], enhancedScratched: null };
}

/**
 * The fields to set when the Enhanced text becomes *prompt*, *scene* and *nextParts* by hand (typing, a trigger word put in); the boxes stay as they are when
 * *nextParts* is left out. Text typed by hand is no longer what the enhancer wrote, so the record is dropped. Typing in a shown version replaces that
 * version's text, found by its text before the edit, and drops its record there too; emptying the prompt, the scene and every box is a Scratch.
 */
export function editEnhancedPatch(state: EnhancedState, edit: { prompt: string; scene: string; nextParts?: string[] }): Partial<DraftState> {
  const entry: Shown = { prompt: edit.prompt, scene: edit.scene, nextParts: edit.nextParts ?? state.enhancedNextParts };
  if (!hasEnhanced({ enhancedPrompt: entry.prompt, enhancedScene: entry.scene, enhancedNextParts: entry.nextParts })) return scratchRewritePatch(state);
  const position = hasEnhanced(state) ? shownPosition(state.enhancedHistory, shownPair(state), READER) : -1;
  const history = editedHistory(state.enhancedHistory, position, (earlier) => ({ ...entry, from: withoutRecord(earlier.from) as EnhancedSource }));
  return { ...showing(entry, withoutRecord(state.enhancedFrom)), enhancedHistory: history };
}
