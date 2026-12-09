import type { DraftState, JobMemory, MemoryRow } from '$lib/types';
import { currentRow, lowMemoryLevelKey } from './memoryEstimate';

/**
 * What Auto chain will do with the job as set, from the memory answer. Each row of a clip or an extension that Auto chain would split (Too large once room for other programs is left free, or longer than
 * the Longest part) carries the same job made in parts (`row.chain`), so the plan follows the level the form holds without asking again. Pure.
 */
export interface ChainPlan {
  /** The Auto chain switch is on, in a kind whose model can extend. */
  on: boolean;
  /** The memory level the form holds (the tag's level: Low memory `on`/`off`), or null for a model with no choice. */
  level: string | null;
  /** The job is made in parts. */
  chaining: boolean;
  /** The part count while chaining, else null. */
  parts: number | null;
  /** Part 1's frames while chaining (New: the first clip; Extend: its new frames), else null. */
  partFrames: number | null;
  /** Each part's length in seconds while chaining (one per part), else null. */
  partSeconds: number[] | null;
  /** Beside the switch: `One clip` or `3 parts`; null while off (today's row, nothing new). */
  value: string | null;
  /** The reason a job can't be made in parts; null otherwise. */
  hint: string | null;
}

const REASONS: Record<NonNullable<JobMemory['parts_reason']>, string> = {
  end_image: 'A clip with a last frame can’t be made in parts, so this runs as one clip.',
  prompt_file: 'A prompt file runs each prompt as one clip.',
  low_memory: 'Turn on Low memory to make it fit.',
  too_large: 'Even the shortest part is too large for this computer, so this runs as one clip.',
};

/** How the job as set will run with Auto chain: one clip, or in parts (the row's own `chain`, at the level the form holds). */
export function chainPlan(answer: JobMemory | null, { on, level }: Pick<ChainPlan, 'on' | 'level'>): ChainPlan {
  const off: ChainPlan = { on, level, chaining: false, parts: null, partFrames: null, partSeconds: null, value: null, hint: null };
  if (!on) return off;
  const one: ChainPlan = { ...off, value: 'One clip' };
  if (!answer) return one;
  const row = currentRow(answer, level);
  // A row over the Longest part chains whatever its status; one that was not planned has no `chain` key.
  if (row.status !== 'too_large' && row.chain === undefined) return one;
  if (!row.chain) return { ...one, hint: REASONS[answer.parts_reason ?? 'too_large'] };
  const { parts, part_frames: partFrames, part_seconds: partSeconds } = row.chain;
  return { ...off, chaining: true, parts, partFrames, partSeconds, value: `${parts} parts`, hint: null };
}

/**
 * The plan for the form as it stands: the switch counts only where the kind's model can extend, and the level is the one the form holds
 * (Low memory, where the model has the choice).
 */
export function chainPlanFor(answer: JobMemory | null, state: Pick<DraftState, 'autoChain' | 'lowMemory'>, caps: { showAutoChain: boolean; showLowMemory: boolean }): ChainPlan {
  return chainPlan(answer, { on: caps.showAutoChain && state.autoChain, level: caps.showLowMemory ? lowMemoryLevelKey(state.lowMemory) : null });
}

/** What the memory tag shows: the answer, its word's suffix, and while chaining the rows of one part. */
export interface ChainTag {
  memory: JobMemory;
  /** `5 parts` after the word (`Fits · 5 parts` or `Tight · 5 parts`) while chaining; null otherwise. */
  suffix: string | null;
}

/**
 * The tag shows how the job will run. While Auto chain makes it in parts, every row that would be chained reads as one part
 * (its largest window), the title says so, and a note names the count; the word gets `· N parts`. While Auto chain is off and
 * the job is Too large and can be split, the popover adds one line pointing at the switch. Otherwise the answer as it is.
 */
export function chainTag(answer: JobMemory, plan: ChainPlan): ChainTag {
  if (plan.chaining) {
    const rows = answer.rows.map((row): MemoryRow => (row.chain ? { ...row, status: row.chain.status, word: row.chain.word, sentence: row.chain.sentence, gpu_gb: row.chain.gpu_gb, ram_gb: row.chain.ram_gb, details: row.chain.details } : row));
    return {
      memory: { ...answer, rows, title: answer.title.replace(/^Memory for this /, 'Memory for one part of this '), notes: [...(answer.notes ?? []), `Made in ${plan.parts} parts with Auto chain. The table shows the largest part.`] },
      suffix: `${plan.parts} parts`,
    };
  }
  const row = currentRow(answer, plan.level);
  if (!plan.on && row.status === 'too_large' && row.chain) {
    return { memory: { ...answer, notes: [...(answer.notes ?? []), `Turn on Auto chain to make it in ${row.chain.parts} parts.`] }, suffix: null };
  }
  return { memory: answer, suffix: null };
}
