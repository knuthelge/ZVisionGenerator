import { describe, expect, it } from 'vitest';

import type { JobMemory } from '$lib/types';
import { lowMemoryClip, memoryChain, memoryRow, singleMemory, withChain } from '../../test-utils/memory';
import { chainPlan, chainTag, type ChainPlan } from './videoParts';

/** An H3 clip answer (one row, no level): Too large in one go, made in `parts` of one part's verdict. */
function h3Clip(chain: ReturnType<typeof memoryChain> | null, overrides: Partial<JobMemory> = {}): JobMemory {
  const answer = singleMemory('too_large', { title: 'Memory for this clip', ...overrides });
  answer.rows = [withChain(answer.rows[0], chain)];
  return answer;
}

/** An LTX clip answer: Low memory Off is Too large and has its own chain, On is `on` (with a chain of its own while it is Too large too). */
function ltxClip(on: 'fits' | 'tight' | 'too_large', current: 'on' | 'off' = 'off', overrides: Partial<JobMemory> = {}): JobMemory {
  return lowMemoryClip(current, {
    off: withChain(memoryRow('off', 'too_large', 14, 40), memoryChain(5, 41)),
    on: on === 'too_large' ? withChain(memoryRow('on', 'too_large', 12, 30), memoryChain(3, 57)) : memoryRow('on', on, 8, 20),
  }, { title: 'Memory for this clip', ...overrides });
}

const FACTS = { on: true, level: null };

describe('chainPlan', () => {
  it('shows nothing while Auto chain is off, however large the job is', () => {
    expect(chainPlan(h3Clip(memoryChain(5, 97)), { ...FACTS, on: false })).toEqual({ on: false, level: null, chaining: false, parts: null, partFrames: null, partSeconds: null, value: null, hint: null });
    expect(chainPlan(null, { ...FACTS, on: false }).value).toBeNull();
  });

  it('reads One clip, muted and with no hint, for a job that fits or is tight', () => {
    for (const status of ['fits', 'tight'] as const) {
      expect(chainPlan(singleMemory(status), FACTS)).toEqual({ on: true, level: null, chaining: false, parts: null, partFrames: null, partSeconds: null, value: 'One clip', hint: null });
    }
  });

  it('reads One clip with no hint while there is no answer', () => {
    expect(chainPlan(null, FACTS)).toMatchObject({ chaining: false, value: 'One clip', hint: null });
  });

  it('reads N parts in the accent, and carries part 1 for the form', () => {
    const plan = chainPlan(h3Clip(memoryChain(5, 97)), FACTS);

    expect(plan).toEqual({ on: true, level: null, chaining: true, parts: 5, partFrames: 97, partSeconds: [4.04, 4.04, 4.04, 4.04, 4.04], value: '5 parts', hint: null });
  });

  it('carries each part\'s seconds while chaining, and none otherwise', () => {
    expect(chainPlan(h3Clip(memoryChain(3, 97, 'fits', { part_seconds: [5, 5, 4.5] })), FACTS).partSeconds).toEqual([5, 5, 4.5]);
    expect(chainPlan(h3Clip(null), FACTS).partSeconds).toBeNull();
    expect(chainPlan(h3Clip(memoryChain(3, 97)), { ...FACTS, on: false }).partSeconds).toBeNull();
  });

  it('has no hint while chaining, even for a Too large job that can be split', () => {
    expect(chainPlan(h3Clip(memoryChain(5, 97), { expected_seconds: 1500 }), FACTS).hint).toBeNull();
  });

  it('chains a Fits row that has a chain (over the Longest part), and keeps One clip for a row with none or no key', () => {
    const fits = singleMemory('fits');
    fits.rows = [withChain(fits.rows[0], memoryChain(2, 374, 'fits', { part_seconds: [15.79, 14.88] }))];

    expect(chainPlan(fits, FACTS)).toMatchObject({ chaining: true, parts: 2, partFrames: 374, partSeconds: [15.79, 14.88], value: '2 parts', hint: null });

    const unsplittable = singleMemory('fits', { parts_reason: 'end_image' });
    unsplittable.rows = [withChain(unsplittable.rows[0], null)];
    expect(chainPlan(unsplittable, FACTS)).toMatchObject({ chaining: false, value: 'One clip', hint: 'A clip with a last frame can’t be made in parts, so this runs as one clip.' });
    expect(chainPlan(singleMemory('fits'), FACTS)).toMatchObject({ chaining: false, value: 'One clip', hint: null });
  });

  it('follows the level the form holds: each Too large row has its own part count', () => {
    const answer = ltxClip('too_large');

    expect(chainPlan(answer, { ...FACTS, level: 'off' })).toMatchObject({ chaining: true, parts: 5, partFrames: 41 });
    expect(chainPlan(answer, { ...FACTS, level: 'on' })).toMatchObject({ chaining: true, parts: 3, partFrames: 57 });
  });

  it('plans at the level the form holds and never turns Low memory on: Off is Too large with its own chain even though On fits', () => {
    const answer = ltxClip('fits');

    expect(chainPlan(answer, { ...FACTS, level: 'off' })).toMatchObject({ chaining: true, parts: 5, partFrames: 41 });
    expect(chainPlan(ltxClip('fits', 'on'), { ...FACTS, level: 'on' })).toMatchObject({ chaining: false, value: 'One clip', hint: null });
  });

  it.each([
    ['end_image', 'A clip with a last frame can’t be made in parts, so this runs as one clip.'],
    ['prompt_file', 'A prompt file runs each prompt as one clip.'],
    ['low_memory', 'Turn on Low memory to make it fit.'],
    ['too_large', 'Even the shortest part is too large for this computer, so this runs as one clip.'],
  ] as const)('says why a Too large job that cannot be split runs as one clip (%s)', (reason, sentence) => {
    expect(chainPlan(h3Clip(null, { parts_reason: reason }), FACTS)).toEqual({ on: true, level: null, chaining: false, parts: null, partFrames: null, partSeconds: null, value: 'One clip', hint: sentence });
  });

  it('gives the shortest-part-too-large reason for a Too large row with no chain and no reason', () => {
    expect(chainPlan(h3Clip(null), FACTS).hint).toContain('Even the shortest part is too large');
  });
});

describe('chainTag', () => {
  const CHAINING: ChainPlan = chainPlan(ltxClip('too_large'), { ...FACTS, level: 'off' });

  it('judges one part while chaining: the word, the suffix, the title and the note', () => {
    const answer = ltxClip('too_large');
    const { memory, suffix } = chainTag(answer, CHAINING);

    expect(suffix).toBe('5 parts');
    expect(memory.title).toBe('Memory for one part of this clip');
    expect(memory.notes).toEqual(['Made in 5 parts with Auto chain. The table shows the largest part.']);
    expect(memory.rows[0]).toMatchObject({ key: 'off', status: 'fits', word: 'Fits', sentence: 'One part: the sentence of fits.', gpu_gb: 7.5, ram_gb: 20, details: 'One part of 5' });
  });

  it('shows a part that grades Tight as Tight, since a part only has to avoid Too large', () => {
    const answer = h3Clip(memoryChain(2, 328, 'tight'));
    const plan = chainPlan(answer, FACTS);
    const { memory, suffix } = chainTag(answer, plan);

    expect(plan).toMatchObject({ chaining: true, parts: 2, partFrames: 328 });
    expect(suffix).toBe('2 parts');
    expect(memory.rows[0]).toMatchObject({ status: 'tight', word: 'Tight' });
  });

  it('keeps the verdict of a row that has no chain', () => {
    const answer = ltxClip('too_large');
    answer.rows[1] = memoryRow('on', 'too_large', 12, 30);
    const { memory } = chainTag(answer, CHAINING);

    expect(memory.rows[1]).toEqual(answer.rows[1]);
  });

  it('shows the part verdict on every row that has a chain', () => {
    const answer = ltxClip('too_large');
    const plan = chainPlan(answer, { ...FACTS, level: 'on' });
    const { memory } = chainTag(answer, plan);

    expect(memory.rows.map((row) => [row.key, row.details])).toEqual([['off', 'One part of 5'], ['on', 'One part of 3']]);
  });

  it('keeps the notes the server sent and does not change the answer it was given', () => {
    const answer = ltxClip('too_large', 'off', { notes: ['A LoRA is not downloaded.'] });
    const before = JSON.stringify(answer);

    expect(chainTag(answer, CHAINING).memory.notes).toEqual(['A LoRA is not downloaded.', 'Made in 5 parts with Auto chain. The table shows the largest part.']);
    expect(JSON.stringify(answer)).toBe(before);
  });

  it('titles an extension the same way', () => {
    const answer = h3Clip(memoryChain(4, 160), { title: 'Memory for this extension' });
    const plan = chainPlan(answer, FACTS);

    expect(chainTag(answer, plan).memory.title).toBe('Memory for one part of this extension');
  });

  it('points at the switch while Auto chain is off, the job is Too large and it can be split', () => {
    const answer = ltxClip('too_large');
    const off = chainPlan(answer, { ...FACTS, on: false, level: 'off' });
    const { memory, suffix } = chainTag(answer, off);

    expect(suffix).toBeNull();
    expect(memory.notes).toEqual(['Turn on Auto chain to make it in 5 parts.']);
    expect(memory.rows).toEqual(answer.rows);
    expect(memory.title).toBe(answer.title);
  });

  it('adds nothing while off for a job that fits, one that cannot be split, or a kind with no switch', () => {
    const fitting = ltxClip('fits', 'on');
    const off = (answer: JobMemory, level: string | null): ChainPlan => chainPlan(answer, { ...FACTS, on: false, level });

    expect(chainTag(fitting, off(fitting, 'on'))).toEqual({ memory: fitting, suffix: null });
    const stuck = h3Clip(null, { parts_reason: 'end_image' });
    expect(chainTag(stuck, off(stuck, null))).toEqual({ memory: stuck, suffix: null });
  });

  it('leaves the answer as it is while on and the job runs as one clip', () => {
    const fitting = ltxClip('fits', 'on');
    const plan = chainPlan(fitting, { ...FACTS, level: 'on' });

    expect(chainTag(fitting, plan)).toEqual({ memory: fitting, suffix: null });
  });
});
