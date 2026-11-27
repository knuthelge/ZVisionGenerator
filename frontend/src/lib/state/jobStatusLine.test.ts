import { describe, expect, it } from 'vitest';

import type { ActiveJobState } from '$lib/types';
import { jobStatusLine } from './jobStatusLine';

function job(overrides: Partial<ActiveJobState> = {}): ActiveJobState {
  return {
    job_id: 'j1', workflow: 'txt2img', prompt: 'p', model: 'm', runs: 1, created_at: '', supported_controls: [],
    status: 'running', phase: 'generate', currentStep: 12, totalSteps: 32, elapsed: 0, remaining: 0,
    stageName: 'text_to_image', stageIndex: 0, batchLabel: '', batchIndex: 0, paused: false, message: '', outputs: [], previewUrl: null,
    ...overrides,
  } as ActiveJobState;
}

describe('jobStatusLine', () => {
  it('is Ready with nothing running and nothing queued', () => {
    expect(jobStatusLine(null, 0)).toEqual({ text: 'Ready', tone: 'idle' });
  });

  it('counts the queue when idle', () => {
    expect(jobStatusLine(null, 2).text).toBe('2 queued');
  });

  it('names the step while generating, with the item position for a batch', () => {
    expect(jobStatusLine(job(), 0)).toEqual({ text: 'Step 12 of 32', tone: 'running' });
    expect(jobStatusLine(job({ runs: 3, batchIndex: 1 }), 0).text).toBe('2/3 · Step 12 of 32');
  });

  it('counts the batches of a video upscale instead of steps', () => {
    const upscale = { workflow: 'upscale' as const, media_type: 'video' as const, totalSteps: 28 };

    expect(jobStatusLine(job({ ...upscale, currentStep: 0 }), 0)).toEqual({ text: 'Batch 0 of 28', tone: 'running' });
    expect(jobStatusLine(job({ ...upscale, currentStep: 3 }), 0).text).toBe('Batch 3 of 28');
    expect(jobStatusLine(job({ workflow: 'upscale', currentStep: 3, totalSteps: 8 }), 0).text).toBe('Step 3 of 8');
  });

  it('names the phase before the steps', () => {
    expect(jobStatusLine(job({ phase: 'load' }), 0).text).toBe('Loading model…');
    expect(jobStatusLine(job({ phase: 'enhance' }), 0).text).toBe('Enhancing…');
    expect(jobStatusLine(job({ phase: 'queue', status: 'queued' }), 0).text).toBe('Queued');
  });

  it('says Review while a render waits', () => {
    expect(jobStatusLine(job({ status: 'paused', paused: true, review: { iteration: 1, decisions: ['approve', 'discard'] } as ActiveJobState['review'] }), 0)).toEqual({ text: 'Review', tone: 'review' });
  });

  it('reads Voice 2 of 3 for a designed voice, never a step', () => {
    const design = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'voice_design', media_type: 'audio', runs: 3, currentStep: 0, totalSteps: 0, ...overrides });

    expect(jobStatusLine(design({ audio: { phase: 'Design', step: 2, total: 3, part: 1, parts: 1 } }), 0)).toEqual({ text: 'Voice 2 of 3', tone: 'running' });
    expect(jobStatusLine(design({ phase: 'load' }), 0).text).toBe('Loading VoiceDesign…');
    expect(jobStatusLine(design({ phase: 'queue', status: 'queued' }), 0).text).toBe('Waiting in the queue');
    expect(jobStatusLine(design(), 0).text).toBe('Making voices');
  });
});

describe('jobStatusLine for an HDR copy', () => {
  const hdr = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'hdr', media_type: 'video', stageName: 'hdr', currentStep: 62, totalSteps: 146, ...overrides });

  it('reads the share done, never the frame count', () => {
    expect(jobStatusLine(hdr(), 0)).toEqual({ text: 'HDR · 42%', tone: 'running' });
    expect(jobStatusLine(hdr({ currentStep: 146 }), 0).text).toBe('HDR · 99%');
  });

  it('reads HDR… before the first progress', () => {
    expect(jobStatusLine(hdr({ currentStep: 0, totalSteps: 0 }), 0).text).toBe('HDR…');
  });
});
