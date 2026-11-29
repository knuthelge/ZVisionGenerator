import { describe, expect, it } from 'vitest';

import type { ActiveJobState } from '$lib/types';

import { mountComponent } from '../../../test-utils/mount';
import JobPhaseLog from './JobPhaseLog.svelte';

const job = (overrides: Partial<ActiveJobState> = {}): ActiveJobState => ({
  job_id: 'j', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '', status: 'running', phase: 'generate',
  currentStep: 0, totalSteps: 28, elapsed: 0, remaining: 0, stageName: '', stageIndex: 0, batchLabel: '', batchIndex: 0,
  paused: false, message: '', outputs: [], previewUrl: null, supported_controls: [], ...overrides,
});

const badges = () => Array.from(document.querySelectorAll('.badges')).map((node) => node.textContent?.trim().replace(/\s+/g, ' '));

describe('JobPhaseLog badges', () => {
  it.each([
    ['an Enhance job rewritten', {}, 'enhanced', 'Enhanced'],
    ['an Enhance job not rewritten', {}, 'skipped', 'Not enhanced'],
    ['an Idea job written', { settings: { prompt_source: 'idea' } }, 'enhanced', 'From idea'],
    ['an Idea job not written', { settings: { prompt_source: 'idea' } }, 'skipped', 'Not written'],
  ] as const)('says %s', (_name, extra, enhanceStatus, text) => {
    mountComponent(JobPhaseLog, { job: job({ ...extra, enhanceStatus }), now: 0 });
    expect(badges()).toEqual([text]);
  });
});
