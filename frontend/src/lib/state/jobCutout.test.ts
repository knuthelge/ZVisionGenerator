import { describe, expect, it } from 'vitest';

import { workflowLabel } from '$lib/state/assetActions';
import { queueMetaParts } from '../../features/workspace/queueView';
import type { ActiveJobState, JobSnapshot } from '$lib/types';
import { caption } from './jobCaption';
import { trackJobEvent } from './jobPhases';
import { ringView } from './jobRing';
import { jobStatusLine } from './jobStatusLine';
import { headline, isFileJob, loadBody, phaseRows, readySummary } from './jobView';

const MATTE = { type: 'model_downloading', mode: 'image', role: 'matte', model: 'Background removal', repo: 'org/birefnet', part: 1, parts: 2, bytes_total: 600, bytes_per_sec: 100, download_eta_secs: 1, shared: false };

function queuedCutout(): ActiveJobState {
  return {
    job_id: 'c', workflow: 'cutout', prompt: '', model: '', runs: 1, created_at: '', status: 'queued', phase: 'queue', phaseMarks: { queue: { start: 100 } },
    currentStep: 0, totalSteps: 0, elapsed: 0, remaining: 0, stageName: '', stageIndex: 0, batchLabel: '', batchIndex: 0, paused: false, message: '', outputs: [],
    previewUrl: null, supported_controls: ['quit'], inputs: [{ role: 'source', name: 'a.png', kind: 'image' }],
  };
}

/** Replay the events the server sends for a cut-out, with one second between them. */
function replay(events: ReadonlyArray<[string, Record<string, unknown>?]>, start: ActiveJobState = queuedCutout()): ActiveJobState {
  let state: ActiveJobState = { ...start, status: 'running' };
  events.forEach(([type, data], index) => {
    state = trackJobEvent(state, type, { type, timestamp: 101 + index, ...data }, 1000 + index);
  });
  return state;
}

const SETUP: Array<[string, Record<string, unknown>?]> = [['job_started']];
const RUN: Array<[string, Record<string, unknown>?]> = [
  ['batch_started', { mode: 'image' }], ['prompt_started', { prompt: '' }], ['generation_started'], ['workflow_started', { stage_names: ['matte'] }], ['workflow_stage_started', { stage_name: 'matte' }],
];
const FINISH: Array<[string, Record<string, unknown>?]> = [['workflow_stage_completed'], ['workflow_finished'], ['generation_finished', { status: 'success' }], ['batch_completed']];
const labels = (job: ActiveJobState) => phaseRows(job).map((row) => row.label);

describe('a background removal job', () => {
  it('is a job on a file, with its own names', () => {
    expect(isFileJob(queuedCutout())).toBe(true);
    expect(workflowLabel('cutout')).toBe('Remove background');
    expect(queueMetaParts({ ...queuedCutout(), runs: 1, model: '', job_type: 'Remove background' } as unknown as JobSnapshot)).toEqual(['Remove background']);
  });

  it('logs Queued then Remove background when the models are on disk, and never a model load', () => {
    const running = replay([...SETUP, ...RUN]);
    expect(labels(running)).toEqual(['Queued', 'Remove background']);

    const done = { ...replay([...SETUP, ...RUN, ...FINISH, ['job_completed', { outputs: [] }]]), status: 'completed' as const };
    expect(labels(done)).toEqual(['Queued', 'Remove background']);
    expect(phaseRows(done).map((row) => row.status)).toEqual(['done', 'done']);
  });

  it('logs the download as its own row when the models are fetched, before and after the run', () => {
    const download: Array<[string, Record<string, unknown>?]> = [...SETUP, ['model_downloading', { ...MATTE, bytes_done: 100 }], ['model_downloading', { ...MATTE, bytes_done: 600 }]];

    const running = replay([...download, ...RUN]);
    expect(labels(running)).toEqual(['Queued', 'Background removal download', 'Remove background']);

    const done = { ...replay([...download, ...RUN, ...FINISH, ['job_completed', { outputs: [] }]]), status: 'completed' as const };
    expect(labels(done)).toEqual(['Queued', 'Background removal download', 'Remove background']);
    expect(phaseRows(done).map((row) => row.status)).toEqual(['done', 'done', 'done']);
  });

  it('shows the download row while it downloads, and none before the job starts', () => {
    expect(labels(queuedCutout())).toEqual(['Queued', 'Remove background']);
    const downloading = replay([...SETUP, ['model_downloading', { ...MATTE, bytes_done: 100 }]]);
    expect(phaseRows(downloading).map((row) => [row.label, row.status])).toEqual([['Queued', 'done'], ['Background removal download', 'current'], ['Remove background', 'pending']]);
  });

  it('never offers prompt enhancement', () => {
    expect(phaseRows(replay([...SETUP, ...RUN])).map((row) => row.key)).not.toContain('enhance');
  });

  it('sweeps its ring while it removes the background, with no step arc', () => {
    for (const events of [SETUP, [...SETUP, ...RUN]]) {
      const ring = ringView(replay(events));
      expect(ring.kind).toBe('busy');
      expect(ring.arcs).toEqual([]);
    }
    expect(ringView({ ...replay([...SETUP, ...RUN]), paused: true, status: 'paused' }).kind).toBe('rest');
  });

  it('says it removes the background, in the load phase and the generate phase', () => {
    const starting = replay(SETUP);
    expect(starting.phase).toBe('load');
    expect(headline(starting)).toBe('Removing background');
    expect(headline(starting)).not.toContain('Loading');
    expect(headline(replay([...SETUP, ...RUN]))).toBe('Removing background');
    expect(headline(replay([...SETUP, ['model_downloading', { ...MATTE, bytes_done: 100 }]]))).toBe('Downloading background removal');
  });

  it('captions the load phase without a model-load sentence, and the generate phase with nothing', () => {
    const starting = replay(SETUP);
    expect(loadBody(starting)).not.toMatch(/into memory/);
    expect(caption(starting)?.lead.join(' ')).not.toMatch(/Loading|memory/);
    expect(caption(replay([...SETUP, ...RUN]))).toBeNull();
    expect(caption(replay([...SETUP, ...RUN, ['workflow_stage_completed']]))).toBeNull();
  });

  it('reads Downloading…, then Removing background…, never a model load, a step or Generating…', () => {
    const line = (events: Parameters<typeof replay>[0]) => jobStatusLine(replay(events), 0).text;
    expect(line(SETUP)).toBe('Removing background…');
    expect(line([...SETUP, ['model_downloading', { ...MATTE, bytes_done: 100 }]])).toBe('Downloading…');
    expect(line([...SETUP, ...RUN])).toBe('Removing background…');
    expect(line([...SETUP, ['model_downloading', { ...MATTE, bytes_done: 600 }], ...RUN])).toBe('Removing background…');
    expect(jobStatusLine({ ...queuedCutout(), status: 'queued' }, 0).text).toBe('Queued');
  });

  it('summarises the setup as downloaded only after a download, never as a model loaded', () => {
    const plain = readySummary(replay([...SETUP, ...RUN]));
    expect(plain.parts.join(' ')).not.toMatch(/model|downloaded/);

    const fetched = readySummary(replay([...SETUP, ['model_downloading', { ...MATTE, bytes_done: 600 }], ...RUN]));
    expect(fetched.parts.some((part) => part.startsWith('downloaded'))).toBe(true);
    expect(fetched.parts.join(' ')).not.toContain('model');
  });
});
