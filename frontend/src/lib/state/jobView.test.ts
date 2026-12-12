import { describe, expect, it } from 'vitest';

import { auroraNote, auroraProgress, MUSIC_PHASES } from '$lib/components/molecules/audioAurora';
import type { ActiveJobState, AudioWorkflow } from '$lib/types';
import { downloadFromEvent, trackJobEvent } from './jobPhases';
import {
  activeDownload, AUDIO_FIELD_LABELS, enhanceBadgeLabels, audioFraction, audioRows, documentTitle, downloadFraction, downloadRowKey, downloadView, etaLabel, failureToastText, finishingLabel, GENERIC_FAILURE_MESSAGE, headline, isFileJob, isHdrJob, isReviewing, isAudioJob, isSteppedStage, isVideo, isVideoUpscale, isVoiceDesignJob, itemActivity, itemFraction, iterations, itemNoun,
  jobControls, jobTone, livePreviewNote, loadBody, outcome, phaseRows, positionLabel, readySummary, reviewDecisions, reviewFactor, reviewHasSound, reviewLine, reviewSceneScope,
  reviewVideoUrl, stageBars, stepUnit, timeLeft, voiceDesignLine, voiceDesignProgress
} from './jobView';
import { formatClock } from './clock';

const IMAGE_CONTROLS = ['next', 'pause', 'resume', 'repeat', 'quit'];

function job(overrides: Partial<ActiveJobState> = {}): ActiveJobState {
  return {
    job_id: 'j', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '', status: 'running', phase: 'generate',
    currentStep: 0, totalSteps: 28, elapsed: 0, remaining: 0, stageName: '', stageIndex: 0, batchLabel: '', batchIndex: 0,
    paused: false, message: '', outputs: [], previewUrl: null, supported_controls: IMAGE_CONTROLS, ...overrides,
  };
}

const batch = (overrides: Partial<ActiveJobState> = {}) => job({ runs: 8, promptCount: 3, promptNumber: 2, batchIndex: 2, ...overrides });

describe('jobView', () => {
  it('places the current item in the batch from its run and prompt', () => {
    expect(iterations(batch())).toEqual({ total: 24, index: 7, done: 7 });
    expect(iterations(batch({ itemFinished: true })).done).toBe(8);
    expect(iterations(job({ phase: 'enhance', runs: 4 })).index).toBe(0);
  });

  describe('model name', () => {
    it('shows the model label in the load headline, body and row, and the id when there is none', () => {
      const named = { model: 'klein9b', model_label: 'FLUX.2 Klein 9B' };
      const loadDetail = (state: ActiveJobState) => phaseRows(state).find((row) => row.key === 'load')!.detail;

      expect(headline(job({ phase: 'load', loadPhase: 'downloading', ...named }))).toBe('Downloading FLUX.2 Klein 9B');
      expect(headline(job({ phase: 'load', loadPhase: 'building', ...named }))).toBe('Building FLUX.2 Klein 9B');
      expect(loadBody(job(named))).toContain('FLUX.2 Klein 9B');
      expect(loadDetail(job({ phase: 'load', ...named }))).toBe('FLUX.2 Klein 9B');
      expect(headline(job({ phase: 'load', loadPhase: 'downloading', model: 'klein9b' }))).toBe('Downloading klein9b');
      expect(loadDetail(job({ phase: 'load', model: 'klein9b' }))).toBe('klein9b');
    });
  });

  describe('headline', () => {
    it.each([
      ['a waiting job', job({ status: 'queued', phase: 'queue' }), 'Waiting to start'],
      ['a rewrite', job({ phase: 'enhance', stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 4 }), 'Enhancing prompt 2 of 4'],
      ['a first-use model prep', job({ phase: 'load', loadQuant: 8 }), 'Preparing the model'],
      ['a batch item', batch(), 'Generating image 8 of 24'],
      ['the upscale pass', batch({ stageNames: ['text_to_image', 'upscale'], stageName: 'upscale' }), 'Upscaling image 8 of 24'],
      ['a pause between images', batch({ status: 'paused', paused: true, itemFinished: true }), 'Paused after image 8 of 24'],
      ['a pause before the first image', batch({ status: 'paused', paused: true, batchIndex: 0, promptNumber: 1 }), 'Paused before image 1 of 24'],
      ['a failure while loading', job({ status: 'failed', phase: 'load' }), 'Failed while loading the model'],
      ['a failure on an item', batch({ status: 'failed' }), 'Failed on image 8 of 24'],
      ['a stop during enhancement', job({ status: 'cancelled', phase: 'enhance' }), 'Stopped while enhancing prompts'],
      ['a stop mid-batch', batch({ status: 'cancelled', itemFinished: true, outputs: Array.from({ length: 8 }, () => ({ id: 'a' }) as never) }), 'Stopped after 8 of 24 images'],
      ['a lost connection', batch({ connection: 'reconnecting' }), 'Reconnecting…'],
      ['a video', job({ workflow: 'txt2vid' }), 'Generating video'],
    ])('describes %s', (_, state, text) => {
      expect(headline(state)).toBe(text);
    });

    it('tells a model download, the copy saved after it and a plain load apart', () => {
      const downloading = headline(job({ phase: 'load', model: 'SeedVR2 7B q8', loadPhase: 'downloading' }));
      const saving = headline(job({ phase: 'load', loadPhase: 'saving_quant', loadQuant: 8, loadReplacesDownload: true }));
      const loading = headline(job({ phase: 'load', loadPhase: 'loading' }));

      expect(new Set([downloading, saving, loading]).size).toBe(3);
      expect(downloading).toContain('SeedVR2 7B q8');
      expect(saving).toBe(headline(job({ phase: 'load', loadQuant: 8 })));
    });
  });

  describe('controls', () => {
    it('splits job and item controls while generating a batch', () => {
      expect(jobControls(batch())).toEqual({ job: ['pause', 'quit'], item: ['next', 'repeat'] });
    });

    it('offers no Skip for a single item', () => {
      expect(jobControls(job()).item).toEqual(['repeat']);
    });

    it('follows what the server honours in each phase', () => {
      expect(jobControls(job({ status: 'queued', phase: 'queue' }))).toEqual({ job: ['quit'], item: [] });
      expect(jobControls(job({ phase: 'enhance', stageName: 'enhancing_prompts', currentStep: 0, totalSteps: 3 }))).toEqual({ job: ['pause', 'quit'], item: ['next'] });
      expect(jobControls(job({ phase: 'load' }))).toEqual({ job: ['pause', 'quit'], item: [] });
      expect(jobControls(batch({ status: 'paused', paused: true }))).toEqual({ job: ['resume', 'quit'], item: [] });
      expect(jobControls(job({ workflow: 'upscale', supported_controls: ['quit'] }))).toEqual({ job: ['quit'], item: [] });
      expect(jobControls(batch({ workflow: 'txt2vid', supported_controls: IMAGE_CONTROLS }))).toEqual({ job: ['pause', 'quit'], item: ['next', 'repeat'] });
      expect(jobControls(batch({ status: 'completed' }))).toEqual({ job: [], item: [] });
    });
  });

  describe('stages', () => {
    const upscaling = { stageNames: ['resolve_prompt', 'text_to_image', 'upscale', 'save_image'], stageSteps: { text_to_image: 28, upscale: 12 } };

    it('shows a bar per stepped stage only when an item has more than one', () => {
      expect(stageBars(job({ stageNames: ['resolve_prompt', 'text_to_image', 'save_image'] }))).toEqual([]);
      expect(stageBars(job({ ...upscaling, stageName: 'text_to_image', currentStep: 14, totalSteps: 28 })).map((bar) => bar.state)).toEqual(['current', 'next']);
      expect(stageBars(job({ ...upscaling, stageName: 'upscale', currentStep: 6, totalSteps: 12 })).map((bar) => [bar.label, bar.state, bar.total])).toEqual([
        ['Generate', 'done', 28], ['Upscale', 'current', 12],
      ]);
    });

    it('counts each stage of the item equally', () => {
      expect(itemFraction(job({ ...upscaling, stageName: 'text_to_image', currentStep: 14, totalSteps: 28 }))).toBe(0.25);
      expect(itemFraction(job({ ...upscaling, stageName: 'upscale', currentStep: 6, totalSteps: 12 }))).toBe(0.75);
    });
  });

  it('lists the run log with the ended phase marked', () => {
    const rows = phaseRows(job({ status: 'failed', phase: 'load', enhanceTotal: 0, phaseMarks: { queue: { start: 0, end: 2 }, load: { start: 2, end: 9 } } }));
    expect(rows.map((row) => [row.key, row.status, row.secs ?? null, row.detail])).toEqual([
      ['queue', 'done', 2, ''], ['load', 'failed', 7, 'zit'], ['generate', 'pending', null, 'Not started'],
    ]);
  });

  it('tells a model build apart from a download and a plain load', () => {
    const loadRow = (overrides: Partial<ActiveJobState>) => phaseRows(job({ phase: 'load', model: 'ideo', ...overrides })).find((row) => row.key === 'load')!;
    const building = job({ phase: 'load', model: 'ideo', loadPhase: 'building' });

    expect(headline(building)).toContain('ideo');
    expect(headline(building)).not.toBe(headline(job({ phase: 'load', model: 'ideo', loadPhase: 'downloading' })));
    expect(loadRow({ loadPhase: 'building' }).label).not.toBe(loadRow({ loadPhase: 'loading' }).label);
    expect(loadBody(building)).not.toBe(loadBody(job({ phase: 'load', model: 'ideo', loadPhase: 'downloading' })));
  });

  it('labels the load row for a download, a copy being saved and a plain load', () => {
    const loadRow = (overrides: Partial<ActiveJobState>) => phaseRows(job({ phase: 'load', model: 'SeedVR2 7B q8', ...overrides })).find((row) => row.key === 'load')!;

    const downloading = loadRow({ loadPhase: 'downloading' });
    const saving = loadRow({ loadPhase: 'saving_quant', loadQuant: 8 });
    const loading = loadRow({ loadPhase: 'loading' });

    expect(new Set([downloading.label, saving.label, loading.label]).size).toBe(3);
    expect(downloading.detail).toBe('SeedVR2 7B q8');
    expect(loading.detail).toBe('SeedVR2 7B q8');
    expect(saving.detail).toContain('q8');
  });

  it('explains the load row differently for a download, a replaced download, a saved copy and a plain load', () => {
    const downloading = loadBody(job({ loadPhase: 'downloading' }));
    const replacing = loadBody(job({ loadPhase: 'saving_quant', loadQuant: 8, loadReplacesDownload: true }));
    const quantizing = loadBody(job({ loadPhase: 'saving_quant', loadQuant: 8 }));
    const loading = loadBody(job({ model: 'zit' }));

    expect(new Set([downloading, replacing, quantizing, loading]).size).toBe(4);
    expect(loading).toContain('zit');
  });

  it('lists prompt enhancement only for a job that rewrites prompts', () => {
    expect(phaseRows(job({ phase: 'load', enhanceTotal: 0 })).map((row) => row.key)).toEqual(['queue', 'load', 'generate']);
    expect(phaseRows(job({ phase: 'load', enhanceTotal: 2 })).map((row) => [row.key, row.status])).toEqual([
      ['queue', 'done'], ['enhance', 'done'], ['load', 'current'], ['generate', 'pending'],
    ]);
  });

  describe('item activity', () => {
    const upscaled = { stageNames: ['resolve_prompt', 'text_to_image', 'upscale', 'save_image'] };

    it.each([
      ['before the first step', job({ totalSteps: 0 }), 'starting'],
      ['while steps run', job({ currentStep: 3 }), 'stepping'],
      ['after the last step, while the file is written', job({ currentStep: 28 }), 'finishing'],
      ['in a stage after the steps (saving)', job({ ...upscaled, stageName: 'save_image', stageSteps: { text_to_image: 28, upscale: 12 }, currentStep: 12, totalSteps: 12 }), 'finishing'],
      ['after the generate pass, before the upscale pass', job({ ...upscaled, stageName: 'text_to_image', currentStep: 28 }), 'starting'],
      ['between the two passes of an upscaled video', job({ workflow: 'txt2vid', stepPhase: 'video_upscale_stage_1', currentStep: 30, totalSteps: 30 }), 'starting'],
    ] as const)('is %s', (_, state, activity) => {
      expect(itemActivity(state)).toBe(activity);
    });

    it('counts a finishing item as complete in the job bar', () => {
      expect(itemFraction(job({ currentStep: 28 }))).toBe(1);
    });
  });

  it('leaves out prompt enhancement for gallery upscales', () => {
    expect(phaseRows(job({ workflow: 'upscale' })).map((row) => row.key)).toEqual(['queue', 'load', 'generate']);
  });

  it('folds the setup phases into one Ready line, without durations it does not know', () => {
    const marks = { queue: { start: 0, end: 1 }, enhance: { start: 1, end: 23 }, load: { start: 23, end: 37 } };
    expect(readySummary(job({ enhanceTotal: 3, phaseMarks: marks }))).toEqual({ parts: ['queued 0:01', '3 prompts enhanced 0:22', 'model loaded 0:14'], secs: 37, warn: null });
    expect(readySummary(job({ enhanceStatus: 'failed' }))).toEqual({ parts: ['queued', 'model loaded'], secs: undefined, warn: 'enhancer failed, original prompt used' });
  });

  it('says where the item sits, or what runs next when paused between items', () => {
    expect(positionLabel(batch())).toBe('Prompt 2 of 3 · run 3 of 8');
    expect(positionLabel(batch({ status: 'paused', paused: true, itemFinished: true }))).toBe('Next: prompt 3 of 3 · run 3 of 8');
    expect(positionLabel(job({ runs: 4 }))).toBe('Run 1 of 4');
    expect(positionLabel(job({ workflow: 'upscale' }))).toBe('Source prompt');
  });

  it('gives an estimate only for running multi-item jobs', () => {
    expect(etaLabel(batch({ remaining: 1104 }))).toBe('About 18 min left');
    expect(etaLabel(batch())).toBe('Estimate after the first image');
    expect(etaLabel(job({ remaining: 300 }))).toBe('');
    expect(etaLabel(batch({ remaining: 600, status: 'paused', paused: true }))).toBe('');
    expect(timeLeft(30)).toBe('Under a minute left');
    expect(timeLeft(7210)).toBe('About 2 h 0 min left');
  });

  describe('live preview note', () => {
    it('promises a preview until two steps pass without one, then says the model renders none', () => {
      expect(livePreviewNote(job({ currentStep: 0 }))).toBe('First preview after the first step');
      expect(livePreviewNote(job({ currentStep: 1 }))).toBe('First preview after the first step');
      expect(livePreviewNote(job({ currentStep: 2 }))).toBe('No live preview for this model');
    });

    it('says a background removal removes the background, at any step count', () => {
      expect(livePreviewNote(job({ workflow: 'cutout', currentStep: 0, totalSteps: 0 }))).toBe('Removing background');
      expect(livePreviewNote(job({ workflow: 'cutout', currentStep: 5 }))).toBe('Removing background');
    });

    it('says the image is finishing once the steps are done', () => {
      expect(livePreviewNote(job({ currentStep: 28 }))).toBe(finishingLabel(job({ currentStep: 28 })));
    });
  });

  describe('a video upscale', () => {
    const upscale = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'upscale', media_type: 'video', stageName: 'upscale', currentStep: 0, totalSteps: 28, ...overrides });

    it('is a video and counts batches', () => {
      expect(isVideo(upscale())).toBe(true);
      expect(isVideoUpscale(upscale())).toBe(true);
      expect(itemNoun(upscale())).toBe('video');
      expect(headline(upscale())).toBe('Upscaling video');
      expect(stepUnit(upscale())).toBe('Batch');
    });

    it('leaves an image upscale and other jobs as they were', () => {
      expect(isVideo(job({ workflow: 'upscale' }))).toBe(false);
      expect(isVideoUpscale(job({ workflow: 'upscale' }))).toBe(false);
      expect(headline(job({ workflow: 'upscale' }))).toBe('Upscaling');
      expect(stepUnit(job({ workflow: 'upscale' }))).toBe('Step');
      expect(stepUnit(job())).toBe('Step');
    });

    it('shows the time left from its batches although it is one item', () => {
      expect(etaLabel(upscale())).toBe('Estimate after the first batch');
      expect(etaLabel(upscale({ currentStep: 3, remaining: 240 }))).toBe('About 4 min left');
      expect(etaLabel(upscale({ currentStep: 28, remaining: 0 }))).toBe('');
      expect(etaLabel(upscale({ currentStep: 3, remaining: 240, status: 'paused', paused: true }))).toBe('');
    });

    it('counts steps for the LTX upscale, which reports its encode, steps and decode', () => {
      const ltx = (overrides: Partial<ActiveJobState> = {}) => upscale({ stepPhase: 'video_file_refine', totalSteps: 4, ...overrides });

      expect(stepUnit(ltx())).toBe('Step');
      expect(stepUnit(upscale({ stepPhase: 'video_file_upscale' }))).toBe('Batch');
      expect(etaLabel(ltx())).toBe('Estimate after the first step');
      expect(etaLabel(ltx({ currentStep: 2, remaining: 300 }))).toBe('About 5 min left');
      expect(etaLabel(ltx({ currentStep: 4, remaining: 0 }))).toBe('');
    });

    it('counts by the job\'s upscale method when the server names it, before any step has arrived', () => {
      expect(stepUnit(upscale({ upscale_method: 'ltx' }))).toBe('Step');
      expect(etaLabel(upscale({ upscale_method: 'ltx' }))).toBe('Estimate after the first step');
      expect(stepUnit(upscale({ upscale_method: 'seedvr2', stepPhase: 'video_file_refine' }))).toBe('Batch');
    });

    it('does not give a single-item image job an estimate', () => {
      expect(etaLabel(job({ workflow: 'upscale', remaining: 240 }))).toBe('');
      expect(etaLabel(job({ remaining: 240 }))).toBe('');
    });
  });

  it('counts what an ended job saved and what never ran', () => {
    const asset = { id: 'a' } as ActiveJobState['outputs'][number];
    expect(outcome(batch({ status: 'failed', message: 'CUDA out of memory.', outputs: Array(7).fill(asset) }))).toEqual({
      text: 'CUDA out of memory.', error: true, saved: '7 of 24 saved to the Gallery · 16 not run',
    });
    expect(outcome(job({ status: 'cancelled', message: 'Job stopped.' }))).toEqual({ text: 'You stopped the job.', error: false, saved: 'Nothing saved' });
    expect(outcome(batch())).toBeNull();
  });

  describe('a video made in parts', () => {
    const video = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'txt2vid', ...overrides });
    const asset = { id: 'a' } as ActiveJobState['outputs'][number];

    it('says a stop during a part names that part', () => {
      expect(headline(video({ status: 'cancelled', videoPart: { part: 3, parts: 5, finished: 2 } }))).toBe('Stopped in part 3 of 5');
    });

    it('says a stop between parts names the parts that finished', () => {
      expect(headline(video({ status: 'cancelled', videoPart: { part: 2, parts: 5, finished: 2 } }))).toBe('Stopped after part 2 of 5');
    });

    it('keeps the plain headline for a stop in a video made in one go, and "The video failed" on a failure in a part', () => {
      expect(headline(video({ status: 'cancelled' }))).toBe('Stopped');
      expect(headline(video({ status: 'failed', videoPart: { part: 3, parts: 5, finished: 2 } }))).toBe('The video failed');
    });

    it('names the chain only for a single video; a batch keeps its count of videos', () => {
      expect(headline(video({ runs: 3, itemFinished: true, status: 'cancelled', batchIndex: 0, outputs: [asset], videoPart: { part: 3, parts: 5, finished: 2 } }))).toBe('Stopped after 1 of 3 videos');
    });

    it('says how many parts the saved file holds, when it was stopped or failed with some done', () => {
      expect(outcome(video({ status: 'cancelled', message: 'Job stopped.', outputs: [asset], videoPart: { part: 3, parts: 5, finished: 2 } }))).toEqual({ text: 'You stopped the job.', error: false, saved: 'Saved to the Gallery · 2 of 5 parts' });
      expect(outcome(video({ status: 'failed', message: 'Part 3 of 5 failed: out of memory.', outputs: [asset], videoPart: { part: 3, parts: 5, finished: 2 } }))).toEqual({ text: 'Part 3 of 5 failed: out of memory.', error: true, saved: 'Saved to the Gallery · 2 of 5 parts' });
    });

    it('says nothing saved when no part finished, and plainly "Saved" for a finished video', () => {
      expect(outcome(video({ status: 'cancelled', message: 'Job stopped.', videoPart: { part: 1, parts: 5, finished: 0 } }))?.saved).toBe('Nothing saved');
      expect(outcome(video({ status: 'completed', outputs: [asset] }))?.saved).toBe('Saved to the Gallery');
      expect(outcome(video({ status: 'completed', outputs: [asset], videoPart: { part: 5, parts: 5, finished: 5 } }))?.saved).toBe('Saved to the Gallery');
    });

    it('leaves a running job without an outcome', () => {
      expect(outcome(video({ videoPart: { part: 2, parts: 5, finished: 1 } }))).toBeNull();
    });
  });

  it('tones the job by status, connection and phase', () => {
    expect(jobTone(job({ phase: 'load' }))).toBe('preparing');
    expect(jobTone(batch({ connection: 'reconnecting' }))).toBe('stale');
    expect(jobTone(batch({ status: 'cancelled' }))).toBe('stopped');
  });

  it('formats clocks from seconds', () => {
    expect(formatClock(75)).toBe('1:15');
    expect(formatClock(3725)).toBe('1:02:05');
    expect(formatClock(Number.NaN)).toBe('0:00');
  });

  it('treats the edit stage as stepped, and the composite after it as not', () => {
    expect([isSteppedStage('edit'), isSteppedStage('composite')]).toEqual([true, false]);
  });

  describe('extend', () => {
    const extending = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'extend', stageNames: ['extend_video', 'join_clips'], stageName: 'extend_video', ...overrides });

    it('treats an extension as a video job', () => {
      expect(isVideo(extending())).toBe(true);
      expect(headline(extending())).toBe('Generating video');
    });

    it('steps through the extension stage and not through the join', () => {
      expect(isSteppedStage('extend_video')).toBe(true);
      expect(isSteppedStage('join_clips')).toBe(false);
      expect(itemActivity(extending({ currentStep: 3, totalSteps: 8, stageSteps: { extend_video: 8 } }))).toBe('stepping');
    });

    it('is finishing while the clips are joined, after the last step', () => {
      const joining = extending({ stageName: 'join_clips', currentStep: 8, totalSteps: 8, stageSteps: { extend_video: 8 } });
      expect(itemActivity(joining)).toBe('finishing');
      expect(finishingLabel(joining)).toBe('Joining clips…');
    });

    it('labels the matte stage after the steps as removing the background, and keeps it finishing on its progress event', () => {
      const generating = job({ stageNames: ['text_to_image', 'matte', 'save'], stageName: 'text_to_image', currentStep: 8, totalSteps: 8, stageSteps: { text_to_image: 8 } });
      const matting = trackJobEvent({ ...generating, stageName: 'matte' }, 'step_progress', { workflow_stage_name: 'matte', phase: 'image_matte', current_step: 1, total_steps: 1 }, 0);
      const stepped = { ...matting, currentStep: 1, totalSteps: 1 };
      expect(itemActivity(stepped)).toBe('finishing');
      expect(finishingLabel(stepped)).toBe('Removing background…');
      expect(livePreviewNote(stepped)).toBe('Removing background…');
    });

    it('labels the finishing stretch of other stages as finishing up', () => {
      expect(finishingLabel(job({ stageName: 'save' }))).toBe('Finishing up…');
      expect(finishingLabel(extending())).toBe('Finishing up…');
    });

    it('labels the extension bar Generate when the item has more than one stepped stage', () => {
      const bars = stageBars(extending({ stageNames: ['extend_video', 'upscale'], currentStep: 2, totalSteps: 8 }));
      expect(bars.map((bar) => bar.label)).toEqual(['Generate', 'Upscale']);
    });
  });
});

describe('reviewSceneScope', () => {
  it.each([
    ['next', { part: 13, parts: 16 }, 'Parts 14–16'],
    ['next', { part: 15, parts: 16 }, 'Part 16'],
    ['retake', { part: 13, parts: 16 }, 'Parts 13–16'],
    ['retake', { part: 16, parts: 16 }, 'Part 16'],
    ['retake', { part: 1, parts: 1 }, ''],
    ['retake', undefined, ''],
    ['next', null, ''],
  ] as const)('names the parts a %s edit reaches in %j', (kind, videoPart, scope) => {
    expect(reviewSceneScope(kind, videoPart)).toBe(scope);
  });
});

describe('review before upscaling', () => {
  const REVIEW_CONTROLS = [...IMAGE_CONTROLS.slice(0, -1), 'approve', 'retake', 'discard', 'quit'];
  const reviewing = (overrides: Partial<ActiveJobState> = {}) => batch({
    status: 'paused', paused: true, review: { iteration: 3 }, supported_controls: REVIEW_CONTROLS, stageName: 'review',
    stageNames: ['text_to_image', 'review', 'upscale'], stageSteps: { text_to_image: 8 }, currentStep: 8, totalSteps: 8,
    settings: { upscale: '2' }, ...overrides,
  });

  it('offers only Stop with the job while a review waits', () => {
    expect(jobControls(reviewing())).toEqual({ job: ['quit'], item: [] });
    expect(jobControls(reviewing({ supported_controls: ['approve', 'discard'] }))).toEqual({ job: [], item: [] });
  });

  it('offers the decisions the job lists, only while a review waits', () => {
    expect(reviewDecisions(reviewing())).toEqual(['approve', 'retake', 'discard']);
    expect(reviewDecisions(reviewing({ supported_controls: ['quit'] }))).toEqual([]);
    expect(reviewDecisions(reviewing({ review: null }))).toEqual([]);
    expect(isReviewing(reviewing({ status: 'cancelled' }))).toBe(false);
    expect(isReviewing(null)).toBe(false);
  });

  it('puts the review ahead of finishing, which the review stage would otherwise give', () => {
    const waiting = reviewing();
    expect(itemActivity({ ...waiting, review: null, status: 'running', paused: false })).toBe('finishing');
    expect(itemActivity(waiting)).toBe('reviewing');
    expect(itemFraction(waiting)).toBeLessThan(1);
    expect(headline(waiting)).toBe('Waiting for your review');
    expect(jobTone(waiting)).toBe('paused');
  });

  it('describes the render by its position and its sizes before and after the upscale', () => {
    const waiting = reviewing();
    expect(reviewLine(waiting, { width: 832, height: 1216 })).toBe('Review 3 of 24 · 832×1216 → 1664×2432');
    expect(reviewLine(reviewing({ settings: { upscale: '4' } }), { width: 100, height: 50 })).toBe('Review 3 of 24 · 100×50 → 400×200');
  });

  it('leaves out what is not known', () => {
    expect(reviewLine(reviewing(), null)).toBe('Review 3 of 24');
    expect(reviewLine(reviewing({ settings: undefined }), { width: 832, height: 1216 })).toBe('Review 3 of 24 · 832×1216');
    expect(reviewFactor(reviewing({ settings: { upscale: ['2', '2'] } }))).toBe(2);
    expect(reviewFactor(reviewing({ settings: { upscale: 'x' } }))).toBeNull();
  });

  describe('for a video', () => {
    const video = (overrides: Partial<ActiveJobState> = {}) => reviewing({ workflow: 'txt2vid', supported_controls: ['approve', 'retake', 'discard', 'quit'], settings: { upscale: '2', audio: ['on', 'false'] }, ...overrides });

    it('serves the render from the review route, one URL per review pause', () => {
      expect(reviewVideoUrl(video())).toBe('/jobs/j/review?v=0');
      expect(reviewVideoUrl(video({ review: { iteration: 3, version: 1 } }))).toBe('/jobs/j/review?v=1');
      expect(reviewVideoUrl(video({ review: { iteration: 3, version: 2 } }))).toBe('/jobs/j/review?v=2');
    });

    it('has no video URL for an image, outside a review, or after the job ended', () => {
      expect(reviewVideoUrl(reviewing())).toBeNull();
      expect(reviewVideoUrl(video({ review: null }))).toBeNull();
      expect(reviewVideoUrl(video({ status: 'cancelled' }))).toBeNull();
    });

    it('offers Approve and Discard, and only Stop with the job', () => {
      expect(reviewDecisions(video())).toEqual(['approve', 'retake', 'discard']);
      expect(jobControls(video())).toEqual({ job: ['quit'], item: [] });
      expect(itemActivity(video())).toBe('reviewing');
      expect(headline(video())).toBe('Waiting for your review');
    });

    it('keeps the sound when the job was submitted with Audio on or follows an audio track', () => {
      expect(reviewHasSound(video())).toBe(true);
      expect(reviewHasSound(video({ settings: { upscale: '2', audio: 'false' } }))).toBe(false);
      expect(reviewHasSound(video({ settings: { upscale: '2' } }))).toBe(false);
      expect(reviewHasSound(video({ settings: undefined }))).toBe(false);
      expect(reviewHasSound(video({ settings: { audio_track_path: '/tracks/song.mp3' } }))).toBe(true);
      expect(reviewHasSound(video({ settings: { audio_track_file: 'song.m4a' } }))).toBe(true);
      expect(reviewHasSound(video({ settings: { audio: 'false', audio_track_path: ' ', audio_track_file: '' } }))).toBe(false);
    });

    it('says where the video is in its batch and in its parts, with no sizes', () => {
      expect(reviewLine(video(), { width: 704, height: 448 })).toBe('Video 3 of 24');
      const chained = video({ videoPart: { part: 2, parts: 3, finished: 1 } });
      expect(reviewLine(chained, { width: 704, height: 448 })).toBe('Video 3 of 24 · Part 2 of 3');
    });

    it('names the part of a single video made in parts, and says nothing for one clip', () => {
      expect(reviewLine(video({ runs: 1, promptCount: 1, review: { iteration: 1, version: 1 }, videoPart: { part: 2, parts: 3, finished: 1 } }), null)).toBe('Part 2 of 3');
      expect(reviewLine(video({ runs: 1, promptCount: 1, review: { iteration: 1, version: 1 }, videoPart: { part: 1, parts: 1, finished: 0 } }), null)).toBe('');
      expect(reviewLine(video({ runs: 1, promptCount: 1, review: { iteration: 1, version: 1 } }), null)).toBe('');
    });
  });

  it('marks the tab title only while a review waits', () => {
    expect(documentTitle('ZVision Generator', true)).toBe('⏸ Review · ZVision Generator');
    expect(documentTitle('ZVision Generator', false)).toBe('ZVision Generator');
  });

  describe('model downloads', () => {
    const base = { bytes_done: 250, bytes_total: 1000, bytes_per_sec: null, download_eta_secs: null, repo: 'org/repo', part: 1, parts: 1, shared: false };
    const download = (overrides: Record<string, unknown> = {}) => downloadFromEvent({ role: 'model', model: 'klein9b', ...base, ...overrides })!;
    const downloading = (overrides: Partial<ActiveJobState> = {}, event: Record<string, unknown> = {}) =>
      job({ phase: 'load', model: 'klein9b', download: download(event), ...overrides });

    it('puts the download on the load row for a model and the enhance row for an enhancer', () => {
      expect(downloadRowKey(download())).toBe('load');
      expect(downloadRowKey(download({ role: 'enhancer' }))).toBe('enhance');
    });

    it('shows the download only while the job waits on it', () => {
      expect(activeDownload(downloading())).not.toBeNull();
      expect(activeDownload(downloading({ phase: 'generate' }))).toBeNull();
      expect(activeDownload(downloading({ status: 'cancelled' }))).toBeNull();
      expect(activeDownload(job())).toBeNull();
    });

    it('derives the fraction from the bytes, or none when the total is unknown', () => {
      expect(downloadFraction({ bytes_done: 250, bytes_total: 1000 })).toBe(0.25);
      expect(downloadFraction({ bytes_done: 2000, bytes_total: 1000 })).toBe(1);
      expect(downloadFraction({ bytes_done: 250, bytes_total: null })).toBeNull();
      expect(downloadFraction({ bytes_done: 0, bytes_total: 0 })).toBeNull();
    });

    it('describes the block: parts, accessible values and the help for each kind of download', () => {
      const own = downloadView(download({ parts: 2, part: 2 }));
      expect(own.part).toBe('Part 2 of 2');
      expect(own.amount).toMatch(/ \/ /);
      expect(own.valuetext).not.toBe(downloadView(download()).valuetext);

      const unknown = downloadView(download({ bytes_total: null }));
      expect(unknown.amount).not.toMatch(/ \/ /);
      expect(unknown.valuetext).not.toBe(own.valuetext);

      const shared = downloadView(download({ shared: true }));
      const enhancer = downloadView(download({ role: 'enhancer' }));
      expect(new Set([own.help, shared.help, enhancer.help]).size).toBe(3);
      expect(enhancer.help).toContain('org/repo');
    });

    it('puts a background removal download on the load row and names it in the headline, row and help', () => {
      const matte = { role: 'matte', model: 'Background removal', repo: 'org/birefnet' };
      expect(downloadRowKey(download(matte))).toBe('load');

      const view = downloadView(download(matte));
      expect(view.help).toContain('org/birefnet');

      expect(headline(downloading({}, matte))).toBe('Downloading background removal');
      expect(phaseRows(downloading({}, matte)).find((row) => row.key === 'load')!.label).toBe('Background removal download');
      expect(headline(downloading({ status: 'cancelled', downloadStop: 'stopped' }, matte))).toBe('Stopped while downloading background removal');
    });

    it('names the download in the headline, the row and the way a stop ended', () => {
      expect(headline(downloading())).toContain('klein9b');
      expect(headline(downloading())).not.toBe(headline(job({ phase: 'load' })));
      const enhancing = downloading({ phase: 'enhance', enhanceTotal: 2 }, { role: 'enhancer' });
      expect(headline(enhancing)).not.toBe(headline(job({ phase: 'enhance', enhanceTotal: 2 })));
      expect(headline(enhancing)).not.toContain('klein9b');

      const rows = (state: ActiveJobState) => phaseRows(state);
      expect(rows(downloading()).find((row) => row.key === 'load')!.label).not.toBe(rows(job({ phase: 'load' })).find((row) => row.key === 'load')!.label);

      const stopped = downloading({ status: 'cancelled', downloadStop: 'stopped' });
      const detached = downloading({ status: 'cancelled', downloadStop: 'detached' });
      expect(headline(stopped)).toBe(headline(detached));
      expect(headline(stopped)).not.toBe(headline(job({ status: 'cancelled', phase: 'load' })));
      expect(new Set([outcome(stopped)!.text, outcome(detached)!.text, outcome(job({ status: 'cancelled', message: 'Job stopped.' }))!.text]).size).toBe(3);
    });
  });
});

describe('failureToastText', () => {
  it('includes the reason the job failed with', () => {
    expect(failureToastText('CUDA out of memory', false)).toContain('CUDA out of memory');
    expect(failureToastText('CUDA out of memory', true)).toContain('CUDA out of memory');
  });

  it('never appends the generic job-card fallback to the toast', () => {
    expect(failureToastText(GENERIC_FAILURE_MESSAGE, false)).not.toContain(GENERIC_FAILURE_MESSAGE);
    expect(failureToastText(GENERIC_FAILURE_MESSAGE, false)).toBe('Generation failed');
  });

  it('falls back to the plain texts without a reason', () => {
    for (const reason of ['', '   ', null, undefined]) {
      expect(failureToastText(reason, false)).toBe('Generation failed');
      expect(failureToastText(reason, true)).toBe('Generation failed. Starting the next queued job.');
    }
  });

  it('still says the next queued job starts when a reason is shown', () => {
    expect(failureToastText('Out of memory', true)).toMatch(/next queued job/);
    expect(failureToastText('Out of memory.', true)).not.toContain('..');
  });
});

describe('an audio job', () => {
  const take = (overrides: Partial<ActiveJobState> = {}) => job({ workflow: 'music', media_type: 'audio', currentStep: 0, totalSteps: 0, ...overrides });
  const progress = (phase: string, step: number, total: number | null, part = 1, parts = 1) => ({ phase, step, total, part, parts });
  const speech = (audio: ActiveJobState['audio'], overrides: Partial<ActiveJobState> = {}) => take({ workflow: 'speech', audio, ...overrides });
  const sound = (audio: ActiveJobState['audio'], overrides: Partial<ActiveJobState> = {}) => take({ workflow: 'sound', audio, ...overrides });
  const states = (state: ActiveJobState) => audioRows(state).map((row) => row.state);

  it('lists the phases of a song as rows, and speech and a sound as one row', () => {
    expect(states(take())).toEqual(['current', 'next', 'next', 'next']);
    expect(states(speech(null))).toEqual(['current']);
    expect(states(sound(null))).toEqual(['current']);
    expect(audioRows(job())).toEqual([]);
  });

  it('marks the finished phases of a song and gives the current one its percentage when it has a total', () => {
    const rows = audioRows(take({ audio: progress('Synthesis', 5, 8) }));

    expect(rows.map((row) => row.state)).toEqual(['done', 'done', 'current', 'next']);
    expect(rows[2]).toMatchObject({ percent: 63 });
  });

  it('measures the writing of a song in time, which has no total, and counts nothing while it plans', () => {
    const [plan, writing] = audioRows(take({ audio: progress('Song tokens', 25 * 75, null) }));

    expect(plan.state).toBe('done');
    expect(writing).toMatchObject({ state: 'current', percent: null });
    expect(writing.text).toContain('1:15');
    expect(audioRows(take({ audio: progress('Plan', 125, null) }))[0]).toMatchObject({ text: 'Planning', percent: null });
  });

  it('names each phase of a song alike on the card and in the strip', () => {
    for (const { id, label } of MUSIC_PHASES) {
      const current = audioRows(take({ audio: progress(id, 10, null) })).find((row) => row.state === 'current');
      expect(current?.text.startsWith(label)).toBe(true);
      expect(auroraNote('music', progress(id, 10, null)).startsWith(label)).toBe(true);
    }
  });

  it('keeps the bar of a song\'s decode moving, whatever step count it reports', () => {
    expect(audioRows(take({ audio: progress('Decode', 0, 1) }))[3]).toMatchObject({ state: 'current', percent: null });
    expect(audioRows(take({ audio: progress('Decode', 1, 1) }))[3]).toMatchObject({ state: 'current', percent: null });
  });

  it('never counts steps from zero while the decode runs, or when a phase has no total', () => {
    const texts = [
      audioRows(take({ audio: progress('Decode', 0, null) }))[3],
      audioRows(take({ audio: progress('Synthesis', 0, null) }))[2],
      audioRows(sound(progress('Decode', 0, null)))[0],
      audioRows(sound(progress('Sampling', 0, null)))[0],
    ].map((row) => row.text);

    for (const text of texts) expect(text).not.toMatch(/step 0/i);
  });

  it('shows a sound as one step line, then as finishing at 100% once it is decoding', () => {
    expect(audioRows(sound(progress('Sampling', 5, 8)))[0]).toMatchObject({ percent: 63 });
    expect(audioRows(sound(progress('Sampling', 5, 8)))[0].text).toContain('5 of 8');
    expect(audioRows(sound(progress('Decode', 0, 1)))[0]).toMatchObject({ text: finishingLabel(sound(null)), percent: 100 });
  });

  it('shows speech as one row that names the part and spans all parts', () => {
    const [reading] = audioRows(speech(progress('Speech', 0, 1, 2, 4)));
    const [read] = audioRows(speech(progress('Speech', 1, 1, 2, 4)));

    expect(reading.text).toBe('Reading part 2 of 4');
    expect(read.text).toBe('Reading part 2 of 4');
    expect(reading.percent).toBe(25);
    expect(read.percent).toBe(50);
  });

  it('shows speech with no clock, as Reading for one part', () => {
    expect(audioRows(speech(progress('Speech', 0, 1, 1, 1)))[0].text).toBe('Reading');
  });

  it('finishes every row of a song with the take', () => {
    expect(states(take({ audio: progress('Decode', 1, 1), itemFinished: true }))).toEqual(['done', 'done', 'done', 'done']);
    expect(audioFraction(take({ itemFinished: true }))).toBe(1);
  });

  describe('the take\'s bar', () => {
    const fraction = (state: ActiveJobState) => itemFraction(state);

    it('is the Aurora estimate, so the bar, the segments and the strip agree', () => {
      for (const state of [take({ audio: progress('Song tokens', 500, null) }), speech(progress('Speech', 1, 1, 2, 4)), sound(progress('Sampling', 4, 8))]) {
        expect(audioFraction(state)).toBe(auroraProgress(state.workflow as AudioWorkflow, state.audio ?? null));
        expect(fraction(state)).toBe(audioFraction(state));
      }
      expect(audioFraction(take())).toBe(0);
    });

    it('never runs backwards across the parts of a speech take', () => {
      const parts = 4;
      const events = [
        ...Array.from({ length: parts }, (_, index) => [progress('Speech', 0, 1, index + 1, parts), progress('Speech', 1, 1, index + 1, parts)]).flat(),
      ];
      const bars = events.map((audio) => audioFraction(speech(audio)));

      for (let i = 1; i < bars.length; i += 1) expect(bars[i]).toBeGreaterThanOrEqual(bars[i - 1]);
      expect(bars[0]).toBe(0);
      expect(bars[bars.length - 1]).toBeCloseTo(1);
      expect(audioFraction(speech(events[events.length - 1], { itemFinished: true }))).toBe(1);
    });

    it('moves while a song writes its tokens, and keeps rising into the render', () => {
      const bars = [25 * 5, 25 * 40, 25 * 120].map((step) => audioFraction(take({ audio: progress('Song tokens', step, null) })));

      expect(bars[0]).toBeGreaterThan(0.06);
      expect(bars[1]).toBeGreaterThan(bars[0]);
      expect(bars[2]).toBeGreaterThan(bars[1]);
      expect(audioFraction(take({ audio: progress('Synthesis', 1, 8) }))).toBeGreaterThan(bars[2]);
    });

    it('reaches 100% for a sound as its decode starts', () => {
      expect(audioFraction(sound(progress('Sampling', 8, 8)))).toBe(1);
      expect(audioFraction(sound(progress('Decode', 0, 1)))).toBe(1);
      expect(audioFraction(sound(progress('Sampling', 4, 8)))).toBe(0.5);
    });
  });

  it('labels the take\'s text by kind, and says which take is next when paused between two', () => {
    expect(positionLabel(take({ runs: 2 }))).toBe(AUDIO_FIELD_LABELS.music);
    expect(positionLabel(speech(null, { runs: 2 }))).toBe(AUDIO_FIELD_LABELS.speech);
    expect(positionLabel(sound(null))).toBe(AUDIO_FIELD_LABELS.sound);
    expect(new Set(Object.values(AUDIO_FIELD_LABELS)).size).toBe(3);
    expect(positionLabel(take({ runs: 3, batchIndex: 0, itemFinished: true, status: 'paused', paused: true }))).toContain('take 2 of 3');
    expect(positionLabel(take({ runs: 3, batchIndex: 0, itemFinished: true, status: 'paused', paused: true }))).not.toMatch(/run/i);
  });

  it('counts takes in the headline', () => {
    expect(headline(take({ runs: 2 }))).toBe('Take 1 of 2');
    expect(headline(take({ runs: 2, batchIndex: 1 }))).toBe('Take 2 of 2');
    expect(headline(take())).toBe('Making the take');
    expect(headline(take({ runs: 3, status: 'completed', phase: 'generate' }))).toBe('Finished 3 takes');
    expect(headline(take({ runs: 2, status: 'failed' }))).toBe('Failed on take 1 of 2');
  });
});

describe('a voice design job', () => {
  const progress = (step: number, total = 3) => ({ phase: 'Design', step, total, part: 1, parts: 1 });
  const design = (overrides: Partial<ActiveJobState> = {}) => job({
    workflow: 'voice_design', media_type: 'audio', model_label: 'Qwen3-TTS 1.7B VoiceDesign', runs: 3, currentStep: 0, totalSteps: 0, supported_controls: ['quit'], ...overrides,
  });

  it('is its own kind of job: audio, but neither a take nor an image', () => {
    expect(isVoiceDesignJob(design())).toBe(true);
    expect(isAudioJob(design())).toBe(false);
    expect(isVoiceDesignJob(job({ workflow: 'speech', media_type: 'audio' }))).toBe(false);
    expect(isAudioJob(job({ workflow: 'speech', media_type: 'audio' }))).toBe(true);
    expect(itemNoun(design())).toBe('voice');
    expect(audioRows(design({ audio: progress(1) }))).toEqual([]);
  });

  it('says where it is: waiting, loading, downloading, making, then which voice of how many', () => {
    expect(voiceDesignLine(design({ status: 'queued', phase: 'queue' }))).toBe('Waiting in the queue');
    expect(voiceDesignLine(design({ phase: 'load' }))).toBe('Loading VoiceDesign…');
    expect(voiceDesignLine(design({ phase: 'load', loadPhase: 'downloading' }))).toBe('Downloading VoiceDesign…');
    expect(voiceDesignLine(design())).toBe('Making voices');
    expect(voiceDesignLine(design({ audio: progress(2) }))).toBe('Voice 2 of 3');
    expect(voiceDesignLine(design({ audio: progress(1, 6), runs: 3 }))).toBe('Voice 1 of 6');
  });

  it('counts the voices made as the work done, and never past the voices asked for', () => {
    expect(voiceDesignProgress(design())).toEqual({ done: 0, total: 3 });
    expect(voiceDesignProgress(design({ audio: progress(2) }))).toEqual({ done: 2, total: 3 });
    expect(voiceDesignProgress(design({ audio: progress(5) }))).toEqual({ done: 3, total: 3 });
    expect(iterations(design({ audio: progress(2) }))).toEqual({ total: 3, index: 2, done: 2 });
    expect(iterations(design({ phase: 'load', audio: progress(2) }))).toEqual({ total: 3, index: 0, done: 0 });
  });

  it('titles the card with that line in flight, and by voices once it has ended', () => {
    expect(headline(design({ audio: progress(2) }))).toBe('Voice 2 of 3');
    expect(headline(design({ status: 'queued', phase: 'queue' }))).toBe('Waiting in the queue');
    expect(headline(design({ audio: progress(3), status: 'completed' }))).toBe('Finished 3 voices');
    expect(headline(design({ audio: progress(2), status: 'failed' }))).toBe('Failed on voice 3 of 3');
    expect(headline(design({ audio: progress(2), status: 'cancelled' }))).toBe('Stopped after 2 of 3 voices');
    expect(headline(design({ audio: progress(2), connection: 'reconnecting' }))).toBe('Reconnecting…');
  });

  it('offers Cancel only: no Pause, Skip or Repeat', () => {
    expect(jobControls(design({ audio: progress(1) }))).toEqual({ job: ['quit'], item: [] });
    expect(jobControls(design({ status: 'queued', phase: 'queue' }))).toEqual({ job: ['quit'], item: [] });
  });

  it('names its row Make voices with the count in its detail, and its text the description', () => {
    expect(phaseRows(design({ audio: progress(2) })).at(-1)).toMatchObject({ key: 'generate', label: 'Make voices', detail: '2 of 3', status: 'current' });
    expect(positionLabel(design())).toBe('Description');
  });

  it('says how many voices were made, not that anything reached the Gallery', () => {
    expect(outcome(design({ audio: progress(3), status: 'completed' }))?.saved).toBe('3 of 3 voices made');
    expect(outcome(design({ audio: progress(2), status: 'cancelled' }))?.saved).toBe('2 of 3 voices made');
    expect(outcome(design({ status: 'failed', message: 'No sound.' }))).toMatchObject({ error: true, saved: 'No voices made' });
  });
});

describe('an HDR copy of a video', () => {
  const hdr = (overrides: Partial<ActiveJobState> = {}) => job({
    workflow: 'hdr', media_type: 'video', meta: 'Vivid', stageName: 'hdr', stageNames: ['hdr'], currentStep: 0, totalSteps: 146, supported_controls: ['quit'],
    inputs: [{ role: 'source', name: 'sea.mp4', kind: 'video' }], ...overrides,
  });

  it('is a job on a file, like an upscale, and nothing else is', () => {
    expect(isFileJob(job({ workflow: 'upscale' }))).toBe(true);
    expect(isFileJob(hdr())).toBe(true);
    expect(isHdrJob(hdr())).toBe(true);
    expect(isHdrJob(job({ workflow: 'upscale' }))).toBe(false);
    for (const workflow of ['txt2img', 'txt2vid', 'extend', 'speech', 'voice_design'] as const) expect(isFileJob(job({ workflow }))).toBe(false);
  });

  it('says it is making HDR video, and counts its video as one item', () => {
    expect(headline(hdr())).toBe('Making HDR video');
    expect(headline(hdr({ status: 'queued', phase: 'queue' }))).not.toBe('Making HDR video');
    expect(itemNoun(hdr())).toBe('video');
    expect(isSteppedStage('hdr')).toBe(true);
    expect(itemActivity(hdr({ currentStep: 40 }))).toBe('stepping');
  });

  it('logs Queued then Convert to HDR, with no prompt enhancement and no model to load', () => {
    const rows = phaseRows(hdr());
    expect(rows.map((row) => row.key)).toEqual(['queue', 'generate']);
    expect(rows[1].label).toBe('Convert to HDR');
    expect(phaseRows(hdr({ phase: 'queue', status: 'queued' })).map((row) => row.label)).not.toContain('Load model');
  });

  it('summarises the setup as queued only, never as a model loaded', () => {
    const summary = readySummary(hdr({ phaseMarks: { queue: { start: 10, end: 10 }, generate: { start: 10 } } }));
    expect(summary.parts).toEqual(['queued 0:00']);
    expect(summary.parts.join(' ')).not.toContain('model');
  });

  it('labels the recorded prompt as its source\'s and gives no time left', () => {
    expect(positionLabel(hdr())).toBe('Source prompt');
    expect(etaLabel(hdr({ currentStep: 40, remaining: 12 }))).toBe('');
  });
});

describe('jobView for an idea job', () => {
  const idea = { prompt_source: 'idea', prompt: 'cosy cabins' };
  const writing = (settings?: Record<string, string>, overrides: Partial<ActiveJobState> = {}) => job({ phase: 'enhance', stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 4, enhanceTotal: 4, ...(settings ? { settings } : {}), ...overrides });

  it('labels the phase, and the line, as writing prompts', () => {
    expect(headline(writing(idea))).toBe('Writing prompt 2 of 4');
    expect(phaseRows(writing(idea)).find((row) => row.key === 'enhance')?.label).toBe('Write prompts');
  });

  it('keeps the Enhance wording for any other job', () => {
    for (const settings of [undefined, { prompt_source: 'inline' }, { prompt_source: 'file' }]) {
      expect(headline(writing(settings))).toBe('Enhancing prompt 2 of 4');
      expect(phaseRows(writing(settings)).find((row) => row.key === 'enhance')?.label).toBe('Enhance prompts');
      expect(headline(writing(settings, { paused: true }))).toBe('Paused while enhancing prompts');
    }
  });

  it('waits for the first rewrite with the unchanged enhancer line', () => {
    expect(headline(job({ phase: 'enhance', settings: idea }))).toBe('Loading the prompt enhancer');
  });

  it('says it is paused while writing prompts', () => {
    expect(headline(writing(idea, { paused: true }))).toBe('Paused while writing prompts');
    expect(headline(writing(idea, { status: 'paused' }))).toBe('Paused while writing prompts');
  });

  it('says a job that ended while writing prompts failed or stopped there', () => {
    expect(headline(job({ status: 'failed', phase: 'enhance', settings: idea }))).toBe('Failed while writing prompts');
    expect(headline(job({ status: 'cancelled', phase: 'enhance', settings: idea }))).toBe('Stopped while writing prompts');
    expect(headline(job({ status: 'failed', phase: 'enhance' }))).toBe('Failed while enhancing prompts');
    expect(headline(job({ status: 'cancelled', phase: 'enhance', settings: { prompt_source: 'inline' } }))).toBe('Stopped while enhancing prompts');
    // Only the prompt-writing phase changes its words.
    expect(headline(job({ status: 'failed', phase: 'load', settings: idea }))).toBe('Failed while loading the model');
  });

  it('counts the prompts written in the phase row', () => {
    const detail = (settings?: Record<string, string>, overrides: Partial<ActiveJobState> = {}) => phaseRows(writing(settings, overrides)).find((row) => row.key === 'enhance')?.detail;
    expect(detail(idea)).toBe('1 of 4 written');
    expect(detail()).toBe('1 of 4 rewritten');
    // Once the phase is done, the row names the number of prompts, as for Enhance.
    expect(detail(idea, { phase: 'load', stageName: '' })).toBe('4 prompts');
  });

  it('reports the prompts written in the Ready summary, singular and plural', () => {
    const marks = { queue: { start: 0, end: 1 }, enhance: { start: 1, end: 23 }, load: { start: 23, end: 37 } };
    expect(readySummary(job({ enhanceTotal: 3, phaseMarks: marks, settings: idea })).parts).toEqual(['queued 0:01', '3 prompts written 0:22', 'model loaded 0:14']);
    expect(readySummary(job({ enhanceTotal: 1, phaseMarks: marks, settings: idea })).parts[1]).toBe('1 prompt written 0:22');
    expect(readySummary(job({ enhanceTotal: 1, phaseMarks: marks })).parts[1]).toBe('1 prompt enhanced 0:22');
    expect(readySummary(job({ enhanceTotal: 3, phaseMarks: marks, settings: { prompt_source: 'inline' } })).parts[1]).toBe('3 prompts enhanced 0:22');
  });

  it('words the Ready warning by whether the item can still be made', () => {
    expect(readySummary(job({ enhanceStatus: 'failed', settings: idea })).warn).toBe('prompt not written, not made');
    expect(readySummary(job({ enhanceStatus: 'failed', settings: { prompt_source: 'inline' } })).warn).toBe('enhancer failed, original prompt used');
    expect(readySummary(job({ settings: idea })).warn).toBeNull();
  });

  it('words the badges by where the prompt came from', () => {
    expect(enhanceBadgeLabels(job({ settings: idea }))).toEqual({ enhanced: 'From idea', skipped: 'Not written' });
    expect(enhanceBadgeLabels(job())).toEqual({ enhanced: 'Enhanced', skipped: 'Not enhanced' });
    expect(enhanceBadgeLabels(job({ settings: { prompt_source: 'inline' } }))).toEqual({ enhanced: 'Enhanced', skipped: 'Not enhanced' });
  });
});
