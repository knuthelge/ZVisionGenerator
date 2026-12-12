import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { readActiveJobId } from './activeJobStorage';
import { jobStore } from './job.svelte';
import { reviewVideoUrl } from './jobView';
import { lastEventSource } from '../../test-utils/eventSource';

describe('jobStore reconnect contract', () => {
  beforeEach(() => {
    sessionStorage.clear();
    jobStore.clearJob();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('keeps deleted outputs out when the job later reports its outputs', () => {
    jobStore.startJob({ job_id: 'job-removed', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 2, created_at: '' });
    const source = lastEventSource();
    const keep = { id: 'out/keep.png', url: '/media/out/keep.png', thumbnail_url: '', filename: 'keep.png', created_at: '', workflow: 'txt2img', prompt: 'P', model: 'zit', media_type: 'image', reuse_workspace_url: '' };
    const gone = { ...keep, id: 'out/gone.png', url: '/media/out/gone.png', filename: 'gone.png' };

    jobStore.removeOutputs([gone.id]);
    source.emit('job_completed', { type: 'job_completed', job_id: 'job-removed', total_runs: 2, outputs: [keep, gone] });

    expect(jobStore.current?.outputs.map((output) => output.id)).toEqual([keep.id]);
  });

  describe('a moved output', () => {
    const output = (id: string, project: string | null) => ({ id, url: `/media/${id}`, thumbnail_url: '', filename: id.split('/').pop() as string, created_at: '', project, workflow: 'txt2img', prompt: 'P', model: 'zit', media_type: 'image', reuse_workspace_url: '' });
    const outputIds = () => jobStore.current?.outputs.map((item) => item.id);

    it('is shown under its new ID, and stays so when the server lists it again under the old one', () => {
      jobStore.startJob({ job_id: 'job-moved', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 2, created_at: '' });
      const source = lastEventSource();
      const old = output('a.png', null);
      const moved = output('Night Bus/a.png', 'Night Bus');
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: old, run_index: 1 });

      jobStore.replaceOutputs([{ from: 'a.png', from_path: '/o/a.png', asset: moved as never }]);
      expect(jobStore.current?.outputs[0]).toMatchObject({ id: 'Night Bus/a.png', project: 'Night Bus' });

      // The server's record still holds the old ID: neither the finished event nor a repeat brings it back.
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: old, run_index: 1 });
      source.emit('job_completed', { type: 'job_completed', job_id: 'job-moved', total_runs: 2, outputs: [old, output('b.png', null)] });
      expect(outputIds()).toEqual(['Night Bus/a.png', 'b.png']);
    });

    it('shows a file moved on again, and back, under the ID it has now', () => {
      jobStore.startJob({ job_id: 'job-back', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      const source = lastEventSource();
      const first = output('a.png', null);
      const inBus = output('Night Bus/a.png', 'Night Bus');
      const inZoo = output('Zoo/a.png', 'Zoo');
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: first, run_index: 1 });

      jobStore.replaceOutputs([{ from: 'a.png', from_path: '/o/a.png', asset: inBus as never }]);
      jobStore.replaceOutputs([{ from: 'Night Bus/a.png', from_path: '/o/Night Bus/a.png', asset: inZoo as never }]);
      expect(outputIds()).toEqual(['Zoo/a.png']);

      jobStore.replaceOutputs([{ from: 'Zoo/a.png', from_path: '/o/Zoo/a.png', asset: first as never }]);
      expect(outputIds()).toEqual(['a.png']);
      source.emit('job_completed', { type: 'job_completed', job_id: 'job-back', total_runs: 1, outputs: [first] });
      expect(outputIds()).toEqual(['a.png']);
    });

    it('is still removed by a delete of its new ID', () => {
      jobStore.startJob({ job_id: 'job-del', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      const source = lastEventSource();
      const old = output('a.png', null);
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: old, run_index: 1 });

      jobStore.replaceOutputs([{ from: 'a.png', from_path: '/o/a.png', asset: output('Night Bus/a.png', 'Night Bus') as never }]);
      jobStore.removeOutputs(['Night Bus/a.png']);
      source.emit('job_completed', { type: 'job_completed', job_id: 'job-del', total_runs: 1, outputs: [old] });

      expect(outputIds()).toEqual([]);
    });

    it('carries a star the user set, and keeps it when the server lists the output again', () => {
      jobStore.startJob({ job_id: 'job-star', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      const source = lastEventSource();
      const made = output('a.png', null);
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: made, run_index: 1 });
      expect(jobStore.current?.outputs[0].starred).toBeUndefined();

      jobStore.setStarred('a.png', true);
      expect(jobStore.current?.outputs[0].starred).toBe(true);

      source.emit('job_completed', { type: 'job_completed', job_id: 'job-star', total_runs: 1, outputs: [made] });
      expect(jobStore.current?.outputs[0].starred).toBe(true);

      jobStore.setStarred('a.png', false);
      expect(jobStore.current?.outputs[0].starred).toBe(false);
    });

    it('takes the star a move reports over an earlier choice', () => {
      jobStore.startJob({ job_id: 'job-star-move', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      const source = lastEventSource();
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: output('a.png', null), run_index: 1 });
      jobStore.setStarred('a.png', true);

      jobStore.replaceOutputs([{ from: 'a.png', from_path: '/o/a.png', asset: { ...output('Night Bus/a.png', 'Night Bus'), starred: false } as never }]);

      expect(jobStore.current?.outputs[0]).toMatchObject({ id: 'Night Bus/a.png', starred: false });
    });

    it('is forgotten with the job: a new job starts with the IDs the server gives', () => {
      jobStore.startJob({ job_id: 'job-one', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      jobStore.replaceOutputs([{ from: 'a.png', from_path: '/o/a.png', asset: output('Night Bus/a.png', 'Night Bus') as never }]);

      jobStore.startJob({ job_id: 'job-two', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      lastEventSource().emit('generation_finished', { type: 'generation_finished', status: 'success', asset: output('a.png', null), run_index: 1 });

      expect(outputIds()).toEqual(['a.png']);
    });
  });

  it('updates paused state from pause and resume SSE events', () => {
    jobStore.startJob({
      job_id: 'job-1',
      workflow: 'txt2img',
      prompt: 'Test prompt',
      model: 'zit',
      runs: 1,
      created_at: '2026-04-22T00:00:00Z',
      supported_controls: ['pause', 'resume'],
    });

    const mockEventSource = lastEventSource();

    mockEventSource.emit('job_paused', { type: 'job_paused', job_id: 'job-1' });
    expect(jobStore.current?.paused).toBe(true);

    mockEventSource.emit('job_resumed', { type: 'job_resumed', job_id: 'job-1' });
    expect(jobStore.current?.paused).toBe(false);

    mockEventSource.close();
  });

  it('follows an audio take through its phases and starts the next take from the first', () => {
    jobStore.startJob({ job_id: 'take', workflow: 'speech', media_type: 'audio', prompt: 'Hello', model: 'qwen3_tts', runs: 2, created_at: '' });
    const source = lastEventSource();
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'Hello', run_index: 0, total_runs: 2 });
    expect(jobStore.current).toMatchObject({ phase: 'generate', audio: null });

    source.emit('audio_progress', { type: 'audio_progress', phase: 'Speech', step: 0, total: 1, part: 2, n_parts: 4, run_index: 0 });
    expect(jobStore.current).toMatchObject({ status: 'running', phase: 'generate', audio: { phase: 'Speech', step: 0, total: 1, part: 2, parts: 4 } });

    source.emit('audio_progress', { type: 'audio_progress', phase: 'Speech', step: 1, total: null, part: 2, n_parts: 4 });
    expect(jobStore.current?.audio).toMatchObject({ step: 1, total: null });

    source.emit('prompt_started', { type: 'prompt_started', prompt: 'Hello', run_index: 1, total_runs: 2 });
    expect(jobStore.current?.audio).toBeNull();
  });

  it('takes the elapsed time and the time left from an audio take\'s progress, and clears the take on a repeat', () => {
    jobStore.startJob({ job_id: 'take-clock', workflow: 'music', media_type: 'audio', prompt: 'Song', model: 'yue2', runs: 2, created_at: '' });
    const source = lastEventSource();

    source.emit('audio_progress', { type: 'audio_progress', phase: 'Decode', step: 1, total: 1, part: 1, n_parts: 1, elapsed_secs: 42, eta_secs: 18 });
    expect(jobStore.current).toMatchObject({ elapsed: 42, remaining: 18 });

    // A progress event without an estimate keeps the last one.
    source.emit('audio_progress', { type: 'audio_progress', phase: 'Decode', step: 1, total: 1, part: 1, n_parts: 1, elapsed_secs: 43 });
    expect(jobStore.current).toMatchObject({ elapsed: 43, remaining: 18 });

    source.emit('generation_repeat', { type: 'generation_repeat', job_id: 'take-clock' });
    expect(jobStore.current?.audio).toBeNull();
  });

  it('keeps the takes an audio job saves as its outputs, from each generation and from the end of the job', () => {
    jobStore.startJob({ job_id: 'take-outputs', workflow: 'music', media_type: 'audio', prompt: 'Song', model: 'yue2', runs: 2, created_at: '' });
    const source = lastEventSource();
    const take = (id: string) => ({ id, url: `/media/${id}`, thumbnail_url: `/media/${id}`, filename: id, created_at: '', workflow: 'music', prompt: 'Song', model: 'yue2', media_type: 'audio', reuse_workspace_url: '' });

    source.emit('generation_finished', { type: 'generation_finished', status: 'success', run_index: 0, asset: take('a.flac') });
    expect(jobStore.current?.outputs.map((output) => output.id)).toEqual(['a.flac']);

    source.emit('job_completed', { type: 'job_completed', job_id: 'take-outputs', total_runs: 2, outputs: [take('a.flac'), take('b.flac')] });
    expect(jobStore.current?.outputs.map((output) => output.id)).toEqual(['a.flac', 'b.flac']);
  });

  it('keeps a paused audio job paused while it reports progress', () => {
    jobStore.startJob({ job_id: 'take-paused', workflow: 'music', media_type: 'audio', prompt: 'Song', model: 'yue2', runs: 1, created_at: '', supported_controls: ['pause', 'resume'] });
    const source = lastEventSource();
    source.emit('job_paused', { type: 'job_paused', job_id: 'take-paused' });

    source.emit('audio_progress', { type: 'audio_progress', phase: 'Plan', step: 1, total: null, part: 1, n_parts: 1 });

    expect(jobStore.current?.status).toBe('paused');
  });

  it('tracks prompts across YAML groups and repeat runs, retaining context during steps', () => {
    jobStore.startJob({ job_id: 'prompts', workflow: 'txt2img', prompt: 'First', model: 'zit', runs: 2, created_at: '' });
    const source = lastEventSource();
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'Third', run_index: 0, total_runs: 2, ran_iterations: 3, total_iterations: 6, prompt_index: 0, total_prompts: 1 });
    expect(jobStore.current).toMatchObject({ prompt: 'Third', promptNumber: 3, promptCount: 3, batchIndex: 0, currentStep: 0, totalSteps: 0 });
    source.emit('step_progress', { type: 'step_progress', current_step: 4, total_steps: 20, elapsed_secs: 1 });
    expect(jobStore.current).toMatchObject({ prompt: 'Third', promptNumber: 3, currentStep: 4 });
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'First again', run_index: 1, total_runs: 2, ran_iterations: 4, total_iterations: 6 });
    expect(jobStore.current).toMatchObject({ prompt: 'First again', promptNumber: 1, promptCount: 3, batchIndex: 1, currentStep: 0, totalSteps: 0 });
  });

  it('distinguishes saving a stored quant from a plain model load', () => {
    jobStore.startJob({ job_id: 'quant', workflow: 'txt2img', prompt: 'a fox', model: 'atlas', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'atlas' });
    const loadingMessage = jobStore.current?.message;
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'atlas', phase: 'saving_quant', quantize: 8 });
    expect(jobStore.current?.message).not.toBe(loadingMessage);
    expect(jobStore.current?.message).toContain('q8');
  });

  it('adds the note of a model_loading event to the job\'s notices once, with the load kept as it was', () => {
    jobStore.startJob({ job_id: 'note', workflow: 'txt2img', prompt: 'a fox', model: 'atlas', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'atlas' });
    const note = 'Only 7.6 GB of GPU memory is free, so this runs slower.';

    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'atlas', note });
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'atlas', note });

    expect(jobStore.current?.notices).toEqual([note]);
    expect(jobStore.current?.phase).toBe('load');
  });

  it('describes a SeedVR2 download and a copy that replaces it differently from a plain saved copy', () => {
    jobStore.startJob({ job_id: 'seedvr2', workflow: 'upscale', prompt: '', model: 'SeedVR2 7B q8', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'SeedVR2 7B q8', phase: 'downloading', quantize: 8, replaces_download: true });
    expect(jobStore.current).toMatchObject({ loadPhase: 'downloading' });
    const downloading = jobStore.current?.message;
    source.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'SeedVR2 7B q8', phase: 'saving_quant', quantize: 8, replaces_download: true });
    const replacing = jobStore.current?.message;
    expect(jobStore.current).toMatchObject({ loadPhase: 'saving_quant', loadQuant: 8, loadReplacesDownload: true });

    jobStore.startJob({ job_id: 'plain', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 1, created_at: '' });
    const next = lastEventSource();
    next.emit('model_loading', { type: 'model_loading', mode: 'image', model: 'zit', phase: 'saving_quant', quantize: 8 });
    const plain = jobStore.current?.message;

    expect(downloading).toContain('SeedVR2 7B q8');
    expect(replacing).toContain('q8');
    expect(new Set([downloading, replacing, plain]).size).toBe(3);
  });

  it('shows enhancer phases and the per-image enhanced prompt, resetting it for the next prompt', () => {
    jobStore.startJob({ job_id: 'enh', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('enhancer_loading', { type: 'enhancer_loading', phase: 'downloading' });
    expect(jobStore.current?.message).toBe('Downloading prompt enhancer (first use only)...');
    source.emit('enhancer_loading', { type: 'enhancer_loading', phase: 'loading' });
    expect(jobStore.current?.message).toBe('Loading prompt enhancer...');
    source.emit('enhancer_loading', { type: 'enhancer_loading', phase: 'cpu' });
    expect(jobStore.current?.message).toContain('runs on the CPU');
    source.emit('enhancer_loading', { type: 'enhancer_loading', phase: 'describing' });
    expect(jobStore.current?.message).toBe('Looking at the images...');
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'a fox' });
    source.emit('prompt_enhanced', { type: 'prompt_enhanced', enhanced_prompt: 'A red fox in snow.' });
    expect(jobStore.current).toMatchObject({ enhancedPrompt: 'A red fox in snow.', message: 'Prompt enhanced.' });
    source.emit('step_progress', { type: 'step_progress', current_step: 1, total_steps: 4, elapsed_secs: 1, enhanced_prompt: 'A red fox in snow.' });
    expect(jobStore.current?.enhancedPrompt).toBe('A red fox in snow.');
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'a cat' });
    expect(jobStore.current?.enhancedPrompt).toBeUndefined();
  });

  it('names the background removal download and its stage in the status messages', () => {
    jobStore.startJob({ job_id: 'matte', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('model_downloading', { type: 'model_downloading', mode: 'image', role: 'matte', model: 'Background removal', repo: 'org/birefnet', part: 1, parts: 2, bytes_done: 5, bytes_total: 10 });
    expect(jobStore.current?.message).toContain('Downloading background removal');
    expect(jobStore.current?.message).not.toContain('Background removal (');
    source.emit('workflow_stage_started', { type: 'workflow_stage_started', stage_name: 'matte' });
    expect(jobStore.current?.message).toBe('Removing background.');
    source.emit('workflow_stage_started', { type: 'workflow_stage_started', stage_name: 'save_image' });
    expect(jobStore.current?.message).toBe('Running save image.');
  });

  it('shows preflight rewrite progress as a stage bar and resets it before generation', () => {
    jobStore.startJob({ job_id: 'pre', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('preflight_started', { type: 'preflight_started', mode: 'image', total_iterations: 3, total_rewrites: 3 });
    expect(jobStore.current).toMatchObject({ currentStep: 0, totalSteps: 0, stageName: '' });
    source.emit('prompts_enhancing', { type: 'prompts_enhancing', mode: 'image', index: 2, total: 3 });
    expect(jobStore.current).toMatchObject({ stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 3, message: 'Enhancing prompt 2 of 3...' });
    source.emit('prompt_enhance_failed', { type: 'prompt_enhance_failed', mode: 'image', index: 2, total: 3, message: 'boom' });
    expect(jobStore.current?.message).toBe('Could not enhance prompt 2 of 3; it uses the original prompt.');
    expect(jobStore.current).toMatchObject({ stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 3 });
    source.emit('preflight_finished', { type: 'preflight_finished', mode: 'image', total_iterations: 3, enhanced: 2, failed: 1, skipped: 0 });
    expect(jobStore.current).toMatchObject({ currentStep: 0, totalSteps: 0, stageName: '' });
  });

  describe('an idea job', () => {
    const IDEA = { prompt_source: 'idea', prompt: 'cosy cabins' };
    const lines = (settings: Record<string, string> | undefined) => {
      jobStore.clearJob();
      jobStore.startJob({ job_id: 'wording', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 3, created_at: '', ...(settings ? { settings } : {}) });
      const source = lastEventSource();
      const message = (type: string, event: Record<string, unknown>) => {
        source.emit(type, { type, mode: 'image', index: 2, total: 3, ...event });
        return jobStore.current?.message;
      };
      return {
        writing: message('prompts_enhancing', {}),
        failed: message('prompt_enhance_failed', { message: 'boom' }),
        failedClip: message('prompt_enhance_failed', { mode: 'video', message: 'boom' }),
        done: message('prompt_enhanced', {}),
      };
    };

    it('says it writes prompts, and that a failed item will not be made', () => {
      expect(lines(IDEA)).toEqual({
        writing: 'Writing prompt 2 of 3...',
        failed: "Could not write prompt 2 of 3; that image won't be made.",
        failedClip: "Could not write prompt 2 of 3; that clip won't be made.",
        done: 'Prompt written.',
      });
    });

    it('keeps the Enhance wording for any other job', () => {
      const enhance = {
        writing: 'Enhancing prompt 2 of 3...',
        failed: 'Could not enhance prompt 2 of 3; it uses the original prompt.',
        failedClip: 'Could not enhance prompt 2 of 3; it uses the original prompt.',
        done: 'Prompt enhanced.',
      };
      expect(lines(undefined)).toEqual(enhance);
      expect(lines({ prompt_source: 'inline', prompt: 'a fox' })).toEqual(enhance);
    });

    it('shows the same stage bar as an Enhance job', () => {
      lines(IDEA);
      expect(jobStore.current).toMatchObject({ stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 3 });
    });

    it('shows the idea line again for a job rebuilt from a snapshot', async () => {
      const snapshot = (id: string, settings: Record<string, string>) => ({
        id, job_id: id, workflow: 'txt2img' as const, job_type: 'txt2img', status: 'running' as const,
        prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 4, paused: false, settings,
        last_event: { type: 'prompts_enhancing', event_id: 4, index: 2, total: 5 },
      });
      jobStore.clearJob();
      await jobStore.reconnectActiveJob({ snapshot: snapshot('idea-restore', IDEA) });
      expect(jobStore.current?.message).toBe('Writing prompt 2 of 5...');
      // The events that follow keep the wording: the settings travel with the job.
      lastEventSource().emit('prompts_enhancing', { type: 'prompts_enhancing', event_id: 5, index: 3, total: 5 });
      expect(jobStore.current?.message).toBe('Writing prompt 3 of 5...');
      jobStore.clearJob();
      await jobStore.reconnectActiveJob({ snapshot: snapshot('enhance-restore', { prompt_source: 'inline' }) });
      expect(jobStore.current?.message).toBe('Enhancing prompt 2 of 5...');
    });
  });

  it('takes the per-generation enhance status from prompt_started and clears it when absent', () => {
    jobStore.startJob({ job_id: 'status', workflow: 'txt2img', prompt: 'a fox', model: 'zit', runs: 1, created_at: '' });
    const source = lastEventSource();
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'a fox', enhance_status: 'failed' });
    expect(jobStore.current).toMatchObject({ enhanceStatus: 'failed', enhancedPrompt: undefined });
    source.emit('step_progress', { type: 'step_progress', current_step: 1, total_steps: 4, elapsed_secs: 1, enhance_status: 'failed' });
    expect(jobStore.current?.enhanceStatus).toBe('failed');
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'a cat', enhance_status: 'enhanced' });
    source.emit('prompt_enhanced', { type: 'prompt_enhanced', enhanced_prompt: 'A cat on a sill.' });
    expect(jobStore.current).toMatchObject({ enhanceStatus: 'enhanced', enhancedPrompt: 'A cat on a sill.' });
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'a dog' });
    expect(jobStore.current?.enhanceStatus).toBeUndefined();
    expect(jobStore.current?.enhancedPrompt).toBeUndefined();
  });

  it('restores preflight progress and enhance status from a reconnect snapshot', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-pre', job_id: 'restore-pre', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 4, paused: false,
      last_event: { type: 'prompts_enhancing', event_id: 4, index: 2, total: 5 },
    } });
    expect(jobStore.current?.message).toBe('Enhancing prompt 2 of 5...');
    const source = lastEventSource();
    source.emit('prompts_enhancing', { type: 'prompts_enhancing', event_id: 4, index: 2, total: 5 });
    expect(jobStore.current).toMatchObject({ stageName: 'enhancing_prompts', currentStep: 1, totalSteps: 5 });
    jobStore.clearJob();

    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-status', job_id: 'restore-status', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 9, paused: false,
      last_event: { type: 'step_progress', event_id: 9, current_step: 2, total_steps: 8, enhance_status: 'skipped' },
    } });
    expect(jobStore.current?.enhanceStatus).toBe('skipped');
  });

  it('carries the project a reconnected job saves into', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-project', job_id: 'restore-project', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 1, paused: false, save_project: 'Night Bus',
    } });

    expect(jobStore.current?.save_project).toBe('Night Bus');
  });

  describe('model downloads', () => {
    type Source = { emit: (type: string, data: unknown) => void };
    const source = (): Source => lastEventSource();
    const progress = { bytes_done: 5, bytes_total: 10, bytes_per_sec: 2, download_eta_secs: 3, repo: 'org/repo', part: 1, parts: 2, shared: false };

    it('follows a download from the first event to the model loading, and keeps how a stop left it', () => {
      jobStore.startJob({ job_id: 'dl', workflow: 'txt2img', prompt: 'P', model: 'klein9b', runs: 1, created_at: '' });
      source().emit('job_started', { type: 'job_started' });
      source().emit('model_downloading', { type: 'model_downloading', mode: 'image', role: 'model', model: 'klein9b', ...progress });
      expect(jobStore.current).toMatchObject({ phase: 'load', download: { role: 'model', bytes_done: 5, bytes_total: 10 } });
      expect(jobStore.current?.message).toContain('klein9b');

      source().emit('model_downloading', { type: 'model_downloading', mode: 'image', role: 'model', model: 'klein9b', ...progress, bytes_done: 8 });
      expect(jobStore.current?.download?.bytes_done).toBe(8);

      source().emit('job_cancelled', { type: 'job_cancelled', download: 'stopped' });
      expect(jobStore.current).toMatchObject({ status: 'cancelled', downloadStop: 'stopped' });
    });

    it('clears the download when the model loads', () => {
      jobStore.startJob({ job_id: 'dl-load', workflow: 'txt2img', prompt: 'P', model: 'klein9b', runs: 1, created_at: '' });
      source().emit('model_downloading', { type: 'model_downloading', mode: 'image', role: 'model', model: 'klein9b', ...progress });
      source().emit('model_loading', { type: 'model_loading', mode: 'image', model: 'klein9b' });
      expect(jobStore.current?.download).toBeNull();
    });

    it('restores the download and the load phase from a reconnect snapshot', async () => {
      await jobStore.reconnectActiveJob({ snapshot: {
        id: 'dl-restore', job_id: 'dl-restore', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
        prompt: 'P', model: 'klein9b', runs: 1, created_at: '', event_count: 3, paused: false,
        last_event: { type: 'model_downloading', event_id: 3, mode: 'image', role: 'model', model: 'klein9b', ...progress },
      } });
      expect(jobStore.current).toMatchObject({ phase: 'load', download: { role: 'model', bytes_done: 5, parts: 2 } });
    });

    it('restores an enhancer download in the enhance phase', async () => {
      await jobStore.reconnectActiveJob({ snapshot: {
        id: 'dl-enh', job_id: 'dl-enh', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
        prompt: 'P', model: 'klein9b', runs: 1, created_at: '', event_count: 3, paused: false,
        last_event: { type: 'model_downloading', event_id: 3, mode: 'image', role: 'enhancer', model: 'enhancer', ...progress },
      } });
      expect(jobStore.current).toMatchObject({ phase: 'enhance', download: { role: 'enhancer' } });
    });
  });

  it('tracks the live preview URL from step versions and clears it when the generation ends', () => {
    jobStore.startJob({ job_id: 'job-preview', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
    const source = lastEventSource();
    expect(jobStore.current?.previewUrl).toBeNull();
    source.emit('step_progress', { type: 'step_progress', current_step: 2, total_steps: 8, elapsed_secs: 1, preview_version: 3 });
    expect(jobStore.current?.previewUrl).toBe('/jobs/job-preview/preview?v=3');
    source.emit('step_progress', { type: 'step_progress', current_step: 3, total_steps: 8, elapsed_secs: 1 });
    expect(jobStore.current?.previewUrl).toBe('/jobs/job-preview/preview?v=3');
    // A skipped or stopped image keeps its last frame; a finished one drops it.
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-preview', status: 'skipped' });
    expect(jobStore.current?.previewUrl).toBe('/jobs/job-preview/preview?v=3');
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-preview', status: 'success' });
    expect(jobStore.current?.previewUrl).toBeNull();
    source.emit('step_progress', { type: 'step_progress', current_step: 2, total_steps: 8, elapsed_secs: 1, preview_version: 4 });
    source.emit('prompt_started', { type: 'prompt_started', prompt: 'Next' });
    expect(jobStore.current?.previewUrl).toBeNull();
    // A new stage (the upscale pass) keeps the last preview until it sends its own, and starts its own step count.
    source.emit('step_progress', { type: 'step_progress', current_step: 8, total_steps: 8, elapsed_secs: 1, preview_version: 5 });
    source.emit('workflow_stage_started', { type: 'workflow_stage_started', stage_name: 'upscale' });
    expect(jobStore.current).toMatchObject({ previewUrl: '/jobs/job-preview/preview?v=5', stageName: 'upscale', currentStep: 0, totalSteps: 0 });
    // A stage without steps (saving the file) keeps the finished count.
    source.emit('step_progress', { type: 'step_progress', current_step: 12, total_steps: 12, elapsed_secs: 1 });
    source.emit('workflow_stage_started', { type: 'workflow_stage_started', stage_name: 'save_image' });
    expect(jobStore.current).toMatchObject({ currentStep: 12, totalSteps: 12 });
  });

  it('ignores preview changes in history replayed up to the reconnect snapshot', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'replay-preview', job_id: 'replay-preview', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 12, paused: false, preview_version: 7,
      last_event: { type: 'step_progress', event_id: 12, current_step: 5, total_steps: 8 },
    } });
    const source = lastEventSource();
    const current = '/jobs/replay-preview/preview?v=7';
    expect(jobStore.current?.previewUrl).toBe(current);
    source.emit('step_progress', { type: 'step_progress', event_id: 3, current_step: 2, total_steps: 8, elapsed_secs: 1, preview_version: 1 });
    source.emit('prompt_started', { type: 'prompt_started', event_id: 9, prompt: 'P' });
    source.emit('generation_finished', { type: 'generation_finished', event_id: 10, job_id: 'replay-preview', status: 'success' });
    expect(jobStore.current?.previewUrl).toBe(current);
    source.emit('step_progress', { type: 'step_progress', event_id: 13, current_step: 6, total_steps: 8, elapsed_secs: 1, preview_version: 8 });
    expect(jobStore.current?.previewUrl).toBe('/jobs/replay-preview/preview?v=8');
  });

  it('restores the current live preview from the snapshot even when the last event is not a milestone', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-preview', job_id: 'restore-preview', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 10, paused: false, preview_version: 2,
      last_event: { type: 'step_progress', current_step: 5, total_steps: 8 },
    } });
    expect(jobStore.current?.previewUrl).toBe('/jobs/restore-preview/preview?v=2');
  });

  it('keeps the size label from the snapshot, so the live preview keeps the output shape', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-meta', job_id: 'restore-meta', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'P', model: 'zit', runs: 1, created_at: '', event_count: 10, paused: false, meta: '2:3 · m · 8 steps',
      last_event: { type: 'step_progress', current_step: 5, total_steps: 8 },
    } });
    expect(jobStore.current?.meta).toBe('2:3 · m · 8 steps');
  });

  it('keeps a video upscale a video after a reload, with its batches and time left', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-video-upscale', job_id: 'restore-video-upscale', workflow: 'upscale', media_type: 'video', job_type: 'Upscale', status: 'running',
      prompt: '', model: 'SeedVR2 7B fp8', runs: 1, created_at: '', event_count: 10, paused: false,
      last_event: { type: 'step_progress', current_step: 3, total_steps: 28, eta_secs: 240 },
    } });
    expect(jobStore.current).toMatchObject({ media_type: 'video', currentStep: 3, totalSteps: 28, remaining: 240 });
  });

  it('restores the current prompt and counter from a step snapshot', async () => {
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'restore-prompts', job_id: 'restore-prompts', workflow: 'txt2img', job_type: 'txt2img', status: 'running',
      prompt: 'Original', model: 'zit', runs: 2, created_at: '', event_count: 10, paused: false,
      last_event: { type: 'step_progress', prompt: 'Current', total_runs: 2, total_iterations: 6, ran_iterations: 5, run_index: 1, current_step: 2, total_steps: 20 },
    } });
    expect(jobStore.current).toMatchObject({ prompt: 'Current', promptNumber: 2, promptCount: 3, batchIndex: 1, currentStep: 2 });
  });

  it('clears stored continuity when reconnect finds a terminal snapshot', async () => {
    sessionStorage.setItem('ziv-active-job-id-v1', 'job-terminal');
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        id: 'job-terminal',
        job_id: 'job-terminal',
        workflow: 'txt2img',
        job_type: 'Text to Image',
        status: 'completed',
        created_at: '2026-04-22T00:00:00Z',
        completed_at: '2026-04-22T00:00:05Z',
        event_count: 4,
        last_event: { type: 'job_completed' },
        supported_controls: [],
        paused: false,
        result_path: '/tmp/output.png',
        prompt: 'Finished prompt',
        model: 'zit',
        runs: 1,
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await expect(jobStore.reconnectActiveJob()).resolves.toBe(false);

    expect(readActiveJobId()).toBeNull();
    expect(jobStore.current).toBeNull();
  });

  it('keeps the stored job id when the reload snapshot lookup fails transiently', async () => {
    sessionStorage.setItem('ziv-active-job-id-v1', 'job-503');
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 503, statusText: 'Unavailable', text: async () => 'busy' }));

    await expect(jobStore.reconnectActiveJob()).resolves.toBe(false);

    expect(readActiveJobId()).toBe('job-503');
  });

  it('forgets the stored job id when the server no longer knows the job on reload', async () => {
    sessionStorage.setItem('ziv-active-job-id-v1', 'job-404');
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 404, statusText: 'Not Found', text: async () => 'Unknown job' }));

    await expect(jobStore.reconnectActiveJob()).resolves.toBe(false);

    expect(readActiveJobId()).toBeNull();
  });

  it('reconnects a stored active job from snapshot lookup and preserves continuity state', async () => {
    sessionStorage.setItem('ziv-active-job-id-v1', 'job-reconnect');
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        id: 'job-reconnect',
        job_id: 'job-reconnect',
        workflow: 'txt2img',
        job_type: 'Text to Image',
        status: 'running',
        created_at: '2026-04-22T00:00:00Z',
        completed_at: null,
        event_count: 2,
        last_event: null,
        supported_controls: ['next', 'pause', 'resume', 'repeat', 'quit'],
        paused: false,
        result_path: null,
        prompt: 'Recovered prompt',
        model: 'zit',
        runs: 2,
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await expect(jobStore.reconnectActiveJob()).resolves.toBe(true);

    expect(fetchMock).toHaveBeenCalledWith('/jobs/job-reconnect', { method: 'GET', headers: {}, body: undefined });
    expect(jobStore.current?.job_id).toBe('job-reconnect');
    expect(jobStore.current?.prompt).toBe('Recovered prompt');
    expect(readActiveJobId()).toBe('job-reconnect');

    const mockEventSource = lastEventSource();
    expect(mockEventSource.url).toBe('/jobs/job-reconnect/events');
  });

  it('restores an active job directly from a backend bootstrap snapshot', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    const outputAsset = {
      id: 'outputs/result.png',
      url: '/media/outputs/result.png',
      thumbnail_url: '/media/outputs/result.png',
      filename: 'result.png',
      created_at: '2026-04-22T00:00:04Z',
      project: null,
      workflow: 'txt2vid' as const,
      prompt: 'Recovered video prompt',
      model: 'ltx-8',
      media_type: 'image' as const,
      reuse_workspace_url: '#/workspace?workflow=txt2vid',
    };

    await expect(jobStore.reconnectActiveJob({
      snapshot: {
        id: 'job-bootstrap',
        job_id: 'job-bootstrap',
        workflow: 'txt2vid',
        job_type: 'Text to Video',
        status: 'running',
        created_at: '2026-04-22T00:00:00Z',
        completed_at: null,
        event_count: 3,
        last_event: {
          type: 'step_progress',
          current_step: 2,
          total_steps: 8,
          elapsed_secs: 5,
          eta_secs: 12,
        },
        supported_controls: [],
        paused: false,
        result_path: null,
        outputs: [outputAsset],
        prompt: 'Recovered video prompt',
        model: 'ltx-8',
        runs: 1,
      },
    })).resolves.toBe(true);

    expect(fetchMock).not.toHaveBeenCalled();
    expect(jobStore.current?.job_id).toBe('job-bootstrap');
    expect(jobStore.current?.currentStep).toBe(2);
    expect(jobStore.current?.totalSteps).toBe(8);
    expect(jobStore.current?.remaining).toBe(12);
    expect(jobStore.current?.outputs).toEqual([outputAsset]);
    expect(readActiveJobId()).toBe('job-bootstrap');
  });

  it('reconnects batch progress from the backend iteration-shaped batch_completed snapshot', async () => {
    await expect(jobStore.reconnectActiveJob({
      snapshot: {
        id: 'job-batch-reconnect',
        job_id: 'job-batch-reconnect',
        workflow: 'txt2img',
        job_type: 'Text to Image',
        status: 'running',
        created_at: '2026-04-22T00:00:00Z',
        completed_at: null,
        event_count: 6,
        last_event: {
          type: 'batch_completed',
          mode: 'image',
          completed_iterations: 12,
          total_iterations: 20,
        },
        supported_controls: [],
        paused: false,
        result_path: null,
        outputs: [],
        prompt: 'Recovered batch prompt',
        model: 'zit',
        runs: 2,
      },
    })).resolves.toBe(true);

    expect(jobStore.current?.batchLabel).toBe('12 / 20 iterations');
    expect(jobStore.current?.message).toBe('Batch completed: 12 of 20 iterations.');
  });

  it('keeps one transport while lifecycle ownership moves from a detached consumer to a new consumer', () => {
    const ownerA = vi.fn();
    const ownerB = vi.fn();
    const detachA = jobStore.subscribeLifecycle({ onComplete: ownerA });

    jobStore.startJob({
      job_id: 'job-lifecycle',
      workflow: 'txt2img',
      prompt: 'Test prompt',
      model: 'zit',
      runs: 1,
      created_at: '2026-04-22T00:00:00Z',
    });

    const MockEventSource = globalThis.EventSource as unknown as {
      instances: Array<{ emit: (type: string, data: unknown) => void; closeCalls: number }>;
      lastInstance: { emit: (type: string, data: unknown) => void; closeCalls: number };
    };
    const constructionCount = MockEventSource.instances.length;
    const source = MockEventSource.lastInstance;

    detachA();
    detachA();
    const detachB = jobStore.subscribeLifecycle({ onComplete: ownerB });
    expect(jobStore.isRunning).toBe(true);

    source.emit('job_completed', { type: 'job_completed', job_id: 'job-lifecycle', total_runs: 1, outputs: [] });

    expect(ownerA).not.toHaveBeenCalled();
    expect(ownerB).toHaveBeenCalledOnce();
    expect(jobStore.current?.status).toBe('completed');
    expect(source.closeCalls).toBe(1);
    expect(MockEventSource.instances).toHaveLength(constructionCount);
    detachB();
  });

  it('isolates lifecycle sync throws and async rejections while terminalizing and closing', async () => {
    const reportError = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    const healthy = vi.fn();
    const detachThrowing = jobStore.subscribeLifecycle({
      onComplete: () => { throw new Error('sync consumer failure'); },
    });
    const detachRejecting = jobStore.subscribeLifecycle({
      onComplete: async () => { throw new Error('async consumer failure'); },
    });
    const detachHealthy = jobStore.subscribeLifecycle({ onComplete: healthy });

    jobStore.startJob({
      job_id: 'job-isolation',
      workflow: 'txt2img',
      prompt: 'Test prompt',
      model: 'zit',
      runs: 1,
      created_at: '2026-04-22T00:00:00Z',
    });
    const source = lastEventSource();

    source.emit('job_completed', { type: 'job_completed', job_id: 'job-isolation', total_runs: 1, outputs: [] });
    await Promise.resolve();
    await Promise.resolve();

    expect(healthy).toHaveBeenCalledOnce();
    expect(jobStore.current?.status).toBe('completed');
    expect(source.closeCalls).toBe(1);
    expect(reportError).toHaveBeenCalledTimes(2);

    detachThrowing();
    detachRejecting();
    detachHealthy();
    reportError.mockRestore();
  });

  it('retains its subscription after a transient EventSource error and clears it only after a real close', async () => {
    jobStore.startJob({
      job_id: 'job-retry',
      workflow: 'txt2img',
      prompt: 'Test prompt',
      model: 'zit',
      runs: 1,
      created_at: '2026-04-22T00:00:00Z',
    });
    const MockEventSource = globalThis.EventSource as unknown as {
      instances: Array<{ emitError: () => void; closeCalls: number }>;
      lastInstance: { emitError: () => void; closeCalls: number };
    };
    const source = MockEventSource.lastInstance;
    const constructionCount = MockEventSource.instances.length;

    source.emitError();
    await expect(jobStore.reconnectActiveJob()).resolves.toBe(true);

    expect(MockEventSource.instances).toHaveLength(constructionCount);
    expect(source.closeCalls).toBe(0);
    jobStore.clearJob();
    expect(source.closeCalls).toBe(1);
  });

  it('shows successful generation assets immediately, ignores informational/failed events, then accepts terminal order', () => {
    jobStore.startJob({
      job_id: 'job-progressive', workflow: 'txt2img', prompt: 'Test prompt', model: 'zit', runs: 3,
      created_at: '2026-04-22T00:00:00Z',
    });
    const source = lastEventSource();
    const first = makeOutput('first');
    const second = makeOutput('second');
    const terminalOnly = makeOutput('terminal');

    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'success', run_index: 0, asset: first });
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'success', run_index: 1, asset: second });
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'success', run_index: 1, asset: first });
    expect(jobStore.current?.outputs.map((asset) => asset.id)).toEqual([first.id, second.id]);

    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'success', filename: 'no-asset.png' });
    expect(jobStore.current?.outputs.map((asset) => asset.id)).toEqual([first.id, second.id]);
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'failed', filename: 'failed.png' });
    expect(jobStore.current?.message).toBe('Generation failed for failed.png.');
    source.emit('generation_finished', { type: 'generation_finished', job_id: 'job-progressive', status: 'skipped', filename: 'skipped.png' });
    expect(jobStore.current?.message).toBe('Skipped skipped.png.');
    source.emit('batch_completed', { type: 'batch_completed', job_id: 'job-progressive', completed_iterations: 2, total_iterations: 3 });
    expect(jobStore.current?.outputs.map((asset) => asset.id)).toEqual([first.id, second.id]);
    expect(jobStore.current?.message).toBe('Batch completed: 2 of 3 iterations.');

    source.emit('job_completed', {
      type: 'job_completed', job_id: 'job-progressive', total_runs: 3,
      outputs: [second, terminalOnly, second, first],
    });
    expect(jobStore.current?.status).toBe('completed');
    expect(jobStore.current?.outputs.map((asset) => asset.id)).toEqual([second.id, terminalOnly.id, first.id]);
  });

  it('preserves progressive assets for malformed or missing terminal output lists and for failed/cancelled jobs', () => {
    const terminalCases: Array<{ terminal: 'job_completed' | 'job_failed' | 'job_cancelled'; outputs?: unknown }> = [
      { terminal: 'job_completed' },
      { terminal: 'job_completed', outputs: [{ id: 'not-a-gallery-asset' }] },
      { terminal: 'job_failed' },
      { terminal: 'job_cancelled' },
    ];

    for (const [index, testCase] of terminalCases.entries()) {
      jobStore.clearJob();
      const jobId = `job-preserve-${index}`;
      jobStore.startJob({ job_id: jobId, workflow: 'txt2img', prompt: 'Test prompt', model: 'zit', runs: 1, created_at: '2026-04-22T00:00:00Z' });
      const source = lastEventSource();
      const output = makeOutput(`preserved-${index}`);
      source.emit('generation_finished', { type: 'generation_finished', job_id: jobId, status: 'success', asset: output });
      source.emit(testCase.terminal, { type: testCase.terminal, job_id: jobId, total_runs: 1, ...(testCase.outputs === undefined ? {} : { outputs: testCase.outputs }) });

      expect(jobStore.current?.outputs).toEqual([output]);
      expect(jobStore.current?.status).toBe(testCase.terminal.replace('job_', ''));
    }
  });

  function startAndLoseStream(jobId: string): void {
    jobStore.startJob({ job_id: jobId, workflow: 'txt2img', prompt: 'p', model: 'zit', runs: 1, created_at: '' });
    lastEventSource().emitFatalError();
  }

  function snapshot(jobId: string, status: string, extra: Record<string, unknown> = {}) {
    return {
      ok: true,
      json: async () => ({ id: jobId, job_id: jobId, workflow: 'txt2img', job_type: 'txt2img', status, prompt: 'p', model: 'zit', runs: 1, created_at: '', event_count: 1, paused: false, supported_controls: [], ...extra }),
    };
  }

  describe('when the event stream closes permanently', () => {
    it('ends the job neutrally (not as failed) when the server no longer knows it', async () => {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 404, statusText: 'Not Found', text: async () => 'Unknown job' }));
      const onFailed = vi.fn();
      const onLost = vi.fn();
      const detach = jobStore.subscribeLifecycle({ onFailed, onLost });

      startAndLoseStream('lost-job');

      await vi.waitFor(() => expect(onLost).toHaveBeenCalledOnce());
      expect(jobStore.current?.status).toBe('unknown');
      expect(jobStore.current?.message).toContain('Check the gallery');
      expect(jobStore.isRunning).toBe(false);
      expect(onFailed).not.toHaveBeenCalled();
      expect(readActiveJobId()).toBeNull();
      detach();
    });

    it('keeps a running job and retries when the snapshot lookup fails transiently', async () => {
      vi.useFakeTimers();
      try {
        const fetchMock = vi.fn()
          .mockResolvedValueOnce({ ok: false, status: 503, statusText: 'Unavailable', text: async () => 'busy' })
          .mockRejectedValueOnce(new TypeError('Failed to fetch'))
          .mockResolvedValue(snapshot('flaky-job', 'completed'));
        vi.stubGlobal('fetch', fetchMock);
        const onFailed = vi.fn();
        const detach = jobStore.subscribeLifecycle({ onFailed });

        startAndLoseStream('flaky-job');
        await vi.advanceTimersByTimeAsync(0);

        expect(fetchMock).toHaveBeenCalledTimes(1);
        expect(jobStore.current?.status).toBe('running');
        expect(readActiveJobId()).toBe('flaky-job');

        await vi.advanceTimersByTimeAsync(1000);
        expect(fetchMock).toHaveBeenCalledTimes(2);
        expect(jobStore.current?.status).toBe('running');

        await vi.advanceTimersByTimeAsync(2000);
        // Three snapshot lookups; the finished job then re-reads the job list to follow the next one.
        expect(fetchMock.mock.calls.filter(([url]) => url !== '/api/jobs')).toHaveLength(3);
        expect(jobStore.current?.status).toBe('completed');
        expect(onFailed).not.toHaveBeenCalled();
        detach();
      } finally {
        vi.useRealTimers();
      }
    });

    it('backs off instead of reconnecting in a tight loop when the stream keeps failing', async () => {
      vi.useFakeTimers();
      try {
        const fetchMock = vi.fn().mockResolvedValue(snapshot('loop-job', 'running'));
        vi.stubGlobal('fetch', fetchMock);
        const source = () => lastEventSource();

        startAndLoseStream('loop-job');
        await vi.advanceTimersByTimeAsync(0);
        expect(fetchMock).toHaveBeenCalledTimes(1);

        source().emitFatalError();
        await vi.advanceTimersByTimeAsync(999);
        expect(fetchMock).toHaveBeenCalledTimes(1);
        await vi.advanceTimersByTimeAsync(1);
        expect(fetchMock).toHaveBeenCalledTimes(2);

        source().emitFatalError();
        await vi.advanceTimersByTimeAsync(1999);
        expect(fetchMock).toHaveBeenCalledTimes(2);
        await vi.advanceTimersByTimeAsync(1);
        expect(fetchMock).toHaveBeenCalledTimes(3);
        expect(jobStore.isRunning).toBe(true);
      } finally {
        vi.useRealTimers();
      }
    });

    it('adopts a terminal snapshot status', async () => {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(snapshot('done-job', 'completed')));
      const onComplete = vi.fn();
      const detach = jobStore.subscribeLifecycle({ onComplete });

      startAndLoseStream('done-job');

      await vi.waitFor(() => expect(jobStore.current?.status).toBe('completed'));
      expect(onComplete).toHaveBeenCalledOnce();
      detach();
    });

    it('reattaches to a job that is still running', async () => {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(snapshot('alive-job', 'running')));
      const before = (globalThis.EventSource as unknown as { instances: unknown[] }).instances.length;

      startAndLoseStream('alive-job');

      await vi.waitFor(() => expect((globalThis.EventSource as unknown as { instances: unknown[] }).instances.length).toBe(before + 2));
      expect(jobStore.current?.status).toBe('running');
      expect(jobStore.isRunning).toBe(true);
    });
  });

  describe('when the tab becomes visible again', () => {
    type Source = { emit: (type: string, data: unknown) => void; emitError: () => void; emitFatalError: () => void; closeCalls: number; url: string };
    type MockEventSourceClass = { instances: Source[] };
    const sources = (): MockEventSourceClass => globalThis.EventSource as unknown as MockEventSourceClass;
    const stepEvent = (eventId: number) => ({ type: 'step_progress', event_id: eventId, current_step: eventId, total_steps: 20, elapsed_secs: 1, workflow_stage_name: 'denoise', workflow_stage_index: 0 });
    let stopWatching: () => void;

    function setHidden(hidden: boolean): void {
      Object.defineProperty(document, 'hidden', { configurable: true, value: hidden });
    }

    /** Hide the tab, then show it again. */
    function leaveAndReturn(): void {
      setHidden(true);
      document.dispatchEvent(new Event('visibilitychange'));
      setHidden(false);
      document.dispatchEvent(new Event('visibilitychange'));
    }

    function start(jobId: string): void {
      jobStore.startJob({ job_id: jobId, workflow: 'txt2img', prompt: 'p', model: 'zit', runs: 1, created_at: '', supported_controls: ['pause', 'resume'] });
    }

    beforeEach(() => {
      vi.useFakeTimers();
      stopWatching = jobStore.watchVisibility(document);
    });

    afterEach(() => {
      stopWatching();
      setHidden(false);
      vi.useRealTimers();
    });

    it('reattaches once after the last received event, keeping the job state and fetching no snapshot', async () => {
      const fetchMock = vi.fn();
      vi.stubGlobal('fetch', fetchMock);
      start('resume-job');
      const old = lastEventSource();
      const asset = makeOutput('shown');
      old.emit('step_progress', stepEvent(3));
      old.emit('generation_finished', { type: 'generation_finished', event_id: 9, status: 'success', run_index: 0, asset });
      old.emit('step_progress', stepEvent(5));
      const before = jobStore.current;
      const count = sources().instances.length;

      leaveAndReturn();

      expect(sources().instances).toHaveLength(count + 1);
      expect(lastEventSource().url).toMatch(/^\/jobs\/resume-job\/events\?after=9$/);
      expect(old.closeCalls).toBe(1);
      expect(lastEventSource().closeCalls).toBe(0);
      expect(fetchMock).not.toHaveBeenCalled();
      expect(jobStore.current).toEqual(before);
      expect(jobStore.current?.outputs.map((output) => output.id)).toEqual([asset.id]);

      await vi.advanceTimersByTimeAsync(0);
      expect(jobStore.current).toEqual(before);
      expect(fetchMock).not.toHaveBeenCalled();
    });

    it('replays from the start after a snapshot reattach, which rebuilds state from the full history', async () => {
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(snapshot('snap-job', 'running')));
      start('snap-job');
      lastEventSource().emit('step_progress', stepEvent(6));
      lastEventSource().emitFatalError();
      await vi.advanceTimersByTimeAsync(0);

      leaveAndReturn();

      expect(lastEventSource().url).toBe('/jobs/snap-job/events');
    });

    it('does nothing without a followed job, while the tab is hidden, or once the job has ended', () => {
      jobStore.clearJob();
      const count = sources().instances.length;
      leaveAndReturn();
      expect(sources().instances).toHaveLength(count);

      start('hidden-job');
      const live = lastEventSource();
      const liveCount = sources().instances.length;
      setHidden(true);
      document.dispatchEvent(new Event('visibilitychange'));
      expect(sources().instances).toHaveLength(liveCount);
      expect(live.closeCalls).toBe(0);
      setHidden(false);

      live.emit('job_completed', { type: 'job_completed', event_id: 4, total_runs: 1, outputs: [] });
      leaveAndReturn();
      expect(sources().instances).toHaveLength(liveCount);
    });

    it('reattaches at once instead of waiting out a scheduled recovery', async () => {
      const fetchMock = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));
      vi.stubGlobal('fetch', fetchMock);
      startAndLoseStream('backoff-job');
      await vi.advanceTimersByTimeAsync(0);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(jobStore.current?.connection).toBe('reconnecting');
      const count = sources().instances.length;

      leaveAndReturn();
      expect(sources().instances).toHaveLength(count + 1);
      await vi.advanceTimersByTimeAsync(0);
      expect(jobStore.current).toMatchObject({ status: 'running', connection: 'live' });

      await vi.advanceTimersByTimeAsync(60_000);
      expect(sources().instances).toHaveLength(count + 1);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('marks a reconnecting paused review job live again once the stream opens, keeping its controls', async () => {
      start('review-job');
      lastEventSource().emit('job_paused', { type: 'job_paused', event_id: 2, review: { iteration: 1 } });
      lastEventSource().emitError();
      expect(jobStore.current).toMatchObject({ paused: true, review: { iteration: 1 }, connection: 'reconnecting' });

      leaveAndReturn();
      await vi.advanceTimersByTimeAsync(0);

      expect(jobStore.current).toMatchObject({ status: 'paused', paused: true, review: { iteration: 1 }, connection: 'live' });
    });

    it('keeps the reattached stream when a recovery snapshot that was in flight reports the job finished', async () => {
      let resolveSnapshot: (value: unknown) => void = () => {};
      const fetchMock = vi.fn().mockReturnValue(new Promise((resolve) => { resolveSnapshot = resolve; }));
      vi.stubGlobal('fetch', fetchMock);
      const onComplete = vi.fn();
      const detach = jobStore.subscribeLifecycle({ onComplete });
      startAndLoseStream('race-job');
      await vi.advanceTimersByTimeAsync(0);
      expect(fetchMock).toHaveBeenCalledTimes(1);

      leaveAndReturn();
      const attached = lastEventSource();
      const count = sources().instances.length;
      resolveSnapshot(snapshot('race-job', 'completed'));
      await vi.advanceTimersByTimeAsync(0);

      expect(jobStore.current?.status).toBe('running');
      expect(onComplete).not.toHaveBeenCalled();
      expect(attached.closeCalls).toBe(0);
      expect(sources().instances).toHaveLength(count);
      detach();
    });
  });
});

function makeOutput(id: string) {
  return {
    id: `outputs/${id}.png`, url: `/media/${id}.png`, thumbnail_url: `/media/${id}.png`, filename: `${id}.png`,
    created_at: '2026-04-22T00:00:00Z', workflow: 'txt2img' as const, prompt: 'Test prompt', model: 'zit',
    media_type: 'image' as const, reuse_workspace_url: '#/workspace?workflow=txt2img',
  };
}

describe('jobStore queue', () => {
  type Source = { emit: (type: string, data: unknown) => void };
  const lastSource = (): Source => lastEventSource();

  function snap(jobId: string, status: string, extra: Record<string, unknown> = {}) {
    return { id: jobId, job_id: jobId, workflow: 'txt2img', job_type: 'Text to Image', status, prompt: jobId, model: 'zit', runs: 1, created_at: '', event_count: 1, paused: false, supported_controls: [], ...extra };
  }

  /** Answer `/api/jobs` with the given list and record every request. */
  function serveJobs(list: () => { active_job: unknown; queued_jobs: unknown[] }) {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === '/api/jobs') return { ok: true, json: async () => list() };
      return { ok: true, json: async () => ({ url, method: init?.method }) };
    });
    vi.stubGlobal('fetch', fetchMock);
    return fetchMock;
  }

  beforeEach(() => {
    sessionStorage.clear();
    jobStore.clearJob();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('adds a submitted job to the queue when the server says it waits, keeping the running job', async () => {
    let queued: unknown[] = [];
    serveJobs(() => ({ active_job: snap('first', 'running'), queued_jobs: queued }));
    jobStore.jobSubmitted({ job_id: 'first', workflow: 'txt2img', prompt: 'first', model: 'zit', runs: 1, created_at: '', queue_position: null });
    expect(jobStore.current?.job_id).toBe('first');

    queued = [snap('second', 'queued', { queue_position: 1 })];
    jobStore.jobSubmitted({ job_id: 'second', workflow: 'txt2img', prompt: 'second', model: 'zit', runs: 1, created_at: '', queue_position: 1 });
    await vi.waitFor(() => expect(jobStore.queuedJobs.map((job) => job.job_id)).toEqual(['second']));

    expect(jobStore.current?.job_id).toBe('first');
    expect(jobStore.jobsActive).toBe(true);
  });

  it('picks up an active job another tab started when its own submit is queued', async () => {
    serveJobs(() => ({ active_job: snap('other-tab', 'running'), queued_jobs: [snap('mine', 'queued', { queue_position: 1 })] }));

    jobStore.jobSubmitted({ job_id: 'mine', workflow: 'txt2img', prompt: 'mine', model: 'zit', runs: 1, created_at: '', queue_position: 1 });

    await vi.waitFor(() => expect(jobStore.current?.job_id).toBe('other-tab'));
    expect(jobStore.queuedJobs.map((job) => job.job_id)).toEqual(['mine']);
  });

  it('lists the inputs of each queued job, and of the active job when it is followed', async () => {
    const door = { role: 'source', name: 'door.png', kind: 'image' };
    serveJobs(() => ({
      active_job: snap('first', 'running', { inputs: [{ ...door }] }),
      queued_jobs: [snap('second', 'queued', { queue_position: 1, inputs: [door] }), snap('third', 'queued', { queue_position: 2 })],
    }));

    await jobStore.refreshJobs();

    // A job from a server that lists no inputs has none.
    expect(jobStore.queuedJobs.map((job) => job.inputs ?? [])).toEqual([[door], []]);
    expect(jobStore.current?.inputs).toEqual([{ ...door }]);
  });

  it('shows the inputs a submit response carries before the job list answers', () => {
    serveJobs(() => ({ active_job: null, queued_jobs: [] }));
    const start = { role: 'start', name: 'first.png', kind: 'image' };

    jobStore.startJob({ job_id: 'head', workflow: 'img2vid', prompt: 'p', model: 'ltx', runs: 1, created_at: '', inputs: [start as never] });

    expect(jobStore.current?.inputs).toEqual([start]);
  });

  it('keeps the inputs of the followed job through its events', () => {
    serveJobs(() => ({ active_job: null, queued_jobs: [] }));
    const source = { role: 'source', name: 'clip.mp4', kind: 'video' };
    jobStore.startJob({ job_id: 'head', workflow: 'extend', prompt: 'p', model: 'ltx', runs: 1, created_at: '', inputs: [source as never] });

    lastSource().emit('job_started', { type: 'job_started', job_id: 'head' });

    expect(jobStore.current?.inputs).toEqual([source]);
  });

  it('seeds the queue from the workspace payload with its inputs', () => {
    jobStore.seedQueue([snap('second', 'queued', { queue_position: 1, inputs: [{ role: 'reference', name: 'fox.png', kind: 'image' }] }) as never]);

    expect(jobStore.queuedJobs[0].inputs).toEqual([{ role: 'reference', name: 'fox.png', kind: 'image' }]);
  });

  it('follows the next job when the followed one ends, without the workspace mounted', async () => {
    let jobs: { active_job: unknown; queued_jobs: unknown[] } = { active_job: snap('first', 'running'), queued_jobs: [snap('second', 'queued', { queue_position: 1 })] };
    serveJobs(() => jobs);
    const onComplete = vi.fn();
    const detach = jobStore.subscribeLifecycle({ onComplete });
    jobStore.startJob({ job_id: 'first', workflow: 'txt2img', prompt: 'first', model: 'zit', runs: 1, created_at: '' });

    jobs = { active_job: snap('second', 'running'), queued_jobs: [] };
    lastSource().emit('job_completed', { type: 'job_completed', job_id: 'first', outputs: [] });

    expect(onComplete).toHaveBeenCalledOnce();
    await vi.waitFor(() => expect(jobStore.current?.job_id).toBe('second'));
    expect(jobStore.current?.status).toBe('running');
    expect(jobStore.queuedJobs).toEqual([]);
    detach();
  });

  it('marks the followed job running on job_started', () => {
    serveJobs(() => ({ active_job: null, queued_jobs: [] }));
    jobStore.startJob({ job_id: 'head', workflow: 'txt2img', prompt: 'p', model: 'zit', runs: 1, created_at: '' });
    lastSource().emit('job_started', { type: 'job_started', job_id: 'head' });
    expect(jobStore.current?.status).toBe('running');
  });

  it('treats a followed job removed from the queue as removed, not stopped', async () => {
    serveJobs(() => ({ active_job: null, queued_jobs: [] }));
    const onCancelled = vi.fn();
    const detach = jobStore.subscribeLifecycle({ onCancelled });
    jobStore.startJob({ job_id: 'head', workflow: 'txt2img', prompt: 'p', model: 'zit', runs: 1, created_at: '' });

    lastSource().emit('job_cancelled', { type: 'job_cancelled', job_id: 'head', reason: 'removed' });

    expect(onCancelled).not.toHaveBeenCalled();
    expect(jobStore.current?.status).toBe('cancelled');
    expect(jobStore.current?.message).toBe('Removed from the queue.');
    expect(readActiveJobId()).toBeNull();
    detach();
  });

  it('removes one queued job and clears the queue through the API', async () => {
    const fetchMock = serveJobs(() => ({ active_job: snap('first', 'running'), queued_jobs: [] }));
    jobStore.seedQueue([snap('a', 'queued', { queue_position: 1 }), snap('b', 'queued', { queue_position: 2 })] as never);

    await jobStore.removeQueued('a');
    expect(fetchMock).toHaveBeenCalledWith('/api/jobs/a/cancel', expect.objectContaining({ method: 'POST' }));

    jobStore.seedQueue([snap('b', 'queued', { queue_position: 1 })] as never);
    await jobStore.clearQueue();
    expect(fetchMock).toHaveBeenCalledWith('/api/jobs/queue', expect.objectContaining({ method: 'DELETE' }));
    expect(jobStore.queuedJobs).toEqual([]);
  });

  it('re-reads the job list on focus and on a timer while visible: often with jobs active, rarely when idle', async () => {
    vi.useFakeTimers();
    let jobs: { active_job: unknown; queued_jobs: unknown[] } = { active_job: null, queued_jobs: [] };
    const fetchMock = serveJobs(() => jobs);
    const listCalls = () => fetchMock.mock.calls.filter(([url]) => url === '/api/jobs').length;
    const stop = jobStore.startSync();
    await vi.advanceTimersByTimeAsync(0);
    expect(listCalls()).toBe(1);

    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(0);
    expect(listCalls()).toBe(2);

    // Idle: every 15 s.
    await vi.advanceTimersByTimeAsync(8000);
    expect(listCalls()).toBe(2);
    await vi.advanceTimersByTimeAsync(8000);
    expect(listCalls()).toBe(3);

    // Active: every 4 s.
    jobStore.seedQueue([snap('q', 'queued', { queue_position: 1 })] as never);
    jobs = { active_job: snap('run', 'running'), queued_jobs: [snap('q', 'queued')] };
    await vi.advanceTimersByTimeAsync(16000);
    expect(listCalls()).toBeGreaterThanOrEqual(6);

    // Hidden: no polling.
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    const hiddenStart = listCalls();
    await vi.advanceTimersByTimeAsync(20000);
    expect(listCalls()).toBe(hiddenStart);
    Object.defineProperty(document, 'hidden', { configurable: true, value: false });

    stop();
    await vi.advanceTimersByTimeAsync(20000);
    window.dispatchEvent(new Event('focus'));
    expect(listCalls()).toBe(hiddenStart);
  });
});

describe('jobStore job card bookkeeping', () => {
  type Source = { emit: (type: string, data: unknown) => void; emitError: () => void; readyState: number };
  const source = (): Source => lastEventSource();

  beforeEach(() => {
    sessionStorage.clear();
    jobStore.clearJob();
    jobStore.startJob({ job_id: 'job-card', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 3, created_at: '100' });
  });

  it('keeps the server reason a job failed for', () => {
    source().emit('job_failed', { type: 'job_failed', job_id: 'job-card', message: 'CUDA out of memory.' });
    expect(jobStore.current).toMatchObject({ status: 'failed', message: 'CUDA out of memory.' });
  });

  it('falls back to a generic line when the failure has no reason', () => {
    source().emit('job_failed', { type: 'job_failed', job_id: 'job-card' });
    expect(jobStore.current?.message).toBe('Job failed.');
  });

  it('follows the phases in server order and times the finished ones', () => {
    source().emit('job_started', { type: 'job_started', timestamp: 104 });
    expect(jobStore.current?.phase).toBe('load');
    source().emit('preflight_started', { type: 'preflight_started', timestamp: 105, total_rewrites: 3 });
    expect(jobStore.current).toMatchObject({ phase: 'enhance', enhanceTotal: 3 });
    source().emit('model_loading', { type: 'model_loading', timestamp: 120, phase: 'saving_quant', quantize: 8 });
    expect(jobStore.current).toMatchObject({ phase: 'load', loadQuant: 8 });
    source().emit('batch_started', { type: 'batch_started', timestamp: 150 });
    expect(jobStore.current?.phase).toBe('generate');
    expect(jobStore.current?.phaseMarks).toMatchObject({ queue: { start: 100, end: 104 }, enhance: { start: 105, end: 120 }, load: { start: 120, end: 150 } });
  });

  it('keeps a control the server queued until it takes effect', () => {
    source().emit('control_queued', { type: 'control_queued', action: 'pause' });
    expect(jobStore.current?.controlQueued).toBe('pause');
    source().emit('step_progress', { type: 'step_progress', current_step: 3, total_steps: 8, elapsed_secs: 1 });
    expect(jobStore.current?.controlQueued).toBe('pause');
    source().emit('job_paused', { type: 'job_paused' });
    expect(jobStore.current?.controlQueued).toBeNull();
  });

  it('keeps a queued pause, next or repeat through a review and its decision', () => {
    for (const action of ['pause', 'next', 'repeat']) {
      source().emit('control_queued', { type: 'control_queued', action });
      source().emit('job_paused', { type: 'job_paused', review: { iteration: 1 } });
      expect(jobStore.current).toMatchObject({ review: { iteration: 1 }, controlQueued: action });
      source().emit('control_queued', { type: 'control_queued', action: 'approve' });
      expect(jobStore.current?.controlQueued).toBe(action);
      source().emit('job_resumed', { type: 'job_resumed' });
      expect(jobStore.current).toMatchObject({ review: null, controlQueued: action });
      source().emit('job_paused', { type: 'job_paused' });
      source().emit('prompt_started', { type: 'prompt_started', prompt: 'Next' });
      expect(jobStore.current?.controlQueued).toBeNull();
    }
  });

  it('learns the stages of each image and the steps of those that ran', () => {
    source().emit('workflow_started', { type: 'workflow_started', stage_names: ['text_to_image', 'upscale'] });
    source().emit('step_progress', { type: 'step_progress', current_step: 28, total_steps: 28, elapsed_secs: 1, workflow_stage_name: 'text_to_image' });
    expect(jobStore.current).toMatchObject({ stageNames: ['text_to_image', 'upscale'], stageSteps: { text_to_image: 28 } });
    source().emit('generation_finished', { type: 'generation_finished', status: 'success' });
    expect(jobStore.current?.itemFinished).toBe(true);
    source().emit('prompt_started', { type: 'prompt_started', prompt: 'Next' });
    expect(jobStore.current).toMatchObject({ itemFinished: false, stageSteps: {} });
  });

  it('marks the job as reconnecting while the stream is down, and live again on the next event', () => {
    source().readyState = 0;
    source().emitError();
    expect(jobStore.current?.connection).toBe('reconnecting');
    source().emit('step_progress', { type: 'step_progress', current_step: 1, total_steps: 8, elapsed_secs: 1 });
    expect(jobStore.current?.connection).toBe('live');
  });
});

describe('jobStore review before upscaling', () => {
  type Source = { emit: (type: string, data: unknown) => void };
  const source = (): Source => lastEventSource();
  const reviewPause = { type: 'job_paused', mode: 'image', review: { iteration: 2 }, preview_version: 6 };

  beforeEach(() => {
    sessionStorage.clear();
    jobStore.clearJob();
    jobStore.startJob({ job_id: 'job-review', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 3, created_at: '' });
  });

  it('shows the small render of a review pause as the job preview', () => {
    source().emit('job_paused', reviewPause);
    expect(jobStore.current).toMatchObject({ status: 'paused', paused: true, review: { iteration: 2 }, previewUrl: '/jobs/job-review/preview?v=6' });
  });

  it('does not start a review for a plain pause', () => {
    source().emit('job_paused', { type: 'job_paused' });
    expect(jobStore.current).toMatchObject({ status: 'paused', paused: true, review: null });
  });

  it.each([
    ['job_resumed', { type: 'job_resumed' }],
    ['generation_finished', { type: 'generation_finished', status: 'skipped' }],
    ['prompt_started', { type: 'prompt_started', prompt: 'Next' }],
    ['job_completed', { type: 'job_completed', outputs: [] }],
    ['job_failed', { type: 'job_failed', message: 'boom' }],
    ['job_cancelled', { type: 'job_cancelled' }],
  ])('clears the review on %s', (type, event) => {
    source().emit('job_paused', reviewPause);
    source().emit(type, event);
    expect(jobStore.current?.review).toBeNull();
  });

  it('follows consecutive reviews, each with its own render', () => {
    source().emit('job_paused', reviewPause);
    source().emit('job_resumed', { type: 'job_resumed' });
    source().emit('job_paused', { ...reviewPause, review: { iteration: 3 }, preview_version: 8 });
    expect(jobStore.current).toMatchObject({ review: { iteration: 3 }, previewUrl: '/jobs/job-review/preview?v=8' });
  });

  it('restores a waiting review from a reconnect snapshot, and ignores history replayed up to it', async () => {
    jobStore.clearJob();
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'job-snap', job_id: 'job-snap', workflow: 'txt2img', job_type: 'txt2img', status: 'paused', prompt: 'P', model: 'zit', runs: 3,
      created_at: '', event_count: 12, paused: true, preview_version: 5, review: { iteration: 2 }, settings: { upscale: '2' },
      supported_controls: ['approve', 'discard', 'quit'],
      last_event: { type: 'job_paused', event_id: 12, review: { iteration: 2 }, preview_version: 5 },
    } });
    expect(jobStore.current).toMatchObject({ paused: true, review: { iteration: 2 }, previewUrl: '/jobs/job-snap/preview?v=5', settings: { upscale: '2' } });

    // Earlier events of the replayed history must not end or restart the review the snapshot already shows.
    source().emit('job_resumed', { type: 'job_resumed', event_id: 8 });
    source().emit('generation_finished', { type: 'generation_finished', event_id: 9, status: 'success' });
    source().emit('job_paused', { type: 'job_paused', event_id: 10, review: { iteration: 1 }, preview_version: 2 });
    expect(jobStore.current).toMatchObject({ review: { iteration: 2 }, previewUrl: '/jobs/job-snap/preview?v=5' });

    source().emit('job_resumed', { type: 'job_resumed', event_id: 13 });
    expect(jobStore.current?.review).toBeNull();
  });

  it('shows no review for a snapshot without one', async () => {
    jobStore.clearJob();
    await jobStore.reconnectActiveJob({ snapshot: {
      id: 'job-plain', job_id: 'job-plain', workflow: 'txt2img', job_type: 'txt2img', status: 'paused', prompt: 'P', model: 'zit', runs: 1,
      created_at: '', event_count: 3, paused: true, review: null, last_event: { type: 'job_paused', event_id: 3 },
    } });
    expect(jobStore.current).toMatchObject({ paused: true, review: null });
  });

  it('does not show the previous iteration\'s render for the next review of a batch', () => {
    source().emit('job_paused', reviewPause);
    source().emit('job_resumed', { type: 'job_resumed' });
    source().emit('generation_finished', { type: 'generation_finished', status: 'success' });
    expect(jobStore.current).toMatchObject({ review: null, previewUrl: null });
    source().emit('prompt_started', { type: 'prompt_started', prompt: 'Next' });
    // A review pause that carries no new preview must not fall back to the render that was already decided.
    source().emit('job_paused', { type: 'job_paused', review: { iteration: 3 } });
    expect(jobStore.current).toMatchObject({ review: { iteration: 3 }, previewUrl: null });
    source().emit('job_resumed', { type: 'job_resumed' });
    source().emit('job_paused', { ...reviewPause, review: { iteration: 3 }, preview_version: 11 });
    expect(jobStore.current?.previewUrl).toBe('/jobs/job-review/preview?v=11');
  });

  it('shows a plain pause after a review as a plain pause', () => {
    source().emit('job_paused', reviewPause);
    source().emit('job_resumed', { type: 'job_resumed' });
    source().emit('job_paused', { type: 'job_paused' });
    expect(jobStore.current).toMatchObject({ paused: true, review: null });
  });

  describe('for a video', () => {
    const videoPause = { type: 'job_paused', mode: 'video', review: { iteration: 2, version: 1 } };

    beforeEach(() => {
      jobStore.clearJob();
      jobStore.startJob({ job_id: 'job-video', workflow: 'txt2vid', prompt: 'P', model: 'ltx', runs: 3, created_at: '', settings: { upscale: '2', audio: ['on', 'false'] } });
    });

    it('holds a review pause that carries no preview, and serves the render from the review route', () => {
      source().emit('job_paused', videoPause);
      expect(jobStore.current).toMatchObject({ status: 'paused', paused: true, review: { iteration: 2 }, previewUrl: null });
      expect(reviewVideoUrl(jobStore.current!)).toBe('/jobs/job-video/review?v=1');
    });

    it('follows the next video of the batch to its own URL, and drops the URL once resumed', () => {
      source().emit('job_paused', videoPause);
      source().emit('job_resumed', { type: 'job_resumed' });
      expect(reviewVideoUrl(jobStore.current!)).toBeNull();
      source().emit('job_paused', { ...videoPause, review: { iteration: 3, version: 2 } });
      expect(reviewVideoUrl(jobStore.current!)).toBe('/jobs/job-video/review?v=2');
    });

    it('gives each review pause of the same video its own URL, as the parts of a chain do', () => {
      source().emit('job_paused', { ...videoPause, review: { iteration: 2, attempt: 1, version: 1 } });
      const first = reviewVideoUrl(jobStore.current!);
      source().emit('job_resumed', { type: 'job_resumed' });
      source().emit('job_paused', { ...videoPause, review: { iteration: 2, attempt: 1, version: 2 } });
      expect(jobStore.current?.review).toEqual({ iteration: 2, attempt: 1, version: 2 });
      expect(reviewVideoUrl(jobStore.current!)).toBe('/jobs/job-video/review?v=2');
      expect(reviewVideoUrl(jobStore.current!)).not.toBe(first);
    });

    it('keeps the prompt, the opening point and the third button’s text of a video review, from the event and from a snapshot', async () => {
      const review = { iteration: 1, version: 2, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Keep only parts 1–12' };
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review });
      expect(jobStore.current?.review).toEqual({ ...review, attempt: 1 });

      jobStore.clearJob();
      await jobStore.reconnectActiveJob({ snapshot: {
        id: 'job-vkeep', job_id: 'job-vkeep', workflow: 'txt2vid', job_type: 'txt2vid', status: 'paused', prompt: 'P', model: 'ltx', runs: 1,
        created_at: '', event_count: 7, paused: true, review, supported_controls: ['approve', 'retake', 'discard', 'quit'],
        last_event: { type: 'job_paused', event_id: 7, review },
      } });
      expect(jobStore.current?.review).toEqual({ ...review, attempt: 1 });
      expect(jobStore.current?.message).toBe('Waiting for your review.');
    });

    it('keeps the next part’s text of a review, empty or not, from the event and from a snapshot, and leaves it out when absent or not text', async () => {
      const review = { iteration: 1, version: 2, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Keep only parts 1–12' };
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { ...review, next_prompt: 'She opens it.' } });
      expect(jobStore.current?.review?.next_prompt).toBe('She opens it.');
      source().emit('job_resumed', { type: 'job_resumed' });
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { ...review, version: 3, next_prompt: '' } });
      expect(jobStore.current?.review?.next_prompt).toBe('');
      source().emit('job_resumed', { type: 'job_resumed' });
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { ...review, version: 4, next_prompt: 5 } });
      expect(jobStore.current?.review?.next_prompt).toBeUndefined();
      source().emit('job_resumed', { type: 'job_resumed' });
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { ...review, version: 5 } });
      expect(jobStore.current?.review?.next_prompt).toBeUndefined();

      for (const next_prompt of ['Then she leaves.', '']) {
        jobStore.clearJob();
        const snapshotReview = { ...review, next_prompt };
        await jobStore.reconnectActiveJob({ snapshot: {
          id: 'job-vnext', job_id: 'job-vnext', workflow: 'txt2vid', job_type: 'txt2vid', status: 'paused', prompt: 'P', model: 'ltx', runs: 1,
          created_at: '', event_count: 7, paused: true, review: snapshotReview, supported_controls: ['approve', 'retake', 'discard', 'quit'],
          last_event: { type: 'job_paused', event_id: 7, review: snapshotReview },
        } });
        expect(jobStore.current?.review?.next_prompt).toBe(next_prompt);
      }
    });

    it('keeps the scene of a video review, empty or not, from the event and from a snapshot, and leaves it out when absent or not text', async () => {
      const review = { iteration: 1, version: 2, prompt: 'She walks to the door.' };
      for (const [index, [sent, kept]] of ([['A red fox.', 'A red fox.'], ['', ''], [5, undefined], [undefined, undefined]] as const).entries()) {
        source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { ...review, version: index + 2, scene: sent } });
        expect(jobStore.current?.review?.scene).toBe(kept);
        source().emit('job_resumed', { type: 'job_resumed' });
      }

      for (const scene of ['A red fox.', '']) {
        jobStore.clearJob();
        const snapshotReview = { ...review, scene };
        await jobStore.reconnectActiveJob({ snapshot: {
          id: 'job-vscene', job_id: 'job-vscene', workflow: 'txt2vid', job_type: 'txt2vid', status: 'paused', prompt: 'P', model: 'ltx', runs: 1,
          created_at: '', event_count: 7, paused: true, review: snapshotReview, supported_controls: ['approve', 'retake', 'discard', 'quit'],
          last_event: { type: 'job_paused', event_id: 7, review: snapshotReview },
        } });
        expect(jobStore.current?.review?.scene).toBe(scene);
      }
    });

    it('leaves out the fields a review lacks or sends in the wrong form', () => {
      source().emit('job_paused', { type: 'job_paused', mode: 'video', review: { iteration: 1, version: 1, prompt: 4, start: 'x', discard_label: null } });
      expect(jobStore.current?.review).toEqual({ iteration: 1, attempt: 1, version: 1 });
    });

    it('restores a waiting review from a reconnect snapshot, including after the first decision and before job_resumed', async () => {
      jobStore.clearJob();
      await jobStore.reconnectActiveJob({ snapshot: {
        id: 'job-vsnap', job_id: 'job-vsnap', workflow: 'txt2vid', job_type: 'txt2vid', status: 'paused', prompt: 'P', model: 'ltx', runs: 3,
        created_at: '', event_count: 7, paused: true, review: { iteration: 2, version: 3 }, settings: { upscale: '2', audio: 'false' },
        supported_controls: ['approve', 'discard', 'quit'], last_event: { type: 'job_paused', event_id: 7, review: { iteration: 2, version: 3 } },
      } });
      expect(jobStore.current).toMatchObject({ paused: true, review: { iteration: 2, version: 3 }, previewUrl: null });
      expect(reviewVideoUrl(jobStore.current!)).toBe('/jobs/job-vsnap/review?v=3');
      source().emit('job_resumed', { type: 'job_resumed', event_id: 8 });
      expect(jobStore.current?.review).toBeNull();
    });
  });

  describe('a replaced output', () => {
    const output = (id: string, url = `/media/${id}`) => ({ id, url, thumbnail_url: '', filename: id.split('/').pop() as string, created_at: '', project: null, workflow: 'txt2img', prompt: 'P', model: 'zit', media_type: 'image', reuse_workspace_url: '' });

    it('shows the file as it is now, and keeps doing so when the server lists the old one again', () => {
      jobStore.startJob({ job_id: 'job-replaced', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 2, created_at: '' });
      const source = lastEventSource();
      const made = output('a.png');
      const other = output('b.png');
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: made, run_index: 1 });
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: other, run_index: 2 });

      const replaced = { ...made, url: '/media/a.png?v=9', width: 640 };
      jobStore.replaceOutput(replaced as never);
      expect(jobStore.current?.outputs).toEqual([replaced, other]);

      source.emit('job_completed', { type: 'job_completed', job_id: 'job-replaced', total_runs: 2, outputs: [made, other] });
      expect(jobStore.current?.outputs).toEqual([replaced, other]);
    });

    it('does not hide an output that arrives after the replacement, and a replaced file stays one entry', () => {
      jobStore.startJob({ job_id: 'job-later', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 3, created_at: '' });
      const source = lastEventSource();
      const made = output('a.png');
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: made, run_index: 1 });
      const replaced = { ...made, url: '/media/a.png?v=3' };
      jobStore.replaceOutput(replaced as never);

      const later = output('c.png');
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: later, run_index: 2 });
      source.emit('generation_finished', { type: 'generation_finished', status: 'success', asset: made, run_index: 1 });

      expect(jobStore.current?.outputs).toEqual([replaced, later]);
    });

    it('ignores a file that is not an output of the job, and is forgotten with the job', () => {
      jobStore.startJob({ job_id: 'job-one', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      lastEventSource().emit('generation_finished', { type: 'generation_finished', status: 'success', asset: output('a.png'), run_index: 1 });
      jobStore.replaceOutput(output('z.png', '/media/z.png?v=2') as never);
      expect(jobStore.current?.outputs.map((item) => item.id)).toEqual(['a.png']);

      jobStore.replaceOutput(output('a.png', '/media/a.png?v=2') as never);
      jobStore.startJob({ job_id: 'job-two', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 1, created_at: '' });
      lastEventSource().emit('generation_finished', { type: 'generation_finished', status: 'success', asset: output('a.png'), run_index: 1 });
      expect(jobStore.current?.outputs[0].url).toBe('/media/a.png');
    });
  });
});

describe('jobStore: a video made in parts', () => {
  // The saved video of a chain is `out/part-2.mp4`; the parts before it are private to the server.
  const clip = (part: number) => ({ id: `out/part-${part}.mp4`, url: `/media/out/part-${part}.mp4`, thumbnail_url: `/thumbs/out/part-${part}.mp4`, filename: `part-${part}.mp4`, file_path: `/o/out/part-${part}.mp4`, created_at: '', workflow: 'txt2vid', prompt: 'P', model: 'h3', media_type: 'video', reuse_workspace_url: '' });
  /** The event of part *part* finishing. */
  const finished = (part: number, extra: Record<string, unknown> = {}) => ({
    type: 'part_finished', part, n_parts: 5, part_version: part, ...extra,
  });
  const start = () => {
    jobStore.startJob({ job_id: 'job-chain', workflow: 'txt2vid', prompt: 'P', model: 'h3', runs: 1, created_at: '' });
    return lastEventSource();
  };
  const chain = () => jobStore.current?.videoPart;

  beforeEach(() => {
    sessionStorage.clear();
    jobStore.clearJob();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('keeps no part for a job made in one go', () => {
    const source = start();

    source.emit('workflow_started', { type: 'workflow_started', stage_names: ['generate'] });
    source.emit('step_progress', { type: 'step_progress', current_step: 1, total_steps: 8, elapsed_secs: 1 });

    expect(chain()).toBeUndefined();
  });

  it('follows the part from workflow_started and from the steps, with none finished at the start', () => {
    const source = start();

    source.emit('workflow_started', { type: 'workflow_started', part: 1, n_parts: 5, stage_names: ['generate'] });
    expect(chain()).toEqual({ part: 1, parts: 5, finished: 0 });
    source.emit('step_progress', { type: 'step_progress', part: 1, n_parts: 5, current_step: 3, total_steps: 8, elapsed_secs: 4 });

    expect(chain()).toEqual({ part: 1, parts: 5, finished: 0 });
    expect(jobStore.current).toMatchObject({ currentStep: 3, totalSteps: 8 });
  });

  it('counts a part finished at part_finished and moves to the next part at its workflow_started', () => {
    const source = start();
    source.emit('workflow_started', { type: 'workflow_started', part: 1, n_parts: 5 });

    source.emit('part_finished', finished(1));
    expect(chain()).toEqual({ part: 1, parts: 5, finished: 1 });
    source.emit('workflow_started', { type: 'workflow_started', part: 2, n_parts: 5 });
    expect(chain()).toEqual({ part: 2, parts: 5, finished: 1 });
    source.emit('step_progress', { type: 'step_progress', part: 2, n_parts: 5, current_step: 6, total_steps: 8, elapsed_secs: 40 });

    expect(chain()).toEqual({ part: 2, parts: 5, finished: 1 });
  });

  it('never counts fewer finished parts when an event replays', () => {
    const source = start();
    source.emit('workflow_started', { type: 'workflow_started', part: 2, n_parts: 5 });
    source.emit('part_finished', finished(2));
    source.emit('part_finished', finished(1));

    expect(chain()).toMatchObject({ finished: 2 });
  });

  it('keeps the newest part as the preview, and adds no output for a part', () => {
    const source = start();

    source.emit('part_finished', finished(1));
    expect(jobStore.current?.partVersion).toBe(1);
    source.emit('part_finished', finished(2));

    expect(jobStore.current?.partVersion).toBe(2);
    expect(jobStore.current?.outputs).toEqual([]);
  });

  it('clears the part when the generation finishes, whatever its outcome, and shows the saved video', () => {
    const source = start();
    source.emit('part_finished', finished(1, { n_parts: 2 }));
    source.emit('part_finished', finished(2, { n_parts: 2 }));

    source.emit('generation_finished', { type: 'generation_finished', status: 'skipped', asset: clip(2), run_index: 1 });

    expect(jobStore.current?.partVersion).toBeUndefined();
    expect(jobStore.current?.outputs.map((output) => output.id)).toEqual(['out/part-2.mp4']);
  });

  it('clears the part on a terminal event', () => {
    const source = start();
    source.emit('part_finished', finished(1));

    source.emit('job_failed', { type: 'job_failed', job_id: 'job-chain', message: 'The run failed.' });

    expect(jobStore.current?.partVersion).toBeUndefined();
  });

  it('keeps where the chain stood when the video is stopped or fails, for the card to say', () => {
    const source = start();
    source.emit('workflow_started', { type: 'workflow_started', part: 1, n_parts: 5 });
    source.emit('part_finished', finished(1));
    source.emit('workflow_started', { type: 'workflow_started', part: 2, n_parts: 5 });
    source.emit('part_finished', finished(2));
    source.emit('workflow_started', { type: 'workflow_started', part: 3, n_parts: 5 });

    source.emit('generation_finished', { type: 'generation_finished', status: 'failed' });
    source.emit('job_failed', { type: 'job_failed', job_id: 'job-chain', message: 'Part 3 of 5 failed: out of memory.' });

    expect(chain()).toEqual({ part: 3, parts: 5, finished: 2 });
    expect(jobStore.current).toMatchObject({ status: 'failed', message: 'Part 3 of 5 failed: out of memory.' });
  });

  describe('events the snapshot already holds, replayed after a reconnect', () => {
    /** Reconnect to a job whose snapshot is at event *floor* and holds part 3 as the preview. */
    async function reconnected(floor: number) {
      await jobStore.reconnectActiveJob({ snapshot: {
        id: 'job-chain', job_id: 'job-chain', workflow: 'txt2vid', job_type: 'txt2vid', status: 'running',
        prompt: 'P', model: 'h3', runs: 1, created_at: '', event_count: floor, paused: false,
        last_event: { type: 'step_progress', event_id: floor, current_step: 2, total_steps: 8 },
        outputs: [], part_version: 3,
      } } as never);
      return lastEventSource();
    }

    it('keep the snapshot\'s part, while still counting toward the parts finished', async () => {
      const source = await reconnected(10);
      expect(jobStore.current?.partVersion).toBe(3);

      source.emit('part_finished', finished(2, { event_id: 7 }));
      source.emit('part_finished', finished(3, { event_id: 9 }));

      expect(jobStore.current?.partVersion).toBe(3);
      expect(chain()).toMatchObject({ finished: 3 });
    });

    it('apply once they are past the snapshot', async () => {
      const source = await reconnected(10);

      source.emit('part_finished', finished(4, { event_id: 11 }));

      expect(jobStore.current?.partVersion).toBe(4);
    });
  });
});
