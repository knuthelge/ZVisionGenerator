import type { ActiveJobState, AudioWorkflow, JobControlAction, JobDownload, JobPhase } from '$lib/types';
import { jobReviewUrl } from '$lib/api/workspace';
import { auroraNote, auroraProgress, MUSIC_PHASES, PHASE_DECODE, PHASE_SONG_TOKENS, TOKENS_PER_SECOND } from '$lib/components/molecules/audioAurora';
import { formatClock } from './clock';
import { downloadParts, partLabel } from './downloadProgress';
import { phaseSeconds } from './jobPhases';
import { checked, isIdeaSettings, values } from './jobSettings';


/** What the job card says about a job, derived from its state. Every function here is pure. */

/** What the job card says when the server gave no reason for a failure. */
export const GENERIC_FAILURE_MESSAGE = 'Job failed.';

export type JobTone = 'queued' | 'preparing' | 'running' | 'paused' | 'stale' | 'completed' | 'failed' | 'stopped' | 'unknown';
export type PhaseRowStatus = 'done' | 'current' | 'paused' | 'pending' | 'skipped' | 'failed' | 'stopped' | 'unknown';

export interface Iterations {
  /** Items in the job (runs × prompts). */
  total: number;
  /** 0-based position of the current (or last) item. */
  index: number;
  /** Items finished, counting the current one once its generation finished. */
  done: number;
}

export interface PhaseRow {
  key: JobPhase;
  label: string;
  detail: string;
  status: PhaseRowStatus;
  /** Seconds the phase took; undefined while it runs or when its timing is unknown. */
  secs?: number;
  /** Server epoch seconds the running phase started at, for a live duration. */
  startedAt?: number;
}

export interface StageBar {
  name: string;
  label: string;
  state: 'done' | 'current' | 'next';
  current: number;
  total: number;
}

/** What the job card's download block shows for one download. */
export interface DownloadView {
  /** "Part 2 of 3" for a download with several parts, otherwise null. */
  part: string | null;
  /** "18.3 / 46.1 GB", or "18.3 GB" while the total is unknown. */
  amount: string;
  /** "52 MB/s", or null while the speed is unknown. */
  speed: string | null;
  /** "about 9 min" or "less than a minute", or null while the time left is unknown. */
  eta: string | null;
  valuetext: string;
  /** The line under the bar: why the download happens and what Cancel does. */
  help: string;
}

export interface JobControls {
  /** Job-scoped controls for the header: Pause or Resume, then Cancel. */
  job: JobControlAction[];
  /** Item-scoped controls for the current task's line: Skip, Repeat. */
  item: JobControlAction[];
}

/** Workflow stages that run denoising steps, with the label their bar gets. */
const STEPPED_STAGES: Record<string, string> = {
  text_to_image: 'Generate', edit: 'Generate', upscale: 'Upscale', hdr: 'HDR', text_to_video: 'Generate', image_to_video: 'Generate', extend_video: 'Generate',
};

/** What an item shows after its last step, for stages that name their work; others read "Finishing up…". */
const FINISHING_LABELS: Record<string, string> = { join_clips: 'Joining clips…', matte: 'Removing background…' };

/** The label for the stretch after the last step: what the current stage is doing, or "Finishing up…". */
export function finishingLabel(job: ActiveJobState): string {
  return FINISHING_LABELS[job.stageName] ?? 'Finishing up…';
}

/** Whether a workflow stage runs denoising steps (as opposed to e.g. resolving the prompt or saving the file). */
export function isSteppedStage(name: string): boolean {
  return name in STEPPED_STAGES;
}

/**
 * What the current item is doing: getting ready for its first step (or for the next pass), running steps,
 * finishing up after its last step (decoding, post-processing and writing the file), or waiting for the user to
 * review its small render. A waiting review wins over finishing, which its `review` stage would otherwise give.
 */
export function itemActivity(job: ActiveJobState): 'starting' | 'stepping' | 'finishing' | 'reviewing' {
  if (job.review) return 'reviewing';
  const stepped = (job.stageNames ?? []).filter(isSteppedStage);
  const stepsRan = Object.keys(job.stageSteps ?? {}).length > 0;
  // A later non-stepped stage (contrast, sharpen, save) after the denoising passes.
  if (job.stageName && !isSteppedStage(job.stageName) && job.stageName !== 'enhancing_prompts' && stepsRan) return 'finishing';
  if (!(job.totalSteps > 0)) return 'starting';
  if (job.currentStep < job.totalSteps) return 'stepping';
  // All steps of this pass ran. Another pass may follow: the upscale stage, or the second stage of an upscaled video.
  const lastPass = !stepped.length || stepped.indexOf(job.stageName) === stepped.length - 1;
  return lastPass && job.stepPhase !== 'video_upscale_stage_1' ? 'finishing' : 'starting';
}
const ENDED_PHASE_WORDS: Record<JobPhase, string> = {
  queue: 'before starting',
  enhance: 'while enhancing prompts',
  load: 'while loading the model',
  generate: 'while generating',
};

/** What follows "Failed" or "Stopped" for a job that ended before generating: an idea job writes its prompts, any other enhances them. */
function endedPhaseWords(job: ActiveJobState, phase: JobPhase): string {
  return phase === 'enhance' && isIdeaSettings(job.settings) ? 'while writing prompts' : ENDED_PHASE_WORDS[phase];
}

/** Return the width/height ratio of the job's output, or 1 when the job does not say its size. */
export function outputAspect(job: ActiveJobState): number {
  return job.width && job.height ? job.width / job.height : 1;
}

export function isActive(job: ActiveJobState): boolean {
  return job.status === 'queued' || job.status === 'running' || job.status === 'paused';
}

export function isPaused(job: ActiveJobState): boolean {
  return isActive(job) && (job.paused || job.status === 'paused');
}

export function isVideo(job: ActiveJobState): boolean {
  return job.workflow === 'txt2vid' || job.workflow === 'img2vid' || job.workflow === 'extend' || job.media_type === 'video';
}

/** Whether the job upscales an existing video file, whose one item runs in batches of frames. */
export function isVideoUpscale(job: ActiveJobState): boolean {
  return job.workflow === 'upscale' && job.media_type === 'video';
}

/** Whether the job makes an HDR copy of a video file. */
export function isHdrJob(job: { workflow?: string }): boolean {
  return job.workflow === 'hdr';
}

/** Whether the job removes the background of an image file: it loads no generation model, and counts no steps. */
export function isCutoutJob(job: { workflow?: string }): boolean {
  return job.workflow === 'cutout';
}

/** Whether the job works on one existing file (an upscale, an HDR copy or a background removal): it leads with its source file and loads no prompt enhancer. */
export function isFileJob(job: { workflow?: string }): boolean {
  return job.workflow === 'upscale' || isHdrJob(job) || isCutoutJob(job);
}

/** Whether the job is a video upscale whose progress counts batches of frames (SeedVR2); the LTX upscale counts steps. */
function countsBatches(job: ActiveJobState): boolean {
  if (!isVideoUpscale(job)) return false;
  return job.upscale_method ? job.upscale_method === 'seedvr2' : job.stepPhase !== 'video_file_refine';
}

/** What one progress unit is called: a "Batch" of frames for a SeedVR2 video upscale, a "Step" otherwise. */
export function stepUnit(job: ActiveJobState): 'Batch' | 'Step' {
  return countsBatches(job) ? 'Batch' : 'Step';
}

/** What the job makes, one at a time: an image, a video, a take (a piece of audio) or a voice (a candidate of the voice designer). */
export function itemNoun(job: ActiveJobState): 'image' | 'video' | 'take' | 'voice' {
  if (isVoiceDesignJob(job)) return 'voice';
  if (isAudioJob(job)) return 'take';
  return isVideo(job) ? 'video' : 'image';
}

/** Whether the job designs candidate voices from a description. It makes audio but no takes: nothing it makes reaches the Gallery. */
export function isVoiceDesignJob(job: { workflow?: string }): boolean {
  return job.workflow === 'voice_design';
}

/** Whether the job makes audio takes (music, speech or sound). */
export function isAudioJob(job: ActiveJobState): boolean {
  return job.media_type === 'audio' && !isVoiceDesignJob(job);
}

/** How far a design job has come: the voices made of the voices asked for (the last `audio_progress` event; none before the first). */
export function voiceDesignProgress(job: ActiveJobState): { done: number; total: number } {
  const total = Math.max(1, Math.floor(job.audio?.total ?? (Number.isFinite(job.runs) ? job.runs : 1)));
  return { done: Math.min(total, Math.max(0, job.audio?.step ?? 0)), total };
}

/**
 * The one line that says where a design job is: waiting, loading (or downloading) the design model, which voice it has made of how
 * many, or just that it is making them before the first is done.
 */
export function voiceDesignLine(job: ActiveJobState): string {
  const phase = jobPhase(job);
  if (phase === 'queue') return 'Waiting in the queue';
  if (phase === 'load') return job.download?.role === 'model' || job.loadPhase === 'downloading' ? 'Downloading VoiceDesign…' : 'Loading VoiceDesign…';
  const { done, total } = voiceDesignProgress(job);
  return done > 0 ? `Voice ${done} of ${total}` : 'Making voices';
}

/** The field that holds the text of a take, by kind: what the job card calls its prompt. */
export const AUDIO_FIELD_LABELS: Readonly<Record<AudioWorkflow, string>> = { music: 'Style', speech: 'Text', sound: 'Prompt' };

/** One row of an audio take's progress. */
export interface AudioRow {
  /** The model's name for the phase, or the kind for a take that has one row. */
  key: string;
  /** What the row says: its label, and for the current row where it is. */
  text: string;
  state: 'done' | 'current' | 'next';
  /** The current row's percentage; null while its total is unknown, and the bar is indeterminate. */
  percent: number | null;
}

/** What the current phase of a song says after its label: the time written so far, its steps, or nothing where it cannot count. */
function musicProgress(phase: string, step: number, total: number | null): string {
  if (phase === PHASE_DECODE) return '';
  if (phase === PHASE_SONG_TOKENS) return `${formatClock(step / TOKENS_PER_SECOND)} so far`;
  return total !== null && total > 0 ? `step ${step} of ${total}` : '';
}

function percentOf(step: number, total: number | null): number | null {
  return total !== null && total > 0 ? Math.min(100, Math.round((step / total) * 100)) : null;
}

/** The rows of a song: one per phase, with where the model is in the current one. */
function musicRows(job: ActiveJobState): AudioRow[] {
  const progress = job.audio ?? null;
  const current = job.itemFinished ? MUSIC_PHASES.length : progress ? MUSIC_PHASES.findIndex(({ id }) => id === progress.phase) : 0;
  return MUSIC_PHASES.map(({ id: phase, label }, index): AudioRow => {
    const state = index < current ? 'done' : index === current ? 'current' : 'next';
    if (state !== 'current') return { key: phase, text: label, state, percent: null };
    const step = progress?.step ?? 0;
    const total = progress?.total ?? null;
    const said = progress ? musicProgress(phase, step, total) : 'Starting…';
    // Decoding reports a step count of one, which says nothing about how long it takes: its bar keeps moving.
    return { key: phase, text: said ? `${label} · ${said}` : label, state, percent: progress && phase !== PHASE_DECODE ? percentOf(step, total) : null };
  });
}

/** The one row of a speech take, or of a sound, whose bar is the take's progress: what Aurora's note says for speech, the image card's step line for a sound. */
function singleRow(job: ActiveJobState): AudioRow {
  const kind = job.workflow as AudioWorkflow;
  const progress = job.audio ?? null;
  const fraction = audioFraction(job);
  const percent = Math.round(fraction * 100);
  const key = kind;
  if (job.itemFinished) return { key, text: finishingLabel(job), state: 'current', percent: 100 };
  if (progress === null) return { key, text: 'Starting…', state: 'current', percent: null };
  if (kind === 'speech') return { key, text: auroraNote(kind, progress), state: 'current', percent };
  if (progress.phase === PHASE_DECODE || !(progress.total !== null && progress.total > 0)) return { key, text: finishingLabel(job), state: 'current', percent: progress.phase === PHASE_DECODE ? 100 : null };
  return { key, text: `Step ${progress.step} of ${progress.total}`, state: 'current', percent };
}

/** The rows the card shows for the current take: a song's phases, or one row for speech and for a sound. Empty for a job that is not audio. */
export function audioRows(job: ActiveJobState): AudioRow[] {
  if (!isAudioJob(job)) return [];
  return job.workflow === 'music' ? musicRows(job) : [singleRow(job)];
}

/** The current take's progress in [0, 1]: Aurora's estimate, so the bar, the batch segments and the strip agree. */
export function audioFraction(job: ActiveJobState): number {
  return job.itemFinished ? 1 : auroraProgress(job.workflow as AudioWorkflow, job.audio ?? null);
}

export function jobPhase(job: ActiveJobState): JobPhase {
  return job.phase ?? (job.status === 'queued' ? 'queue' : 'generate');
}

export function jobTone(job: ActiveJobState): JobTone {
  if (job.status === 'completed') return 'completed';
  if (job.status === 'failed') return 'failed';
  if (job.status === 'cancelled') return 'stopped';
  if (job.status === 'unknown') return 'unknown';
  if (job.connection === 'reconnecting') return 'stale';
  if (isPaused(job)) return 'paused';
  if (job.status === 'queued' || jobPhase(job) === 'queue') return 'queued';
  return jobPhase(job) === 'generate' ? 'running' : 'preparing';
}

function promptsPerRun(job: ActiveJobState): number {
  return Number.isInteger(job.promptCount) && job.promptCount! > 1 ? job.promptCount! : 1;
}

export function iterations(job: ActiveJobState): Iterations {
  if (isVoiceDesignJob(job)) {
    const { done, total } = voiceDesignProgress(job);
    return jobPhase(job) === 'generate' ? { total, index: Math.min(total - 1, done), done } : { total, index: 0, done: 0 };
  }
  const perRun = promptsPerRun(job);
  const total = Math.max(1, Number.isFinite(job.runs) ? Math.floor(job.runs) : 1) * perRun;
  const run = Number.isFinite(job.batchIndex) ? Math.max(0, Math.floor(job.batchIndex)) : 0;
  const prompt = perRun > 1 && Number.isInteger(job.promptNumber) ? Math.max(1, job.promptNumber!) : 1;
  const index = jobPhase(job) === 'generate' ? Math.min(total - 1, run * perRun + prompt - 1) : 0;
  if (jobPhase(job) !== 'generate') return { total, index, done: 0 };
  // An item that was stopped or skipped made no output, so it is not done.
  let done = index + (job.itemFinished && !job.itemSkipped ? 1 : 0);
  // A job that ended early has only what it saved: items skipped before the end are not counted as done.
  if (!isActive(job) && job.status !== 'completed') done = Math.min(done, job.outputs.length);
  return { total, index, done };
}

/**
 * What an image's preview slot says until a live preview arrives.
 *
 * The server renders one on every step but the last, so a model still without one after two steps renders none.
 * After the last step the preview is dropped, so the slot says what the job is doing until the image arrives.
 */
export function livePreviewNote(job: ActiveJobState): string {
  // A background removal renders no preview and counts no steps: the slot says what it does.
  if (isCutoutJob(job)) return 'Removing background';
  const activity = itemActivity(job);
  if (activity === 'finishing') return finishingLabel(job);
  return activity === 'stepping' && job.currentStep >= 2 ? 'No live preview for this model' : 'First preview after the first step';
}

/** The current item's step progress in [0, 1]. */
export function stepFraction(job: ActiveJobState): number {
  if (jobPhase(job) !== 'generate' || !(job.totalSteps > 0) || !Number.isFinite(job.currentStep)) return 0;
  return Math.min(1, Math.max(0, job.currentStep / job.totalSteps));
}

/** One bar per stepped stage when the item has more than one (generate, then upscale); otherwise none. */
export function stageBars(job: ActiveJobState): StageBar[] {
  const names = (job.stageNames ?? []).filter((name) => name in STEPPED_STAGES);
  if (names.length < 2) return [];
  const currentIndex = names.indexOf(job.stageName);
  return names.map((name, index) => {
    const label = STEPPED_STAGES[name];
    const steps = job.stageSteps?.[name] ?? 0;
    if (index === currentIndex && !job.itemFinished) return { name, label, state: 'current', current: job.currentStep, total: job.totalSteps };
    const finished = job.itemFinished || (currentIndex >= 0 ? index < currentIndex : steps > 0);
    return finished ? { name, label, state: 'done', current: steps, total: steps } : { name, label, state: 'next', current: 0, total: steps };
  });
}

/** The current item's progress in [0, 1], counting each stage of a multi-stage item equally. */
export function itemFraction(job: ActiveJobState): number {
  if (isAudioJob(job)) return audioFraction(job);
  if (job.itemFinished || itemActivity(job) === 'finishing') return 1;
  const bars = stageBars(job);
  if (!bars.length) return stepFraction(job);
  const done = bars.filter((bar) => bar.state === 'done').length;
  const current = bars.find((bar) => bar.state === 'current');
  const part = current && current.total > 0 ? Math.min(1, current.current / current.total) : 0;
  return (done + part) / bars.length;
}

/** The phase row a download belongs to: the enhancer's in the enhance step, the model's in the load step. */
export function downloadRowKey(download: JobDownload): JobPhase {
  return download.role === 'enhancer' ? 'enhance' : 'load';
}

/** The download the job is waiting on right now, or null (none, already generating, or the job ended). */
export function activeDownload(job: ActiveJobState): JobDownload | null {
  return job.download && isActive(job) && jobPhase(job) !== 'generate' ? job.download : null;
}

/** The download in progress as a fraction in [0, 1], or null when no total is known. */
export function downloadFraction(download: Pick<JobDownload, 'bytes_done' | 'bytes_total'>): number | null {
  if (download.bytes_total === null || !(download.bytes_total > 0)) return null;
  return Math.min(1, Math.max(0, download.bytes_done / download.bytes_total));
}

/** The name of a download's progress bar and phase row, by what it fetches. */
export function downloadLabel(role: JobDownload['role']): string {
  if (role === 'enhancer') return 'Enhancer download';
  return role === 'matte' ? 'Background removal download' : 'Model download';
}

/** The text, percentage and accessible values of a download block. */
export function downloadView(download: JobDownload): DownloadView {
  const { amount, speed, eta } = downloadParts(download);
  const part = partLabel(download);
  const fraction = downloadFraction(download);
  const valuetext = fraction === null ? `${amount} downloaded, size unknown` : `${amount.replace(' / ', ' of ')}${part ? `, ${part}` : ''}`;
  let help = 'Only the first time; later jobs load the saved files.';
  if (download.shared) help = 'Already downloading. Cancel stops this job; the download keeps going.';
  else if (download.role === 'enhancer' || download.role === 'matte') help = `Downloading ${download.repo}. Only the first time.`;
  return {
    part: part ? part.charAt(0).toUpperCase() + part.slice(1) : null,
    amount,
    speed,
    eta,
    valuetext,
    help,
  };
}

const DOWNLOAD_STOP_TEXT: Record<string, string> = {
  stopped: 'Download stopped. Finished files are kept; the file in progress starts over.',
  detached: 'Stopped. The download continues on the Models page.',
};

/** The one sentence that says what is happening, or how the job ended and where. */
export function headline(job: ActiveJobState): string {
  const { total, index, done } = iterations(job);
  const noun = itemNoun(job);
  const phase = jobPhase(job);
  const generating = phase === 'generate';
  const tone = jobTone(job);
  if (tone === 'failed') {
    if (!generating) return `Failed ${endedPhaseWords(job, phase)}`;
    return total > 1 ? `Failed on ${noun} ${index + 1} of ${total}` : `The ${noun} failed`;
  }
  if (tone === 'stopped') {
    if (phase === 'queue' && job.message.startsWith('Removed')) return 'Removed from the queue';
    if (job.downloadStop) {
      if (phase === 'enhance') return 'Stopped while downloading the prompt enhancer';
      return job.download?.role === 'matte' ? 'Stopped while downloading background removal' : 'Stopped while downloading the model';
    }
    if (!generating) return `Stopped ${endedPhaseWords(job, phase)}`;
    const chain = job.videoPart ?? null;
    if (chain && total === 1) return chain.finished >= chain.part ? `Stopped after part ${chain.finished} of ${chain.parts}` : `Stopped in part ${chain.part} of ${chain.parts}`;
    return total > 1 ? `Stopped after ${done} of ${total} ${noun}s` : 'Stopped';
  }
  if (tone === 'unknown') return 'Lost track of this job';
  if (tone === 'completed') return total > 1 ? `Finished ${total} ${noun}s` : 'Finished';
  if (tone === 'stale') return 'Reconnecting…';
  if (tone === 'paused') {
    if (job.review) return 'Waiting for your review';
    if (!generating) return phase === 'enhance' ? (isIdeaSettings(job.settings) ? 'Paused while writing prompts' : 'Paused while enhancing prompts') : 'Paused';
    if (total === 1) return 'Paused';
    return job.itemFinished ? `Paused after ${noun} ${index + 1} of ${total}` : `Paused before ${noun} ${index + 1} of ${total}`;
  }
  if (isVoiceDesignJob(job)) return voiceDesignLine(job);
  if (phase === 'queue') return 'Waiting to start';
  if (phase === 'enhance') {
    if (job.download?.role === 'enhancer') return 'Downloading the prompt enhancer';
    const rewrite = enhanceProgress(job);
    if (!rewrite) return 'Loading the prompt enhancer';
    return `${isIdeaSettings(job.settings) ? 'Writing' : 'Enhancing'} prompt ${rewrite.current} of ${rewrite.total}`;
  }
  if (phase === 'load') {
    if (job.download?.role === 'matte') return 'Downloading background removal';
    // A background removal loads its models inside the run: past the download, setup is just the job starting.
    if (isCutoutJob(job)) return 'Removing background';
    if (job.download?.role === 'model' || job.loadPhase === 'downloading') return `Downloading ${job.model_label || job.model}`;
    if (job.loadPhase === 'building') return `Building ${job.model_label || job.model}`;
    return job.loadQuant ? 'Preparing the model' : 'Loading the model';
  }
  if (job.workflow === 'upscale') return isVideo(job) ? 'Upscaling video' : 'Upscaling';
  if (isHdrJob(job)) return 'Making HDR video';
  if (isCutoutJob(job)) return 'Removing background';
  if (isAudioJob(job)) return total > 1 ? `Take ${index + 1} of ${total}` : 'Making the take';
  const verb = job.stageName === 'upscale' && !job.itemFinished ? 'Upscaling' : 'Generating';
  return total > 1 ? `${verb} ${noun} ${index + 1} of ${total}` : `${verb} ${noun}`;
}

/** What the Job card's badges say of the prompt: `enhanced` for a rewritten prompt, `skipped` for one that was not (an idea job's are written, or not). */
export function enhanceBadgeLabels(job: Pick<ActiveJobState, 'settings'>): { enhanced: string; skipped: string } {
  return isIdeaSettings(job.settings) ? { enhanced: 'From idea', skipped: 'Not written' } : { enhanced: 'Enhanced', skipped: 'Not enhanced' };
}

/** The rewrite being worked on (1-based) while prompts are enhanced. */
export function enhanceProgress(job: ActiveJobState): { current: number; done: number; total: number } | null {
  if (job.stageName !== 'enhancing_prompts' || !(job.totalSteps > 0)) return null;
  const done = Math.max(0, Math.min(job.totalSteps, job.currentStep));
  return { current: Math.min(job.totalSteps, done + 1), done, total: job.totalSteps };
}

function supports(job: ActiveJobState, action: JobControlAction): boolean {
  const controls = job.supported_controls ?? [];
  return controls.includes(action) || (action === 'quit' && controls.includes('cancel'));
}

/**
 * Controls the server honours right now, split by scope.
 *
 * Pause waits for the current image or video (or rewrite) and is queued during model load; Skip interrupts the current
 * image, video or rewrite; Repeat waits for the current image or video. A queued job offers only Cancel; a paused one only Resume and Cancel.
 */
export function jobControls(job: ActiveJobState): JobControls {
  if (!isActive(job)) return { job: [], item: [] };
  if (job.review) return { job: supports(job, 'quit') ? ['quit'] : [], item: [] };
  const phase = jobPhase(job);
  const started = job.status !== 'queued' && phase !== 'queue';
  const jobScope: JobControlAction[] = [];
  if (isPaused(job)) {
    if (supports(job, 'resume')) jobScope.push('resume');
  } else if (started && supports(job, 'pause')) {
    jobScope.push('pause');
  }
  if (supports(job, 'quit')) jobScope.push('quit');

  const item: JobControlAction[] = [];
  if (started && !isPaused(job)) {
    if (phase === 'enhance' && enhanceProgress(job) && supports(job, 'next')) item.push('next');
    if (phase === 'generate') {
      if (iterations(job).total > 1 && supports(job, 'next')) item.push('next');
      if (supports(job, 'repeat')) item.push('repeat');
    }
  }
  return { job: jobScope, item };
}

/** Whether the job is waiting for the user to approve, retake or discard a small render. */
export function isReviewing(job: ActiveJobState | null | undefined): boolean {
  return !!job && isActive(job) && !!job.review;
}

/** The decisions the user can make now about the render under review, in display order; empty outside a review. */
export function reviewDecisions(job: ActiveJobState): ('approve' | 'retake' | 'discard')[] {
  if (!isReviewing(job)) return [];
  return (['approve', 'retake', 'discard'] as const).filter((action) => supports(job, action));
}

/** Which parts a scene edit reaches: "Parts 14–16", "Part 16", or '' for a single clip. A retake changes its own part and every later one; an approval, the later ones only. */
export function reviewSceneScope(kind: 'retake' | 'next', videoPart: { part: number; parts: number } | null | undefined): string {
  if (!videoPart || videoPart.parts <= 1) return '';
  const first = kind === 'retake' ? videoPart.part : videoPart.part + 1;
  return first >= videoPart.parts ? `Part ${videoPart.parts}` : `Parts ${first}–${videoPart.parts}`;
}

/** Pixel size of a render, as shown in the review line. */
export interface ReviewSize {
  width: number;
  height: number;
}

/** The factor an image job upscales by, read from the settings it was submitted with. */
export function reviewFactor(job: ActiveJobState): number | null {
  const value = job.settings?.upscale;
  const factor = Number(Array.isArray(value) ? value[0] : value);
  return Number.isFinite(factor) && factor > 0 ? factor : null;
}

/** The video under review, served by the job's review route; null for an image, whose render is the job preview. */
export function reviewVideoUrl(job: ActiveJobState): string | null {
  if (!isReviewing(job) || !isVideo(job)) return null;
  return jobReviewUrl(job.job_id, job.review?.version ?? 0);
}

/** Whether the video under review keeps its sound: when the job was submitted with Audio on, or to follow an audio track. */
export function reviewHasSound(job: ActiveJobState): boolean {
  if (!job.settings) return false;
  if (job.settings.audio !== undefined && checked(job.settings, 'audio')) return true;
  // A track is a path (a saved job's settings) or an upload (the form's, which a live job mirrors).
  const settings = job.settings;
  return ['audio_track_path', 'audio_track_file'].some((key) => values(settings, key).some((name) => name.trim() !== ''));
}

/** Where a video's review is: `Part 2 of 3`, `Video 2 of 4` or both; empty for one clip, whose review needs no place. */
function videoReviewLine(job: ActiveJobState): string {
  const chain = job.videoPart && job.videoPart.parts > 1 ? job.videoPart : null;
  const { total } = iterations(job);
  const video = total > 1 ? `Video ${job.review?.iteration ?? iterations(job).index + 1} of ${total}` : null;
  return [video, chain ? `Part ${chain.part} of ${chain.parts}` : null].filter((part) => part !== null).join(' · ');
}

/**
 * The line under the render being reviewed. An image's: its position in the job, then the small size and the size it upscales to.
 * A video's: where it is in the batch and in its parts, or nothing for one clip.
 *
 * A size that is not known yet is left out, so the line never shows a guess.
 */
export function reviewLine(job: ActiveJobState, size: ReviewSize | null): string {
  if (isVideo(job)) return videoReviewLine(job);
  const review = `Review ${job.review?.iteration ?? iterations(job).index + 1} of ${iterations(job).total}`;
  if (!size || !(size.width > 0) || !(size.height > 0)) return review;
  const factor = reviewFactor(job);
  const small = `${size.width}×${size.height}`;
  return factor ? `${review} · ${small} → ${size.width * factor}×${size.height * factor}` : `${review} · ${small}`;
}

/** The browser tab title: the review marker first while a render waits, otherwise the base title. */
export function documentTitle(base: string, reviewing: boolean): string {
  return reviewing ? `⏸ Review · ${base}` : base;
}

function generateLabel(job: ActiveJobState): string {
  if (job.workflow === 'upscale') return 'Upscale';
  if (isHdrJob(job)) return 'Convert to HDR';
  if (isCutoutJob(job)) return 'Remove background';
  if (isVoiceDesignJob(job)) return 'Make voices';
  return isVideo(job) ? 'Generate video' : 'Generate';
}

/** The run log's rows in server order: queued, prompt enhancement (only when the job rewrites prompts), model load, generation. */
export function phaseRows(job: ActiveJobState): PhaseRow[] {
  const phase = jobPhase(job);
  const order: JobPhase[] = ['queue', 'enhance', 'load', 'generate'];
  const at = order.indexOf(phase);
  const active = isActive(job);
  const enhances = (job.enhanceTotal ?? 0) > 0;
  const { total } = iterations(job);
  const endedStatus: PhaseRowStatus = job.status === 'failed' ? 'failed' : job.status === 'unknown' ? 'unknown' : job.status === 'completed' ? 'done' : 'stopped';
  const rows: PhaseRow[] = [];
  for (const [position, key] of order.entries()) {
    // Only a job that rewrites prompts has an enhancement step; a job on a file never does.
    if (key === 'enhance' && (isFileJob(job) || (!enhances && phase !== 'enhance'))) continue;
    // An HDR copy loads no model.
    if (key === 'load' && isHdrJob(job)) continue;
    // A background removal has a setup row only for its download: its models load inside the run.
    if (key === 'load' && isCutoutJob(job) && !hasMatteDownload(job)) continue;
    let status: PhaseRowStatus;
    if (key === 'enhance' && !enhances && position !== at) status = 'skipped';
    else if (position < at) status = 'done';
    else if (position > at) status = 'pending';
    else status = active ? (isPaused(job) ? 'paused' : 'current') : endedStatus;
    rows.push({
      key,
      label: key === 'queue' ? 'Queued' : key === 'enhance' ? (isIdeaSettings(job.settings) ? 'Write prompts' : 'Enhance prompts') : key === 'load' ? loadLabel(job) : generateLabel(job),
      detail: rowDetail(job, key, status, total),
      status,
      secs: status === 'pending' || status === 'skipped' || status === 'current' || status === 'paused' ? undefined : phaseSeconds(job.phaseMarks, key),
      startedAt: status === 'current' || status === 'paused' ? job.phaseMarks?.[key]?.start : undefined,
    });
  }
  return rows;
}

/** The explanation under the model-load row: what the load is doing and why it only happens the first time. */
export function loadBody(job: ActiveJobState): string {
  if (isCutoutJob(job)) return 'Cutting out the subject.';
  if (job.loadPhase === 'downloading') return 'Downloading the model files. Only the first time; later upscales start from the saved copy.';
  if (job.loadPhase === 'building') return 'Converting the model files for this machine. Only the first time you use this model.';
  if (job.loadQuant && job.loadReplacesDownload) return 'Saving an 8-bit copy and removing the downloaded files to save disk. Only the first time.';
  if (job.loadQuant) return 'Saving a quantized copy so later jobs load in seconds. Only the first time you use this model.';
  return `Loading ${job.model_label || job.model} into memory.`;
}

/** Whether a background removal downloaded its models: the download is live, or its mark stays after the download ended. */
function hasMatteDownload(job: ActiveJobState): boolean {
  return job.phaseMarks?.load?.start !== undefined || job.download?.role === 'matte';
}

function loadLabel(job: ActiveJobState): string {
  if (job.download?.role === 'matte' || isCutoutJob(job)) return downloadLabel('matte');
  if (job.loadPhase === 'downloading' || job.download?.role === 'model') return 'Download model';
  if (job.loadPhase === 'building') return 'Build model';
  return job.loadQuant ? 'Prepare model' : 'Load model';
}

function rowDetail(job: ActiveJobState, key: JobPhase, status: PhaseRowStatus, total: number): string {
  if (status === 'pending' && !isActive(job)) return 'Not started';
  if (key === 'enhance') {
    if (status === 'skipped') return 'Off';
    const rewrite = enhanceProgress(job);
    if (rewrite && status !== 'done') return `${rewrite.done} of ${rewrite.total} ${isIdeaSettings(job.settings) ? 'written' : 'rewritten'}`;
    return job.enhanceTotal ? `${job.enhanceTotal} prompt${job.enhanceTotal === 1 ? '' : 's'}` : '';
  }
  if (key === 'load') {
    if (job.download?.role === 'matte' || isCutoutJob(job)) return '';
    if (job.loadPhase === 'building') return 'first use only';
    return job.loadQuant ? `q${job.loadQuant} copy · first use only` : job.model_label || job.model;
  }
  if (key === 'generate' && isVoiceDesignJob(job)) return `${iterations(job).done} of ${total}`;
  if (key === 'generate') return total > 1 ? `${total} ${itemNoun(job)}s` : '';
  return '';
}

/** The folded "Ready" line once generation runs: each setup phase and how long it took, and `warn`, the warning that goes first when the enhancer failed for this item (null when it did not). */
export function readySummary(job: ActiveJobState): { parts: string[]; secs: number | undefined; warn: string | null } {
  const parts: string[] = [];
  let secs: number | undefined = 0;
  const add = (phase: JobPhase, label: string): void => {
    const took = phaseSeconds(job.phaseMarks, phase);
    parts.push(took === undefined ? label : `${label} ${formatClock(took)}`);
    secs = took === undefined || secs === undefined ? undefined : secs + took;
  };
  add('queue', 'queued');
  // The enhancer failing for this image takes the enhancement's place in the line.
  // An idea has no prompt of its own to fall back on: its item is not made.
  const warn = job.enhanceStatus === 'failed' ? (isIdeaSettings(job.settings) ? 'prompt not written, not made' : 'enhancer failed, original prompt used') : null;
  if ((job.enhanceTotal ?? 0) > 0 && warn === null) add('enhance', `${job.enhanceTotal} prompt${job.enhanceTotal === 1 ? '' : 's'} ${isIdeaSettings(job.settings) ? 'written' : 'enhanced'}`);
  if (isCutoutJob(job)) {
    if (hasMatteDownload(job)) add('load', 'downloaded');
  } else if (!isHdrJob(job)) add('load', job.loadQuant ? 'model prepared' : 'model loaded');
  return { parts, secs, warn };
}

/** The label over an audio take's text: the field's name, since the title counts the takes, or which take comes next when paused between two. */
function audioPositionLabel(job: ActiveJobState): string {
  const { total, index } = iterations(job);
  if (total > 1 && isPaused(job) && job.itemFinished) return `Next: take ${Math.min(total - 1, index + 1) + 1} of ${total}`;
  return AUDIO_FIELD_LABELS[job.workflow as AudioWorkflow] ?? 'Prompt';
}

/** Where the current item sits in the batch, or what runs next when paused between items. */
export function positionLabel(job: ActiveJobState): string {
  if (isFileJob(job)) return 'Source prompt';
  if (isVoiceDesignJob(job)) return 'Description';
  if (isAudioJob(job)) return audioPositionLabel(job);
  const perRun = promptsPerRun(job);
  const runs = Math.max(1, Math.floor(job.runs || 1));
  const { total, index } = iterations(job);
  if (total === 1) return 'Prompt';
  const next = isPaused(job) && job.itemFinished;
  const position = Math.min(total - 1, index + (next ? 1 : 0));
  const parts: string[] = [];
  if (perRun > 1) parts.push(`prompt ${(position % perRun) + 1} of ${perRun}`);
  if (runs > 1) parts.push(`run ${Math.floor(position / perRun) + 1} of ${runs}`);
  const text = parts.join(' · ');
  return next ? `Next: ${text}` : text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * The estimate for the rest of the job, or why there is none yet. Single-item jobs never get one, except a video upscale,
 * whose one item reports the time left from its batches (or steps) and has none once the last one is done.
 */
export function etaLabel(job: ActiveJobState): string {
  if (!isActive(job) || isPaused(job) || jobPhase(job) !== 'generate' || job.connection === 'reconnecting') return '';
  const batches = isVideoUpscale(job);
  if (iterations(job).total < 2 && !batches) return '';
  if (job.remaining > 0) return timeLeft(job.remaining);
  if (batches) return job.totalSteps > 0 && job.currentStep >= job.totalSteps ? '' : `Estimate after the first ${countsBatches(job) ? 'batch' : 'step'}`;
  return `Estimate after the first ${itemNoun(job)}`;
}

export function timeLeft(secs: number): string {
  if (secs < 60) return 'Under a minute left';
  const minutes = Math.round(secs / 60);
  if (minutes < 60) return `About ${minutes} min left`;
  return `About ${Math.floor(minutes / 60)} h ${minutes % 60} min left`;
}

/** How the job ended, and what it saved. Null while it runs. */
export function outcome(job: ActiveJobState): { text: string; error: boolean; saved: string } | null {
  if (isActive(job)) return null;
  const { total, done } = iterations(job);
  const saved = job.outputs.length;
  const failedItem = job.status === 'failed' && jobPhase(job) === 'generate' ? 1 : 0;
  const notRun = Math.max(0, total - Math.max(done, saved) - failedItem);
  let text = job.message;
  if (job.status === 'cancelled' && !job.message.startsWith('Removed')) text = DOWNLOAD_STOP_TEXT[job.downloadStop ?? ''] ?? 'You stopped the job.';
  if (job.status === 'unknown') text = 'The server restarted and no longer has this job.';
  if (isVoiceDesignJob(job)) return { text, error: job.status === 'failed', saved: done === 0 ? 'No voices made' : `${done} of ${total} voices made` };
  const chain = job.videoPart && job.status !== 'completed' && job.videoPart.finished > 0 ? job.videoPart : null;
  const savedText = saved === 0 ? 'Nothing saved' : total > 1 ? `${saved} of ${total} saved to the Gallery` : chain ? `Saved to the Gallery · ${chain.finished} of ${chain.parts} parts` : 'Saved to the Gallery';
  return { text, error: job.status === 'failed', saved: total > 1 && notRun > 0 ? `${savedText} · ${notRun} not run` : savedText };
}

/** The failure toast: the server's reason when the job has one, else the plain text; notes that the next queued job starts. */
export function failureToastText(reason: string | null | undefined, hasQueued: boolean): string {
  const trimmed = reason?.trim() ?? '';
  const text = trimmed && trimmed !== GENERIC_FAILURE_MESSAGE ? trimmed : '';
  if (!text) return hasQueued ? 'Generation failed. Starting the next queued job.' : 'Generation failed';
  if (!hasQueued) return `Generation failed: ${text}`;
  return `Generation failed: ${text}${/[.!?…]$/.test(text) ? '' : '.'} Starting the next queued job.`;
}
