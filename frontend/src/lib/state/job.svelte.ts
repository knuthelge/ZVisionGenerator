import type { ActiveJobState, AudioProgressEvent, EnhanceStatus, JobContext, JobReview, JobSnapshot, GalleryAsset, MemoryReading, MovedAsset, StepEvent, SSEEvent } from '$lib/types';
import { connectJobSSE } from '$lib/api/sse';
import type { SSESubscription } from '$lib/api/sse';
import { ApiError } from '$lib/api/client';
import { cancelJob, clearQueue, getJobSnapshot, jobPreviewUrl, listJobs } from '$lib/api/workspace';
import { clearActiveJobId, readActiveJobId, writeActiveJobId } from './activeJobStorage';
import { downloadFromEvent, downloadStopFromEvent, initialPhase, trackJobEvent } from './jobPhases';
import { downloadLine, partLabel } from './downloadProgress';
import { GENERIC_FAILURE_MESSAGE, isSteppedStage } from './jobView';
import { isIdeaSettings } from './jobSettings';

let _job = $state<ActiveJobState | null>(null);
// Generation jobs waiting behind the active one, oldest first (from the server; shared by every tab).
let _queued = $state<JobSnapshot[]>([]);
// Only the newest job-list request applies, so a slow older response cannot undo a newer one.
let _listRequest = 0;
// Event id the reconnect snapshot was taken at: replayed SSE history up to it must not change the live preview,
// which the snapshot already reflects.
let _previewEventFloor = 0;
// Highest event id received on the current job's stream; a reattach asks the server only for the events after it.
let _lastEventId = 0;
let _subscription: SSESubscription | null = null;
// Consecutive stream-loss recoveries for the current job; reset whenever an event arrives.
let _recoveryAttempts = 0;
let _recoveryTimer: ReturnType<typeof setTimeout> | null = null;

const RECOVERY_BASE_DELAY_MS = 1000;
const RECOVERY_MAX_DELAY_MS = 30000;
/** How often a visible tab re-reads the job list while jobs are active, and while idle. */
export const QUEUE_SYNC_ACTIVE_MS = 4000;
export const QUEUE_SYNC_IDLE_MS = 15000;
/** `reason` of a `job_cancelled` event for a job removed from the queue before it started. */
const REMOVED_REASON = 'removed';
const PAUSED_MESSAGE = 'Job paused. Resume to continue.';
const REVIEW_MESSAGE = 'Waiting for your review.';

export type JobLifecycleCallbacks = {
  onComplete?: (outputs: GalleryAsset[]) => void | Promise<void>;
  onFailed?: () => void | Promise<void>;
  onCancelled?: () => void | Promise<void>;
  /** The server no longer knows the job (pruned after finishing, or restarted); its outcome is unknown. */
  onLost?: (outputs: GalleryAsset[]) => void | Promise<void>;
};

type ReconnectJobOptions = {
  snapshot?: JobSnapshot | null;
};

type LifecycleRegistration = {
  callbacks: JobLifecycleCallbacks;
};

const _lifecycleSubscribers = new Set<LifecycleRegistration>();

function eventFieldNumber(event: Record<string, unknown> | null | undefined, key: string): number {
  const value = event?.[key];
  return typeof value === 'number' ? value : 0;
}

function eventFieldString(event: Record<string, unknown> | null | undefined, key: string): string {
  const value = event?.[key];
  return typeof value === 'string' ? value : '';
}

/** The `version` a video review pause carries, as a field to spread into a `JobReview`; empty when the pause has none (an image review). */
function reviewVersion(version: unknown): { version?: number } {
  return typeof version === 'number' && Number.isFinite(version) ? { version } : {};
}

/** The fields only a video's review carries, as fields to spread into a `JobReview`; empty for an image's. */
function reviewVideoFields(value: { prompt?: unknown; start?: unknown; discard_label?: unknown; next_prompt?: unknown; scene?: unknown }): Pick<JobReview, 'prompt' | 'start' | 'discard_label' | 'next_prompt' | 'scene'> {
  return {
    ...(typeof value.prompt === 'string' ? { prompt: value.prompt } : {}),
    ...(typeof value.start === 'number' && Number.isFinite(value.start) ? { start: value.start } : {}),
    ...(typeof value.discard_label === 'string' ? { discard_label: value.discard_label } : {}),
    ...(typeof value.next_prompt === 'string' ? { next_prompt: value.next_prompt } : {}),
    ...(typeof value.scene === 'string' ? { scene: value.scene } : {}),
  };
}

/** The review a `job_paused` event starts; null for a plain pause. */
function eventReview(event: Record<string, unknown> | null | undefined): JobReview | null {
  const value = event?.review;
  if (!value || typeof value !== 'object') return null;
  const iteration = (value as { iteration?: unknown }).iteration;
  const attempt = (value as { attempt?: unknown }).attempt;
  return {
    iteration: typeof iteration === 'number' && Number.isFinite(iteration) ? iteration : 0,
    attempt: typeof attempt === 'number' && Number.isFinite(attempt) ? attempt : 1,
    ...reviewVersion((value as { version?: unknown }).version),
    ...reviewVideoFields(value),
  };
}

/** A memory reading the server sent; null when it sent none or something that is not an object. */
function memoryReading(value: unknown): MemoryReading | null {
  return value && typeof value === 'object' ? (value as MemoryReading) : null;
}

const ENHANCE_STATUSES: ReadonlySet<string> = new Set(['off', 'enhanced', 'failed', 'skipped']);

function eventEnhanceStatus(event: Record<string, unknown> | null | undefined): EnhanceStatus | undefined {
  const value = event?.enhance_status;
  return typeof value === 'string' && ENHANCE_STATUSES.has(value) ? (value as EnhanceStatus) : undefined;
}

function promptProgress(event: Record<string, unknown> | null | undefined): Partial<ActiveJobState> {
  const runs = eventFieldNumber(event, 'total_runs');
  const total = eventFieldNumber(event, 'total_iterations');
  const iteration = eventFieldNumber(event, 'ran_iterations');
  const count = total / runs;
  const progress: Partial<ActiveJobState> = {};
  // Iterations span all YAML groups; prompt_index is only local to one group.
  if (Number.isInteger(count) && count > 0 && Number.isInteger(iteration) && iteration > 0 && iteration <= total) {
    progress.promptCount = count;
    progress.promptNumber = ((iteration - 1) % count) + 1;
  }
  if (typeof event?.prompt === 'string') progress.prompt = event.prompt;
  if (typeof event?.enhanced_prompt === 'string') progress.enhancedPrompt = event.enhanced_prompt;
  const enhanceStatus = eventEnhanceStatus(event);
  if (enhanceStatus) progress.enhanceStatus = enhanceStatus;
  if (typeof event?.run_index === 'number') progress.batchIndex = event.run_index;
  return progress;
}

/** The progress of an audio take an `audio_progress` event reports; a count that is missing reads as unknown (`total`) or the first (`part`). */
function audioProgressOf(event: AudioProgressEvent): NonNullable<ActiveJobState['audio']> {
  const total = event.total;
  return {
    phase: event.phase,
    step: typeof event.step === 'number' ? event.step : 0,
    total: typeof total === 'number' && total > 0 ? total : null,
    part: typeof event.part === 'number' && event.part > 0 ? event.part : 1,
    parts: typeof event.n_parts === 'number' && event.n_parts > 0 ? event.n_parts : 1,
  };
}

/**
 * The part a video made in parts is in, from an event that carries `part` and `n_parts` (`workflow_started`, step events and `part_finished`); `finished` is how
 * many parts are done. A job made in one go sends neither field and keeps no `videoPart`. The first part's `workflow_started` begins a new chain (the next
 * video of a batch), so it counts none finished. A step or start event counts the parts before its own as done; `part_finished` counts its own too, and never
 * moves the part shown back.
 */
function chainProgress(job: ActiveJobState, { part = 0, n_parts: parts = 0 }: { part?: number; n_parts?: number }, kind: 'step' | 'start' | 'finished' = 'step'): Pick<ActiveJobState, 'videoPart'> | Record<string, never> {
  if (parts < 2 || part < 1 || part > parts) return {};
  const before = job.videoPart && job.videoPart.parts === parts ? job.videoPart.finished : 0;
  const finished = kind === 'start' && part === 1 ? 0 : Math.min(Math.max(before, kind === 'finished' ? part : part - 1), parts);
  return { videoPart: { part: kind === 'finished' ? Math.max(part, job.videoPart?.part ?? 0) : part, parts, finished } };
}

/** @param idea The job writes its prompts from an idea: the rewrite lines say "write" and a failed one says its item won't be made. */
function statusMessageForEvent(type: string | undefined, event: Record<string, unknown> | null | undefined, idea = false): string {
  if (type === 'model_loading') {
    const model = eventFieldString(event, 'model');
    const phase = eventFieldString(event, 'phase');
    if (phase === 'downloading') return `Downloading ${model || 'the model'} (first use only)...`;
    if (phase === 'building') return `Building ${model || 'the model'}: downloading and converting its files (first use only)...`;
    if (phase === 'saving_quant') {
      const bits = eventFieldNumber(event, 'quantize');
      if (event?.replaces_download === true) return `Saving a q${bits} copy of ${model || 'the model'} and removing the download to save disk (first use only)...`;
      return `Saving a q${bits} copy of ${model || 'the model'} for faster loading (first use only)...`;
    }
    return `Loading ${model || 'model'}...`;
  }
  if (type === 'model_downloading') {
    const download = downloadFromEvent(event);
    if (!download) return '';
    const subject = download.role === 'enhancer' ? 'the prompt enhancer' : download.role === 'matte' ? 'background removal' : download.model || 'the model';
    const part = partLabel(download);
    return `Downloading ${subject}${part ? ` (${part})` : ''}: ${downloadLine(download)}`;
  }
  if (type === 'batch_started') {
    return 'Starting generation...';
  }
  if (type === 'job_started') {
    return 'Starting...';
  }
  if (type === 'enhancer_loading') {
    const phase = eventFieldString(event, 'phase');
    if (phase === 'downloading') return 'Downloading prompt enhancer (first use only)...';
    if (phase === 'describing') return 'Looking at the images...';
    if (phase === 'cpu') return 'Prompt enhancer runs on the CPU (no GPU found); each prompt may take a few minutes.';
    return 'Loading prompt enhancer...';
  }
  if (type === 'prompt_enhanced') {
    return idea ? 'Prompt written.' : 'Prompt enhanced.';
  }
  if (type === 'prompts_enhancing') {
    if (idea) return `Writing prompt ${eventFieldNumber(event, 'index')} of ${eventFieldNumber(event, 'total')}...`;
    return `Enhancing prompt ${eventFieldNumber(event, 'index')} of ${eventFieldNumber(event, 'total')}...`;
  }
  if (type === 'prompt_enhance_failed') {
    if (idea) return `Could not write prompt ${eventFieldNumber(event, 'index')} of ${eventFieldNumber(event, 'total')}; that ${eventFieldString(event, 'mode') === 'video' ? 'clip' : 'image'} won't be made.`;
    return `Could not enhance prompt ${eventFieldNumber(event, 'index')} of ${eventFieldNumber(event, 'total')}; it uses the original prompt.`;
  }
  if (type === 'workflow_stage_started') {
    const name = eventFieldString(event, 'stage_name');
    if (name === 'matte') return 'Removing background.';
    return name ? `Running ${name.replaceAll('_', ' ')}.` : 'Running workflow.';
  }
  if (type === 'workflow_stage_completed') {
    const name = eventFieldString(event, 'stage_name');
    return name ? `Finished ${name.replaceAll('_', ' ')}.` : 'Stage complete.';
  }
  if (type === 'generation_finished') {
    const status = eventFieldString(event, 'status');
    const filename = eventFieldString(event, 'filename');
    if (status === 'success') return filename ? `Wrote ${filename}.` : 'Generation finished.';
    if (status === 'failed') return filename ? `Generation failed for ${filename}.` : 'Generation failed.';
    if (status === 'skipped') return filename ? `Skipped ${filename}.` : 'Generation skipped.';
    return 'Generation finished.';
  }
  if (type === 'batch_completed') {
    const completed = eventFieldNumber(event, 'completed_iterations');
    const total = eventFieldNumber(event, 'total_iterations');
    return total > 0 ? `Batch completed: ${completed} of ${total} iterations.` : 'Batch completed.';
  }
  return '';
}

function previewUrlFor(jobId: string, version: number | undefined): string | null {
  return typeof version === 'number' && version > 0 ? jobPreviewUrl(jobId, version) : null;
}

function isReplayedBeforeSnapshot(event: Record<string, unknown>): boolean {
  return _previewEventFloor > 0 && eventFieldNumber(event, 'event_id') <= _previewEventFloor;
}

// Outputs the user deleted during this job; later events (e.g. the terminal output list) must not bring them back.
const _removedOutputIds = new Set<string>();

// Outputs the user moved to another project during this job, by the ID they had. The server's record of the job keeps
// that old ID, so every later list it sends (the terminal output list, a snapshot after a reload) is read through this.
const _movedOutputs = new Map<string, GalleryAsset>();

// Outputs the user starred or unstarred during this job, by the ID they have now. The server's record of the job keeps the
// star the output was made with, so every later list it sends is read through this.
const _starredOutputs = new Map<string, boolean>();

// Outputs the user adjusted with Replace during this job, by the ID they have now. The server's record of the job keeps
// the output as it was made (its old picture URL and size), so every later list it sends is read through this.
const _replacedOutputs = new Map<string, GalleryAsset>();

/** Drop duplicate outputs and outputs the user deleted, show a moved output as the asset it now is, show a replaced one as the file it now is, and carry the user's stars. */
function dedupeOutputs(outputs: GalleryAsset[]): GalleryAsset[] {
  const seen = new Set<string>();
  return outputs.flatMap((output) => {
    const current = _movedOutputs.get(output.id) ?? output;
    const moved = _replacedOutputs.get(current.id) ?? current;
    if (seen.has(moved.id) || _removedOutputIds.has(moved.id)) return [];
    seen.add(moved.id);
    const starred = _starredOutputs.get(moved.id);
    return [starred === undefined || (moved.starred ?? false) === starred ? moved : { ...moved, starred }];
  });
}

function isGalleryAsset(value: unknown): value is GalleryAsset {
  if (!value || typeof value !== 'object') return false;
  const asset = value as Partial<GalleryAsset>;
  return typeof asset.id === 'string' && asset.id.length > 0
    && typeof asset.url === 'string'
    && typeof asset.thumbnail_url === 'string'
    && typeof asset.filename === 'string'
    && (asset.media_type === 'image' || asset.media_type === 'video' || asset.media_type === 'audio');
}

function validTerminalOutputs(value: unknown): GalleryAsset[] | null {
  if (!Array.isArray(value) || !value.every(isGalleryAsset)) return null;
  return dedupeOutputs(value);
}

function makeInitialJobState(ctx: JobContext): ActiveJobState {
  return {
    ...ctx,
    inputs: ctx.inputs ?? [],
    status: ctx.queue_position ? 'queued' : 'running',
    currentStep: 0,
    totalSteps: 0,
    elapsed: 0,
    remaining: 0,
    stageName: '',
    stageIndex: 0,
    batchLabel: '',
    batchIndex: 0,
    paused: false,
    review: null,
    message: 'Waiting for worker allocation...',
    outputs: [],
    previewUrl: null,
    memory: null,
    ...initialPhase('queued', ctx.created_at),
    connection: 'live',
  };
}

function makeJobStateFromSnapshot(snapshot: JobSnapshot): ActiveJobState {
  const lastEvent = snapshot.last_event ?? null;
  const isPaused = snapshot.paused || snapshot.status === 'paused';
  const review = isPaused && snapshot.review ? { iteration: snapshot.review.iteration, attempt: snapshot.review.attempt ?? 1, ...reviewVersion(snapshot.review.version), ...reviewVideoFields(snapshot.review) } : null;
  const batchIndex = eventFieldNumber(lastEvent, 'run_index');
  const completedIterations = eventFieldNumber(lastEvent, 'completed_iterations');
  const totalIterations = eventFieldNumber(lastEvent, 'total_iterations');
  const batchLabel = lastEvent?.type === 'batch_completed' && totalIterations > 0
    ? `${completedIterations} / ${totalIterations} iterations`
    : '';
  const statusMessage = statusMessageForEvent(typeof lastEvent?.type === 'string' ? lastEvent.type : undefined, lastEvent, isIdeaSettings(snapshot.settings));
  const download = lastEvent?.type === 'model_downloading' ? downloadFromEvent(lastEvent) : null;
  return {
    job_id: snapshot.job_id ?? snapshot.id,
    id: snapshot.id,
    workflow: snapshot.workflow,
    media_type: snapshot.media_type,
    upscale_method: snapshot.upscale_method,
    prompt: snapshot.prompt,
    model: snapshot.model,
    model_label: snapshot.model_label,
    runs: snapshot.runs,
    meta: snapshot.meta,
    width: snapshot.width,
    height: snapshot.height,
    created_at: String(snapshot.created_at),
    supported_controls: snapshot.supported_controls ?? [],
    notices: snapshot.notices ?? [],
    inputs: snapshot.inputs ?? [],
    settings: snapshot.settings,
    save_project: snapshot.save_project,
    status: snapshot.status,
    currentStep: eventFieldNumber(lastEvent, 'current_step'),
    totalSteps: eventFieldNumber(lastEvent, 'total_steps'),
    elapsed: eventFieldNumber(lastEvent, 'elapsed_secs'),
    remaining: eventFieldNumber(lastEvent, 'eta_secs'),
    stageName: eventFieldString(lastEvent, 'workflow_stage_name'),
    stageIndex: eventFieldNumber(lastEvent, 'workflow_stage_index'),
    batchLabel,
    batchIndex,
    paused: isPaused,
    review,
    message: review ? REVIEW_MESSAGE : isPaused ? PAUSED_MESSAGE : (statusMessage || 'Reconnected to active job.'),
    ...promptProgress(lastEvent),
    outputs: dedupeOutputs(snapshot.outputs ?? []),
    previewUrl: previewUrlFor(snapshot.job_id ?? snapshot.id, snapshot.preview_version),
    ...(snapshot.part_version ? { partVersion: snapshot.part_version } : {}),
    memory: memoryReading(snapshot.memory),
    ...initialPhase(snapshot.status, snapshot.created_at, lastEvent),
    ...(download ? { download } : {}),
    connection: 'live',
  };
}

/** The server's reason for a failure, from a `job_failed` event or snapshot; a generic line when it gave none. */
function failureMessage(event: Record<string, unknown> | null | undefined): string {
  return eventFieldString(event, 'message').trim() || GENERIC_FAILURE_MESSAGE;
}

/** Apply the phase, timing and queued-control bookkeeping every event carries. */
function track(type: string, event: unknown): void {
  if (!_job) return;
  _job = trackJobEvent(_job, type, event as Record<string, unknown>, Date.now());
  _lastEventId = Math.max(_lastEventId, eventFieldNumber(event as Record<string, unknown>, 'event_id'));
}

function isTerminalStatus(status: string): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled' || status === 'unknown';
}

function cancelRecovery(): void {
  if (_recoveryTimer !== null) clearTimeout(_recoveryTimer);
  _recoveryTimer = null;
  _recoveryAttempts = 0;
}

function closeSubscription(): void {
  if (_recoveryTimer !== null) clearTimeout(_recoveryTimer);
  _recoveryTimer = null;
  const subscription = _subscription;
  _subscription = null;
  subscription?.close();
}

function connectSnapshot(snapshot: JobSnapshot): true {
  _job = makeJobStateFromSnapshot(snapshot);
  _previewEventFloor = eventFieldNumber(snapshot.last_event, 'event_id');
  // The snapshot path rebuilds phase state from the full history, so the stream replays from the start.
  _lastEventId = 0;
  writeActiveJobId(snapshot.job_id ?? snapshot.id);
  attachJobEvents(snapshot.job_id ?? snapshot.id);
  return true;
}

function applyStatusEvent(type: string, event: SSEEvent): void {
  if (!_job) return;
  const data = event as unknown as Record<string, unknown>;
  const msg = statusMessageForEvent(type, data, isIdeaSettings(_job.settings));
  _job = {
    ..._job,
    ...promptProgress(data),
    ...(msg ? { message: msg } : {}),
    ...(type === 'prompt_started' ? { currentStep: 0, totalSteps: 0, stageName: '', stageIndex: 0, message: 'Preparing generation.', enhancedPrompt: undefined, enhanceStatus: eventEnhanceStatus(data), audio: null } : {}),
    // A repeat starts a new take: the rows must not show the last one finished until its own progress arrives.
    ...(type === 'generation_repeat' ? { audio: null } : {}),
    ...(type === 'prompt_started' && !isReplayedBeforeSnapshot(data) ? { review: null } : {}),
    ...(type === 'prompts_enhancing' ? { stageName: 'enhancing_prompts', currentStep: Math.max(0, eventFieldNumber(data, 'index') - 1), totalSteps: eventFieldNumber(data, 'total') } : {}),
    ...(type === 'preflight_finished' ? { currentStep: 0, totalSteps: 0, stageName: '' } : {}),
    // A new denoising pass (e.g. the upscale) starts its own step count; the last pass's count must not show as its own.
    ...(type === 'workflow_stage_started' ? {
      stageName: eventFieldString(data, 'stage_name'),
      ...(isSteppedStage(eventFieldString(data, 'stage_name')) ? { currentStep: 0, totalSteps: 0 } : {}),
    } : {}),
    // A new stage keeps the last preview until it sends its own.
    ...(type === 'prompt_started' && !isReplayedBeforeSnapshot(data) ? { previewUrl: null } : {}),
    ...(type === 'job_started' ? { status: 'running' as const } : {}),
    ...(type === 'workflow_started' ? chainProgress(_job, { part: eventFieldNumber(data, 'part'), n_parts: eventFieldNumber(data, 'n_parts') }, 'start') : {}),
  };
}

function reportLifecycleError(callbackName: keyof JobLifecycleCallbacks, error: unknown): void {
  console.error(`Job lifecycle subscriber ${callbackName} failed`, error);
}

function notifyLifecycle(
  callbackName: keyof JobLifecycleCallbacks,
  outputs: GalleryAsset[] = []
): void {
  for (const registration of Array.from(_lifecycleSubscribers)) {
    try {
      const result = callbackName === 'onComplete'
        ? registration.callbacks.onComplete?.(outputs)
        : callbackName === 'onLost'
          ? registration.callbacks.onLost?.(outputs)
          : callbackName === 'onFailed'
            ? registration.callbacks.onFailed?.()
            : registration.callbacks.onCancelled?.();
      if (result) {
        void Promise.resolve(result).catch((error: unknown) => {
          reportLifecycleError(callbackName, error);
        });
      }
    } catch (error) {
      reportLifecycleError(callbackName, error);
    }
  }
}

function attachJobEvents(jobId: string, afterEventId = 0): void {
  closeSubscription();
  _subscription = connectJobSSE(jobId, {
    onStep(event) {
      _recoveryAttempts = 0;
      if (!_job) return;
      track('step_progress', event);
      const ev = event as unknown as StepEvent;
      _job = {
        ..._job,
        status: _job.status === 'paused' ? 'paused' : 'running',
        ...promptProgress(event as unknown as Record<string, unknown>),
        ...chainProgress(_job, ev),
        currentStep: ev.current_step,
        totalSteps: ev.total_steps,
        elapsed: ev.elapsed_secs,
        remaining: ev.eta_secs ?? _job.remaining,
        stageName: ev.workflow_stage_name ?? _job.stageName,
        stageIndex: ev.workflow_stage_index ?? _job.stageIndex,
        batchIndex: ev.run_index ?? _job.batchIndex,
        previewUrl: isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>)
          ? _job.previewUrl
          : previewUrlFor(_job.job_id, ev.preview_version) ?? _job.previewUrl,
      };
    },
    onAudioProgress(event) {
      _recoveryAttempts = 0;
      if (!_job) return;
      track('audio_progress', event);
      _job = {
        ..._job,
        status: _job.status === 'paused' ? 'paused' : 'running',
        ...promptProgress(event as unknown as Record<string, unknown>),
        audio: audioProgressOf(event),
        elapsed: event.elapsed_secs ?? _job.elapsed,
        remaining: event.eta_secs ?? _job.remaining,
      };
    },
    onGenerationFinished(event) {
      if (!_job) return;
      track('generation_finished', event);
      const asset = isGalleryAsset(event.asset) ? event.asset : null;
      const outputs = asset
        ? dedupeOutputs([..._job.outputs, asset])
        : _job.outputs;
      // A finished video is whole: its parts are over. One that was stopped, skipped or failed keeps where its chain stood, which the card tells.
      const { videoPart: _chain, ...whole } = _job;
      _job = {
        ...(event.status === 'success' ? whole : _job),
        outputs,
        batchIndex: typeof event.run_index === 'number' ? event.run_index : _job.batchIndex,
        // A finished image drops its preview. One that was stopped or skipped keeps its last frame, which a stopped job's stage still shows; the next prompt clears it.
        previewUrl: isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>) || event.status !== 'success' ? _job.previewUrl : null,
        review: isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>) ? _job.review : null,
        // The finished (or stopped) video is an output now: the newest part is no longer the preview.
        partVersion: isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>) ? _job.partVersion : undefined,
      };
    },
    onPartFinished(event) {
      _recoveryAttempts = 0;
      if (!_job) return;
      track('part_finished', event);
      // The newest part is the preview of the stage; a part the snapshot already holds is not counted again.
      _job = {
        ..._job,
        ...chainProgress(_job, event, 'finished'),
        partVersion: isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>) ? _job.partVersion : event.part_version,
      };
    },
    onBatchCompleted(event) {
      if (!_job) return;
      const completed = typeof event.completed_iterations === 'number' ? event.completed_iterations : null;
      const total = typeof event.total_iterations === 'number' ? event.total_iterations : null;
      _job = {
        ..._job,
        batchLabel: completed !== null && total !== null ? `${completed} / ${total} iterations` : 'Batch completed',
        message: completed !== null && total !== null ? `Batch completed: ${completed} of ${total} iterations.` : 'Batch completed.',
      };
    },
    onMemory(event) {
      _recoveryAttempts = 0;
      // Not a progress event: it must not go through track(), which would move the phase and clock. A late reading
      // after the job ended is ignored.
      if (!_job || isTerminalStatus(_job.status)) return;
      const memory = memoryReading(event.memory);
      _lastEventId = Math.max(_lastEventId, eventFieldNumber(event as unknown as Record<string, unknown>, 'event_id'));
      if (memory) _job = { ..._job, memory };
    },
    onJobCompleted(event) {
      track('job_completed', event);
      finishCompleted((event as { outputs?: unknown }).outputs);
    },
    onJobFailed(event) {
      track('job_failed', event);
      finishFailed(failureMessage(event as unknown as Record<string, unknown>));
    },
    onJobCancelled(event) {
      track('job_cancelled', event);
      if (event.type === 'job_cancelled' && event.reason === REMOVED_REASON) finishRemoved();
      else finishCancelled();
    },
    onJobPaused(event) {
      if (!_job) return;
      track('job_paused', event);
      const data = event as unknown as Record<string, unknown>;
      const review = eventReview(data);
      // The small render under review is the job preview at the version this event bumped. A replayed event is
      // already reflected by the snapshot the tab reconnected from.
      const shown = review && !isReplayedBeforeSnapshot(data)
        ? { review, previewUrl: previewUrlFor(_job.job_id, eventFieldNumber(data, 'preview_version')) ?? _job.previewUrl }
        : {};
      _job = { ..._job, status: 'paused', paused: true, message: review ? REVIEW_MESSAGE : PAUSED_MESSAGE, ...shown };
    },
    onJobResumed(event) {
      if (!_job) return;
      track('job_resumed', event);
      const replayed = isReplayedBeforeSnapshot(event as unknown as Record<string, unknown>);
      _job = { ..._job, status: 'running', paused: false, review: replayed ? _job.review : null, message: 'Job resumed.' };
    },
    onStatus(type, event) {
      _recoveryAttempts = 0;
      track(type, event);
      applyStatusEvent(type, event);
    },
    onReconnecting() {
      if (_job && !isTerminalStatus(_job.status)) _job = { ..._job, connection: 'reconnecting' };
    },
    onOpen() {
      if (_job && !isTerminalStatus(_job.status)) _job = { ..._job, connection: 'live' };
    },
    onClose() {
      _subscription = null;
    },
    onStreamLost() {
      scheduleRecovery(jobId);
    }
  }, afterEventId);
}

function finishCompleted(outputs: unknown): void {
  if (!_job) return;
  const terminalOutputs = validTerminalOutputs(outputs);
  _job = { ..._job, status: 'completed', paused: false, review: null, partVersion: undefined, outputs: dedupeOutputs(terminalOutputs ?? _job.outputs), message: 'Job completed.' };
  clearActiveJobId(_job.job_id);
  notifyLifecycle('onComplete', _job.outputs);
  void refreshJobs();
}

function finishFailed(message: string): void {
  if (!_job) return;
  _job = { ..._job, status: 'failed', paused: false, review: null, partVersion: undefined, message };
  clearActiveJobId(_job.job_id);
  notifyLifecycle('onFailed');
  void refreshJobs();
}

function finishCancelled(downloadStop?: ActiveJobState['downloadStop']): void {
  if (!_job) return;
  _job = { ..._job, status: 'cancelled', paused: false, review: null, partVersion: undefined, message: 'Job stopped.', ...(downloadStop ? { downloadStop } : {}) };
  clearActiveJobId(_job.job_id);
  notifyLifecycle('onCancelled');
  void refreshJobs();
}

/** The followed job was taken off the queue before it started: not a stop, so no lifecycle callbacks. */
function finishRemoved(): void {
  if (!_job) return;
  _job = { ..._job, status: 'cancelled', paused: false, review: null, message: 'Removed from the queue.' };
  clearActiveJobId(_job.job_id);
  void refreshJobs();
}

function wasRemoved(snapshot: JobSnapshot): boolean {
  return snapshot.status === 'cancelled' && snapshot.last_event?.reason === REMOVED_REASON;
}

/** Follow a job the server reports as active, unless this tab already follows a live job. */
function followActive(active: JobSnapshot | null): void {
  if (!active || (_job && !isTerminalStatus(_job.status))) return;
  cancelRecovery();
  _removedOutputIds.clear();
  _movedOutputs.clear();
  _starredOutputs.clear();
  _replacedOutputs.clear();
  connectSnapshot(active);
}

/** Re-read the job list: refresh the queue and follow the next active job once the followed one has ended. */
async function refreshJobs(): Promise<void> {
  const request = ++_listRequest;
  try {
    const jobs = await listJobs();
    if (request !== _listRequest) return;
    _queued = jobs.queued_jobs ?? [];
    followActive(jobs.active_job ?? null);
  } catch {
    // Transient: the next sync, focus or job event tries again.
  }
}

function isCurrentLiveJob(jobId: string): boolean {
  return _job !== null && _job.job_id === jobId && !isTerminalStatus(_job.status);
}

/** Retry recovery with exponential backoff; the first attempt after a healthy stream runs immediately. */
function scheduleRecovery(jobId: string): void {
  const delay = _recoveryAttempts === 0 ? 0 : Math.min(RECOVERY_BASE_DELAY_MS * 2 ** (_recoveryAttempts - 1), RECOVERY_MAX_DELAY_MS);
  _recoveryAttempts += 1;
  if (_recoveryTimer !== null) clearTimeout(_recoveryTimer);
  _recoveryTimer = setTimeout(() => {
    _recoveryTimer = null;
    void recoverLostStream(jobId);
  }, delay);
}

function finishLost(): void {
  if (!_job) return;
  // The server keeps the final status of pruned jobs, so a 404 means it restarted: the outcome is unknown.
  _job = {
    ..._job,
    status: 'unknown',
    paused: false,
    review: null,
    outputs: dedupeOutputs(_job.outputs),
    message: 'Outcome unknown: the server restarted and no longer has this job. Check the gallery for its results.',
  };
  clearActiveJobId(_job.job_id);
  notifyLifecycle('onLost', _job.outputs);
}

/** Resolve the job's real state after its event stream closed without a terminal event. */
async function recoverLostStream(jobId: string): Promise<void> {
  if (!isCurrentLiveJob(jobId)) return;
  let snapshot: JobSnapshot;
  try {
    snapshot = await getJobSnapshot(jobId);
  } catch (error) {
    // Ignore if the store moved on (new job, cleared, or already terminal) while the snapshot was loading.
    if (!isCurrentLiveJob(jobId)) return;
    if (_subscription) return; // the tab reattached while the snapshot was loading
    if (error instanceof ApiError && error.status === 404) {
      finishLost();
    } else {
      // Transient (network, 5xx, ...): keep the job and its stored id so a later attempt or reload can reattach.
      _job = { ..._job!, connection: 'reconnecting', message: 'Connection to the job lost. Retrying...' };
      scheduleRecovery(jobId);
    }
    return;
  }
  if (!isCurrentLiveJob(jobId)) return;
  if (_subscription) return; // the tab reattached while the snapshot was loading
  if (snapshot.status === 'completed') {
    finishCompleted(snapshot.outputs);
  } else if (wasRemoved(snapshot)) {
    finishRemoved();
  } else if (snapshot.status === 'cancelled') {
    finishCancelled(downloadStopFromEvent(snapshot.last_event));
  } else if (snapshot.status === 'failed') {
    finishFailed(failureMessage(snapshot.last_event));
  } else {
    // Still running: reattach. The attempt count persists until an event arrives, so a stream that keeps failing backs off.
    connectSnapshot(snapshot);
  }
}

export const jobStore = {
  get current(): ActiveJobState | null { return _job; },
  get isRunning(): boolean { return _job?.status === 'queued' || _job?.status === 'running' || _job?.status === 'paused'; },
  /** Generation jobs waiting behind the active one, oldest first. */
  get queuedJobs(): JobSnapshot[] { return _queued; },
  /** Whether a job is running or waiting: new submissions join the queue and on-demand enhancement is unavailable. */
  get jobsActive(): boolean { return this.isRunning || _queued.length > 0; },

  subscribeLifecycle(callbacks: JobLifecycleCallbacks): () => void {
    const registration = { callbacks };
    let subscribed = true;
    _lifecycleSubscribers.add(registration);
    return () => {
      if (!subscribed) return;
      subscribed = false;
      _lifecycleSubscribers.delete(registration);
    };
  },

  /** Remove deleted assets from the current job's outputs. */
  removeOutputs(ids: Iterable<string>): void {
    for (const id of ids) _removedOutputIds.add(id);
    if (_job) _job = { ..._job, outputs: dedupeOutputs(_job.outputs) };
  },

  /**
   * Replace the current job's outputs that were moved to another project with the assets they now are, and keep doing so
   * for the outputs the server sends later. A file moved back regains its old ID and shows under it again.
   */
  replaceOutputs(moves: readonly MovedAsset[]): void {
    for (const { from, asset } of moves) {
      for (const [oldId, current] of _movedOutputs) if (current.id === from) _movedOutputs.set(oldId, asset);
      _movedOutputs.set(from, asset);
      // The move's answer carries the file's star, so an earlier choice under either ID is out of date.
      _starredOutputs.delete(from);
      _starredOutputs.delete(asset.id);
    }
    if (_job) _job = { ..._job, outputs: dedupeOutputs(_job.outputs) };
  },

  /**
   * Show the current job's output as starred or unstarred, and keep doing so for the outputs the server sends later.
   */
  setStarred(id: string, starred: boolean): void {
    _starredOutputs.set(id, starred);
    if (_job) _job = { ..._job, outputs: dedupeOutputs(_job.outputs) };
  },

  /**
   * Show the current job's output as the file it is after an adjustment replaced it (same ID, new picture and size), and
   * keep doing so for the outputs the server sends later. An asset that is not an output of the job changes nothing.
   */
  replaceOutput(asset: GalleryAsset): void {
    if (!_job) return;
    if (!_job.outputs.some((output) => output.id === asset.id)) return;
    _replacedOutputs.set(asset.id, asset);
    _job = { ..._job, outputs: dedupeOutputs(_job.outputs) };
  },

  /** Take the response of a submit: follow the job when it is the active one, otherwise add it to the queue. */
  jobSubmitted(ctx: JobContext): void {
    if (ctx.queue_position) {
      void refreshJobs();
      return;
    }
    this.startJob(ctx);
    void refreshJobs();
  },

  /** Seed the queue from the workspace payload. */
  seedQueue(jobs: JobSnapshot[]): void {
    _queued = jobs;
  },

  refreshJobs,

  /** Remove one queued job (it never runs). */
  async removeQueued(jobId: string): Promise<void> {
    _queued = _queued.filter((job) => (job.job_id ?? job.id) !== jobId);
    try {
      await cancelJob(jobId);
    } finally {
      await refreshJobs();
    }
  },

  /** Remove every queued job; the active job keeps running. */
  async clearQueue(): Promise<void> {
    _queued = [];
    try {
      await clearQueue();
    } finally {
      await refreshJobs();
    }
  },

  /** Keep the job list current while this tab is visible: on focus, and on a timer (faster while jobs are active). */
  startSync(): () => void {
    let lastSync = 0;
    const sync = (): void => {
      lastSync = Date.now();
      void refreshJobs();
    };
    const onVisible = (): void => {
      if (!document.hidden) sync();
    };
    const timer = setInterval(() => {
      if (document.hidden) return;
      const interval = this.jobsActive ? QUEUE_SYNC_ACTIVE_MS : QUEUE_SYNC_IDLE_MS;
      if (Date.now() - lastSync >= interval - 50) sync();
    }, QUEUE_SYNC_ACTIVE_MS);
    window.addEventListener('focus', sync);
    document.addEventListener('visibilitychange', onVisible);
    sync();
    return () => {
      clearInterval(timer);
      window.removeEventListener('focus', sync);
      document.removeEventListener('visibilitychange', onVisible);
    };
  },

  /** Reconnect the followed job's event stream when the tab becomes visible, since the OS may have dropped it in the background. */
  watchVisibility(doc: Document): () => void {
    const onVisible = (): void => {
      if (doc.hidden || !_job || isTerminalStatus(_job.status)) return;
      cancelRecovery();
      attachJobEvents(_job.job_id, _lastEventId);
    };
    doc.addEventListener('visibilitychange', onVisible);
    return () => doc.removeEventListener('visibilitychange', onVisible);
  },

  startJob(ctx: JobContext): void {
    cancelRecovery();
    _removedOutputIds.clear();
    _movedOutputs.clear();
    _starredOutputs.clear();
    _replacedOutputs.clear();
    _job = makeInitialJobState(ctx);
    _previewEventFloor = 0;
    _lastEventId = 0;
    writeActiveJobId(ctx.job_id);
    attachJobEvents(ctx.job_id);
  },

  async reconnectActiveJob(options: ReconnectJobOptions = {}): Promise<boolean> {
    const { snapshot = null } = options;
    if (_job && !isTerminalStatus(_job.status)) return true;
    const snapshotJobId = snapshot ? (snapshot.job_id ?? snapshot.id) : null;
    if (snapshot) {
      if (isTerminalStatus(snapshot.status)) {
        if (snapshotJobId) clearActiveJobId(snapshotJobId);
      } else {
        return connectSnapshot(snapshot);
      }
    }
    const jobId = readActiveJobId();
    if (!jobId) return false;
    try {
      const snapshot = await getJobSnapshot(jobId);
      if (isTerminalStatus(snapshot.status)) {
        clearActiveJobId(jobId);
        return false;
      }
      return connectSnapshot(snapshot);
    } catch (error) {
      // Only forget the job when the server says it does not exist; keep it on transient failures so a later reload can reattach.
      if (error instanceof ApiError && error.status === 404) clearActiveJobId(jobId);
      return false;
    }
  },

  clearJob(): void {
    if (_job) clearActiveJobId(_job.job_id);
    cancelRecovery();
    closeSubscription();
    _previewEventFloor = 0;
    _lastEventId = 0;
    _job = null;
    _queued = [];
    _listRequest += 1;
  }
};
