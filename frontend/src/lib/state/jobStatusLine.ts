import type { ActiveJobState } from '$lib/types';
import { isCutoutJob, isHdrJob, isReviewing, isVoiceDesignJob, iterations, jobPhase, stepUnit, voiceDesignLine } from './jobView';

/** One short line of job state for a strip or a bar: Ready, Step 12 of 32 (Batch 3 of 28 for a video upscale, Voice 2 of 3 for a designed voice, HDR · 42% for an HDR copy), Review, 2 queued. */
export function jobStatusLine(job: ActiveJobState | null, queuedCount: number): { text: string; tone: 'idle' | 'running' | 'review' } {
  if (job && isReviewing(job)) return { text: 'Review', tone: 'review' };
  if (job && (job.status === 'running' || job.status === 'paused' || job.status === 'queued')) {
    if (isVoiceDesignJob(job)) return { text: voiceDesignLine(job), tone: 'running' };
    const phase = jobPhase(job);
    if (phase === 'queue') return { text: 'Queued', tone: 'running' };
    if (phase === 'enhance') return { text: job.status === 'paused' ? 'Paused' : 'Enhancing…', tone: 'running' };
    if (isCutoutJob(job)) return { text: phase === 'load' && job.download?.role === 'matte' ? 'Downloading…' : 'Removing background…', tone: 'running' };
    if (phase === 'load') return { text: 'Loading model…', tone: 'running' };
    if (job.status === 'paused') return { text: 'Paused', tone: 'running' };
    const items = iterations(job);
    const position = items.total > 1 ? `${items.index + 1}/${items.total} · ` : '';
    // An HDR copy counts no frames: its share done, as the ring says.
    if (isHdrJob(job)) return { text: job.totalSteps > 0 ? `HDR · ${Math.min(99, Math.floor((job.currentStep / job.totalSteps) * 100))}%` : 'HDR…', tone: 'running' };
    if (job.totalSteps > 0) return { text: `${position}${stepUnit(job)} ${job.currentStep} of ${job.totalSteps}`, tone: 'running' };
    return { text: `${position}Generating…`, tone: 'running' };
  }
  if (queuedCount > 0) return { text: `${queuedCount} queued`, tone: 'idle' };
  return { text: 'Ready', tone: 'idle' };
}
