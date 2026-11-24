import type { SSEEvent, AudioProgressEvent, BatchCompletedEvent, GenerationFinishedEvent, MemoryUsageEvent, PartFinishedEvent } from '$lib/types';

export type SSEEventHandler<T extends SSEEvent = SSEEvent> = (event: T) => void;

export interface SSESubscription {
  close: () => void;
}

/** Open a job's event stream; with *afterEventId*, the server sends only the events after that id. */
export function connectJobSSE(
  jobId: string,
  handlers: {
    onStep?: SSEEventHandler;
    /** An audio take moved on: the phase the model is in and how far it is. */
    onAudioProgress?: SSEEventHandler<AudioProgressEvent>;
    onGenerationFinished?: SSEEventHandler<GenerationFinishedEvent>;
    /** A video made in parts finished one part: it is the newest part, which the preview plays. */
    onPartFinished?: SSEEventHandler<PartFinishedEvent>;
    onBatchCompleted?: SSEEventHandler<BatchCompletedEvent>;
    onJobCompleted?: SSEEventHandler;
    onJobFailed?: SSEEventHandler;
    onJobCancelled?: SSEEventHandler;
    onProgressText?: SSEEventHandler;
    onJobPaused?: SSEEventHandler;
    onJobResumed?: SSEEventHandler;
    /** The job's memory use was sampled; carries no progress. */
    onMemory?: SSEEventHandler<MemoryUsageEvent>;
    onStatus?: (type: string, data: SSEEvent) => void;
    onClose?: () => void;
    /** The stream closed for good without a terminal event (e.g. 404 after a server restart or job pruning). */
    onStreamLost?: () => void;
    /** The stream dropped and the browser is reconnecting; `onOpen` reports when it is connected again. */
    onReconnecting?: () => void;
    /** The stream is connected (again), even before the next event arrives. */
    onOpen?: () => void;
  },
  afterEventId = 0
): SSESubscription {
  const es = new EventSource(afterEventId > 0 ? `/jobs/${jobId}/events?after=${afterEventId}` : `/jobs/${jobId}/events`);
  const TERMINAL_EVENTS: ReadonlySet<string> = new Set(['job_completed', 'job_failed', 'job_cancelled']);
  let closed = false;

  function close(): void {
    if (closed) return;
    closed = true;
    es.close();
    handlers.onClose?.();
  }

  function handleEvent(type: string, data: SSEEvent): void {
    switch (type) {
      case 'step_progress': handlers.onStep?.(data); break;
      case 'audio_progress': handlers.onAudioProgress?.(data as AudioProgressEvent); break;
      case 'model_loading':
      case 'model_downloading':
      case 'prompt_started':
      case 'batch_started':
      case 'workflow_stage_started':
      case 'workflow_stage_completed':
      case 'enhancer_loading':
      case 'prompt_enhanced':
      case 'preflight_started':
      case 'prompts_enhancing':
      case 'prompt_enhance_failed':
      case 'preflight_finished':
      case 'job_started':
      case 'workflow_started':
      case 'generation_repeat':
      case 'control_queued':
        handlers.onStatus?.(type, data);
        break;
      case 'generation_finished': {
        const ev = data as GenerationFinishedEvent;
        handlers.onGenerationFinished?.(ev);
        handlers.onStatus?.(type, ev);
        break;
      }
      case 'part_finished': handlers.onPartFinished?.(data as PartFinishedEvent); break;
      case 'batch_completed': {
        const ev = data as BatchCompletedEvent;
        handlers.onBatchCompleted?.(ev);
        // Only close if this is the LAST batch in a multi-run job
        // (job_completed is the reliable terminal event — this is informational)
        break;
      }
      case 'job_completed': handlers.onJobCompleted?.(data); break;
      case 'job_failed': handlers.onJobFailed?.(data); break;
      case 'job_cancelled': handlers.onJobCancelled?.(data); break;
      case 'progress_text': handlers.onProgressText?.(data); break;
      case 'job_paused': handlers.onJobPaused?.(data); break;
      case 'job_resumed': handlers.onJobResumed?.(data); break;
      case 'memory_usage': handlers.onMemory?.(data as MemoryUsageEvent); break;
    }

  }

  const eventTypes = ['prompt_started', 'step_progress', 'audio_progress', 'batch_completed', 'job_completed', 'job_failed', 'job_cancelled', 'progress_text', 'job_paused', 'job_resumed', 'memory_usage', 'model_loading', 'model_downloading', 'batch_started', 'workflow_stage_started', 'workflow_stage_completed', 'generation_finished', 'part_finished', 'enhancer_loading', 'prompt_enhanced', 'preflight_started', 'prompts_enhancing', 'prompt_enhance_failed', 'preflight_finished', 'job_started', 'workflow_started', 'generation_repeat', 'control_queued'];
  eventTypes.forEach(type => {
    es.addEventListener(type, (event: Event) => {
      try {
        const data = JSON.parse((event as MessageEvent).data) as SSEEvent;
        if (TERMINAL_EVENTS.has(type)) {
          try {
            handleEvent(type, data);
          } finally {
            close();
          }
        } else {
          handleEvent(type, data);
        }
      } catch {
        // ignore malformed events
      }
    });
  });

  // EventSource reconnects automatically and sends Last-Event-ID after a
  // transient failure. A non-200 response instead closes it permanently
  // (readyState CLOSED, no retry), so hand recovery to the caller.
  es.onopen = () => {
    if (!closed) handlers.onOpen?.();
  };

  es.onerror = () => {
    if (closed) return;
    if (es.readyState === EventSource.CONNECTING) {
      handlers.onReconnecting?.();
      return;
    }
    if (es.readyState !== EventSource.CLOSED) return;
    close();
    handlers.onStreamLost?.();
  };

  return { close };
}
