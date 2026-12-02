<script lang="ts">
  import { untrack } from 'svelte';
  import { Icon, Waveform } from '$lib/components/atoms';
  import { jobPartUrl } from '$lib/api/workspace';
  import { PEAK_COUNT } from '$lib/components/atoms/Waveform.svelte';
  import { activeDownload, headline, isActive, isAudioJob, isCutoutJob, isPaused, isVideo, isVoiceDesignJob, jobPhase, livePreviewNote, outputAspect, stepFraction } from '$lib/state/jobView';
  import type { ActiveJobState, AudioWorkflow } from '$lib/types';
  import AudioAurora from './AudioAurora.svelte';
  import MediaPlayer from './MediaPlayer.svelte';
  import { lastTakeCaption } from './audioAurora';
  import { claimPlayback, releasePlayback } from '$lib/state/nowPlaying';

  interface Props {
    job: ActiveJobState;
    class?: string;
  }

  let { job, class: extraClass = '' }: Props = $props();

  const AUDIO_SLOT_ASPECT = 4;
  /** The bars of a design job's tile: a voice has no waveform until it is made, so the tile holds a still, even one. */
  const DESIGN_PEAKS = Array.from({ length: PEAK_COUNT }, (_, index) => Math.round(70 + 120 * Math.abs(Math.sin(index * 0.55) * Math.cos(index * 0.17))));

  const phase = $derived(jobPhase(job));
  // The slot keeps the output's shape from the start, so it never jumps.
  // A take has no picture: its slot is a 4:1 strip.
  const audio = $derived(isAudioJob(job));
  // A design job makes voices, not takes: its slot is the same strip, with a still waveform and no Aurora.
  const designing = $derived(isVoiceDesignJob(job));
  const aspect = $derived(audio || designing ? AUDIO_SLOT_ASPECT : outputAspect(job));
  // Paused between images: the image that just finished, sharp. Otherwise the transient live preview.
  const pausedBetween = $derived(isPaused(job) && phase === 'generate' && !!job.itemFinished);
  const lastOutput = $derived(job.outputs[job.outputs.length - 1]);
  // Once the job has ended nothing is rendering any more: its frame is a last preview, with no percentage.
  const ended = $derived(!isActive(job));
  // The addresses that failed to load (a frame the server no longer keeps, say), so the next best picture takes the slot.
  let failedUrls = $state<ReadonlySet<string>>(new Set());
  // From a take's first progress event the slot shows the Aurora animation, which lands on the take's waveform when it is ready.
  // Before that, while the job loads or enhances (and before its first take reports), the same animation waits at zero progress.
  const waiting = $derived(audio && phase !== 'queue' && isActive(job) && !job.audio && job.outputs.length === 0);
  // A job that failed or was stopped keeps no live Aurora: the ribbons would hold their last frame for good. A finished job still lets its last take land.
  const stopped = $derived(!isActive(job) && job.status !== 'completed');
  const live = $derived(audio && !stopped && ((phase === 'generate' && !!job.audio) || waiting));
  // The load step is a download first on a model's first use: say so, as the job card does.
  // A background removal loads its models inside the run, so past the download there is no load to name.
  const loadNote = $derived(isCutoutJob(job) ? (activeDownload(job) ? 'Downloading background removal' : 'Removing background') : activeDownload(job) ? 'Downloading the model' : 'Loading the model');
  const waitingNote = $derived(phase === 'enhance' ? 'Enhancing the prompt' : phase === 'load' ? loadNote : 'Starting');
  // The outputs the job had when the current take began: a take that is skipped or fails adds none, and has no waveform to land on.
  let outputsBefore = $state(0);
  $effect.pre(() => {
    if (!job.itemFinished) outputsBefore = job.outputs.length;
  });
  const readyOutput = $derived(live && job.itemFinished && job.outputs.length > outputsBefore ? lastOutput : undefined);
  // Between takes, paused after one, and once the job failed or was stopped, the slot keeps the waveform of the last take saved; otherwise there is nothing to preview.
  const holdsLast = $derived(audio && phase === 'generate' && (pausedBetween || stopped || (!job.audio && job.outputs.length > 0)));
  const lastPeaks = $derived(holdsLast ? (lastOutput?.peaks ?? []) : []);
  // Between takes an image shows in full; a video shows its still, since an <img> cannot play the file.
  const savedFrame = $derived((lastOutput?.media_type === 'video' ? lastOutput.thumbnail_url : lastOutput?.url) ?? null);
  const usable = (url: string | null): string | null => (url !== null && !failedUrls.has(url) ? url : null);
  // While the job runs, the live frame; between images, the image that just finished. Once it has ended, the live frame
  // if the server still serves it, otherwise the last image the job saved.
  const src = $derived(pausedBetween ? usable(savedFrame) : ended ? (usable(job.previewUrl) ?? usable(savedFrame)) : usable(job.previewUrl));
  const shown = $derived(!audio && src !== null);
  const savedShown = $derived(shown && ended && src !== job.previewUrl);
  // A finished cut-out sits on a checkerboard; the live preview is the opaque render and never does.
  const transparent = $derived((pausedBetween || savedShown) && lastOutput?.transparent === true);
  const wave = $derived(lastPeaks.length > 0);
  // The held take can be played from the slot: a job that waits or ended leaves it no other player on a phone.
  // It is the waveform the slot shows, whether the Aurora has landed on it (a take just finished, or the job is paused) or the slot holds it still.
  const heldUrl = $derived(wave ? (lastOutput?.url ?? null) : readyOutput && (readyOutput.peaks?.length ?? 0) > 0 ? readyOutput.url : null);
  let held = $state<HTMLAudioElement | null>(null);
  let heldPlaying = $state(false);
  $effect(() => {
    const element = held;
    void heldUrl;
    heldPlaying = false;
    return () => {
      if (!element) return;
      element.pause();
      releasePlayback(element);
    };
  });
  function toggleHeld(): void {
    if (!held) return;
    if (held.paused) void held.play().catch(() => { heldPlaying = false; });
    else held.pause();
  }
  // A video made in parts plays its newest finished part until the video is saved. A newer part replaces the shown one at once, unless
  // the shown one is playing: then a chip offers it, and the click switches.
  type PartShown = { version: number; part: number; parts: number };
  const partVersion = $derived(job.partVersion ?? 0);
  const partNumber = $derived(job.videoPart?.finished ?? 0);
  const partCount = $derived(job.videoPart?.parts ?? 0);
  let partShown = $state<PartShown | null>(null);
  let partPending = $state<PartShown | null>(null);
  let partPlaying = $state(false);
  const partsShown = $derived(!shown && !audio && partShown !== null);
  $effect(() => {
    const next = { version: partVersion, part: partNumber, parts: partCount };
    untrack(() => {
      if (next.version === 0) { partShown = partPending = null; partPlaying = false; }
      else if (partShown && partPlaying) partPending = next;
      else { partShown = next; partPending = null; }
    });
  });
  function showPending(): void {
    partShown = partPending;
    partPending = null;
    partPlaying = false;
  }
  const partLabel = (part: PartShown): string => (part.parts > 0 ? `Part ${part.part} of ${part.parts}` : 'Latest part');
  // The media the job makes, as the captions word it.
  const medium = $derived(isVideo(job) ? 'video' : 'image');
  const tag = $derived(savedShown ? `Last saved ${medium}` : ended ? 'Last preview' : pausedBetween ? `Last finished ${medium}` : `Live preview · ${Math.round(stepFraction(job) * 100)}%`);
  const endWord = $derived(job.status === 'failed' ? 'failed' : job.status === 'completed' ? 'finished' : 'stopped');
  const alt = $derived(
    savedShown ? `The last ${medium} saved before the job ${endWord}`
      : ended ? `Last preview before the job ${endWord}`
      : pausedBetween ? `The last finished ${medium}` : 'Live preview of the generation in progress'
  );
  // What fills the slot until a preview arrives, by phase.
  const note = $derived.by(() => {
    // An ended job's phase says what it was doing, not what the slot holds.
    if (ended) return audio ? 'No take saved' : 'No preview kept';
    if (phase === 'queue') return 'Waiting in the queue';
    if (phase === 'enhance') return 'Enhancing the prompt';
    if (phase === 'load') return loadNote;
    if (audio) return 'Waiting for the take';
    if (isVideo(job)) return 'No live preview for video';
    return livePreviewNote(job);
  });
</script>

<!-- The held take's player: the audio element and the button that plays it. -->
{#snippet heldPlayer()}
  {#if heldUrl}
    <!-- svelte-ignore a11y_media_has_caption because a take has no captions to show -->
    <audio
      bind:this={held}
      src={heldUrl}
      preload="none"
      onplay={() => { heldPlaying = true; if (held) claimPlayback(held); }}
      onpause={() => { heldPlaying = false; }}
      onended={() => { heldPlaying = false; }}
    ></audio>
    <button type="button" class="job-preview-play" aria-label={heldPlaying ? 'Pause the last take' : 'Play the last take'} aria-pressed={heldPlaying} onclick={toggleHeld}>
      <Icon name={heldPlaying ? 'pause' : 'play'} size={16} />
    </button>
  {/if}
{/snippet}

<!-- The forming image, as large as the stage allows; the job's facts sit in the card beside it. -->
<figure class="job-preview {extraClass}" class:empty={!shown && !wave && !live && !designing && !partsShown} data-sheen={!shown && !wave && !live && !designing && !partsShown && !ended ? '' : undefined} style:aspect-ratio={aspect} style:--ar={aspect} data-testid="job-preview">
  {#if shown && src}
    <img
      {src}
      {alt}
      class:ended
      class:ui-checkerboard={transparent}
      data-transparent={transparent}
      onerror={(event) => { const url = event.currentTarget.getAttribute('src'); if (url) failedUrls = new Set([...failedUrls, url]); }}
    >
    <figcaption class="media-tag job-preview-tag">{tag}</figcaption>
  {:else if designing}
    <span class="job-preview-wave job-preview-design"><Waveform peaks={DESIGN_PEAKS} /></span>
    <figcaption class="media-tag job-preview-tag">{headline(job)}</figcaption>
  {:else if live}
    <AudioAurora
      kind={job.workflow as AudioWorkflow}
      progress={job.audio ?? null}
      {waitingNote}
      peaks={readyOutput ? (readyOutput.peaks ?? []) : null}
      seconds={readyOutput?.duration ?? null}
      idle={isPaused(job) || !isActive(job) || (!!job.itemFinished && !readyOutput)}
    />
    {@render heldPlayer()}
  {:else if wave}
    <span class="job-preview-wave"><Waveform peaks={lastPeaks} /></span>
    {@render heldPlayer()}
    <figcaption class="media-tag job-preview-tag">{lastTakeCaption(lastOutput?.duration)}</figcaption>
  {:else if partsShown && partShown}
    <!-- The player's media events do not bubble, so the wrapper hears them on the way down. -->
    <div class="job-preview-part" onplaycapture={() => { partPlaying = true; }} onpausecapture={() => { partPlaying = false; }} onendedcapture={() => { partPlaying = false; }}>
      {#key partShown.version}
        <MediaPlayer kind="video" size="stage" src={jobPartUrl(job.job_id, partShown.version)} label={partLabel(partShown)} muted />
      {/key}
    </div>
    <figcaption class="media-tag job-preview-tag">{partLabel(partShown)}</figcaption>
    {#if partPending}
      <button type="button" class="job-preview-chip" onclick={showPending}>{`Part ${partPending.part} ready`}</button>
    {/if}
  {:else}
    <figcaption class="job-preview-note">{#if audio}<Icon name="waveform" size={14} />{:else if isVideo(job)}<Icon name="film" size={14} />{/if}{note}</figcaption>
  {/if}
</figure>

<style>
  /* As large as the stage allows at the output's shape: the width that fits both ways in the size container around it
     (a portrait phone fits a landscape job by width, a desktop stage a portrait one by height). */
  .job-preview { position: relative; flex: none; margin: 0; width: min(100cqw, 100cqh * var(--ar, 1)); max-width: 100%; max-height: 100%; overflow: hidden; border-radius: var(--radius-xs); background: var(--color-bg-surface); }
  .job-preview img { display: block; width: 100%; height: 100%; object-fit: cover; }
  /* The last frame of a job that ended is desaturated to 60 % and darkened to 80 %: it no longer shows work in progress. */
  .job-preview img.ended { filter: saturate(0.6) brightness(0.8); }
  /* Until a preview arrives, a slow sheen crosses the output's shape, so the slot reads as working rather than empty. A job that has ended has none: nothing is coming. */
  .job-preview.empty { display: grid; place-items: center; }
  .job-preview.empty[data-sheen] { background: linear-gradient(105deg, transparent 30%, color-mix(in srgb, var(--color-text-primary) 5%, transparent) 50%, transparent 70%) var(--color-bg-surface) no-repeat; background-size: 250% 100%; animation: job-preview-sheen 2.4s ease-in-out infinite; }
  @keyframes job-preview-sheen { from { background-position: 100% 0; } to { background-position: -150% 0; } }
  @media (prefers-reduced-motion: reduce) { .job-preview.empty[data-sheen] { animation: none; } }
  .job-preview-tag { position: absolute; top: 8px; left: 8px; z-index: 1; }
  .job-preview-part { position: absolute; inset: 0; }
  /* The newest part, waiting while the shown one plays. */
  .job-preview-chip { position: absolute; top: 8px; right: 8px; z-index: 1; height: 28px; padding: 0 12px; border-radius: 999px; background: color-mix(in srgb, var(--color-bg-overlay) 88%, transparent); box-shadow: 0 2px 10px var(--color-scrim); font-size: var(--text-meta); font-weight: 600; color: var(--color-text-primary); cursor: pointer; backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); }
  @media (hover: hover) { .job-preview-chip:hover { background: var(--color-bg-surface-hover); } }
  .job-preview-wave { position: absolute; inset: 14% 6%; display: block; }
  .job-preview-design { color: var(--color-text-muted); }
  .job-preview-play { position: absolute; right: 8px; bottom: 8px; display: grid; place-items: center; width: 36px; height: 36px; padding: 0; border: 0; border-radius: 50%; cursor: pointer; color: var(--color-text-primary); background: color-mix(in srgb, var(--color-bg-surface) 80%, transparent); box-shadow: 0 0 0 1px var(--color-border-subtle); }
  @media (hover: hover) { .job-preview-play:hover { background: var(--color-bg-surface); } }
  .job-preview-note { display: inline-flex; align-items: center; gap: 6px; padding: 8px 16px; text-align: center; font-size: var(--text-content); font-weight: 600; color: var(--color-text-secondary); }
</style>
