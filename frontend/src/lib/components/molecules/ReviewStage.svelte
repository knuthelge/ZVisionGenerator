<script lang="ts">
  import { tick, untrack } from 'svelte';
  import { errorText } from '$lib/api/client';
  import { Button, Icon } from '$lib/components/atoms';
  import { acceptsPageShortcut, hasOpenModal, inMenu, isPlainKey, isTyping, isUnfocusedTarget } from '$lib/keyboard';
  import { claimPlayback, releasePlayback } from '$lib/state/nowPlaying';
  import { isVideo, itemNoun, reviewDecisions, reviewHasSound, reviewLine, reviewVideoUrl, type ReviewSize } from '$lib/state/jobView';
  import type { ActiveJobState } from '$lib/types';
  import ActionBar from './ActionBar.svelte';
  import Alert from './Alert.svelte';
  import RetakeDialog from './RetakeDialog.svelte';

  type Decision = 'approve' | 'retake' | 'discard';
  /** The edited prompt of a retake; a decision without one sends no body. */
  type DecisionBody = { prompt: string };
  type DecisionCallback = (jobId: string, body?: DecisionBody) => void | Promise<unknown>;
  /** Where a decision was made: the screen's buttons and keys, or the editor of the prompt. */
  type DecisionSource = 'screen' | 'editor';

  interface Props {
    /** The job whose render waits for a decision. */
    job: ActiveJobState;
    onapprove: DecisionCallback;
    onretake: DecisionCallback;
    ondiscard: DecisionCallback;
  }

  let { job, onapprove, onretake, ondiscard }: Props = $props();

  const KEYS: Record<string, Decision> = { y: 'approve', r: 'retake', n: 'discard' };
  const decisions = $derived(reviewDecisions(job));
  const offline = $derived(job.connection === 'reconnecting');
  const video = $derived(isVideo(job));

  const videoUrl = $derived(reviewVideoUrl(job));
  const noun = $derived(itemNoun(job));
  // Sound is for jobs submitted with Audio on, or to follow a track. Without it the clip is muted.
  const sound = $derived(reviewHasSound(job));
  const prompt = $derived(job.review?.prompt ?? '');
  const discardLabel = $derived(job.review?.discard_label ?? 'Discard');

  let naturalWidth = $state(0);
  let naturalHeight = $state(0);
  let videoElement = $state<HTMLVideoElement | null>(null);
  let root = $state<HTMLElement | null>(null);
  let promptButton = $state<HTMLButtonElement | null>(null);
  let failedUrl = $state<string | null>(null);
  let editing = $state(false);
  // The decision sent and the reason the server refused one; both belong to the review they were made for. Each
  // review has its own iteration and attempt (a repeat after a discard or a retake is another attempt of the same iteration)
  // and, when it has a preview, its own preview version.
  let sending = $state<{ jobId: string; render: string | null; iteration: number; attempt: number } | null>(null);
  let rejected = $state<{ jobId: string; render: string | null; iteration: number; attempt: number; reason: string; source: DecisionSource } | null>(null);

  const mediaUrl = $derived(videoUrl ?? job.previewUrl);
  const size = $derived<ReviewSize | null>(naturalWidth > 0 && naturalHeight > 0 ? { width: naturalWidth, height: naturalHeight } : null);
  const line = $derived(reviewLine(job, size));
  const iteration = $derived(job.review?.iteration ?? 0);
  const attempt = $derived(job.review?.attempt ?? 1);
  // A retake inside a video made in parts is the same iteration and attempt again; only the server's review version tells its pause apart.
  const version = $derived(job.review?.version ?? 0);
  const busy = $derived(sending?.jobId === job.job_id && sending.render === mediaUrl && sending.iteration === iteration && sending.attempt === attempt);
  const refusal = $derived(
    rejected?.jobId === job.job_id && rejected.render === mediaUrl && rejected.iteration === iteration && rejected.attempt === attempt ? rejected : null
  );
  const shownUrl = $derived(mediaUrl && failedUrl !== mediaUrl ? mediaUrl : null);
  const label = $derived(video && job.videoPart && job.videoPart.parts > 1 ? `Review, part ${job.videoPart.part} of ${job.videoPart.parts}` : 'Review');

  /** Make a decision; true when the server took it. */
  async function decide(action: Decision, body?: DecisionBody, source: DecisionSource = 'screen'): Promise<boolean> {
    if (busy || offline || !decisions.includes(action)) return false;
    const callback = { approve: onapprove, retake: onretake, discard: ondiscard }[action];
    const target = { jobId: job.job_id, render: mediaUrl, iteration, attempt };
    rejected = null;
    sending = target;
    try {
      const result = body ? callback(job.job_id, body) : callback(job.job_id);
      if (result) await result;
      // Left set on success: the render stays until the server's job_resumed event clears the review.
      return true;
    } catch (error) {
      sending = null;
      rejected = { ...target, reason: errorText(error, 'Try again.'), source };
      return false;
    }
  }

  function togglePlayback(): void {
    if (!videoElement) return;
    if (videoElement.paused) void videoElement.play()?.catch(() => {});
    else videoElement.pause();
  }

  /** Close the editor, dropping what was typed; focus goes back to the prompt line. */
  function closeEditor(): void {
    editing = false;
    void tick().then(() => promptButton?.focus());
  }

  async function retakeEdited(text: string | null): Promise<void> {
    const sent = await decide('retake', text === null ? undefined : { prompt: text }, 'editor');
    if (sent) editing = false;
  }

  // A review that changes under an open editor (decided on another device, or the next part) takes the editor with it.
  $effect(() => {
    void iteration;
    void attempt;
    void version;
    untrack(() => { editing = false; });
  });

  // An image's review puts focus on Approve, so Enter decides. A video's puts it on the review itself: Approve keeps the
  // clip, and Space, which plays a video everywhere else, must not approve it unwatched. Focus is not trapped, and it moves
  // only when nothing else has it: not a field being typed in, not a menu or other control the user is working in, and not
  // while a dialog (the asset viewer) is open, since an Enter there must not decide a render nobody has seen.
  $effect(() => {
    void iteration;
    void attempt;
    void version;
    const active = document.activeElement;
    const idle = !active || active === document.body || active === document.documentElement
      || !!root?.contains(active) || (active instanceof HTMLButtonElement && active.disabled);
    if (!idle || isTyping(active) || hasOpenModal()) return;
    if (untrack(() => video)) root?.focus({ preventScroll: true });
    else root?.querySelector<HTMLElement>('[data-decision="approve"]:not(:disabled)')?.focus();
  });

  // A new render has its own size, which is not known until it has loaded.
  $effect(() => {
    void mediaUrl;
    naturalWidth = 0;
    naturalHeight = 0;
  });

  // Leaving the review (or the video element going away) stops the player and drops its source, so the browser
  // stops buffering a render that is about to be deleted. A changed source needs no such step: the browser abandons
  // the old load itself when `src` changes.
  $effect(() => {
    const player = videoElement;
    if (!player) return;
    return () => {
      player.pause();
      player.removeAttribute('src');
      player.load();
      releasePlayback(player);
    };
  });

  $effect(() => {
    function handleKeydown(event: KeyboardEvent): void {
      if (video && event.key === ' ') {
        // Space plays and pauses the clip when no control has the keyboard; a button, link or the player's own controls keep their Space.
        if (event.defaultPrevented || !isPlainKey(event) || !videoElement || !isUnfocusedTarget(event.target) || inMenu(event.target) || hasOpenModal()) return;
        event.preventDefault();
        if (!event.repeat) togglePlayback();
        return;
      }
      if (!acceptsPageShortcut(event)) return;
      const action = KEYS[event.key.toLowerCase()];
      if (!action || !decisions.includes(action)) return;
      event.preventDefault();
      if (!event.repeat) void decide(action);
    }
    document.addEventListener('keydown', handleKeydown);
    return () => document.removeEventListener('keydown', handleKeydown);
  });

  // The clip opens one second before the new footage, so the join can be watched. iOS Safari can ignore a position set
  // before the clip has data, so it is set again when the clip can play and when it starts, until a seek has happened.
  let openedAtJoin = false;

  function openAtJoin(event: Event & { currentTarget: HTMLVideoElement }): void {
    const target = Math.max(0, (job.review?.start ?? 0) - 1);
    if (openedAtJoin || target === 0) return;
    event.currentTarget.currentTime = target;
  }
</script>

{#if video}
  <div
    bind:this={root}
    class="review-stage video"
    role="dialog"
    aria-modal="false"
    aria-label={label}
    tabindex="-1"
    data-review={`${iteration}-${attempt}-${version}`}
  >
    <div class="review-media">
      {#if shownUrl}
        <video
          bind:this={videoElement}
          src={shownUrl}
          aria-label="The clip to review"
          preload="auto"
          playsinline
          controls
          muted={!sound}
          onloadstart={() => { openedAtJoin = false; }}
          onloadedmetadata={openAtJoin}
          oncanplay={openAtJoin}
          onseeked={() => { openedAtJoin = true; }}
          onplay={(event) => { openAtJoin(event); claimPlayback(event.currentTarget); }}
          onerror={(event) => { failedUrl = event.currentTarget.getAttribute('src'); }}
        ></video>
      {:else}
        <p class="ui-help">This clip can’t be shown.</p>
      {/if}
    </div>
    <div class="review-side">
      <p class="review-line" class:sr-only={!line} role="status">{line || 'Ready for review'}</p>
      {#if refusal?.source === 'screen'}<Alert tone="error" live>The decision didn’t go through. {refusal.reason}</Alert>{/if}
      <div class="review-foot">
        {#if decisions.includes('retake')}
          <button type="button" class="review-prompt" class:blank={prompt.trim() === ''} bind:this={promptButton} aria-haspopup="dialog" disabled={busy || offline} onclick={() => { editing = true; }}>
            <span class="review-prompt-text">{prompt.trim() === '' ? 'What happens' : prompt}</span>
            <span class="review-prompt-edit">Edit</span><span class="sr-only"> the prompt</span>
          </button>
        {/if}
        <ActionBar class="review-actions" busy={busy || offline}>
          {#if decisions.includes('approve')}
            <Button variant="primary" data-decision="approve" disabled={busy || offline} title="Approve (Y)" aria-keyshortcuts="Y" onclick={() => void decide('approve')}>Approve</Button>
          {/if}
          {#if decisions.includes('retake')}
            <Button data-decision="retake" disabled={busy || offline} title="Retake (R)" aria-keyshortcuts="R" onclick={() => void decide('retake')}>Retake</Button>
          {/if}
          {#if decisions.includes('discard')}
            <Button data-decision="discard" disabled={busy || offline} title={`${discardLabel} (N)`} aria-keyshortcuts="N" onclick={() => void decide('discard')}>{discardLabel}</Button>
          {/if}
        </ActionBar>
      </div>
    </div>
  </div>
  {#if editing}
    <RetakeDialog {prompt} busy={busy || offline} refusal={refusal?.source === 'editor' ? refusal.reason : null} onretake={(text) => void retakeEdited(text)} onclose={closeEditor} />
  {/if}
{:else}
  <div bind:this={root} class="review-stage" role="dialog" aria-modal="false" aria-label="Review" data-review={`${iteration}-${attempt}-${version}`}>
    <div class="review-media">
      {#if shownUrl}
        <img
          src={shownUrl}
          alt="The small render, waiting for your decision"
          bind:naturalWidth
          bind:naturalHeight
          onerror={(event) => { failedUrl = event.currentTarget.getAttribute('src'); }}
        />
      {:else}
        <p class="ui-help">The small render is not available to show. You can still approve, retake or discard it.</p>
      {/if}
    </div>
    <p class="review-line" role="status">{line}</p>
    {#if refusal}<Alert tone="error" live>The decision didn’t go through. {refusal.reason}</Alert>{/if}
    <ActionBar class="review-actions">
      {#if decisions.includes('approve')}
        <Button variant="primary" data-decision="approve" disabled={busy || offline} aria-label="Approve" title={`Upscale this ${noun} (Y)`} onclick={() => void decide('approve')}>
          <Icon name="check" size={14} />Approve<kbd aria-hidden="true">Y</kbd>
        </Button>
      {/if}
      {#if decisions.includes('retake')}
        <Button data-decision="retake" disabled={busy || offline} aria-label="Retake" title={`Make this ${noun} again with a new seed (R)`} onclick={() => void decide('retake')}>
          <Icon name="reuse" size={14} />Retake<kbd aria-hidden="true">R</kbd>
        </Button>
      {/if}
      {#if decisions.includes('discard')}
        <Button data-decision="discard" disabled={busy || offline} aria-label="Discard" title={`Skip this ${noun}: no upscale, nothing saved (N)`} onclick={() => void decide('discard')}>
          <Icon name="close" size={14} />Discard<kbd aria-hidden="true">N</kbd>
        </Button>
      {/if}
    </ActionBar>
  </div>
{/if}

<style>
  .review-stage { display: flex; flex-direction: column; align-items: center; gap: 10px; width: 100%; height: 100%; min-height: 0; padding: 16px; }
  .review-stage:focus { outline: none; }
  .review-media { display: flex; flex: 1; align-items: center; justify-content: center; width: 100%; min-height: 0; }
  .review-media img, .review-media video { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: var(--radius-md); }
  .review-line { flex: none; font-size: var(--text-ui); color: var(--color-text-secondary); font-variant-numeric: tabular-nums; }
  .review-stage :global(.review-actions) { flex: none; flex-wrap: wrap; justify-content: center; }

  /* A video's review: the prompt line and the three buttons sit right of Blob (72 px; 48 on a phone), on one row where they fit. */
  .review-side { display: contents; }
  .review-foot { display: flex; flex-wrap: wrap; align-items: center; align-content: center; gap: 8px; width: 100%; min-height: 68px; padding-left: 76px; }
  .review-prompt {
    display: flex; flex: 1 1 200px; align-items: center; gap: 12px; min-width: 0; height: var(--spacing-bar); padding: 0 12px;
    border: 0; border-radius: var(--radius-md); background: var(--color-bg-fill); color: var(--color-text-secondary);
    font-size: var(--text-content); text-align: left; cursor: text;
  }
  .review-prompt-text { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .review-prompt.blank .review-prompt-text { color: var(--color-text-muted); }
  .review-prompt-edit { flex: none; font-weight: 600; color: var(--color-primary-main); }
  .review-prompt:disabled { opacity: 0.4; cursor: default; }
  @media (hover: hover) {
    .review-prompt:hover:not(:disabled) { background: var(--color-bg-control-hover); }
    .review-prompt:hover:not(:disabled):not(.blank) .review-prompt-text { color: var(--color-text-primary); }
  }
  @media (hover: none) {
    .review-prompt:active:not(:disabled) { background: var(--color-bg-control-hover); }
    .review-prompt:active:not(:disabled):not(.blank) .review-prompt-text { color: var(--color-text-primary); }
  }
  .video :global(.review-actions) { flex: none; flex-wrap: nowrap; margin-inline: auto; }
  .video :global(.review-actions .ui-btn) { white-space: nowrap; }
  @media (max-width: 639px), (max-height: 499px) {
    .review-foot { min-height: 0; padding-left: 0; }
    .review-prompt { flex-basis: 100%; }
    .video :global(.review-actions) { display: grid; grid-template-columns: 1fr 1fr; width: 100%; }
    .video :global([data-decision='discard']) { grid-column: 1 / -1; margin-left: 52px; }
  }
  @media (max-height: 499px) {
    .review-stage.video { flex-direction: row; gap: 12px; padding: 8px; }
    .video .review-media { flex: 1; width: auto; height: 100%; margin-left: 52px; }
    .video .review-side { display: flex; flex: none; flex-direction: column; align-items: center; justify-content: center; gap: 8px; width: 272px; }
    .video :global([data-decision='discard']) { margin-left: 0; }
  }
</style>
