<script lang="ts">
  import { tick, untrack } from 'svelte';
  import { errorText } from '$lib/api/client';
  import { Button, Icon } from '$lib/components/atoms';
  import { acceptsPageShortcut, hasOpenModal, inMenu, isPlainKey, isTyping, isUnfocusedTarget } from '$lib/keyboard';
  import { layout } from '$lib/state/layoutMode.svelte';
  import { claimPlayback, releasePlayback } from '$lib/state/nowPlaying';
  import { isVideo, itemNoun, reviewDecisions, reviewHasSound, reviewLine, reviewSceneScope, reviewVideoUrl, type ReviewSize } from '$lib/state/jobView';
  import type { ActiveJobState } from '$lib/types';
  import ActionBar from './ActionBar.svelte';
  import ActionMenu, { type ActionMenuEntry } from './ActionMenu.svelte';
  import Alert from './Alert.svelte';
  import ReviewEditor from './ReviewEditor.svelte';

  type Decision = 'approve' | 'retake' | 'discard';
  /** The edited action of a retake or of the next part with an approve, and the edited scene; only what changed, and a decision without an edit sends no body. */
  type DecisionBody = { prompt?: string; next_prompt?: string; scene?: string };
  type DecisionCallback = (jobId: string, body?: DecisionBody) => void | Promise<unknown>;
  /** Where a decision was made: the screen's buttons and keys, or the editor of the prompt. */
  type DecisionSource = 'screen' | 'editor';
  /** What the editor is for: the clip's own prompt (Retake) or the next part's text (Approve and continue). */
  type EditorKind = 'retake' | 'next';
  /** The control that opened the editor, which gets focus back when it closes. */
  type Opener = 'prompt-line' | 'approve-menu';

  const EDITOR_ID = 'review-editor';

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
  // Present, even empty, only when the video has a next part: Approve can then send it edited.
  const nextPrompt = $derived(video ? job.review?.next_prompt : undefined);
  const hasNext = $derived(nextPrompt !== undefined && decisions.includes('approve'));
  // The scene the clip was sent with, present (even empty) for a video: the editor can then change it.
  const scene = $derived(video ? job.review?.scene : undefined);
  const nextNumber = $derived(job.videoPart ? job.videoPart.part + 1 : null);
  const nextHeading = $derived(job.videoPart && nextNumber ? `Part ${nextNumber} of ${job.videoPart.parts}` : 'Next part');

  let naturalWidth = $state(0);
  let naturalHeight = $state(0);
  let videoElement = $state<HTMLVideoElement | null>(null);
  let root = $state<HTMLElement | null>(null);
  let chevron = $state<HTMLButtonElement | null>(null);
  let failedUrl = $state<string | null>(null);
  let editing = $state<EditorKind | null>(null);
  let opener = $state<Opener | null>(null);
  let editorFocus = $state<'box' | 'heading'>('box');
  let menuOpen = $state(false);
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

  const approveMenuItems = $derived<ActionMenuEntry[]>([
    { kind: 'item', id: 'approve-edit-next', label: 'Approve and edit next part…', hint: layout.coarse ? undefined : 'E', onselect: () => openNext(false) }
  ]);

  /** Open the editor on the clip's own prompt. A touch screen starts on the heading, so the keyboard stays down until the box is tapped. */
  function openRetake(): void {
    if (busy || offline || editing) return;
    opener = 'prompt-line';
    editorFocus = layout.coarse ? 'heading' : 'box';
    editing = 'retake';
  }

  /** Open the editor on the next part's text; a key puts the caret in the box on any device. */
  function openNext(fromKey: boolean): void {
    if (!hasNext || busy || offline || editing) return;
    opener = 'approve-menu';
    editorFocus = fromKey || !layout.coarse ? 'box' : 'heading';
    editing = 'next';
  }

  /** Close the editor, dropping what was typed; focus goes back to the control that opened it, as it is drawn again. */
  async function closeEditor(): Promise<void> {
    const from = opener;
    editing = null;
    opener = null;
    rejected = null;
    await tick();
    const again = from === 'prompt-line' ? root?.querySelector<HTMLElement>('.review-prompt') : from === 'approve-menu' ? root?.querySelector<HTMLElement>('.review-approve-more') : null;
    (again ?? root)?.focus();
  }

  async function submitEdited(text: string | null, newScene: string | null): Promise<void> {
    const kind = editing;
    const body: DecisionBody = {
      ...(text === null ? {} : kind === 'retake' ? { prompt: text } : { next_prompt: text }),
      ...(newScene === null ? {} : { scene: newScene })
    };
    await decide(kind === 'retake' ? 'retake' : 'approve', Object.keys(body).length > 0 ? body : undefined, 'editor');
  }

  /** A tap on the clip puts the keyboard away, so the clip grows back; the tap itself still lands. */
  function releaseKeyboard(): void {
    const active = document.activeElement;
    if (editing && active instanceof HTMLTextAreaElement && root?.contains(active)) active.blur();
  }

  // A review that changes under an open editor (decided on another device, or the next part) takes the editor with it.
  $effect(() => {
    void iteration;
    void attempt;
    void version;
    untrack(() => {
      editing = null;
      opener = null;
      menuOpen = false;
    });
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
      // While the editor is open no decision key decides, wherever focus is: the heading, its buttons or the page.
      if (!acceptsPageShortcut(event) || editing) return;
      if (event.key.toLowerCase() === 'e') {
        if (!hasNext || busy || offline) return;
        event.preventDefault();
        if (!event.repeat) openNext(true);
        return;
      }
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
    <div class="review-body" class:editing={editing !== null}>
      <!-- svelte-ignore a11y_no_static_element_interactions -->
      <div class="review-media" onpointerdown={releaseKeyboard}>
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
        {#if !editing && refusal?.source === 'screen'}<Alert tone="error" live>The decision didn’t go through. {refusal.reason}</Alert>{/if}
        <div class="review-foot" class:editing={editing !== null}>
          {#if editing === 'retake'}
            <ReviewEditor
              id={EDITOR_ID}
              heading="Retake"
              boxLabel="Action"
              placeholder="What happens"
              submitLabel="Retake"
              action="retake"
              text={prompt}
              {scene}
              sceneScope={reviewSceneScope('retake', job.videoPart)}
              focus={editorFocus}
              sending={busy}
              {offline}
              refusal={refusal?.source === 'editor' ? refusal.reason : null}
              onsubmit={(text, newScene) => void submitEdited(text, newScene)}
              onclose={() => void closeEditor()}
            />
          {:else if editing === 'next'}
            <ReviewEditor
              id={EDITOR_ID}
              heading={nextHeading}
              boxLabel={nextNumber ? `Action of part ${nextNumber}` : 'Action of the next part'}
              placeholder="Leave empty to carry on from this clip"
              submitLabel="Approve and continue"
              action="approve-next"
              text={nextPrompt ?? ''}
              {scene}
              sceneScope={reviewSceneScope('next', job.videoPart)}
              focus={editorFocus}
              sending={busy}
              {offline}
              refusal={refusal?.source === 'editor' ? refusal.reason : null}
              onsubmit={(text, newScene) => void submitEdited(text, newScene)}
              onclose={() => void closeEditor()}
            />
          {:else}
            {#if decisions.includes('retake')}
              <button type="button" class="review-prompt" class:blank={prompt.trim() === ''} aria-expanded="false" aria-controls={EDITOR_ID} disabled={busy || offline} onclick={openRetake}>
                <span class="review-prompt-text">{prompt.trim() === '' ? 'What happens' : prompt}</span>
                <span class="review-prompt-edit">Edit</span><span class="sr-only"> the prompt</span>
              </button>
            {/if}
            <ActionBar class="review-actions" busy={busy || offline}>
              {#if decisions.includes('approve')}
                {#if hasNext}
                  <span class="review-approve-split">
                    <Button variant="primary" data-decision="approve" disabled={busy || offline} title="Approve (Y)" aria-keyshortcuts="Y" onclick={() => void decide('approve')}>Approve</Button>
                    <button
                      bind:this={chevron}
                      type="button"
                      class="ui-btn ui-btn-primary review-approve-more"
                      aria-label="More ways to approve"
                      title="More ways to approve"
                      aria-haspopup="menu"
                      aria-expanded={menuOpen}
                      disabled={busy || offline}
                      onclick={() => { menuOpen = true; }}
                    ><Icon name="chevdown" size={14} /></button>
                  </span>
                {:else}
                  <Button variant="primary" data-decision="approve" disabled={busy || offline} title="Approve (Y)" aria-keyshortcuts="Y" onclick={() => void decide('approve')}>Approve</Button>
                {/if}
              {/if}
              {#if decisions.includes('retake')}
                <Button data-decision="retake" disabled={busy || offline} title="Retake (R)" aria-keyshortcuts="R" onclick={() => void decide('retake')}>Retake</Button>
              {/if}
              {#if decisions.includes('discard')}
                <Button data-decision="discard" disabled={busy || offline} title={`${discardLabel} (N)`} aria-keyshortcuts="N" onclick={() => void decide('discard')}>{discardLabel}</Button>
              {/if}
            </ActionBar>
          {/if}
        </div>
      </div>
    </div>
  </div>
  {#if hasNext}
    <ActionMenu open={menuOpen} anchor={chevron} label="Approve" align="end" side="above" items={approveMenuItems} onclose={() => { menuOpen = false; }} />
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
  .review-media { display: flex; flex: 1 1 0; align-items: center; justify-content: center; width: 100%; min-height: 0; }
  .review-media img, .review-media video { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: var(--radius-md); }
  .review-line { flex: none; font-size: var(--text-ui); color: var(--color-text-secondary); font-variant-numeric: tabular-nums; }
  .review-stage :global(.review-actions) { flex: none; flex-wrap: wrap; justify-content: center; }

  /* A video's review: the root is the size container (the editor's short layout asks how tall the review is, which a viewport query cannot say
     on iOS with the keyboard up), and .review-body carries the layout. The prompt line and the three buttons sit right of Blob
     (--blob-room: 72 px, 48 on a phone, plus a gap), on one row where they fit. */
  .review-stage.video { --blob-room: 76px; display: block; padding: 0; container: review-stage / size; }
  .review-body { display: flex; flex-direction: column; align-items: center; gap: 10px; width: 100%; height: 100%; min-height: 0; padding: 16px; }
  .review-side { display: contents; }
  .review-foot { display: flex; flex-wrap: wrap; align-items: center; align-content: center; gap: 8px; width: 100%; min-height: 68px; padding-left: var(--blob-room); }
  .review-foot.editing { display: block; min-height: 0; }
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

  /* Approve as a split: the chevron's overlay-coloured gap is the divider. */
  .review-approve-split { display: flex; flex: none; gap: 1px; }
  .video :global(.review-approve-split > [data-decision='approve']) { border-radius: var(--radius-sm) 0 0 var(--radius-sm); }
  .video :global(.review-actions .review-approve-more) { width: 32px; padding: 0; border-radius: 0 var(--radius-sm) var(--radius-sm) 0; }
  @media (pointer: coarse) { .video :global(.review-actions .review-approve-more) { width: 44px; } }

  @media (max-width: 639px), (max-height: 499px) {
    .review-stage.video { --blob-room: 52px; }
    .review-foot { min-height: 0; padding-left: 0; }
    .review-prompt { flex-basis: 100%; }
    .video :global(.review-actions) { display: grid; grid-template-columns: 1fr 1fr; width: 100%; }
    .video :global([data-decision='discard']) { grid-column: 1 / -1; margin-left: var(--blob-room); }
    .review-approve-split { min-width: 0; }
    .video :global(.review-approve-split > [data-decision='approve']) { flex: 1; min-width: 0; }
    .review-body.editing .review-line { display: none; }
  }
  @media (max-height: 499px) {
    .review-body { flex-direction: row; gap: 12px; padding: 8px; }
    .review-media { flex: 1; width: auto; height: 100%; margin-left: var(--blob-room); }
    .review-side { display: flex; flex: none; flex-direction: column; align-items: center; justify-content: safe center; gap: 8px; width: 272px; max-height: 100%; overflow-y: auto; }
    .video :global([data-decision='discard']) { margin-left: 0; }
  }
  /* A short review (an iPad with the keyboard docked, a short window): the editor takes the phone's column beside the clip. */
  @container review-stage (max-height: 400px) and (min-width: 560px) {
    .review-body.editing { flex-direction: row; gap: 12px; padding: 8px; }
    .review-body.editing .review-media { flex: 1; width: auto; height: 100%; margin-left: var(--blob-room); }
    .review-body.editing .review-side { display: flex; flex: none; flex-direction: column; justify-content: safe center; gap: 8px; width: 272px; height: 100%; overflow-y: auto; }
    .review-body.editing .review-line { display: none; }
    .review-body.editing .review-foot { padding-left: 0; }
  }
</style>
