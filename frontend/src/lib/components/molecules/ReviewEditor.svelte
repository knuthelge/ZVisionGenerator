<script lang="ts">
  import { onMount, tick, untrack } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { pushEscapeLayer } from '$lib/actions/escapeStack';
  import Alert from './Alert.svelte';

  interface Props {
    /** The editor's id, which the control that opens it points to with `aria-controls`. */
    id: string;
    /** What the editor is for: "Retake", or the next part's name. */
    heading: string;
    /** The action box's accessible name. */
    boxLabel: string;
    /** Shown in an empty box. */
    placeholder: string;
    /** The primary button's text. */
    submitLabel: string;
    /** Which edit this is, for `data-action` on the primary button. */
    action: 'retake' | 'approve-next';
    /** The text the box starts with. */
    text: string;
    /** Where focus goes on open: the box with the caret at the end, or the heading (touch, so the keyboard stays down). */
    focus: 'box' | 'heading';
    /** A decision is being sent: the box is read-only and Cancel and the primary button wait. */
    sending: boolean;
    /** The connection is down: the primary button waits; the box and Cancel stay usable. */
    offline: boolean;
    /** Why the server refused the decision; the editor stays open with the text. */
    refusal: string | null;
    /** A video's scene as the review has it, possibly empty; undefined for a review with no scene to edit, which gets no scene block. */
    scene?: string;
    /** Which parts an edited scene reaches ("Parts 14–16", "Part 16"), or empty for a single clip. */
    sceneScope?: string;
    /** Send the decision; the edited action and scene go with it, each null when it is as it was. */
    onsubmit: (text: string | null, scene: string | null) => void;
    /** The editor was dismissed: Cancel or Esc. The edit is dropped. */
    onclose: () => void;
  }

  let { id, heading, boxLabel, placeholder, submitLabel, action, text: initial, focus, sending, offline, refusal, scene, sceneScope = '', onsubmit, onclose }: Props = $props();

  // Each time the editor opens it starts from the review's own text.
  let text = $state(untrack(() => initial));
  let title = $state<HTMLElement | null>(null);
  let box = $state<HTMLTextAreaElement | null>(null);
  // The scene block starts as a line and, once opened, stays open until the editor closes, so an edit is never out of sight.
  let sceneOpen = $state(false);
  let sceneText = $state(untrack(() => scene ?? ''));
  let sceneBox = $state<HTMLTextAreaElement | null>(null);
  const sceneBlank = $derived((scene ?? '').trim() === '');
  const sceneChanged = $derived(scene !== undefined && sceneText !== scene);
  const sceneBoxId = $derived(`${id}-scene-box`);
  const sceneScopeId = $derived(`${id}-scene-scope`);

  function submit(): void {
    if (sending || offline) return;
    onsubmit(text === initial ? null : text, sceneOpen && sceneChanged ? sceneText : null);
  }

  /** Put the caret at the end of the scene box. */
  function focusScene(): void {
    if (!sceneBox) return;
    sceneBox.focus();
    sceneBox.setSelectionRange(sceneBox.value.length, sceneBox.value.length);
  }

  async function openScene(): Promise<void> {
    if (sending) return;
    sceneOpen = true;
    await tick();
    focusScene();
  }

  function undoScene(): void {
    sceneText = scene ?? '';
    focusScene();
  }

  function cancel(): void {
    if (!sending) onclose();
  }

  // Esc closes the editor alone: as a layer of the escape stack it never reaches the job's Stop. While a decision is on its way it is still taken, and does nothing.
  $effect(() => pushEscapeLayer(cancel));

  // Next frame, after a menu that opened the editor has put focus back where it was.
  onMount(() => {
    const frame = requestAnimationFrame(() => {
      if (focus === 'heading') {
        title?.focus({ preventScroll: true });
      } else if (box) {
        box.focus();
        box.setSelectionRange(box.value.length, box.value.length);
      }
    });
    return () => cancelAnimationFrame(frame);
  });

  function onkeydown(event: KeyboardEvent): void {
    if (event.key !== 'Enter' || !(event.metaKey || event.ctrlKey) || event.altKey) return;
    event.preventDefault();
    if (!event.repeat) submit();
  }
</script>

<!-- Ctrl/Cmd+Enter submits from the box or either button; the group itself takes no key. -->
<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
<div {id} class="review-editor" role="group" aria-labelledby="{id}-title" data-action={action} aria-busy={sending ? 'true' : undefined} {onkeydown}>
  <h2 bind:this={title} id="{id}-title" class="review-editor-title" tabindex="-1">{heading}</h2>
  {#if refusal}<Alert tone="error" live>The decision didn’t go through. {refusal}</Alert>{/if}
  <div class="ui-prompt-box review-editor-box">
    <textarea
      bind:this={box}
      class="ui-part-text"
      aria-label={boxLabel}
      {placeholder}
      rows="1"
      readonly={sending}
      bind:value={text}
      use:autogrow={text}
    ></textarea>
  </div>
  {#if scene !== undefined}
    <div class="review-scene">
      {#if !sceneOpen}
        <button
          type="button"
          class="review-scene-line"
          class:blank={sceneBlank}
          aria-expanded="false"
          aria-controls={sceneBoxId}
          aria-describedby={sceneScope ? sceneScopeId : undefined}
          disabled={sending}
          onclick={() => void openScene()}
        >
          <span class="review-scene-name">Scene</span>
          <span class="review-scene-text">{sceneBlank ? 'None' : scene}</span>
          <span class="review-scene-edit">{sceneBlank ? 'Add' : 'Edit'}</span><span class="sr-only"> the scene</span>
        </button>
        {#if sceneScope}<span id={sceneScopeId} class="sr-only">{sceneScope}</span>{/if}
      {:else}
        <div class="review-scene-head">
          <label class="ui-label" for={sceneBoxId}>Scene</label>
          {#if sceneScope}<span id={sceneScopeId} class="review-scene-scope">· {sceneScope}</span>{/if}
          {#if sceneChanged && !sending}<button type="button" class="review-scene-undo" onclick={undoScene}>Undo changes</button>{/if}
        </div>
        <div class="ui-prompt-box">
          <textarea
            bind:this={sceneBox}
            id={sceneBoxId}
            class="ui-part-text"
            aria-describedby={sceneScope ? sceneScopeId : undefined}
            placeholder="Who and where, look, style, camera"
            rows="1"
            readonly={sending}
            bind:value={sceneText}
            use:autogrow={sceneText}
          ></textarea>
        </div>
      {/if}
    </div>
  {/if}
  <button type="button" class="ui-btn review-editor-cancel" disabled={sending} onclick={cancel}>Cancel</button>
  <button type="button" class="ui-btn ui-btn-primary review-editor-submit" data-action={action} disabled={sending || offline} onclick={submit}>{submitLabel}</button>
</div>

<style>
  .review-editor { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 8px; align-items: center; width: 100%;
    grid-template-areas: 'title title title' 'alert alert alert' 'box box box' 'scene scene scene' '. cancel submit'; }
  .review-editor-title { grid-area: title; margin: 0; font-family: var(--font-heading); font-size: var(--text-content); font-weight: 800; line-height: 20px; color: var(--color-text-primary); }
  .review-editor-title:focus { outline: none; }
  .review-editor > :global(.ui-alert) { grid-area: alert; }
  .review-editor-box { grid-area: box; }
  .review-editor-box .ui-part-text { min-height: calc(3lh + 18px); max-height: calc(8lh + 18px); }
  .review-editor-cancel { grid-area: cancel; }
  .review-scene { grid-area: scene; min-width: 0; }
  .review-scene .ui-part-text { min-height: calc(2lh + 18px); max-height: calc(4lh + 18px); }
  .review-editor-submit { grid-area: submit; }
  .review-editor .ui-btn { height: var(--spacing-bar); padding: 0 14px; font-size: var(--text-content); }

  /* The scene: one quiet row that shows the scene itself, opened by its Edit; opened, a label row over a smaller box. */
  .review-scene-line {
    display: flex; align-items: center; gap: 10px; width: 100%; min-width: 0; height: var(--spacing-bar); padding: 0 12px;
    border: 0; border-radius: var(--radius-md); background: var(--color-bg-surface); color: var(--color-text-secondary);
    font: inherit; font-size: var(--text-ui); text-align: left; cursor: pointer;
  }
  .review-scene-name { flex: none; font-weight: 600; color: var(--color-text-muted); }
  .review-scene-text { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .review-scene-line.blank .review-scene-text { color: var(--color-text-muted); }
  .review-scene-edit { flex: none; font-weight: 600; color: var(--color-primary-main); }
  .review-scene-line:focus-visible { outline: 2px solid var(--color-primary-main); outline-offset: 2px; }
  .review-scene-line:disabled { opacity: 0.4; cursor: default; }
  @media (hover: hover) {
    .review-scene-line:hover:not(:disabled) { background: var(--color-bg-control-hover); }
    .review-scene-line:hover:not(:disabled) .review-scene-name { color: var(--color-text-secondary); }
    .review-scene-line:hover:not(:disabled) .review-scene-text { color: var(--color-text-primary); }
  }
  @media (hover: none) { .review-scene-line:active:not(:disabled) { background: var(--color-bg-control-hover); } }
  .review-scene-head { display: flex; align-items: center; gap: 4px; min-height: 22px; margin-bottom: 4px; }
  .review-scene-head .ui-label { flex: none; }
  .review-scene-scope { min-width: 0; font-size: var(--text-ui); color: var(--color-text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .review-scene-undo { flex: none; margin-left: auto; border: 0; padding: 0; background: none; font: inherit; font-size: var(--text-meta); font-weight: 600; color: var(--color-text-muted); cursor: pointer; }
  @media (hover: hover) { .review-scene-undo:hover { color: var(--color-text-primary); } }
  @media (pointer: coarse) {
    .review-scene-undo { min-height: 32px; padding: 0 4px; margin-right: -4px; }
    .review-scene-head { min-height: 32px; margin-bottom: 0; }
  }

  /* A phone: Cancel moves up beside the heading, and the primary button takes its own row, right of Blob. */
  @media (max-width: 639px), (max-height: 499px) {
    .review-editor { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'title cancel' 'alert alert' 'box box' 'scene scene' 'submit submit'; }
    .review-editor-box .ui-part-text { min-height: calc(2lh + 18px); max-height: calc(4lh + 18px); }
    .review-scene .ui-part-text { max-height: calc(3lh + 18px); }
    .review-editor-submit { margin-left: var(--blob-room); }
  }
  @media (max-height: 499px) {
    .review-editor-submit { margin-left: 0; }
  }
  /* A short review (an iPad with the keyboard docked, a short window): the clip sits left and the editor takes the phone's column. */
  @container review-stage (max-height: 400px) and (min-width: 560px) {
    .review-editor { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'title cancel' 'alert alert' 'box box' 'scene scene' 'submit submit'; }
    .review-editor-box .ui-part-text { min-height: calc(2lh + 18px); max-height: calc(3lh + 18px); }
    .review-scene .ui-part-text { max-height: calc(3lh + 18px); }
    .review-editor-submit { margin-left: 0; }
  }
  /* A short review with the scene open (a phone with the keyboard up, a phone sideways, an iPad with the keyboard docked): both boxes cap at two lines. */
  @container review-stage (max-height: 520px) {
    .review-editor:has(.review-scene .ui-prompt-box) .ui-part-text { max-height: calc(2lh + 18px); }
  }
  /* Very short (iOS Safari's worst case): the box not being typed in drops to one line. */
  @container review-stage (max-height: 440px) and (max-width: 559px) {
    .review-editor:has(.review-scene textarea:focus) .review-editor-box .ui-part-text,
    .review-editor:has(.review-editor-box textarea:focus) .review-scene .ui-part-text { min-height: calc(1lh + 18px); max-height: calc(1lh + 18px); }
  }
  @container review-stage (max-height: 220px) {
    .review-editor .ui-part-text { min-height: calc(1lh + 18px); max-height: calc(2lh + 18px); }
  }
</style>
