<script lang="ts">
  import { onMount, untrack } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { pushEscapeLayer } from '$lib/actions/escapeStack';
  import Alert from './Alert.svelte';

  interface Props {
    /** The editor's id, which the control that opens it points to with `aria-controls`. */
    id: string;
    /** What the editor is for: "Retake", or the next part's name. */
    heading: string;
    /** The box's accessible name. */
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
    /** Send the decision; the edited text goes with it, or null when the text is as it was. */
    onsubmit: (text: string | null) => void;
    /** The editor was dismissed: Cancel or Esc. The edit is dropped. */
    onclose: () => void;
  }

  let { id, heading, boxLabel, placeholder, submitLabel, action, text: initial, focus, sending, offline, refusal, onsubmit, onclose }: Props = $props();

  // Each time the editor opens it starts from the review's own text.
  let text = $state(untrack(() => initial));
  let title = $state<HTMLElement | null>(null);
  let box = $state<HTMLTextAreaElement | null>(null);

  function submit(): void {
    if (sending || offline) return;
    onsubmit(text === initial ? null : text);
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
  <button type="button" class="ui-btn review-editor-cancel" disabled={sending} onclick={cancel}>Cancel</button>
  <button type="button" class="ui-btn ui-btn-primary review-editor-submit" data-action={action} disabled={sending || offline} onclick={submit}>{submitLabel}</button>
</div>

<style>
  .review-editor { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; gap: 8px; align-items: center; width: 100%;
    grid-template-areas: 'title title title' 'alert alert alert' 'box box box' '. cancel submit'; }
  .review-editor-title { grid-area: title; margin: 0; font-family: var(--font-heading); font-size: var(--text-content); font-weight: 800; line-height: 20px; color: var(--color-text-primary); }
  .review-editor-title:focus { outline: none; }
  .review-editor > :global(.ui-alert) { grid-area: alert; }
  .review-editor-box { grid-area: box; }
  .review-editor-box .ui-part-text { min-height: calc(3lh + 18px); max-height: calc(8lh + 18px); }
  .review-editor-cancel { grid-area: cancel; }
  .review-editor-submit { grid-area: submit; }
  .review-editor .ui-btn { height: var(--spacing-bar); padding: 0 14px; font-size: var(--text-content); }

  /* A phone: Cancel moves up beside the heading, and the primary button takes its own row, right of Blob. */
  @media (max-width: 639px), (max-height: 499px) {
    .review-editor { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'title cancel' 'alert alert' 'box box' 'submit submit'; }
    .review-editor-box .ui-part-text { min-height: calc(2lh + 18px); max-height: calc(4lh + 18px); }
    .review-editor-submit { margin-left: var(--blob-room); }
  }
  @media (max-height: 499px) {
    .review-editor-submit { margin-left: 0; }
  }
  /* A short review (an iPad with the keyboard docked, a short window): the clip sits left and the editor takes the phone's column. */
  @container review-stage (max-height: 400px) and (min-width: 560px) {
    .review-editor { grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'title cancel' 'alert alert' 'box box' 'submit submit'; }
    .review-editor-box .ui-part-text { min-height: calc(2lh + 18px); max-height: calc(3lh + 18px); }
    .review-editor-submit { margin-left: 0; }
  }
  @container review-stage (max-height: 220px) {
    .review-editor-box .ui-part-text { min-height: calc(1lh + 18px); max-height: calc(2lh + 18px); }
  }
</style>
