<script lang="ts">
  import { untrack } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { layout } from '$lib/state/layoutMode.svelte';
  import Alert from './Alert.svelte';
  import Modal from './Modal.svelte';

  interface Props {
    /** The text of the clip or part under review, which the box starts with. */
    prompt: string;
    /** A decision is being sent, or the connection is down: Retake waits. */
    busy: boolean;
    /** Why the server refused the retake; the dialog stays open with the text. */
    refusal: string | null;
    /** Retake with a new seed; the edited prompt goes with it, or null when the text is as it was. */
    onretake: (prompt: string | null) => void;
    /** The dialog was dismissed: Cancel, Close, Esc, the scrim or a pull down. The edit is dropped. */
    onclose: () => void;
  }

  let { prompt, busy, refusal, onretake, onclose }: Props = $props();

  // Each time the dialog opens it starts from the review's own text.
  let text = $state(untrack(() => prompt));

  function retake(): void {
    if (busy) return;
    onretake(text === prompt ? null : text);
  }

  /** Put the caret at the end of the text on a mouse screen; a touch screen waits, so the prompt reads before the keyboard rises. */
  function focusAtEnd(node: HTMLTextAreaElement): void {
    if (layout.coarse) return;
    requestAnimationFrame(() => {
      if (!node.isConnected) return;
      node.focus();
      node.setSelectionRange(node.value.length, node.value.length);
    });
  }

  function onkeydown(event: KeyboardEvent): void {
    if (event.key !== 'Enter' || !(event.metaKey || event.ctrlKey) || event.altKey) return;
    event.preventDefault();
    if (!event.repeat) retake();
  }
</script>

<Modal open title="Retake" size="md" {onclose}>
  {#snippet children()}
    <div class="rt-body">
      {#if refusal}<Alert tone="error" live>The decision didn’t go through. {refusal}</Alert>{/if}
      <div class="ui-prompt-box">
        <textarea
          class="ui-part-text rt-text"
          aria-label="Prompt"
          placeholder="What happens"
          rows="1"
          bind:value={text}
          {onkeydown}
          use:autogrow={text}
          use:focusAtEnd
        ></textarea>
      </div>
    </div>
  {/snippet}
  {#snippet footer()}
    {#if !layout.compact}<button type="button" class="ui-btn" onclick={onclose}>Cancel</button>{/if}
    <button type="button" class="ui-btn ui-btn-primary rt-retake" class:wide={layout.compact} data-action="retake" disabled={busy} onclick={retake}>Retake</button>
  {/snippet}
</Modal>

<style>
  .rt-body { display: flex; flex-direction: column; gap: 12px; }
  .rt-text { max-height: calc(12lh + 18px); }
  .rt-retake.wide { flex: 1 1 100%; height: 44px; font-size: 15px; }
</style>
