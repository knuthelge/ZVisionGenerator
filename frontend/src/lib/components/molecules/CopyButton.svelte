<script lang="ts">
  import { onDestroy } from 'svelte';
  import { Icon } from '$lib/components/atoms';
  import { copyText, selectElementText } from '$lib/clipboard';
  import { addToast } from '$lib/state/toasts.svelte';

  /** How long the check and "Copied" stay. */
  const COPIED_MS = 1500;

  interface Props {
    /** The exact text a press copies. */
    text: string;
    /** The button's accessible name, e.g. "Copy prompt". */
    label: string;
    /** What a failed copy names in its toast: "The prompt is selected…". */
    subject: string;
    /** The element that holds the text; a failed copy selects it so the keyboard can copy it. */
    target?: () => HTMLElement | null;
  }

  let { text, label, subject, target }: Props = $props();

  let copied = $state(false);
  let timer: ReturnType<typeof setTimeout> | undefined;

  async function copy(): Promise<void> {
    if (await copyText(text)) {
      copied = true;
      clearTimeout(timer);
      timer = setTimeout(() => { copied = false; }, COPIED_MS);
      return;
    }
    const element = target?.();
    if (element) selectElementText(element);
    addToast(`The ${subject} is selected. Press Ctrl+C or ⌘C to copy it.`, 'info');
  }

  onDestroy(() => clearTimeout(timer));
</script>

<button type="button" class="ui-btn ui-btn-row copy-button" class:done={copied} aria-label={label} data-copied={copied ? '' : undefined} onclick={copy}>
  <Icon name={copied ? 'check' : 'copy'} size={14} />{#if copied}<span aria-hidden="true">Copied</span>{/if}
</button>
<span class="sr-only" role="status">{copied ? 'Copied' : ''}</span>

<style>
  /* Today's quiet row action; "Copied" widens it by its word. It sits at the right end of a line and overhangs it, so the line keeps its
     height: the caller sets --copy-line to the height of that line. */
  .copy-button { --copy-size: 24px; width: auto; min-width: var(--copy-size); height: var(--copy-size); gap: 4px; padding: 0 4px; margin-block: calc((var(--copy-line, 16px) - var(--copy-size)) / 2); margin-left: auto; margin-right: -4px; font-size: var(--text-meta); font-weight: 600; }
  .copy-button.done { color: var(--color-success); }
  @media (pointer: coarse) { .copy-button { --copy-size: 36px; } }
</style>
