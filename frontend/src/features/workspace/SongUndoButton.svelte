<script lang="ts">
  import { Icon } from '$lib/components/atoms';
  import { undoLabel, type SongEdit } from './songEdit';

  interface Props {
    /** The edit the button takes back; null when none is pending. */
    edit: SongEdit | null;
    /** Undo is off (the lyrics helper is writing). */
    locked: boolean;
    onundo: () => void;
  }

  let { edit, locked, onundo }: Props = $props();

  const mac = typeof navigator !== 'undefined' && /mac|iphone|ipad/i.test(navigator.userAgent);
  const shortcut = mac ? '⌘Z' : 'Ctrl+Z';
  const pending = $derived(locked ? null : edit);
  const label = $derived(undoLabel(pending));
  const title = $derived(pending ? `${label} (${shortcut})` : locked ? 'Undo is off while the lyrics helper writes' : 'Nothing to undo');
</script>

<button
  type="button"
  id="ws-lyrics-undo"
  class="ui-btn ui-btn-sm ui-btn-icon undo"
  data-kind={pending?.kind}
  aria-label={label}
  aria-keyshortcuts={mac ? 'Meta+Z' : 'Control+Z'}
  {title}
  disabled={pending === null}
  onclick={onundo}
><Icon name="undo" size={14} /></button>

<style>
  /* Quiet like Edit as text when it is off. */
  .undo { background: transparent; color: var(--color-text-secondary); }
  @media (hover: hover) { .undo:hover:not(:disabled) { background: var(--color-bg-control-hover); color: var(--color-text-primary); } }
  @media (pointer: coarse) { .undo { width: 40px; height: 40px; } }
</style>
