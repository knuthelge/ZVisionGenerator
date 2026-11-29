<script lang="ts">
  import { Icon } from '$lib/components/atoms';

  interface Props {
    /** The place this band stands for: the new section goes at this index, above the block that holds the band. */
    gap: number;
    /** What the + says to a screen reader. */
    label: string;
    /** The band is above the first block, with no words before it: the space above it is the box's top padding, not a gap. */
    first: boolean;
    /** The insert menu of this gap is open: the + stays lit until it closes. */
    open: boolean;
    /** The lyrics helper is writing: the + stays in place, dimmed and off. */
    locked: boolean;
    /** A section is in the hand: the + fades and takes no press, and keeps its place so nothing moves. */
    quiet: boolean;
    /** The + was pressed; *anchor* is the button, which the menu hangs from. */
    onadd: (anchor: HTMLElement) => void;
  }

  let { gap, label, first, open, locked, quiet, onadd }: Props = $props();
</script>

<!-- The button is the band: it starts at the bottom edge of the block above, crosses the gap and runs on under the empty background of this block's head.
     The head's controls stack above it, so they win wherever they are; the mark is only a drawing on it. -->
<button
  type="button"
  id={`ws-lyrics-insert-${gap}`}
  class="gap"
  class:first
  data-testid="song-gap"
  data-drag-omit
  data-gap={gap}
  data-quiet={quiet ? 'true' : undefined}
  tabindex="-1"
  aria-haspopup="menu"
  aria-expanded={open}
  aria-label={label}
  title={locked ? 'The lyrics helper is writing' : 'Add a section here'}
  disabled={locked}
  onclick={(e) => { if (!quiet) onadd(e.currentTarget); }}
><span class="mark" aria-hidden="true"><Icon name="plus" size={10} /></span></button>

<style>
  /* The sizes are the Lyrics box's own (SongBlocks). The block's head children sit at z-index 3, over the band's 2. */
  .gap { --mark-y: calc(var(--song-gap) / 2); position: absolute; z-index: 2; left: 0; right: 0; top: calc(-1 * var(--song-gap)); display: block; width: 100%; height: calc(var(--song-gap) + var(--song-under-head)); padding: 0; border-radius: var(--radius-sm); cursor: pointer; }
  .gap.first { --mark-y: calc(var(--song-top) / 2); top: calc(-1 * var(--song-top)); height: calc(var(--song-top) + var(--song-under-head)); }
  /* The line across the gap that shows where the section would go. */
  .gap::before { content: ''; position: absolute; left: 8px; right: 8px; top: var(--mark-y); height: 2px; margin-top: -1px; border-radius: 2px; background: color-mix(in srgb, var(--color-primary-main) 60%, transparent); opacity: 0; }
  .mark { position: absolute; left: 50%; top: var(--mark-y); display: grid; place-items: center; width: 18px; height: 18px; margin: -9px 0 0 -9px; border-radius: 50%; color: color-mix(in srgb, var(--color-text-muted) 75%, transparent); pointer-events: none; }
  .mark :global(svg) { stroke-width: 2.5; }
  /* Showing or lighting the mark changes colour and opacity only, so nothing moves. */
  @media (hover: hover) {
    .gap:not(:disabled):hover::before { opacity: 1; }
    .gap:not(:disabled):hover .mark { background: var(--color-primary-main); color: var(--color-primary-ink); box-shadow: 0 0 0 3px var(--color-bg-fill); }
  }
  .gap[aria-expanded='true']::before, .gap:focus-visible::before, .gap:not(:disabled):active::before { opacity: 1; }
  .gap[aria-expanded='true'] .mark, .gap:focus-visible .mark { background: var(--color-primary-main); color: var(--color-primary-ink); box-shadow: 0 0 0 3px var(--color-bg-fill); }
  .gap:not(:disabled):active .mark { background: var(--color-primary-hover); color: var(--color-primary-ink); box-shadow: 0 0 0 3px var(--color-bg-fill); }
  .gap:focus-visible { outline: none; }
  .gap:focus-visible .mark { outline: 2px solid var(--color-primary-main); outline-offset: 3px; }
  .gap:disabled { cursor: not-allowed; }
  .gap:disabled .mark { opacity: 0.4; }
  /* While a section is in the hand the mark fades and the band takes no press, but both keep their space. */
  .mark { transition: opacity 0.12s ease; }
  .gap[data-quiet] { pointer-events: none; }
  .gap[data-quiet]::before { opacity: 0 !important; }
  .gap[data-quiet] .mark { opacity: 0; }
  @media (pointer: coarse) {
    .mark { width: 22px; height: 22px; margin: -11px 0 0 -11px; }
    .mark :global(svg) { width: 12px; height: 12px; }
  }
</style>
