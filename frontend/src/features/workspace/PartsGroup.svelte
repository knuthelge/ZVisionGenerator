<script lang="ts">
  import { autogrow } from '$lib/actions/autogrow';
  import { draft } from '$lib/state/draft.svelte';
  import { partRows, setLine } from '$lib/state/partLines';
  import type { ChainPlan } from '$lib/state/videoParts';

  interface Props {
    /** The plan of a job made in parts; its `partSeconds` gives one row per part. */
    plan: ChainPlan;
    /** Where the first part starts in the finished video: 0 for a new video, the kept length of the source for an extension. */
    offset: number;
  }

  let { plan, offset }: Props = $props();

  const rows = $derived(partRows(draft.state.partLines, plan.partSeconds ?? [], offset));
</script>

<div class="parts-group" data-testid="parts-group" role="group" aria-labelledby="ws-parts-title">
  <div>
    <h3 id="ws-parts-title" class="ui-label">Parts</h3>
    <p class="ui-help parts-rule">Scene and Action go into every part. Each box adds to its part only.</p>
  </div>
  {#each rows as row (row.index)}
    {@const id = `ws-part-${row.index}`}
    <div class="part-row" data-testid="part-row">
      <div class="part-head">
        <label class="ui-label" for={id}>{row.label}</label>
        <span class="part-span">· {row.span}</span>
      </div>
      <div class="ui-prompt-box">
        <textarea
          {id}
          class="part-text"
          rows="1"
          placeholder="Optional"
          aria-describedby={row.carried ? `${id}-carried` : undefined}
          value={row.text}
          use:autogrow={row.text}
          oninput={(e) => draft.update('partLines', setLine(draft.state.partLines, row.index - 1, e.currentTarget.value))}
        ></textarea>
      </div>
      {#if row.carried}
        <p id="{id}-carried" class="ui-help part-carried" data-testid="part-carried">{row.carried}</p>
      {/if}
    </div>
  {/each}
</div>

<style>
  .parts-group { display: flex; flex-direction: column; gap: 8px; }
  .parts-group .ui-label { margin: 0; }
  .parts-rule { margin: 2px 0 0; }
  .part-row { display: flex; flex-direction: column; gap: 4px; }
  /* The label on the left with its span after it. */
  .part-head { display: flex; align-items: baseline; gap: 6px; min-height: 18px; }
  .part-span { font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); }
  .part-carried { margin: 0; padding: 0 4px; }
  /* One line when empty, growing to three, then it scrolls. */
  .part-text { display: block; width: 100%; min-height: calc(1lh + 18px); max-height: calc(3lh + 18px); overflow-y: auto; resize: none; padding: 9px 10px; border: 0; background: transparent; font-size: var(--text-content); line-height: 1.5; color: var(--color-text-primary); }
  .part-text:focus, .part-text:focus-visible { outline: none; }
  .part-text::placeholder { color: var(--color-zinc-600); }
  /* Touch: 16px text, below which iOS zooms into a field as it focuses. */
  @media (pointer: coarse) {
    .part-text { font-size: 16px; }
  }
</style>
