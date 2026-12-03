<script lang="ts">
  import type { Snippet } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { draft } from '$lib/state/draft.svelte';
  import { actionSpan, NEXT_PART_PLACEHOLDER, partRows, setLine } from '$lib/state/nextParts';
  import type { ChainPlan } from '$lib/state/videoParts';

  interface Props {
    /** The plan of a job made in parts; its `partSeconds` gives one row per part. */
    plan: ChainPlan;
    /** Where the first part starts in the finished video: 0 for a new video, the kept length of the source for an extension. */
    offset: number;
    /** Part 1's box: the Action's text areas, which the pane owns (your text and, on the Enhanced tab, the Enhanced text). */
    first: Snippet;
    /** The Enhanced tab exists, so Part 1 has a second label for its Enhanced box. */
    showTabs: boolean;
    /** The Enhanced tab is open: Part 1's label names its Enhanced box. */
    showingEnhanced: boolean;
  }

  let { plan, offset, first, showTabs, showingEnhanced }: Props = $props();

  const partSeconds = $derived(plan.partSeconds ?? []);
  const rows = $derived(partRows(draft.state.nextParts, partSeconds, offset));
</script>

<div class="parts-group" data-testid="parts-group" role="group" aria-label="Parts">
  <div class="part-row" data-testid="part-row">
    <div class="part-head">
      <label class="ui-label" for="ws-prompt" hidden={showingEnhanced}>Part 1</label>
      {#if showTabs}<label class="ui-label" for="ws-enhanced-prompt" hidden={!showingEnhanced}>Part 1</label>{/if}
      <span class="part-span">· {actionSpan(partSeconds, offset)}</span>
    </div>
    <div class="ui-prompt-box">{@render first()}</div>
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
          class="ui-part-text"
          rows="1"
          placeholder={NEXT_PART_PLACEHOLDER}
          aria-describedby={row.carried ? `${id}-carried` : undefined}
          value={row.text}
          use:autogrow={row.text}
          oninput={(e) => draft.update('nextParts', setLine(draft.state.nextParts, row.index - 2, e.currentTarget.value))}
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
  .part-row { display: flex; flex-direction: column; gap: 4px; }
  /* The label on the left with its span after it. */
  .part-head { display: flex; align-items: baseline; gap: 6px; min-height: 18px; }
  .part-head .ui-label { margin: 0; }
  .part-head label[hidden] { display: none; }
  .part-span { font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); }
  .part-carried { margin: 0; padding: 0 4px; }
</style>
