<script lang="ts">
  import type { Snippet } from 'svelte';
  import { autogrow } from '$lib/actions/autogrow';
  import { draft } from '$lib/state/draft.svelte';
  import { enhancedBoxUsed } from '$lib/state/promptEnhance';
  import { actionSpan, BLANK_ENHANCED_PART, NEXT_PART_PLACEHOLDER, partRows, setLine } from '$lib/state/nextParts';
  import { editEnhancedPatch } from '$lib/state/rewriteHistory';
  import type { ChainPlan } from '$lib/state/videoParts';

  interface Props {
    /** The plan of a job made in parts; its `partSeconds` gives one row per part. */
    plan: ChainPlan;
    /** Where the first part starts in the finished video: 0 for a new video, the kept length of the source for an extension. */
    offset: number;
    /** Part 1's box: the Action's text areas, which the pane owns (your text and, on the Enhanced tab, the Enhanced text). */
    first: Snippet;
    /** The Enhanced tab exists, so every part has a second box for its Enhanced text. */
    showTabs: boolean;
    /** Which text the boxes show: yours, or the Enhanced text (the Enhanced tab is open). */
    view: 'mine' | 'enhanced';
    /** An Enhance is running: the Enhanced boxes are empty and read-only until it is done. */
    enhancing?: boolean;
  }

  let { plan, offset, first, showTabs, view, enhancing = false }: Props = $props();

  const showingEnhanced = $derived(view === 'enhanced');
  const partSeconds = $derived(plan.partSeconds ?? []);
  const rows = $derived(partRows(draft.state.nextParts, partSeconds, offset));
  const enhancedRows = $derived(partRows(draft.state.enhancedNextParts, partSeconds, offset));

  /** Edit Enhanced box *index* (0 is Part 2) by hand: through the one path every writer of Enhanced text takes. */
  function editEnhancedBox(index: number, value: string): void {
    const s = draft.state;
    draft.patch(editEnhancedPatch(s, { prompt: s.enhancedPrompt, scene: s.enhancedScene, nextParts: setLine(s.enhancedNextParts, index, value) }));
  }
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
  {#each rows as row, at (row.index)}
    {@const id = `ws-part-${row.index}`}
    {@const enhancedId = `ws-enhanced-part-${row.index}`}
    {@const carried = showingEnhanced ? enhancedRows[at]?.carried : row.carried}
    <div class="part-row" data-testid="part-row">
      <div class="part-head">
        <label class="ui-label" for={id} hidden={showingEnhanced}>{row.label}</label>
        {#if showTabs}<label class="ui-label" for={enhancedId} hidden={!showingEnhanced}>{row.label}</label>{/if}
        <span class="part-span">· {row.span}</span>
      </div>
      <div class="ui-prompt-box">
        <textarea
          {id}
          class="ui-part-text"
          rows="1"
          placeholder={NEXT_PART_PLACEHOLDER}
          data-unsent={enhancedBoxUsed(draft.state, row.index - 2) ? '' : undefined}
          hidden={showingEnhanced}
          aria-describedby={carried ? `${id}-carried` : undefined}
          value={row.text}
          use:autogrow={[row.text, showingEnhanced]}
          oninput={(e) => draft.update('nextParts', setLine(draft.state.nextParts, row.index - 2, e.currentTarget.value))}
        ></textarea>
        {#if showTabs}
          {@const enhancedText = enhancing ? '' : (enhancedRows[at]?.text ?? '')}
          <textarea
            id={enhancedId}
            class="ui-part-text"
            rows="1"
            placeholder={enhancing ? '' : BLANK_ENHANCED_PART}
            hidden={!showingEnhanced}
            readonly={enhancing}
            aria-busy={enhancing}
            aria-describedby={carried ? `${id}-carried` : undefined}
            value={enhancedText}
            use:autogrow={[enhancedText, showingEnhanced]}
            oninput={(e) => editEnhancedBox(row.index - 2, e.currentTarget.value)}
          ></textarea>
        {/if}
      </div>
      {#if carried}
        <p id="{id}-carried" class="ui-help part-carried" data-testid="part-carried">{carried}</p>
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
