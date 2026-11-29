<script lang="ts">
  import { Icon } from '$lib/components/atoms';
  import { ActionMenu, requestConfirm } from '$lib/components/molecules';
  import type { ActionMenuEntry } from '$lib/components/molecules/ActionMenu.svelte';
  import { addToast } from '$lib/state/toasts.svelte';
  import type { DocumentSet } from '$lib/types';
  import type { PromptBuilder } from './builder.svelte';
  import type { SvelteSet } from 'svelte/reactivity';
  import { withSlot } from './dragPlaces';
  import PromptEntryCard from './PromptEntryCard.svelte';
  import { dragGrip } from '$lib/drag/controller.svelte';
  import type { PromptDrag } from './promptDrag.svelte';

  interface Props {
    builder: PromptBuilder;
    drag: PromptDrag;
    /** The sets that are folded: local to the page, and not saved. */
    folded: SvelteSet<string>;
    set: DocumentSet;
    /** The set's place in the document, which a slot open among the sets does not shift. */
    index: number;
    ongenerate: (entryId: string) => void;
  }

  let { builder, drag, folded, set, index, ongenerate }: Props = $props();

  let sectionEl = $state<HTMLElement | null>(null);
  let menuAnchor = $state<HTMLButtonElement | null>(null);
  let menuOpen = $state(false);

  const collapsed = $derived(folded.has(set.id));
  const entryIds = $derived(set.entries.map((entry) => entry.id));
  const activeCount = $derived(set.entries.filter((entry) => entry.active).length);
  const problems = $derived(builder.problemsFor(set.id));
  const lastIndex = $derived(builder.doc.sets.length - 1);

  const menuItems = $derived<ActionMenuEntry[]>([
    { kind: 'item', id: 'duplicate', label: 'Duplicate set', onselect: () => builder.duplicateSet(set.id) },
    { kind: 'item', id: 'up', label: 'Move up', disabled: index === 0, onselect: () => builder.moveSet(set.id, builder.doc.sets[index - 1].id, 'before') },
    { kind: 'item', id: 'down', label: 'Move down', disabled: index === lastIndex, onselect: () => builder.moveSet(set.id, builder.doc.sets[index + 1].id, 'after') },
    { kind: 'separator' },
    { kind: 'item', id: 'all-on', label: 'Turn all prompts on', disabled: activeCount === set.entries.length, onselect: () => builder.setAllActive(set.id, true) },
    { kind: 'item', id: 'all-off', label: 'Turn all prompts off', disabled: activeCount === 0, onselect: () => builder.setAllActive(set.id, false) },
    { kind: 'separator' },
    { kind: 'item', id: 'delete', label: 'Delete set', danger: true, onselect: () => void deleteSet() },
  ]);

  async function deleteSet(): Promise<void> {
    if (set.entries.length > 0) {
      const confirmed = await requestConfirm({
        question: `Delete set ${set.name} and its ${set.entries.length} ${set.entries.length === 1 ? 'entry' : 'entries'}?`,
        info: 'Undo (⌘Z) brings it back until you save.',
        confirmLabel: 'Delete set',
        danger: true,
      });
      if (!confirmed) return;
    }
    builder.deleteSet(set.id);
  }

  function rename(input: HTMLInputElement): void {
    const name = input.value.trim();
    if (name === set.name) return;
    const problem = builder.renameSet(set.id, name);
    if (problem) {
      input.value = set.name;
      addToast(problem, 'error');
    } else {
      addToast(`Renamed. New images from this set start with ${name}_`, 'info');
    }
  }

  function addEntry(): void {
    folded.delete(set.id);
    builder.addEntry(set.id);
  }
</script>

<section
  bind:this={sectionEl}
  class="set"
  data-set-id={set.id}
  data-slide-key="set:{set.id}"
  data-held={drag.isHeld('set', set.id) ? 'true' : undefined}
  data-landed={drag.landed === set.id ? 'true' : undefined}
  aria-label="Set {set.name}"
>
  <header class="set-head">
    <span
      class="grip ui-grip"
      use:dragGrip={{ drag: drag.controller, item: { kind: 'set', id: set.id } }}
      role="button"
      tabindex="-1"
      aria-label="Drag to reorder sets"
      title="Drag to reorder sets"
    >⠿</span>
    <button type="button" class="caret" class:caret-closed={collapsed} aria-expanded={!collapsed} aria-label={collapsed ? 'Expand set' : 'Collapse set'} onclick={() => { if (collapsed) folded.delete(set.id); else folded.add(set.id); }}><Icon name="chevdown" size={14} /></button>
    <input
      class="set-name"
      aria-label="Set name"
      value={set.name}
      spellcheck="false"
      onchange={(event) => rename(event.currentTarget)}
      onkeydown={(event) => { if (event.key === 'Enter') event.currentTarget.blur(); }}
    >
    <span class="count">{activeCount} of {set.entries.length} active</span>
    <span class="spacer"></span>
    <button type="button" class="ui-btn ui-btn-sm ui-btn-icon" aria-label="Add prompt to {set.name}" title="Add prompt" onclick={addEntry}>＋</button>
    <button bind:this={menuAnchor} type="button" class="ui-btn ui-btn-sm ui-btn-icon" aria-label="Set actions" aria-haspopup="menu" aria-expanded={menuOpen} onclick={() => { menuOpen = !menuOpen; }}>⋯</button>
    <ActionMenu open={menuOpen} anchor={menuAnchor} items={menuItems} label="Set actions" onclose={() => { menuOpen = false; }} />
  </header>
  {#if problems.length > 0}
    <p class="set-problem" role="alert">{problems.map((problem) => problem.message).join(' ')}</p>
  {/if}

  {#if collapsed}
    <!-- A folded set shows no entries: a prompt carried over it lands first, so its slot sits under the head. -->
    {#if drag.slotIn(set.id) !== undefined}
      <div class="drag-slot" data-testid="drag-slot" data-slide-key="slot" aria-hidden="true" style:height="{drag.list.size}px"></div>
    {/if}
  {:else}
    <div class="entries" data-set-entries>
      {#each withSlot(entryIds, drag.slotIn(set.id)) as row (row.key)}
        {#if 'id' in row}
          <PromptEntryCard {builder} {drag} {set} entry={set.entries[row.index]} index={row.index} {ongenerate} />
        {:else}
          <div class="drag-slot" data-testid="drag-slot" data-slide-key="slot" aria-hidden="true" style:height="{drag.list.size}px"></div>
        {/if}
      {/each}
      <button type="button" class="ui-btn ui-btn-sm ui-btn-quiet add-entry" data-slide-key="add:{set.id}" onclick={addEntry}>＋ Add prompt</button>
    </div>
  {/if}
</section>

<style>
  .set { position: relative; border-radius: var(--radius-md); background: var(--color-bg-surface); }
  .set[data-held='true'] { display: none; }
  /* The set does not clip, so the ring of a dropped set shows whole: the head rounds its own corners. */
  .set-head { display: flex; align-items: center; gap: 6px; min-height: 36px; padding: 0 6px 0 4px; border-radius: var(--radius-md) var(--radius-md) 0 0; background: var(--color-bg-raised); }
  .set-head:last-child { border-radius: var(--radius-md); }
  @media (pointer: coarse) { .set-head { min-height: 44px; } }
  .caret { display: grid; place-items: center; width: 20px; height: 20px; border-radius: var(--radius-xs); color: var(--color-text-muted); transition: transform 120ms; }
  @media (hover: hover) { .caret:hover { color: var(--color-text-primary); } }
  .caret-closed { transform: rotate(-90deg); }
  .set-name { min-width: 4ch; max-width: 100%; field-sizing: content; height: 26px; padding: 0 6px; border: 1px solid transparent; border-radius: var(--radius-sm); background: none; font-family: var(--font-heading); font-size: var(--text-content); font-weight: 800; color: var(--color-text-primary); }
  @media (hover: hover) { .set-name:hover { background: var(--color-bg-surface-hover); } }
  .set-name:focus { outline: 2px solid var(--color-primary-main); outline-offset: 2px; background: var(--color-bg-base); }
  .count { font-size: var(--text-meta); color: var(--color-text-muted); white-space: nowrap; }
  .spacer { flex: 1; }
  .set-problem { padding: 4px 10px; border-bottom: 1px solid var(--color-border-subtle); font-size: var(--text-meta); color: var(--color-error); }
  .entries { display: flex; flex-direction: column; }
  .add-entry { align-self: flex-start; margin: 4px 6px 6px 22px; }
  @media (hover: hover) { .add-entry:hover { color: var(--color-primary-main); } }
</style>
