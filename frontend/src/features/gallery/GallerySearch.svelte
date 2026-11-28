<script lang="ts">
  import { onMount } from 'svelte';
  import { Icon } from '$lib/components/atoms';
  import { acceptsPageShortcut } from '$lib/keyboard';
  import { layout } from '$lib/state/layoutMode.svelte';
  import { fileCount } from './search';

  interface Props {
    /** The text in the field. */
    value: string;
    /** The files the view holds without a search; the placeholder says it. Null while unknown. */
    total: number | null;
    /** The files the search on screen matches; null while the files on screen are no search result, which shows no count. */
    matches: number | null;
    /** The text changed: the page runs the search after a pause. */
    oninput: (value: string) => void;
    /** Enter: run the search now. */
    onsubmit: () => void;
    /** The clear button, or Esc in a field with text: drop the search at once. */
    onclear: () => void;
  }

  let { value, total, matches, oninput, onsubmit, onclear }: Props = $props();

  let inputEl = $state<HTMLInputElement | null>(null);
  // The width of what sits over the field's end, so the text stops before it.
  let endWidth = $state(0);
  const searching = $derived(value.trim() !== '');
  const iconSize = $derived(layout.coarse ? 16 : 14);

  // `/` focuses the field and selects its text, from anywhere that takes no typing and has no dialog or menu open.
  onMount(() => {
    function onSlash(event: KeyboardEvent): void {
      if (event.key !== '/' || !acceptsPageShortcut(event) || !inputEl) return;
      event.preventDefault();
      inputEl.focus();
      inputEl.select();
    }
    document.addEventListener('keydown', onSlash);
    return () => document.removeEventListener('keydown', onSlash);
  });

  function onkeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter') {
      event.preventDefault();
      onsubmit();
    } else if (event.key === 'Escape') {
      // Esc belongs to the field while it has focus: it clears a set search, and blurs once there is nothing to clear.
      event.preventDefault();
      event.stopPropagation();
      if (value !== '') onclear();
      else inputEl?.blur();
    }
  }

  function clear(): void {
    onclear();
    inputEl?.focus();
  }
</script>

<div class="gs" class:compact={layout.compact} role="search">
  <Icon name="search" size={iconSize} class="gs-icon" />
  <input
    bind:this={inputEl}
    class="ui-field gs-input"
    type="search"
    aria-label="Search the Gallery"
    aria-keyshortcuts="/"
    placeholder={total === null ? 'Search files' : `Search ${fileCount(total)}`}
    autocomplete="off"
    spellcheck="false"
    style:padding-right="{endWidth + 8}px"
    {value}
    oninput={(event) => oninput(event.currentTarget.value)}
    {onkeydown}
  />
  <div class="gs-end" bind:clientWidth={endWidth}>
    <span class="gs-count" role="status">{matches === null ? '' : fileCount(matches)}</span>
    {#if searching}
      <button type="button" class="gs-clear" aria-label="Clear search" onclick={clear}><Icon name="close" size={iconSize} /></button>
    {:else if !layout.coarse}
      <kbd class="ui-kbd" aria-hidden="true">/</kbd>
    {/if}
  </div>
</div>

<style>
  /* The field under the title: 320px on a computer or tablet, the full width on a phone. */
  .gs { position: relative; width: 20rem; max-width: 100%; margin-top: var(--sp-6); }
  .gs.compact { width: 100%; margin-top: 0; }
  .gs :global(.gs-icon) { position: absolute; top: 50%; left: var(--sp-8); translate: 0 -50%; color: var(--color-text-muted); pointer-events: none; }
  .gs-input { padding-left: 28px; }
  .gs-input::-webkit-search-cancel-button { appearance: none; }
  .gs-end { position: absolute; top: 0; right: 0; bottom: 0; display: flex; align-items: center; gap: var(--sp-4); padding-right: 3px; }
  .gs-count { font-size: var(--text-meta); font-variant-numeric: tabular-nums; white-space: nowrap; color: var(--color-text-muted); }
  .gs-count:empty { display: none; }
  /* The button is a 22px square (32px with a finger); its hit area grows to the field's full height. */
  .gs-clear { position: relative; display: inline-grid; place-items: center; width: var(--spacing-control-sm); height: var(--spacing-control-sm); border-radius: var(--radius-xs); background: transparent; color: var(--color-text-muted); }
  .gs-clear::after { content: ''; position: absolute; inset: calc((var(--spacing-control-sm) - var(--spacing-control)) / 2) 0; }
  @media (hover: hover) { .gs-clear:hover { background: var(--color-bg-control-hover); color: var(--color-text-primary); } }
  @media (hover: none) { .gs-clear:active { background: var(--color-bg-control-hover); color: var(--color-text-primary); } }
  .gs-end :global(.ui-kbd) { margin-right: 5px; background: var(--color-bg-control-hover); }
  @media (pointer: coarse) {
    .gs :global(.gs-icon) { left: 12px; }
    .gs-input { padding-left: 34px; }
    .gs-end { padding-right: 4px; }
  }
</style>
