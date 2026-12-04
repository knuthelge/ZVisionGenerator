<script lang="ts">
  import { Icon } from '$lib/components/atoms';
  import type { AssetDetailSections } from './assetDetails';
  import CopyButton from './CopyButton.svelte';
  import InspectorSection from './InspectorSection.svelte';

  interface Props {
    sections: AssetDetailSections;
    /** Called with the gallery id of a file the shown one was made from, when its row is pressed. */
    onopen: (assetId: string) => void;
    /**
     * Shown inside a bottom sheet: the band draws its own top, so its colour runs up under the sheet's top strip and its
     * kicker and headline keep clear of Close.
     */
    sheet?: boolean;
  }

  let { sections, onopen, sheet = false }: Props = $props();

  const card = $derived(sections.card);
  // The elements that hold a copyable text, so a copy that fails can select it.
  let textEls = $state<Record<string, HTMLElement | null>>({});
  let seedEl = $state<HTMLElement | null>(null);

  /** The lead is cut to a few lines until Show all is pressed. The host renders the pane afresh for each file, so a file starts cut. */
  const LEAD_ID = 'asset-details-lead';
  let leadEl = $state<HTMLElement | null>(null);
  let expanded = $state(false);
  let cut = $state(false);

  // Whether the cut hides anything: measured on the cut text, again when the text, the box or the fonts change.
  $effect(() => {
    const words = leadEl;
    if (words === null) return;
    void card.lead;
    let live = true;
    const measure = (): void => {
      if (!live || expanded) return;
      // One pixel of tolerance: a line of 20.8px can round either way.
      cut = Array.from(words.querySelectorAll('p')).some((text) => text.scrollHeight > text.clientHeight + 1);
    };
    measure();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure);
    observer?.observe(words);
    void document.fonts?.ready.then(measure);
    return () => {
      live = false;
      observer?.disconnect();
    };
  });
</script>

<!-- The Details pane's sections: the Generation band (kind, model, LoRAs, the lead words, the facts), the texts, what the file was made from, More settings and File. -->
<section class="dp-band" class:dp-none={sections.noSettings} data-sheet-top={sheet || undefined} data-testid="viewer-generation" aria-label="Generation">
  <p class="dp-kicker"><Icon name={card.icon} size={14} />{card.kicker}</p>
  <h3 class="dp-headline">{card.headline}</h3>
  {#if !sections.noSettings}<span class="dp-bar"></span>{/if}
  {#if card.loras.length > 0}
    <ul class="dp-loras" aria-label="LoRAs">
      {#each card.loras as lora, index (index)}
        <li><span class="dp-lora-key">LoRA</span><span class="dp-lora-name">{lora.name}</span>{#if lora.weight !== null}<span class="dp-lora-weight">{lora.weight}</span>{:else}<span></span>{/if}</li>
      {/each}
    </ul>
  {/if}
  {#if card.lead.length > 0 || card.enhance !== null}
    <div class="dp-lead">
      {#if card.lead.length > 0}
        <div class="dp-lead-words" class:two={card.lead.length > 1} class:clamped={!expanded} id={LEAD_ID} bind:this={leadEl}>
          {#each card.lead as block (block.id)}
            <div class="dp-lead-text" data-testid="viewer-{block.id}">
              <div class="dp-lead-h">
                <h4>{block.label}</h4>
                <CopyButton text={block.text} label="Copy {block.label.toLowerCase()}" subject={block.label.toLowerCase()} target={() => textEls[block.id] ?? null} />
              </div>
              <p bind:this={textEls[block.id]}>{block.text}</p>
            </div>
          {/each}
        </div>
        {#if cut}
          <button type="button" class="dp-more" aria-expanded={expanded} aria-controls={LEAD_ID} onclick={() => { expanded = !expanded; }}>{expanded ? 'Show less' : 'Show all'}</button>
        {/if}
      {/if}
      {#if card.enhance !== null}<p class="dp-enh" data-testid="viewer-enhance"><Icon name="sparkle" size={13} /><span><span class="sr-only">{card.enhanceKind === 'idea' ? 'Prompt written by the enhancer: ' : 'Enhanced with: '}</span>{card.enhance}</span></p>{/if}
    </div>
  {/if}
  {#if card.rows.length > 0}
    <dl class="dp-facts">
      {#each card.rows as row (row.label)}
        <dt class:dp-q={row.quiet}>{row.label}</dt>
        <dd class:dp-q={row.quiet}>
          {#if row.copy !== undefined}
            <span bind:this={seedEl}>{row.value}</span>
            <CopyButton text={row.copy} label="Copy {row.label.toLowerCase()}" subject={row.label.toLowerCase()} target={() => seedEl} />
          {:else}
            <span>{row.value}{#if row.note}<span class="dp-note">· {row.note}</span>{/if}</span>
          {/if}
        </dd>
      {/each}
    </dl>
  {/if}
</section>

{#each sections.texts as block (block.id)}
  <section data-testid="viewer-{block.id}">
    <div class="dp-head-line">
      <h4 class="dp-heading ui-area-label">{block.label}</h4>
      <CopyButton text={block.text} label="Copy {block.label.toLowerCase()}" subject={block.label.toLowerCase()} target={() => textEls[block.id] ?? null} />
    </div>
    <p class="dp-text" bind:this={textEls[block.id]}>{block.text}</p>
  </section>
{/each}

{#if sections.madeFrom.length > 0}
  <section data-testid="viewer-source">
    <h4 class="dp-h ui-area-label">Made from</h4>
    <div class="dp-sources">
      {#each sections.madeFrom as row (row.id)}
        {#snippet content()}
          {#if row.thumbnailUrl}
            <img class="dp-thumb" src={row.thumbnailUrl} alt="" loading="lazy">
          {:else}
            <span class="dp-thumb dp-thumb-icon" aria-hidden="true"><Icon name={row.icon} size={18} /></span>
          {/if}
          <span class="dp-source-text">
            <span class="dp-source-role">{row.role}</span>
            <span class="dp-source-name">{row.name}</span>
          </span>
          <span class="dp-source-end">{#if row.size}{row.size}{/if}{#if row.assetId}<Icon name="chevright" size={12} />{/if}</span>
        {/snippet}
        {#if row.assetId}
          <button type="button" class="dp-source link" data-source={row.id} onclick={() => onopen(row.assetId!)}>{@render content()}</button>
        {:else}
          <div class="dp-source" data-source={row.id}>{@render content()}</div>
        {/if}
      {/each}
    </div>
  </section>
{/if}

{#if sections.moreSettings.length > 0}
  <div class="dp-fold" data-testid="viewer-more-settings">
    <InspectorSection id="viewer-more-settings" title="More settings" summary={sections.moreSummary}>
      <dl class="dp-list">
        {#each sections.moreSettings as row, index (index)}
          <dt>{row.label}</dt>
          <dd>{row.value}</dd>
        {/each}
      </dl>
    </InspectorSection>
  </div>
{/if}

<div class="dp-fold" data-testid="viewer-file">
  <InspectorSection id="viewer-file" title="File" summary={sections.fileSummary}>
    <dl class="dp-list">
      {#each sections.file as row (row.label)}
        <dt>{row.label}</dt>
        <dd class:mono={row.mono}>{row.value}</dd>
      {/each}
    </dl>
  </InspectorSection>
</div>

<style>
  .dp-h { margin: 0 0 6px; }
  /* A heading with a copy button at its right end: the button overhangs the line, which keeps its 16px height. */
  .dp-head-line { display: flex; align-items: center; gap: 6px; min-height: 16px; margin: 0 0 6px; --copy-line: 16px; }
  .dp-heading { margin: 0; }

  .dp-text { padding: 8px 10px; border-radius: var(--radius-md); background: var(--color-bg-base); font-size: var(--text-content); line-height: 1.55; color: var(--color-text-secondary); white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; }

  /* The Generation band: the pane's masthead, edge to edge. The host sets --band-top, the band's top colour. */
  .dp-band { margin: -16px -16px 0; padding: 20px 16px 16px; background: linear-gradient(180deg, var(--band-top), var(--color-bg-surface) 220px); box-shadow: inset 0 -1px 0 color-mix(in srgb, var(--color-primary-main) 22%, transparent); }
  .dp-kicker { display: flex; align-items: center; gap: 6px; min-height: 18px; margin: 0; font-family: var(--font-heading); font-size: var(--text-meta); font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--color-primary-main); }
  .dp-kicker :global(svg) { flex: none; }
  .dp-headline { margin: 4px 0 0; font-family: var(--font-heading); font-size: 24px; font-weight: 800; line-height: 1.15; color: var(--color-text-primary); overflow-wrap: anywhere; }
  .dp-bar { display: block; width: 28px; height: 3px; margin: 12px 0; border-radius: 2px; background: var(--color-primary-main); }

  .dp-loras { display: grid; gap: 4px; margin: 0 0 12px; padding: 0; list-style: none; }
  .dp-loras li { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 8px; align-items: first baseline; }
  .dp-lora-key { font-size: var(--text-meta); font-weight: 700; color: var(--color-text-secondary); }
  .dp-lora-name { font-size: var(--text-ui); line-height: 1.4; color: var(--color-text-primary); overflow-wrap: anywhere; }
  .dp-lora-weight { font-family: var(--font-mono); font-size: var(--text-ui); color: var(--color-primary-main); }

  .dp-facts { display: grid; grid-template-columns: max-content minmax(0, 1fr); column-gap: 16px; margin: 0; }
  .dp-facts dt { padding: 3px 0; font-size: var(--text-meta); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; line-height: 20px; color: var(--color-text-secondary); }
  .dp-facts dd { display: flex; align-items: center; min-width: 0; margin: 0; padding: 3px 0; font-size: var(--text-content); font-weight: 600; line-height: 20px; color: var(--color-text-primary); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; --copy-line: 20px; }
  .dp-facts dd > span:first-child { flex: 1; min-width: 0; }
  .dp-note { margin-left: 4px; font-weight: 400; color: var(--color-text-secondary); }
  /* A free text (a take's note): the label above, the text across the full width. */
  .dp-facts .dp-q { grid-column: 1 / -1; }
  .dp-facts dt.dp-q { padding-bottom: 0; }
  .dp-facts dd.dp-q { display: block; padding-top: 0; font-size: var(--text-ui); font-weight: 400; line-height: 1.45; color: var(--color-text-secondary); }

  /* A file without this app's settings: a neutral band, no bar, and a quiet headline. */
  .dp-band.dp-none { background: linear-gradient(180deg, var(--color-bg-raised), var(--color-bg-surface)); box-shadow: inset 0 -1px 0 var(--color-border-subtle); }
  .dp-none .dp-kicker { color: var(--color-text-secondary); }
  .dp-none .dp-headline { font-size: var(--text-title); line-height: 1.3; color: var(--color-text-secondary); }
  .dp-none .dp-facts { margin-top: 10px; }

  /* The lead words: the file's first texts inside the band, cut to a few lines until Show all. */
  .dp-lead { margin: 0; }
  .dp-lead-words { --lead-lines: 8; padding-left: 12px; border-left: 2px solid var(--color-primary-main); }
  .dp-lead-words.two { --lead-lines: 4; }
  .dp-lead-words.clamped p { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: var(--lead-lines); line-clamp: var(--lead-lines); overflow: hidden; }
  .dp-lead-text + .dp-lead-text { margin-top: 10px; }
  .dp-lead-h { display: flex; align-items: center; gap: 6px; min-height: 16px; margin: 0 0 4px; --copy-line: 16px; }
  .dp-lead-h h4 { flex: 1; margin: 0; font-size: var(--text-meta); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; line-height: 16px; color: var(--color-text-secondary); }
  .dp-lead-text p { margin: 0; font-size: var(--text-content); line-height: 1.6; color: var(--color-text-primary); white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; }
  .dp-more { display: inline-flex; align-items: center; min-height: 24px; margin: 2px 0 0 14px; padding: 0 2px; border: 0; border-radius: var(--radius-xs); background: none; font-size: var(--text-ui); font-weight: 600; color: var(--color-primary-main); cursor: pointer; }
  @media (hover: hover) { .dp-more:hover { color: var(--color-primary-hover); } }
  .dp-enh { display: flex; gap: 6px; align-items: baseline; margin: 8px 0 0 14px; font-size: var(--text-ui); line-height: 1.45; color: var(--color-primary-main); overflow-wrap: anywhere; }
  .dp-enh :global(svg) { flex: none; transform: translateY(2px); }
  .dp-lead + .dp-facts { margin-top: 14px; padding-top: 10px; border-top: 1px solid color-mix(in srgb, var(--color-primary-main) 18%, transparent); }

  /* In a sheet the band is the sheet's top: it cancels the body's strip padding so its colour runs to the top edge, under the
     pill and Close, and its kicker and headline sit on Close's line and keep clear of it. */
  .dp-band[data-sheet-top] { margin-top: calc(-1 * var(--sheet-strip)); padding-top: 18px; }
  .dp-band[data-sheet-top] .dp-kicker, .dp-band[data-sheet-top] .dp-headline { padding-right: 48px; }
  .dp-band[data-sheet-top] .dp-lead-words { --lead-lines: 3; }
  .dp-band[data-sheet-top] .dp-lead-words.two { --lead-lines: 2; }
  .dp-band[data-sheet-top] .dp-more { min-height: 32px; }

  /* A phone held sideways: a tighter band and two lines of lead words, one each for two texts. */
  @media (max-height: 499px) {
    .dp-band[data-sheet-top] { padding-bottom: 12px; }
    .dp-band[data-sheet-top] .dp-headline { font-size: 20px; }
    .dp-band[data-sheet-top] .dp-bar { margin: 8px 0; }
    .dp-band[data-sheet-top] .dp-lead-words { --lead-lines: 2; }
    .dp-band[data-sheet-top] .dp-lead-words.two { --lead-lines: 1; }
  }
  /* Wide enough for two columns: the facts move beside the headline, with room for Close. */
  @media (max-height: 499px) and (min-width: 640px) {
    .dp-band[data-sheet-top] { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); column-gap: 24px; align-content: start; }
    .dp-band[data-sheet-top] > :global(*) { grid-column: 1; }
    .dp-band[data-sheet-top] > .dp-facts { grid-column: 2; grid-row: 1 / span 8; align-self: start; margin-top: 0; padding: 0 44px 0 0; border-top: 0; }
    .dp-band[data-sheet-top] .dp-kicker, .dp-band[data-sheet-top] .dp-headline { padding-right: 0; }
  }

  /* Made from: a row per file, a button when the file is in the gallery set. */
  .dp-sources { display: flex; flex-direction: column; gap: 6px; }
  .dp-source { display: grid; grid-template-columns: 40px minmax(0, 1fr) auto; align-items: center; gap: 10px; width: 100%; min-height: var(--row); padding: 6px 8px 6px 6px; border-radius: var(--radius-md); background: var(--color-bg-base); text-align: left; }
  @media (hover: hover) { button.dp-source:hover { background: var(--color-bg-surface-hover); } }
  button.dp-source:focus-visible { outline: 2px solid var(--color-primary-main); outline-offset: 2px; }
  .dp-thumb { width: 40px; height: 40px; border-radius: var(--radius-xs); object-fit: cover; }
  .dp-thumb-icon { display: grid; place-items: center; background: var(--color-bg-surface-hover); color: var(--color-text-secondary); }
  .dp-source-text { display: flex; min-width: 0; flex-direction: column; }
  .dp-source-role { font-size: var(--text-meta); color: var(--color-text-muted); overflow-wrap: anywhere; }
  .dp-source-name { font-size: var(--text-ui); line-height: 1.35; color: var(--color-text-primary); overflow-wrap: anywhere; }
  .dp-source-end { display: flex; align-items: center; gap: 4px; font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); }

  /* More settings and File: the section runs to the pane's edges (the Workspace's band) and lines up with the 16px gutter. Two sections closed stack 12px apart. */
  .dp-fold { margin-inline: -16px; }
  .dp-fold :global(.inspector-head) { padding-inline: 16px; }
  .dp-fold :global(.inspector-body) { padding: 8px 16px 0; }
  .dp-fold + .dp-fold { margin-top: -4px; }
  .dp-list { display: grid; grid-template-columns: 112px minmax(0, 1fr); column-gap: 12px; }
  .dp-list dt, .dp-list dd { padding: 6px 0; border-top: 1px solid var(--color-border-subtle); font-size: var(--text-ui); line-height: 1.45; }
  .dp-list dt:first-of-type, .dp-list dd:first-of-type { border-top: 0; padding-top: 0; }
  .dp-list dt { color: var(--color-text-muted); overflow-wrap: anywhere; }
  .dp-list dd { min-width: 0; color: var(--color-text-secondary); font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
  .dp-list dd.mono { font-family: var(--font-mono); font-size: var(--text-meta); line-height: 18px; }
</style>
