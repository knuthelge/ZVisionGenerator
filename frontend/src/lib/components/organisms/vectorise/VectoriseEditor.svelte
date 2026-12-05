<script lang="ts">
  import { onMount } from 'svelte';
  import { hold } from '$lib/actions/hold';
  import { pushEscapeLayer } from '$lib/actions/escapeStack';
  import { trapTab } from '$lib/actions/trapTab';
  import { errorText } from '$lib/api/client';
  import { vectoriseAsset } from '$lib/api/vectorise';
  import { Button, Icon, Spinner } from '$lib/components/atoms';
  import { fitRect } from '$lib/components/molecules/viewerFlight';
  import { layout } from '$lib/state/layoutMode.svelte';
  import {
    COLOURS_RANGE,
    DETAIL_RANGE,
    LARGE_SVG_BYTES,
    LARGE_SVG_HINT,
    SMOOTHNESS_RANGE,
    TRACE_DELAY_MS,
    VECTORISE_KINDS,
    kindDefaults,
    sizeLine,
    svgFileName,
    usesColours,
    vectoriseBody,
    type VectoriseKind,
    type VectoriseSettings,
  } from '$lib/state/vectorise';
  import type { GalleryAsset } from '$lib/types';
  import { createCompare, createCompareGestures } from '../adjust/adjustCompare.svelte';
  import AdjustSlider from '../adjust/AdjustSlider.svelte';

  interface Props {
    /** The picture to trace. */
    asset: GalleryAsset;
    /** Called when the layer should go away. Nothing is saved, so there is no other way out. */
    onclose: () => void;
  }

  let { asset, onclose }: Props = $props();

  /** The SVG on show: a blob URL the layer owns, and what the server said about it. */
  interface Traced {
    url: string;
    shapes: number;
    bytes: number;
  }

  const uid = $props.id();
  const kindLabelId = `${uid}-kind`;

  let chipEls = $state<Partial<Record<VectoriseKind, HTMLElement>>>({});
  let fitEl = $state<HTMLElement | null>(null);
  let fit = $state({ width: 0, height: 0 });
  /** The picture's width over its height, once an image of it has loaded. */
  let ratio = $state<number | null>(null);

  let kind = $state<VectoriseKind>('illustration');
  let settings = $state<VectoriseSettings>(kindDefaults('illustration'));
  let traced = $state<Traced | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);
  let announcement = $state('');

  let controller: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  /** The blob URL on show, kept outside the reactive state so the teardown can revoke it. */
  let liveUrl: string | null = null;

  const compare = createCompare();

  /** How the layer is composed: the structure follows the layout mode and nothing else (a touch screen only changes sizes). */
  const mode = $derived<'side' | 'bottom' | 'phone' | 'phone-side'>(
    layout.mode === 'wide' ? 'side' : layout.mode === 'tall' ? 'bottom' : layout.short ? 'phone-side' : 'phone',
  );
  const colours = $derived(usesColours(kind));
  /** The original shows on request, and until the first SVG exists. */
  const showOriginal = $derived(compare.showing || traced === null);
  const large = $derived(traced !== null && traced.bytes > LARGE_SVG_BYTES);
  const picture = $derived(
    fit.width > 0 && fit.height > 0
      ? fitRect({ left: 0, top: 0, width: fit.width, height: fit.height }, ratio ?? fit.width / fit.height)
      : { left: 0, top: 0, width: 0, height: 0 },
  );

  // --- Tracing ------------------------------------------------------------------------------------------------------
  /** Start a trace of the current kind and settings now, replacing any that is running or waiting. */
  async function trace(): Promise<void> {
    clearTimeout(timer);
    controller?.abort();
    const mine = new AbortController();
    controller = mine;
    busy = true;
    error = null;
    try {
      const result = await vectoriseAsset(vectoriseBody(asset.id, kind, settings), mine.signal);
      if (controller !== mine) return;
      const previous = liveUrl;
      liveUrl = URL.createObjectURL(result.blob);
      traced = { url: liveUrl, shapes: result.shapes, bytes: result.blob.size };
      if (previous) URL.revokeObjectURL(previous);
      busy = false;
    } catch (failure) {
      // A newer trace has taken over: it owns the busy state, and an abort is no failure.
      if (controller !== mine || (failure instanceof DOMException && failure.name === 'AbortError')) return;
      error = errorText(failure, 'Could not make an SVG');
      busy = false;
    }
  }

  /** Trace once the user has stopped changing things, so a run of releases makes one request. */
  function traceSoon(): void {
    clearTimeout(timer);
    timer = setTimeout(() => void trace(), TRACE_DELAY_MS);
  }

  /** Any edit ends a Compare that a tap left on. */
  function edited(): void {
    compare.clearToggle();
  }

  function pickKind(next: VectoriseKind): void {
    kind = next;
    settings = kindDefaults(next);
    edited();
    void trace();
  }

  function setValue(key: keyof VectoriseSettings, value: number): void {
    settings = { ...settings, [key]: value };
    edited();
  }

  function resetValue(key: keyof VectoriseSettings): void {
    setValue(key, kindDefaults(kind)[key]);
    traceSoon();
  }

  /** Arrow keys move the choice, and pick it, as in any radio group. */
  function onKindKeydown(event: KeyboardEvent): void {
    const step = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 0;
    if (step === 0) return;
    event.preventDefault();
    const index = VECTORISE_KINDS.findIndex((item) => item.id === kind);
    const next = VECTORISE_KINDS[(index + step + VECTORISE_KINDS.length) % VECTORISE_KINDS.length].id;
    pickKind(next);
    chipEls[next]?.focus();
  }

  function measure(image: EventTarget): void {
    if (!(image instanceof HTMLImageElement)) return;
    const { naturalWidth, naturalHeight } = image;
    if (naturalWidth > 0 && naturalHeight > 0) ratio = naturalWidth / naturalHeight;
  }

  // --- Compare ------------------------------------------------------------------------------------------------------
  const gestures = createCompareGestures(compare, () => {
    announcement = compare.toggled ? 'Showing the original' : 'Showing the SVG';
  });

  // --- Life cycle ---------------------------------------------------------------------------------------------------
  $effect(() => pushEscapeLayer(onclose));

  $effect(() => () => {
    clearTimeout(timer);
    controller?.abort();
    controller = null;
    gestures.destroy();
    if (liveUrl) URL.revokeObjectURL(liveUrl);
    liveUrl = null;
  });

  // The room for the picture: what the stage leaves.
  $effect(() => {
    const el = fitEl;
    if (!el) return;
    const read = (): void => {
      fit = { width: el.clientWidth, height: el.clientHeight };
    };
    read();
    const observer = new ResizeObserver(read);
    observer.observe(el);
    return () => observer.disconnect();
  });

  onMount(() => {
    chipEls[kind]?.focus();
    void trace();
  });
</script>

<svelte:window onkeydown={gestures.keydown} onkeyup={gestures.keyup} onblur={() => compare.releaseAll()} />
<svelte:document onvisibilitychange={() => { if (document.visibilityState === 'hidden') compare.releaseAll(); }} />

{#snippet compareButton(iconOnly: boolean)}
  <Button
    data-testid="vectorise-compare"
    icon={iconOnly}
    aria-pressed={compare.showing}
    aria-label="Compare with the original"
    title="Compare — tap, or hold M"
    onpointerdown={gestures.pointerdown}
    onpointerup={gestures.pointerup}
    onpointercancel={gestures.pointeraway}
    onpointerleave={gestures.pointeraway}
    onclick={gestures.click}
  >{#if iconOnly}<Icon name="compare" size={18} />{:else}<Icon name="compare" size={14} />Compare <kbd class="vec-kbd">M</kbd>{/if}</Button>
{/snippet}

<!-- An anchor to the blob on show, so it saves the preview as it is now, busy or not. Before the first SVG there is nothing to save. -->
{#snippet download(main: boolean)}
  {#if traced}
    <a class="ui-btn ui-btn-primary" class:ui-btn-main={main} data-testid="vectorise-download" href={traced.url} download={svgFileName(asset.filename)}>Download SVG</a>
  {:else}
    <button type="button" class="ui-btn ui-btn-primary" class:ui-btn-main={main} data-testid="vectorise-download" disabled>Download SVG</button>
  {/if}
{/snippet}

{#snippet closeButton()}
  <Button onclick={onclose}>Close</Button>
{/snippet}

{#snippet phoneClose()}
  <Button class="phone-close" icon variant="quiet" aria-label="Close" onclick={onclose}><Icon name="close" size={20} /></Button>
{/snippet}

<!-- The chips are one radio group; the arrow keys move and pick. A side panel names it with its Kind label, the other layouts with a name. -->
{#snippet kinds(labelled: boolean)}
  <div
    class="vec-kinds"
    role="radiogroup"
    aria-label={labelled ? undefined : 'Kind'}
    aria-labelledby={labelled ? kindLabelId : undefined}
    tabindex="-1"
    onkeydown={onKindKeydown}
  >
    {#each VECTORISE_KINDS as item (item.id)}
      <button
        bind:this={chipEls[item.id]}
        type="button"
        class="ui-chip"
        role="radio"
        aria-checked={kind === item.id}
        tabindex={kind === item.id ? 0 : -1}
        data-kind={item.id}
        onclick={() => pickKind(item.id)}
      >{item.label}</button>
    {/each}
  </div>
{/snippet}

{#snippet sliders()}
  <div class="vec-sliders">
    <AdjustSlider
      label="Colours"
      range={COLOURS_RANGE}
      value={settings.colours}
      disabled={!colours}
      oninput={(value) => setValue('colours', value)}
      onchange={traceSoon}
      onreset={() => resetValue('colours')}
    />
    <AdjustSlider
      label="Detail"
      range={DETAIL_RANGE}
      value={settings.detail}
      oninput={(value) => setValue('detail', value)}
      onchange={traceSoon}
      onreset={() => resetValue('detail')}
    />
    <AdjustSlider
      label="Smoothness"
      range={SMOOTHNESS_RANGE}
      value={settings.smoothness}
      oninput={(value) => setValue('smoothness', value)}
      onchange={traceSoon}
      onreset={() => resetValue('smoothness')}
    />
  </div>
{/snippet}

<!-- What the trace came to, or why it did not: the error takes the line's place and the last good preview stays. -->
{#snippet sizeStatus()}
  <div class="vec-size" role="status" aria-live="polite" data-testid="vectorise-size">
    {#if error}
      <span class="vec-size-error"><Icon name="circle-x" size={13} /><span>{error}</span></span>
    {:else if traced === null}
      <span class="vec-size-main" data-wait>Tracing…</span>
    {:else}
      <span class="vec-size-main">{sizeLine(traced.shapes, traced.bytes)}</span>
      {#if large}<span class="vec-size-warn"><Icon name="alert" size={13} /><span>{LARGE_SVG_HINT}</span></span>{/if}
    {/if}
  </div>
{/snippet}

<!-- The root covers the whole viewport, the viewer's backdrop included: a click in the gutter does nothing and never closes the viewer. -->
<div
  class="vec ui-viewport"
  role="dialog"
  aria-modal="true"
  aria-label="Vectorise {asset.filename}"
  tabindex="-1"
  data-own-drag
  data-layout={mode}
  use:trapTab
>
  <div class="vec-panel">
    {#if mode === 'side' || mode === 'bottom'}
      <div class="vec-bar">
        <div class="vec-title">
          <b>{asset.filename}</b>
          <small>Vectorise</small>
        </div>
        {@render compareButton(false)}
      </div>
    {:else if mode === 'phone'}
      <div class="phone-top-wrap">
        <div class="phone-top">
          {@render phoneClose()}
          <h2 class="phone-title">Vectorise</h2>
          {@render compareButton(true)}
          {@render download(false)}
        </div>
      </div>
    {/if}

    <!-- The picture sits in one place in this tree whatever the layout, so turning the device does not reload it. A phone held sideways
         puts its rail first in the source (focus follows the actions) and the row runs in reverse. -->
    <div class="vec-main">
      {#if mode === 'phone-side'}
        <section class="phone-col" aria-label="Vectorise controls">
          <div class="phone-actions">
            {@render phoneClose()}
            <span class="phone-grow"></span>
            {@render compareButton(true)}
            {@render download(false)}
          </div>
          <div class="phone-col-body">
            {@render kinds(false)}
            {@render sliders()}
            <div class="dock-line">{@render sizeStatus()}</div>
          </div>
        </section>
      {/if}

      <div class="vec-stage">
        <div class="stage-fit" bind:this={fitEl} use:hold={{ onhold: () => gestures.holdPicture() }}>
          <!-- The checkerboard sits behind every picture: a Line art SVG is transparent even when its source is not. The SVG is only ever
               an image, so nothing in it can run. -->
          <div
            class="pic ui-checkerboard"
            data-testid="vectorise-picture"
            data-busy={busy ? '' : undefined}
            style="left: {picture.left}px; top: {picture.top}px; width: {picture.width}px; height: {picture.height}px"
          >
            {#if showOriginal}
              <img src={asset.url} alt="" draggable="false" onload={(event) => measure(event.currentTarget)}>
            {:else if traced}
              <img src={traced.url} alt="SVG preview of {asset.filename}" draggable="false" onload={(event) => measure(event.currentTarget)}>
            {/if}
            {#if compare.showing}
              <span class="media-tag pic-tag" data-testid="vectorise-original">Original</span>
            {/if}
            {#if busy}
              <span class="pic-spin"><Spinner size="lg" label="Tracing" /></span>
            {/if}
          </div>
        </div>
      </div>

      {#if mode === 'side'}
        <aside class="vec-side" aria-label="Vectorise controls">
          <div class="vec-body">
            <section>
              <h4 class="ui-area-label vec-area" id={kindLabelId}>Kind</h4>
              {@render kinds(true)}
            </section>
            <div class="vec-sep"></div>
            {@render sliders()}
            <p class="vec-help">{colours ? '' : 'Line art is black and white, so Colours is off. '}{layout.coarse ? 'Double-tap' : 'Double-click'} a slider to set it back to the kind's value.</p>
          </div>
          <div class="vec-foot">
            {@render sizeStatus()}
            <div class="ui-action-bar">{@render closeButton()}{@render download(true)}</div>
          </div>
        </aside>
      {:else if mode === 'bottom'}
        <section class="vec-dock" aria-label="Vectorise controls">
          <div class="dock-row">
            {@render kinds(false)}
            <span class="dock-spacer"></span>
            <div class="ui-action-bar dock-actions">{@render closeButton()}{@render download(false)}</div>
          </div>
          {@render sliders()}
          <div class="dock-line">{@render sizeStatus()}</div>
        </section>
      {:else if mode === 'phone'}
        <section class="phone-dock" aria-label="Vectorise controls">
          <div class="dock-line">{@render sizeStatus()}</div>
          {@render kinds(false)}
          {@render sliders()}
        </section>
      {/if}
    </div>
  </div>
  <div class="sr-only" role="status" aria-live="polite" data-testid="vectorise-announce">{announcement}</div>
</div>

<style>
  .vec { z-index: calc(var(--z-viewer) + 1); display: flex; flex-direction: column; padding: 24px; user-select: none; outline: none; }
  .vec-panel { position: relative; display: flex; flex: 1; min-height: 0; flex-direction: column; overflow: hidden; border-radius: var(--radius-lg); background: var(--color-bg-base); box-shadow: 0 24px 64px var(--color-scrim); }

  /* The top bar has the viewer bar's metrics. */
  .vec-bar { display: flex; flex: none; align-items: center; gap: 6px; min-height: 44px; padding: 6px 12px 6px 16px; background: var(--color-bg-surface); }
  .vec-title { display: flex; flex: 1 1 auto; min-width: 7rem; flex-direction: column; }
  .vec-title b { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-content); font-weight: 600; }
  .vec-title small { font-size: var(--text-meta); color: var(--color-text-muted); }
  .vec-kbd { padding: 0 4px; border-radius: var(--radius-xs); background: var(--color-bg-surface); font-family: var(--font-mono); font-size: var(--text-meta); font-weight: 400; line-height: 15px; color: var(--color-text-muted); }
  :global(.ui-btn[aria-pressed='true']) .vec-kbd { background: transparent; color: inherit; }

  .vec-main { display: flex; flex: 1; min-height: 0; }
  .vec[data-layout='bottom'] .vec-main, .vec[data-layout='phone'] .vec-main { flex-direction: column; }
  .vec[data-layout='phone-side'] .vec-main { flex-direction: row-reverse; }

  /* A phone is full screen, like the viewer, with the picture 24px from every edge. */
  .vec[data-layout^='phone'] { padding: 0; --vec-stage-pad: 24px; }
  .vec[data-layout^='phone'] .vec-panel { border-radius: 0; box-shadow: none; }
  .vec[data-layout='phone-side'] { --vec-stage-pad: 24px 24px calc(12px + env(safe-area-inset-bottom, 0px)) max(24px, env(safe-area-inset-left, 0px)); }

  /* The stage: the picture is fitted to what is left; it never sits under the controls. */
  .vec-stage { position: relative; display: flex; flex: 1; min-width: 0; min-height: 0; flex-direction: column; align-items: center; justify-content: center; gap: 12px; padding: var(--vec-stage-pad, 32px); background: var(--color-bg-base); }
  .stage-fit { position: relative; flex: 1; align-self: stretch; min-height: 0; -webkit-touch-callout: none; }
  .pic { position: absolute; overflow: hidden; border-radius: var(--radius-xs); }
  .pic img { display: block; width: 100%; height: 100%; max-width: none; object-fit: contain; user-select: none; -webkit-user-drag: none; }
  .pic-tag { position: absolute; left: 8px; top: 8px; z-index: 3; }
  /* While a trace runs, a veil dims the picture and the checkerboard alike (fading the image would let the board through and make the
     subject look transparent), and a spinner sits on its centre, on a disc so it reads on any picture. */
  .pic::after { content: ''; position: absolute; inset: 0; z-index: 1; background: var(--color-bg-base); opacity: 0; pointer-events: none; transition: opacity 0.12s ease; }
  .pic[data-busy]::after { opacity: 0.5; }
  .pic-spin { position: absolute; left: 50%; top: 50%; z-index: 2; display: grid; width: 48px; height: 48px; place-items: center; translate: -50% -50%; border-radius: 50%; background: color-mix(in srgb, var(--color-bg-overlay) 85%, transparent); color: var(--color-text-primary); }

  /* The side panel takes the Details panel's slot and width: one scrolling body, and the actions at its foot. */
  .vec-side { display: flex; flex: none; flex-direction: column; width: 340px; min-height: 0; background: var(--color-bg-surface); }
  .vec-body { display: flex; flex: 1; min-height: 0; flex-direction: column; gap: 14px; padding: 16px 16px 18px; overflow-y: auto; overscroll-behavior: contain; }
  .vec-foot { flex: none; padding: 12px 16px; border-top: 1px solid var(--color-border-subtle); }
  .vec-foot :global(.ui-action-bar .ui-btn-main) { min-width: 0; }
  .vec-foot > :global(.vec-size) { margin-bottom: 10px; }
  .vec-area { margin: 0 0 8px; }
  .vec-sep { height: 1px; background: var(--color-border-subtle); }
  .vec-help { margin: 0; font-size: var(--text-meta); line-height: 1.45; color: var(--color-text-muted); }
  .vec-sliders { display: flex; flex-direction: column; gap: 14px; }

  /* The kind chips: a radio group. The chosen one also gets a ring, so the choice does not rest on colour alone. */
  .vec-kinds { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
  .vec-kinds .ui-chip { justify-content: center; height: var(--spacing-control); padding: 0 8px; border-radius: var(--radius-sm); }
  .vec-kinds .ui-chip[aria-checked='true'] { box-shadow: inset 0 0 0 1.5px var(--color-primary-main); }

  /* The size line: how big the SVG is, or why there is none. */
  .vec-size { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .vec-size-main { font-family: var(--font-mono); font-size: var(--text-ui); color: var(--color-text-secondary); }
  .vec-size-main[data-wait] { font-family: var(--font-sans); color: var(--color-text-muted); }
  .vec-size-warn, .vec-size-error { display: flex; align-items: flex-start; gap: 5px; font-size: var(--text-meta); font-weight: 600; line-height: 1.35; }
  .vec-size-warn { color: var(--color-warning); }
  .vec-size-error { color: var(--color-error); font-weight: 500; }
  .vec-size-warn :global(svg), .vec-size-error :global(svg) { flex: none; margin-top: 1px; }

  /* The tablet's dock: as tall as its content, under the picture. */
  .vec-dock { display: flex; flex: none; flex-direction: column; gap: 12px; padding: 12px 20px 16px; background: var(--color-bg-surface); }
  .dock-row { display: flex; align-items: center; gap: 8px; }
  .dock-spacer { flex: 1; }
  .dock-actions .ui-btn-primary { min-width: 150px; }
  .vec-dock .vec-kinds { grid-template-columns: repeat(4, auto); }
  .vec-dock .vec-kinds .ui-chip { padding: 0 12px; }
  .vec-dock .vec-sliders { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px 28px; }
  .vec-dock :global(.vec-size) { flex-direction: row; flex-wrap: wrap; align-items: baseline; column-gap: 12px; }

  /* The phone: the top bar, then the dock under the picture. */
  .phone-top-wrap { flex: none; padding-top: env(safe-area-inset-top, 0px); background: var(--color-bg-surface); }
  .phone-top { display: flex; align-items: center; gap: 8px; padding: 6px max(8px, env(safe-area-inset-right, 0px)) 6px max(8px, env(safe-area-inset-left, 0px)); }
  .phone-top :global(.ui-btn), .phone-actions :global(.ui-btn), .phone-top .ui-btn, .phone-actions .ui-btn { height: var(--spacing-bar); padding: 0 14px; font-size: var(--text-content); }
  .phone-top :global(.ui-btn-icon), .phone-actions :global(.ui-btn-icon) { width: var(--spacing-bar); padding: 0; }
  .phone-top :global(.phone-close), .phone-actions :global(.phone-close) { color: var(--color-text-secondary); }
  .phone-title { flex: 1; min-width: 0; margin: 0; overflow: hidden; font-family: var(--font-heading); font-size: var(--text-ui); font-weight: 800; letter-spacing: 0.06em; text-overflow: ellipsis; text-transform: uppercase; white-space: nowrap; color: var(--color-text-secondary); }

  .phone-dock { display: flex; flex: none; flex-direction: column; gap: 10px; padding: 10px max(12px, env(safe-area-inset-right, 0px)) calc(8px + env(safe-area-inset-bottom, 0px)) max(12px, env(safe-area-inset-left, 0px)); background: var(--color-bg-surface); }
  .phone-dock .vec-kinds { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .vec[data-layout^='phone'] .vec-kinds .ui-chip { height: var(--spacing-bar); padding: 0 4px; font-size: var(--text-content); }
  .vec[data-layout^='phone'] .vec-sliders { gap: 8px; }
  .dock-line { display: flex; align-items: center; gap: 8px; min-height: 20px; }

  /* A phone held sideways: no top bar (the actions head the rail), the picture takes the full height. The rail scrolls when a home-indicator
     inset leaves it too short. */
  .phone-col { display: flex; flex: none; flex-direction: column; gap: 10px; width: calc(320px + env(safe-area-inset-right, 0px)); padding: 10px max(12px, env(safe-area-inset-right, 0px)) calc(8px + env(safe-area-inset-bottom, 0px)) 12px; background: var(--color-bg-surface); }
  .phone-actions { display: flex; align-items: center; gap: 8px; }
  .phone-grow { flex: 1; }
  .phone-col-body { display: flex; flex: 1; min-height: 0; flex-direction: column; gap: 10px; overflow-y: auto; overscroll-behavior: contain; }

  /* The sliders are the Adjust editor's; on a phone their text grows and the range gets a 44px hit area that takes 20px of layout. */
  .vec[data-layout^='phone'] :global(.adj-row-head label), .vec[data-layout^='phone'] :global(.adj-value) { font-size: var(--text-content); }
  @media (pointer: coarse) {
    .vec[data-layout^='phone'] :global(.adj-row input) { height: 44px; margin-block: -12px; }
  }
</style>
