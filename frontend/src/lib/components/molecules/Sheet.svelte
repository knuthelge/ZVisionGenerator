<script lang="ts">
  import type { Snippet } from 'svelte';
  import Icon from '../atoms/Icon.svelte';
  import { portal as portalAction } from '$lib/actions/portal';
  import { pushEscapeLayer } from '$lib/actions/escapeStack';
  import { SHEET_SETTLE_MS, sheetDrag } from '$lib/actions/sheetDrag';

  interface Props {
    open?: boolean;
    /** Id of the panel, for a control that points at it (`aria-controls`). */
    id?: string;
    /**
     * Pixels a finger has raised the closed sheet from the bottom edge. The opener owns the touch: it sets `rise` while the
     * finger moves, then on release sets `open` (the sheet continues from where it is) or clears `rise` (it slides back).
     */
    rise?: number | null;
    /** Names the sheet; shown in its head unless `labelledby` points at another name. */
    title: string;
    /** Id of an element inside the sheet that names it instead of `title`. */
    labelledby?: string;
    describedby?: string;
    /** Short status after the title, e.g. "3 changed". */
    meta?: string;
    /**
     * The head's own content, in place of the title and meta: a file's thumbnail and name, say. Close stays at the right, and the
     * top strip is taller to hold it.
     */
    head?: Snippet;
    /** Extra controls in the head, before Close. */
    headActions?: Snippet;
    /**
     * Span the screen instead of the usual width, padded by the safe areas, and hide the head (the grab pill stays): for a
     * phone held sideways, where the content draws its own head and Close in its first row.
     */
    wide?: boolean;
    /** `menu` for an action menu, `alertdialog` for a question to approve. */
    role?: 'dialog' | 'alertdialog' | 'menu';
    /** Which rung of the overlay ladder the sheet sits on (`global.css`). */
    layer?: 'sheet' | 'modal' | 'menu' | 'modal-top';
    onclose?: () => void;
    /**
     * Keep the content in the page while closed (hidden), so form fields inside it still submit and keep their state.
     * Off, the content mounts only while the sheet is open (and while it slides away).
     */
    keepMounted?: boolean;
    /** Always the full height, for browsers and editors that scroll inside; otherwise the height of the content. */
    fill?: boolean;
    /** Lay the content out edge to edge with no padding or scrolling of its own (it scrolls itself). */
    bare?: boolean;
    /** The sheet's panel, for a caller that moves focus or handles keys inside it. */
    panel?: HTMLDivElement | null;
    onkeydown?: (event: KeyboardEvent) => void;
    children: Snippet;
    footer?: Snippet;
  }

  let {
    open = $bindable(false),
    id,
    rise = null,
    title,
    labelledby,
    describedby,
    meta,
    head,
    headActions,
    wide = false,
    role = 'dialog',
    layer = 'sheet',
    onclose,
    keepMounted = false,
    fill = false,
    bare = false,
    panel = $bindable(null),
    onkeydown,
    children,
    footer,
  }: Props = $props();

  // In the page (`present`) and slid in (`shown`) are apart for the length of the slide, so the sheet animates both ways.
  let present = $state(open);
  let shown = $state(false);

  const rising = $derived(rise != null && !open);
  // Whether the sheet was last in the page because a finger was raising it: an open that follows continues from there.
  let risen = false;
  // The body scrolled under the top strip: the strip then gets its frosted backing (`global.css`). A `bare` body clips its
  // content below the strip, so only the body's own scroll counts.
  let scrolled = $state(false);
  let bodyEl = $state<HTMLDivElement | null>(null);

  // Each time the sheet is shown, the strip follows where the content actually is: a kept-mounted sheet keeps its scroll
  // position while closed, and a fresh one starts at the top. A hidden sheet reads 0 and gets its position back only once
  // it is displayed, so this waits for `shown`, not `open`.
  $effect(() => {
    if (shown && bodyEl) scrolled = bodyEl.scrollTop > 0;
  });

  // A finger raising the closed sheet puts it in the page without sliding it; on release it is open (shown at once, so it
  // continues from the rise, in the same update) or the rise ends and the sheet slides back.
  $effect.pre(() => {
    if (rising) {
      present = true;
      risen = true;
    } else if (open && risen) {
      risen = false;
      shown = true;
    } else if (!open) {
      risen = false;
    }
  });

  $effect(() => {
    if (rising) return;
    if (open) {
      present = true;
      // Two frames: the first lays the sheet out below the screen, the second slides it up.
      let second = 0;
      const first = requestAnimationFrame(() => { second = requestAnimationFrame(() => { shown = true; }); });
      return () => { cancelAnimationFrame(first); cancelAnimationFrame(second); };
    }
    shown = false;
    // Content that unmounts starts at the top next time; a kept-mounted body keeps its position, read again once shown.
    const timer = setTimeout(() => { present = false; if (!keepMounted) scrolled = false; }, SHEET_SETTLE_MS);
    return () => clearTimeout(timer);
  });

  function close(): void {
    if (!open) return;
    open = false;
    onclose?.();
  }

  // Escape closes the sheet when it is the innermost overlay; focus moves into the sheet and back out when it closes.
  $effect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    panel?.focus({ preventScroll: true });
    const release = pushEscapeLayer(close);
    return () => {
      release();
      previous?.focus?.({ preventScroll: true });
    };
  });

  /** The fraction of the panel's height a finger has raised it, for the scrim. */
  function riseProgress(px: number, height: number): number {
    return height > 0 ? Math.min(1, px / height) : 0;
  }

  /** Portal unless the content must stay inside its form. */
  function place(node: HTMLElement): { destroy: () => void } | void {
    if (!keepMounted) return portalAction(node);
  }
</script>

{#if present || keepMounted}
  <div use:place class="sheet-root ui-viewport" data-layer={layer} data-shown={shown} data-rising={rising || undefined} style:--sheet-rise={rising ? `${rise}px` : undefined} hidden={!present} inert={!open} data-testid="sheet">
    <button
      type="button"
      class="sheet-scrim"
      style:opacity={rising ? riseProgress(rise ?? 0, panel?.offsetHeight ?? 0) : undefined}
      aria-label="Close"
      tabindex="-1"
      onclick={close}
    ></button>
    <div
      bind:this={panel}
      {id}
      use:sheetDrag={{ onclose: close }}
      class="sheet ui-sheet"
      class:fill
      class:wide
      class:snippet={head !== undefined}
      data-scrolled={scrolled || undefined}
      {role}
      aria-modal={open && role !== 'menu' ? 'true' : undefined}
      aria-label={labelledby ? undefined : title}
      aria-labelledby={labelledby}
      aria-describedby={describedby}
      tabindex="-1"
      {onkeydown}
    >
      <div class="ui-sheet-top" data-sheet-handle role="presentation">
        <div class="ui-sheet-grab" aria-hidden="true"></div>
        {#if !wide}
          <div class="ui-sheet-head sheet-head">
            {#if head}
              {@render head()}
            {:else}
              {#if title}<h2 class="ui-area-label sheet-title">{title}</h2>{/if}
              {#if meta}<span class="sheet-meta">{meta}</span>{/if}
            {/if}
            <span class="ui-sheet-end">
              {@render headActions?.()}
              <button type="button" class="ui-btn ui-btn-icon ui-sheet-close" aria-label="Close" onclick={close}><Icon name="close" size={16} /></button>
            </span>
          </div>
        {/if}
      </div>
      <div bind:this={bodyEl} class="sheet-body" class:bare onscroll={(event) => { scrolled = event.currentTarget.scrollTop > 0; }}>
        {@render children()}
      </div>
      {#if footer}
        <div class="sheet-foot">{@render footer()}</div>
      {/if}
    </div>
  </div>
{/if}

<style>
  .sheet-root { z-index: var(--z-sheet); }
  .sheet-root[data-layer='modal'] { z-index: var(--z-modal); }
  .sheet-root[data-layer='menu'] { z-index: var(--z-menu); }
  .sheet-root[data-layer='modal-top'] { z-index: var(--z-modal-top); }
  .sheet-scrim { position: absolute; inset: 0; background: var(--color-scrim); opacity: 0; transition: opacity 220ms ease; }
  .sheet-root[data-shown='true'] .sheet-scrim { opacity: 1; }
  /* A finger raising the closed sheet: the panel's top edge sits `--sheet-rise` above the bottom edge, never past fully open, and nothing animates. */
  .sheet-root[data-rising='true'] .sheet-scrim { transition: none; }
  .sheet-root[data-rising='true'] .sheet { translate: 0 max(0px, calc(100% - var(--sheet-rise))); transition: none; }
  /* As tall as its content, up to the screen under the top strip; a full sheet always takes that height. */
  .sheet {
    position: absolute; left: 0; right: 0; bottom: 0; display: flex; max-height: calc(100% - 44px - env(safe-area-inset-top, 0px) - 8px); flex-direction: column; outline: none;
    translate: 0 100%; transition: translate 280ms cubic-bezier(0.32, 0.72, 0, 1);
  }
  /* `none`, not `0 0`: any translate makes the sheet the containing block of its fixed descendants, so a tooltip inside it would land offset by the sheet's top. */
  .sheet-root[data-shown='true'] .sheet { translate: none; }
  .sheet.fill { height: calc(100% - 44px - env(safe-area-inset-top, 0px) - 8px); }
  /* Held sideways: the whole screen's width, with the safe areas for its sides (the sheet's own cap is for a tall screen). */
  .sheet.wide { width: auto; margin-inline: 0; }
  .sheet.wide .sheet-body { padding-inline: max(12px, env(safe-area-inset-left, 0px)) max(12px, env(safe-area-inset-right, 0px)); }
  .sheet-title { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sheet-meta { flex: none; font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-primary-main); }
  /* The top strip floats over the body, so the content starts clear of it and scrolls under it. */
  .sheet-body { display: flex; flex: 1 1 auto; min-height: 0; flex-direction: column; overflow-y: auto; overscroll-behavior: contain; border-radius: var(--radius-lg) var(--radius-lg) 0 0; padding-top: var(--sheet-strip); padding-bottom: env(safe-area-inset-bottom, 0px); }
  .sheet-body.bare { overflow: hidden; }
  .sheet-foot { display: flex; flex: none; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 8px; padding: 10px max(12px, env(safe-area-inset-right, 0px)) calc(10px + env(safe-area-inset-bottom, 0px)) max(12px, env(safe-area-inset-left, 0px)); border-top: 1px solid var(--color-border-subtle); }
  .sheet-body:has(+ .sheet-foot) { padding-bottom: 0; }
</style>
