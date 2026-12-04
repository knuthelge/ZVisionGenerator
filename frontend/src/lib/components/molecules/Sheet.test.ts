// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { hasOpenModal } from '$lib/keyboard';
import { escapeLayerOpen } from '$lib/actions/escapeStack';
import { reactiveProps } from '../../../test-utils/reactiveProps.svelte';
import { fireTouch } from '../../../test-utils/touch';
import { SHEET_SETTLE_MS } from '$lib/actions/sheetDrag';
import SheetHost from './SheetHost.test.svelte';

describe('Sheet', () => {
  let target: HTMLDivElement;
  let app: Record<string, unknown> | null = null;

  const sheet = () => document.querySelector<HTMLElement>('[data-testid="sheet"]');

  beforeEach(() => {
    vi.useFakeTimers();
    target = document.createElement('div');
    document.body.appendChild(target);
  });

  afterEach(async () => {
    if (app) {
      await unmount(app);
      app = null;
    }
    target.remove();
    vi.useRealTimers();
  });

  it('mounts its content only while open by default, and counts as an open modal', () => {
    app = flushSync(() => mount(SheetHost, { target, props: { open: false } }));
    expect(sheet()).toBeNull();
    expect(hasOpenModal()).toBe(false);

    (target.querySelector('[data-testid="open"]') as HTMLButtonElement).click();
    flushSync();
    expect(sheet()).not.toBeNull();
    expect(document.querySelector('input[name="steps"]')).not.toBeNull();
    expect(hasOpenModal()).toBe(true);
  });

  it('keeps form fields in the page while closed when asked, hidden, inert and not modal', () => {
    app = flushSync(() => mount(SheetHost, { target, props: { open: false, keepMounted: true } }));
    const root = target.querySelector('[data-testid="sheet"]') as HTMLElement;
    expect(root).not.toBeNull();
    expect(root.hidden).toBe(true);
    expect(root.inert).toBe(true);
    expect(target.querySelector('input[name="steps"]')).not.toBeNull();
    expect(hasOpenModal()).toBe(false);
  });

  it('closes on Escape and on its Close button, reporting it, and leaves once it has slid away', () => {
    const onclose = vi.fn();
    app = flushSync(() => mount(SheetHost, { target, props: { open: true, onclose } }));
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    flushSync();
    expect(onclose).toHaveBeenCalledTimes(1);
    expect(hasOpenModal()).toBe(false);
    expect(sheet()?.inert).toBe(true);
    vi.advanceTimersByTime(SHEET_SETTLE_MS);
    flushSync();
    expect(sheet()).toBeNull();

    (target.querySelector('[data-testid="open"]') as HTMLButtonElement).click();
    flushSync();
    (document.querySelector('[data-testid="sheet"] .sheet-head button[aria-label="Close"]') as HTMLButtonElement).click();
    flushSync();
    expect(onclose).toHaveBeenCalledTimes(2);
  });

  it('draws its own head content in place of the title, with Close still at the right', () => {
    app = flushSync(() => mount(SheetHost, { target, props: { open: true, ownHead: true } }));
    const head = document.querySelector('[data-testid="sheet"] .sheet-head') as HTMLElement;
    expect(head.querySelector('[data-testid="own-head"]')).not.toBeNull();
    expect(head.querySelector('h2')).toBeNull();
    expect(head.querySelector('button[aria-label="Close"]')).not.toBeNull();
  });

  it('has no head row when wide, leaving the content to draw its own, and keeps the grab bar', () => {
    app = flushSync(() => mount(SheetHost, { target, props: { open: true, wide: true } }));
    expect(document.querySelector('[data-testid="sheet"] .sheet-head')).toBeNull();
    expect(document.querySelector('[data-testid="sheet"] .ui-sheet-grab')).not.toBeNull();
  });

  it('closes when the title strip is pulled down', () => {
    const onclose = vi.fn();
    app = flushSync(() => mount(SheetHost, { target, props: { open: true, onclose } }));
    const title = document.querySelector('[data-testid="sheet"] h2') as HTMLElement;
    fireTouch(title, 'touchstart', 100, 100, 0);
    fireTouch(title, 'touchmove', 100, 104, 10);
    fireTouch(title, 'touchmove', 100, 300, 600);
    fireTouch(title, 'touchend', 100, 300, 600);
    vi.advanceTimersByTime(SHEET_SETTLE_MS);
    flushSync();
    expect(onclose).toHaveBeenCalledTimes(1);
  });

  describe('frosted strip', () => {
    const panel = () => document.querySelector<HTMLElement>('[data-testid="sheet"] [role="dialog"]')!;
    const body = () => document.querySelector<HTMLElement>('[data-testid="sheet"] .sheet-body')!;

    /** Scroll *el* to *top* px and let the sheet hear it. */
    function scrollTo(el: HTMLElement, top: number): void {
      Object.defineProperty(el, 'scrollTop', { configurable: true, value: top });
      el.dispatchEvent(new Event('scroll'));
      flushSync();
    }

    it('is set by the body scrolling, and cleared when it is back at the top', () => {
      app = flushSync(() => mount(SheetHost, { target, props: { open: true } }));
      expect(panel().hasAttribute('data-scrolled')).toBe(false);
      scrollTo(body(), 50);
      expect(panel().getAttribute('data-scrolled')).toBe('true');
      scrollTo(body(), 0);
      expect(panel().hasAttribute('data-scrolled')).toBe(false);
    });

    it('is not set by a text box or another scroller inside the body', () => {
      app = flushSync(() => mount(SheetHost, { target, props: { open: true } }));
      const inner = document.createElement('div');
      body().append(inner);

      scrollTo(document.querySelector<HTMLElement>('input[name="steps"]')!, 50);
      scrollTo(inner, 50);
      expect(panel().hasAttribute('data-scrolled')).toBe(false);
    });

    it('follows a kept-mounted sheet that keeps its scroll position through close and reopen', () => {
      app = flushSync(() => mount(SheetHost, { target, props: { open: true, keepMounted: true } }));
      // A hidden element reads 0; the browser gives its scroll position back once it is displayed again.
      Object.defineProperty(body(), 'scrollTop', { configurable: true, get(this: HTMLElement) { return this.closest('[hidden]') ? 0 : 50; } });
      body().dispatchEvent(new Event('scroll'));
      flushSync();
      expect(panel().getAttribute('data-scrolled')).toBe('true');

      (document.querySelector('[data-testid="sheet"] button[aria-label="Close"]') as HTMLButtonElement).click();
      flushSync();
      vi.advanceTimersByTime(SHEET_SETTLE_MS);
      flushSync();
      expect(document.querySelector<HTMLElement>('[data-testid="sheet"]')!.hidden).toBe(true);

      (target.querySelector('[data-testid="open"]') as HTMLButtonElement).click();
      flushSync();
      vi.advanceTimersByTime(50);
      flushSync();
      expect(document.querySelector<HTMLElement>('[data-testid="sheet"]')!.getAttribute('data-shown')).toBe('true');
      expect(panel().getAttribute('data-scrolled')).toBe('true');
    });
  });

  describe('raised by a finger', () => {
    const root = () => document.querySelector<HTMLElement>('[data-testid="sheet"]');

    it('rises in the page without focus or modal role, then opens with no slide-in restart', () => {
      const props = reactiveProps({ open: false, rise: 120 as number | null });
      app = flushSync(() => mount(SheetHost, { target, props }));
      expect(root()?.getAttribute('data-rising')).toBe('true');
      expect(root()?.inert).toBe(true);
      expect(document.querySelector('[role="dialog"]')?.hasAttribute('aria-modal')).toBe(false);
      expect(hasOpenModal()).toBe(false);
      expect(escapeLayerOpen()).toBe(false);

      let shownAtFocus: string | null = null;
      const focus = vi.spyOn(HTMLElement.prototype, 'focus').mockImplementation(function (this: HTMLElement) {
        shownAtFocus = this.closest('[data-testid="sheet"]')?.getAttribute('data-shown') ?? null;
      });
      flushSync(() => { props.open = true; props.rise = null; });
      expect(root()?.getAttribute('data-shown')).toBe('true');
      expect(root()?.hasAttribute('data-rising')).toBe(false);
      expect(document.querySelector('[role="dialog"]')?.getAttribute('aria-modal')).toBe('true');
      expect(shownAtFocus).toBe('true');
      focus.mockRestore();
    });

    it('slides back and leaves when the rise ends without opening', () => {
      const props = reactiveProps({ open: false, rise: 120 as number | null });
      app = flushSync(() => mount(SheetHost, { target, props }));
      flushSync(() => { props.rise = null; });
      expect(root()?.getAttribute('data-shown')).toBe('false');
      vi.advanceTimersByTime(SHEET_SETTLE_MS);
      flushSync();
      expect(root()).toBeNull();
    });
  });
});
