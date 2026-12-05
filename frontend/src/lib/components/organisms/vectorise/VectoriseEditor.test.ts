import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

import { ApiError } from '$lib/api/client';
import { LARGE_SVG_HINT, TRACE_DELAY_MS, sizeLine } from '$lib/state/vectorise';
import type { GalleryAsset } from '$lib/types';
import { mountComponent, settle } from '../../../../test-utils/mount';
import { reactiveProps } from '../../../../test-utils/reactiveProps.svelte';
import VectoriseEditor from './VectoriseEditor.svelte';

const api = vi.hoisted(() => ({ vectoriseAsset: vi.fn() }));
vi.mock('$lib/api/vectorise', () => api);

// The layout mode follows the screen; a test picks one without a real media query.
const screen = reactiveProps({ mode: null as 'wide' | 'tall' | 'compact' | null, short: false });
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return {
    ...actual,
    layout: new Proxy(actual.layout, {
      get: (target, key) => {
        if (screen.mode === null) return Reflect.get(target, key);
        if (key === 'mode') return screen.mode;
        if (key === 'compact') return screen.mode === 'compact';
        if (key === 'short') return screen.short;
        return Reflect.get(target, key);
      },
    }),
  };
});

const ILLUSTRATION = { asset_id: 'out/a.png', kind: 'illustration', colours: 16, detail: 7, smoothness: 4 };

function makeAsset(overrides: Partial<GalleryAsset> = {}): GalleryAsset {
  return {
    id: 'out/a.png',
    url: '/media/out/a.png',
    thumbnail_url: '/media/out/a.png',
    filename: 'a.png',
    created_at: '2026-04-30T12:00:00Z',
    project: null,
    workflow: 'txt2img',
    prompt: 'A lake',
    model: 'zit',
    media_type: 'image',
    file_path: '/outputs/out/a.png',
    seed: 1,
    has_reusable_config: true,
    reuse_workspace_url: '#/workspace',
    ...overrides,
  };
}

/** An SVG result of *bytes* bytes. */
function svg(shapes = 24, bytes = 9000): { blob: Blob; shapes: number } {
  return { blob: new Blob([new Uint8Array(bytes)], { type: 'image/svg+xml' }), shapes };
}

/** A trace the test settles itself: its signal, and the way to answer it. */
interface PendingTrace {
  signal: AbortSignal;
  resolve: (result: { blob: Blob; shapes: number }) => void;
  reject: (error: unknown) => void;
}

/** Make every trace wait for the test, and reject with an AbortError when its signal aborts. */
function holdTraces(): PendingTrace[] {
  const pending: PendingTrace[] = [];
  api.vectoriseAsset.mockImplementation(
    (_body: unknown, signal: AbortSignal) =>
      new Promise((resolve, reject) => {
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        pending.push({ signal, resolve, reject });
      }),
  );
  return pending;
}

function key(type: 'keydown' | 'keyup', init: KeyboardEventInit, target: EventTarget = document.body): KeyboardEvent {
  const event = new KeyboardEvent(type, { bubbles: true, cancelable: true, ...init });
  target.dispatchEvent(event);
  flushSync();
  return event;
}

const q = <T extends Element>(selector: string): T => document.querySelector<T>(selector)!;
const qa = <T extends Element>(selector: string): T[] => [...document.querySelectorAll<T>(selector)];
const chips = (): HTMLButtonElement[] => qa<HTMLButtonElement>('[role="radio"]');
const chip = (label: string): HTMLButtonElement => chips().find((item) => item.textContent?.trim() === label)!;
const ranges = (): HTMLInputElement[] => qa<HTMLInputElement>('input[type="range"]');
const slider = (label: string): HTMLInputElement => ranges().find((input) => input.labels?.[0]?.textContent === label)!;
const preview = (): HTMLImageElement => q<HTMLImageElement>('[data-testid="vectorise-picture"] img');
const picture = (): HTMLElement => q('[data-testid="vectorise-picture"]');
const sizeText = (): string => q('[data-testid="vectorise-size"]').textContent?.trim() ?? '';
const downloadControl = (): HTMLElement => q('[data-testid="vectorise-download"]');
const compareButton = (): HTMLButtonElement => q('[data-testid="vectorise-compare"]');

function button(label: string): HTMLButtonElement {
  const found = qa<HTMLButtonElement>('button').find((item) => item.textContent?.trim() === label);
  if (!found) throw new Error(`No button "${label}"`);
  return found;
}

function drag(label: string, value: number): void {
  const input = slider(label);
  input.value = String(value);
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

function release(label: string): void {
  slider(label).dispatchEvent(new Event('change', { bubbles: true }));
  flushSync();
}

describe('VectoriseEditor', () => {
  let onclose: ReturnType<typeof vi.fn>;
  let urls: string[];
  let revoked: string[];
  const sizes = vi.spyOn(Element.prototype, 'clientWidth', 'get');
  const heights = vi.spyOn(Element.prototype, 'clientHeight', 'get');

  async function mountEditor(asset: GalleryAsset = makeAsset()): Promise<{ unmount: () => Promise<void> }> {
    const mounted = mountComponent(VectoriseEditor, { asset, onclose });
    await settle();
    return mounted;
  }

  beforeEach(() => {
    vi.useFakeTimers();
    screen.mode = null;
    screen.short = false;
    onclose = vi.fn();
    urls = [];
    revoked = [];
    URL.createObjectURL = vi.fn(() => {
      const url = `blob:trace-${urls.length + 1}`;
      urls.push(url);
      return url;
    });
    URL.revokeObjectURL = vi.fn((url: string) => {
      revoked.push(url);
    });
    api.vectoriseAsset.mockReset().mockImplementation(async () => svg());
    sizes.mockReturnValue(640);
    heights.mockReturnValue(480);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  describe('opening', () => {
    it('is a modal dialog named for the file that owns its own drags', async () => {
      await mountEditor();
      const root = q<HTMLElement>('[role="dialog"]');
      expect(root.getAttribute('aria-modal')).toBe('true');
      expect(root.getAttribute('aria-label')).toBe('Vectorise a.png');
      expect(root.hasAttribute('data-own-drag')).toBe(true);
      expect(root.dataset.layout).toBe('side');
    });

    it('traces the picture once on open with the Illustration defaults', async () => {
      await mountEditor();
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();
      expect(api.vectoriseAsset.mock.calls[0][0]).toEqual(ILLUSTRATION);
      expect(api.vectoriseAsset.mock.calls[0][1]).toBeInstanceOf(AbortSignal);
    });

    it('starts on Illustration with its chip focused and the sliders at its values', async () => {
      await mountEditor();
      expect(chip('Illustration').getAttribute('aria-checked')).toBe('true');
      expect(document.activeElement).toBe(chip('Illustration'));
      expect(ranges().map((input) => [input.labels?.[0]?.textContent, input.min, input.max, input.step, input.value])).toEqual([
        ['Colours', '2', '64', '1', '16'],
        ['Detail', '0', '10', '1', '7'],
        ['Smoothness', '0', '10', '1', '4'],
      ]);
    });

    it('shows the original, with a spinner and "Tracing…", until the first SVG arrives', async () => {
      const pending = holdTraces();
      await mountEditor();
      expect(preview().getAttribute('src')).toBe('/media/out/a.png');
      expect(picture().hasAttribute('data-busy')).toBe(true);
      expect(q('[role="status"][aria-label="Tracing"]')).toBeTruthy();
      expect(sizeText()).toBe('Tracing…');
      expect(downloadControl().tagName).toBe('BUTTON');
      expect((downloadControl() as HTMLButtonElement).disabled).toBe(true);

      pending[0].resolve(svg(24, 9000));
      await settle();
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
      expect(picture().hasAttribute('data-busy')).toBe(false);
    });

    it('shows the SVG only as an image', async () => {
      await mountEditor();
      expect(preview().getAttribute('alt')).toBe('SVG preview of a.png');
      expect(picture().querySelector('object, embed, iframe, svg')).toBeNull();
    });

    it('wraps Tab from the last control to the first and back', async () => {
      await mountEditor();
      const focusable = qa<HTMLElement>('[role="dialog"] button:not([disabled]), [role="dialog"] input:not([disabled]), [role="dialog"] [href], [role="dialog"] [tabindex]:not([tabindex="-1"])');
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      last.focus();
      expect(key('keydown', { key: 'Tab' }, last).defaultPrevented).toBe(true);
      expect(document.activeElement).toBe(first);
      expect(key('keydown', { key: 'Tab', shiftKey: true }, first).defaultPrevented).toBe(true);
      expect(document.activeElement).toBe(last);
    });
  });

  describe('kinds', () => {
    it('is a radio group named Kind, with one checked chip that is the only tab stop', async () => {
      await mountEditor();
      const group = q('[role="radiogroup"]');
      expect(group.getAttribute('aria-labelledby')).toBeTruthy();
      expect(document.getElementById(group.getAttribute('aria-labelledby')!)?.textContent).toBe('Kind');
      expect(chips().map((item) => item.textContent?.trim())).toEqual(['Illustration', 'Logo', 'Line art', 'Poster']);
      expect(chips().map((item) => item.getAttribute('aria-checked'))).toEqual(['true', 'false', 'false', 'false']);
      expect(chips().map((item) => item.tabIndex)).toEqual([0, -1, -1, -1]);
      expect(chips().some((item) => item.hasAttribute('aria-pressed'))).toBe(false);
    });

    it('is named Kind by label outside the side panel', async () => {
      screen.mode = 'tall';
      await mountEditor();
      expect(q('[role="radiogroup"]').getAttribute('aria-label')).toBe('Kind');
    });

    it('sets the kind\'s sliders and traces at once on a click', async () => {
      await mountEditor();
      chip('Logo').click();
      flushSync();
      expect(chip('Logo').getAttribute('aria-checked')).toBe('true');
      expect(chip('Illustration').getAttribute('aria-checked')).toBe('false');
      expect(ranges().map((input) => input.value)).toEqual(['6', '5', '6']);
      expect(api.vectoriseAsset).toHaveBeenCalledTimes(2);
      expect(api.vectoriseAsset.mock.calls[1][0]).toEqual({ asset_id: 'out/a.png', kind: 'logo', colours: 6, detail: 5, smoothness: 6 });
    });

    it('drops the values a slider had been moved to when another kind is picked', async () => {
      await mountEditor();
      drag('Detail', 2);
      chip('Poster').click();
      flushSync();
      expect(ranges().map((input) => input.value)).toEqual(['64', '4', '4']);
    });

    it('cancels a pending trace when a kind is picked', async () => {
      await mountEditor();
      drag('Detail', 3);
      release('Detail');
      await settle(TRACE_DELAY_MS - 50);
      chip('Poster').click();
      flushSync();
      await settle(TRACE_DELAY_MS * 2);
      // The open, then the kind: the released slider's trace never fired.
      expect(api.vectoriseAsset).toHaveBeenCalledTimes(2);
      expect(api.vectoriseAsset.mock.calls[1][0]).toMatchObject({ kind: 'poster', detail: 4 });
    });

    it('turns Colours off for Line art and traces it with the placeholder value', async () => {
      await mountEditor();
      expect(slider('Colours').disabled).toBe(false);
      chip('Line art').click();
      flushSync();
      expect(slider('Colours').disabled).toBe(true);
      expect(slider('Colours').getAttribute('aria-valuetext')).toBe('Off');
      expect(slider('Detail').disabled).toBe(false);
      expect(slider('Smoothness').disabled).toBe(false);
      expect(api.vectoriseAsset.mock.calls[1][0]).toEqual({ asset_id: 'out/a.png', kind: 'line_art', colours: 2, detail: 7, smoothness: 4 });
      chip('Logo').click();
      flushSync();
      expect(slider('Colours').disabled).toBe(false);
    });

    it('moves and picks with the arrow keys, wrapping at both ends', async () => {
      await mountEditor();
      key('keydown', { key: 'ArrowRight' }, chip('Illustration'));
      expect(chip('Logo').getAttribute('aria-checked')).toBe('true');
      expect(document.activeElement).toBe(chip('Logo'));
      expect(chip('Logo').tabIndex).toBe(0);
      expect(api.vectoriseAsset.mock.calls[1][0]).toMatchObject({ kind: 'logo' });

      key('keydown', { key: 'ArrowLeft' }, chip('Logo'));
      key('keydown', { key: 'ArrowLeft' }, chip('Illustration'));
      expect(chip('Poster').getAttribute('aria-checked')).toBe('true');
      expect(document.activeElement).toBe(chip('Poster'));

      key('keydown', { key: 'ArrowDown' }, chip('Poster'));
      expect(chip('Illustration').getAttribute('aria-checked')).toBe('true');
    });
  });

  describe('sliders', () => {
    it('does not trace on input, only after the debounce that follows a release', async () => {
      await mountEditor();
      drag('Detail', 3);
      drag('Detail', 2);
      expect(slider('Detail').getAttribute('aria-valuetext')).toBe('2');
      await settle(TRACE_DELAY_MS * 2);
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();

      release('Detail');
      await settle(TRACE_DELAY_MS - 1);
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();
      await settle(1);
      expect(api.vectoriseAsset).toHaveBeenCalledTimes(2);
      expect(api.vectoriseAsset.mock.calls[1][0]).toEqual({ ...ILLUSTRATION, detail: 2 });
    });

    it('restarts the debounce on a newer release, so a run of them makes one request', async () => {
      await mountEditor();
      drag('Colours', 8);
      release('Colours');
      await settle(TRACE_DELAY_MS - 100);
      drag('Smoothness', 9);
      release('Smoothness');
      await settle(TRACE_DELAY_MS - 100);
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();
      await settle(100);
      expect(api.vectoriseAsset).toHaveBeenCalledTimes(2);
      expect(api.vectoriseAsset.mock.calls[1][0]).toEqual({ ...ILLUSTRATION, colours: 8, smoothness: 9 });
    });

    it('aborts the trace still running when a newer one starts', async () => {
      const pending = holdTraces();
      await mountEditor();
      expect(pending).toHaveLength(1);
      expect(pending[0].signal.aborted).toBe(false);

      drag('Detail', 1);
      release('Detail');
      await settle(TRACE_DELAY_MS);
      expect(pending).toHaveLength(2);
      expect(pending[0].signal.aborted).toBe(true);
      expect(pending[1].signal.aborted).toBe(false);

      // The aborted one is no failure: no message, and the layer is still busy for the new one.
      expect(sizeText()).toBe('Tracing…');
      expect(picture().hasAttribute('data-busy')).toBe(true);
      pending[1].resolve(svg(5, 2000));
      await settle();
      expect(sizeText()).toBe(sizeLine(5, 2000));
      expect(picture().hasAttribute('data-busy')).toBe(false);
    });

    it('lets a stale answer, good or bad, change nothing once a newer trace has started', async () => {
      // A transport that ignores the abort: its answers still arrive, late.
      const answers: PendingTrace[] = [];
      api.vectoriseAsset.mockImplementation(
        (_body: unknown, signal: AbortSignal) =>
          new Promise((resolve, reject) => {
            answers.push({ signal, resolve, reject });
          }),
      );
      await mountEditor();
      chip('Logo').click();
      flushSync();
      chip('Poster').click();
      flushSync();
      expect(answers).toHaveLength(3);

      answers[2].resolve(svg(3, 500));
      await settle();
      expect(sizeText()).toBe(sizeLine(3, 500));
      expect(preview().getAttribute('src')).toBe('blob:trace-1');

      answers[1].resolve(svg(99, 9999));
      answers[0].reject(new Error('Too late to matter'));
      await settle();
      expect(sizeText()).toBe(sizeLine(3, 500));
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
      expect(urls).toEqual(['blob:trace-1']);
      expect(revoked).toEqual([]);
    });

    it('traces again from the kind\'s values when the checked kind is clicked', async () => {
      await mountEditor();
      drag('Detail', 1);
      chip('Illustration').click();
      flushSync();
      expect(slider('Detail').value).toBe('7');
      expect(api.vectoriseAsset).toHaveBeenCalledTimes(2);
      expect(api.vectoriseAsset.mock.calls[1][0]).toEqual(ILLUSTRATION);
    });

    it('sets a slider back to the kind\'s value on a double-click and traces after the debounce', async () => {
      await mountEditor();
      chip('Logo').click();
      flushSync();
      drag('Detail', 1);
      expect(slider('Detail').value).toBe('1');
      api.vectoriseAsset.mockClear();

      slider('Detail').dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
      flushSync();
      expect(slider('Detail').value).toBe('5');
      expect(api.vectoriseAsset).not.toHaveBeenCalled();
      await settle(TRACE_DELAY_MS);
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();
      expect(api.vectoriseAsset.mock.calls[0][0]).toEqual({ asset_id: 'out/a.png', kind: 'logo', colours: 6, detail: 5, smoothness: 6 });
    });
  });

  describe('the result', () => {
    it('says how many shapes and how big', async () => {
      api.vectoriseAsset.mockResolvedValue(svg(24, 9000));
      await mountEditor();
      expect(sizeText()).toBe(sizeLine(24, 9000));
      expect(q('[data-testid="vectorise-size"]').getAttribute('aria-live')).toBe('polite');
      expect(sizeText()).not.toContain(LARGE_SVG_HINT);
    });

    it('warns when the SVG is over a megabyte, and still lets it download', async () => {
      api.vectoriseAsset.mockResolvedValue(svg(8827, 1024 * 1024 + 1));
      await mountEditor();
      expect(sizeText()).toContain(sizeLine(8827, 1024 * 1024 + 1));
      expect(sizeText()).toContain(LARGE_SVG_HINT);
      expect(downloadControl().getAttribute('href')).toBe('blob:trace-1');
    });

    it('takes the warning away when a smaller SVG replaces it', async () => {
      api.vectoriseAsset.mockResolvedValueOnce(svg(8827, 2 * 1024 * 1024));
      await mountEditor();
      expect(sizeText()).toContain(LARGE_SVG_HINT);
      chip('Logo').click();
      await settle();
      expect(sizeText()).not.toContain(LARGE_SVG_HINT);
    });
  });

  describe('download', () => {
    it('saves the SVG on show as the picture\'s name with .svg', async () => {
      await mountEditor(makeAsset({ filename: 'holiday.photo.jpg' }));
      const link = downloadControl();
      expect(link.tagName).toBe('A');
      expect(link.getAttribute('href')).toBe('blob:trace-1');
      expect(link.getAttribute('download')).toBe('holiday.photo.svg');
    });

    it('stays enabled while a new trace runs, and saves the preview still on show', async () => {
      const pending = holdTraces();
      await mountEditor();
      pending[0].resolve(svg());
      await settle();

      drag('Detail', 0);
      release('Detail');
      await settle(TRACE_DELAY_MS);
      expect(picture().hasAttribute('data-busy')).toBe(true);
      expect(downloadControl().tagName).toBe('A');
      expect(downloadControl().getAttribute('href')).toBe('blob:trace-1');
      expect(preview().getAttribute('src')).toBe('blob:trace-1');

      pending[1].resolve(svg());
      await settle();
      expect(downloadControl().getAttribute('href')).toBe('blob:trace-2');
    });
  });

  describe('failures', () => {
    it('shows the server\'s explanation without the request line, and keeps the last preview', async () => {
      const detail = 'Could not make an SVG of a.png: The tracer failed';
      api.vectoriseAsset.mockResolvedValueOnce(svg(24, 9000));
      await mountEditor();
      api.vectoriseAsset.mockRejectedValueOnce(new ApiError(detail, 500, detail));

      chip('Poster').click();
      await settle();

      expect(sizeText()).toBe(detail);
      expect(document.body.textContent).not.toContain('POST /api/vectorise');
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
      expect(downloadControl().getAttribute('href')).toBe('blob:trace-1');
      expect(picture().hasAttribute('data-busy')).toBe(false);
    });

    it('clears the explanation when the next trace starts', async () => {
      api.vectoriseAsset.mockRejectedValueOnce(new ApiError('Unknown image: out/a.png', 404, 'Unknown image: out/a.png'));
      await mountEditor();
      expect(sizeText()).toBe('Unknown image: out/a.png');
      // Nothing was traced, so the original is on show and there is nothing to save.
      expect(preview().getAttribute('src')).toBe('/media/out/a.png');
      expect((downloadControl() as HTMLButtonElement).disabled).toBe(true);

      chip('Logo').click();
      await settle();
      expect(sizeText()).toBe(sizeLine(24, 9000));
    });

    it('shows a network failure\'s own message', async () => {
      api.vectoriseAsset.mockRejectedValueOnce(new TypeError('Failed to fetch'));
      await mountEditor();
      expect(sizeText()).toBe('Failed to fetch');
    });
  });

  describe('blob URLs', () => {
    it('revokes the old URL when a new SVG replaces it, and the last one on close', async () => {
      const mounted = await mountEditor();
      expect(urls).toEqual(['blob:trace-1']);
      expect(revoked).toEqual([]);

      chip('Logo').click();
      await settle();
      expect(urls).toEqual(['blob:trace-1', 'blob:trace-2']);
      expect(revoked).toEqual(['blob:trace-1']);
      expect(preview().getAttribute('src')).toBe('blob:trace-2');

      await mounted.unmount();
      expect(revoked).toEqual(['blob:trace-1', 'blob:trace-2']);
    });

    it('aborts a trace still running and starts no pending one when it goes away', async () => {
      const pending = holdTraces();
      const mounted = await mountEditor();
      drag('Detail', 2);
      release('Detail');
      await mounted.unmount();
      expect(pending[0].signal.aborted).toBe(true);
      await settle(TRACE_DELAY_MS * 2);
      expect(pending).toHaveLength(1);
      expect(urls).toEqual([]);
    });

    it('revokes nothing for a trace that was aborted before it finished', async () => {
      const pending = holdTraces();
      await mountEditor();
      drag('Detail', 2);
      release('Detail');
      await settle(TRACE_DELAY_MS);
      pending[1].resolve(svg());
      await settle();
      expect(urls).toEqual(['blob:trace-1']);
      expect(revoked).toEqual([]);
    });
  });

  describe('Compare', () => {
    it('shows the original on a tap and the SVG on the next', async () => {
      await mountEditor();
      expect(compareButton().getAttribute('aria-pressed')).toBe('false');
      compareButton().click();
      flushSync();
      expect(compareButton().getAttribute('aria-pressed')).toBe('true');
      expect(preview().getAttribute('src')).toBe('/media/out/a.png');
      expect(q('[data-testid="vectorise-original"]')).toBeTruthy();
      expect(q('[data-testid="vectorise-announce"]').textContent).toBe('Showing the original');

      compareButton().click();
      flushSync();
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
      expect(document.querySelector('[data-testid="vectorise-original"]')).toBeNull();
    });

    it('shows the original while M is held', async () => {
      await mountEditor();
      key('keydown', { key: 'm', code: 'KeyM' });
      expect(preview().getAttribute('src')).toBe('/media/out/a.png');
      key('keyup', { key: 'm', code: 'KeyM' });
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
    });

    it('ends a tap\'s Compare when a setting changes, so the new trace is what shows', async () => {
      await mountEditor();
      compareButton().click();
      flushSync();
      drag('Detail', 2);
      expect(compareButton().getAttribute('aria-pressed')).toBe('false');
      expect(preview().getAttribute('src')).toBe('blob:trace-1');
    });
  });

  describe('closing', () => {
    it('closes on Escape', async () => {
      await mountEditor();
      key('keydown', { key: 'Escape' });
      expect(onclose).toHaveBeenCalledOnce();
    });

    it('closes on Close in the side panel', async () => {
      await mountEditor();
      button('Close').click();
      expect(onclose).toHaveBeenCalledOnce();
    });

    it('closes on the phone\'s ✕', async () => {
      screen.mode = 'compact';
      await mountEditor();
      q<HTMLButtonElement>('button[aria-label="Close"]').click();
      expect(onclose).toHaveBeenCalledOnce();
    });

    it('does nothing for a click in the gutter around the panel', async () => {
      await mountEditor();
      q<HTMLElement>('[role="dialog"]').click();
      expect(onclose).not.toHaveBeenCalled();
    });
  });

  describe('layouts', () => {
    const LAYOUTS = [
      { name: 'side', mode: 'wide', short: false, close: 'Close' },
      { name: 'bottom', mode: 'tall', short: false, close: 'Close' },
      { name: 'phone', mode: 'compact', short: false, close: '✕' },
      { name: 'phone-side', mode: 'compact', short: true, close: '✕' },
    ] as const;

    for (const item of LAYOUTS) {
      it(`${item.name}: has the picture, the kinds, the sliders, the size, Compare, Download and a way out`, async () => {
        screen.mode = item.mode;
        screen.short = item.short;
        await mountEditor();
        expect(q<HTMLElement>('[role="dialog"]').dataset.layout).toBe(item.name);
        expect(qa('[data-testid="vectorise-picture"]')).toHaveLength(1);
        expect(chips()).toHaveLength(4);
        expect(ranges()).toHaveLength(3);
        expect(qa('[data-testid="vectorise-size"]')).toHaveLength(1);
        expect(qa('[data-testid="vectorise-compare"]')).toHaveLength(1);
        expect(qa('[data-testid="vectorise-download"]')).toHaveLength(1);
        expect(downloadControl().getAttribute('download')).toBe('a.svg');
        const closers = qa<HTMLButtonElement>('button').filter((candidate) => (item.close === '✕' ? candidate.getAttribute('aria-label') === 'Close' : candidate.textContent?.trim() === 'Close'));
        expect(closers).toHaveLength(1);
        expect(q('[aria-label="Vectorise controls"]')).toBeTruthy();
        // The chips and sliders are live in every layout.
        chip('Poster').click();
        flushSync();
        expect(api.vectoriseAsset.mock.calls.at(-1)?.[0]).toMatchObject({ kind: 'poster' });
      });
    }

    it('keeps the SVG on show when the device turns', async () => {
      await mountEditor();
      const before = preview();
      screen.mode = 'compact';
      flushSync();
      expect(q<HTMLElement>('[role="dialog"]').dataset.layout).toBe('phone');
      expect(preview().getAttribute('src')).toBe(before.getAttribute('src'));
      expect(api.vectoriseAsset).toHaveBeenCalledOnce();
    });
  });
});
