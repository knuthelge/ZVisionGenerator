import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { GalleryAsset } from '$lib/types';

// The note follows `(dynamic-range: high)`. The state module reads it when it loads, so the fake exists before any import runs.
const screen = vi.hoisted(() => {
  const QUERY = '(dynamic-range: high)';
  type Listener = (event: { matches: boolean }) => void;
  const state = { high: false, listeners: new Set<Listener>() };
  globalThis.matchMedia = ((query: string) => ({
    get matches() { return query === QUERY ? state.high : false; },
    media: query,
    addEventListener: (_type: string, listener: Listener) => { if (query === QUERY) state.listeners.add(listener); },
    removeEventListener: (_type: string, listener: Listener) => { state.listeners.delete(listener); },
  })) as unknown as typeof matchMedia;
  return {
    /** Move the window to a screen that can, or can't, show HDR. */
    set(high: boolean) {
      state.high = high;
      state.listeners.forEach((listener) => listener({ matches: high }));
    },
  };
});

import AssetViewer from './AssetViewer.svelte';
import { installFakeMedia } from '../../../test-utils/media';
import { mountComponent, settle } from '../../../test-utils/mount';

const browse = vi.hoisted(() => ({ browseInfo: vi.fn() }));
vi.mock('$lib/api/browse', async (importOriginal) => ({ ...(await importOriginal<typeof import('$lib/api/browse')>()), browseInfo: browse.browseInfo }));

function makeVideo(overrides: Partial<GalleryAsset> = {}): GalleryAsset {
  return {
    id: 'out/sea.mp4', url: '/media/out/sea.mp4', thumbnail_url: '/thumbs/out/sea.mp4', filename: 'sea.mp4', created_at: '2026-04-30T12:00:00Z', project: null,
    workflow: 'txt2vid', prompt: 'A sea', model: 'ltx', media_type: 'video', file_path: '/outputs/out/sea.mp4', seed: 1, has_reusable_config: true,
    reuse_workspace_url: '#/workspace?workflow=txt2vid', extend: { available: true, reason: null }, ...overrides,
  };
}

const size = (factor: 2 | 4) => ({ factor, width: 832 * factor, height: 480 * factor, allowed: true, reason: null, warning: null });
const original = makeVideo({ upscale: { factors: [], seedvr2: { options: [size(2), size(4)], model: 'SeedVR2', downloaded: true, download_size_label: null } } });
const copy = makeVideo({
  id: 'out/sea_hdr.mp4', filename: 'sea_hdr.mp4', file_path: '/outputs/out/sea_hdr.mp4', upscale: null,
  extend: { available: false, reason: 'HDR copies can’t be extended. Extend the original.' }, details: { generation: { hdr: { look: 'natural' } } },
});
const image = makeVideo({ id: 'out/a.png', filename: 'a.png', media_type: 'image', file_path: '/outputs/out/a.png', workflow: 'txt2img' });

const NOTE = 'This screen can’t show HDR. View it on an HDR screen.';

describe('AssetViewer, HDR', () => {
  const onhdr = vi.fn();

  beforeEach(() => {
    localStorage.clear();
    installFakeMedia();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    browse.browseInfo.mockReset().mockResolvedValue({ fps: 24, frames: 144, start: 0, seconds: 6 });
    onhdr.mockReset();
    screen.set(false);
  });
  afterEach(() => vi.restoreAllMocks());

  async function open(asset: GalleryAsset): Promise<void> {
    mountComponent(AssetViewer, { assets: [asset], currentId: asset.id, open: true, onclose: vi.fn(), onnavigate: vi.fn(), onreuse: vi.fn(), onextend: vi.fn(), onupscale: vi.fn(), onhdr });
    await settle();
  }

  const note = () => document.querySelector<HTMLElement>('[data-testid="viewer-hdr-note"]');
  const button = () => document.querySelector<HTMLButtonElement>('.viewer-bar [data-action="hdr"]');
  const menuRow = (id: string) => document.querySelector<HTMLElement>(`[role="menu"] [data-action="${id}"]`);

  describe('the screen note', () => {
    it('shows for an HDR copy on a screen that can\'t show HDR, as plain text with nothing to press', async () => {
      await open(copy);

      expect(note()?.textContent).toBe(NOTE);
      expect(note()?.closest('.viewer-foot')).not.toBeNull();
      expect(note()?.querySelector('button, a, input, [tabindex]')).toBeNull();
      expect(note()?.hasAttribute('role')).toBe(false);
      expect(note()?.hasAttribute('aria-live')).toBe(false);
      expect(note()?.closest('[aria-live], [role="alert"], [role="status"]')).toBeNull();
    });

    it('is not there on a screen that can show HDR', async () => {
      screen.set(true);
      await open(copy);

      expect(note()).toBeNull();
    });

    it('is not there for a video that is not a copy', async () => {
      await open(original);
      expect(note()).toBeNull();
    });

    it('comes and goes as the window moves between screens', async () => {
      await open(copy);
      expect(note()).not.toBeNull();

      screen.set(true);
      flushSync();
      expect(note()).toBeNull();

      screen.set(false);
      flushSync();
      expect(note()?.textContent).toBe(NOTE);
    });
  });

  describe('the HDR menu', () => {
    it('is a toolbar button on a video, after Upscale, that opens Natural then Vivid and runs the pick', async () => {
      await open(original);

      const labels = Array.from(document.querySelectorAll('.viewer-bar [data-action]')).map((node) => node.getAttribute('data-action'));
      expect(labels.indexOf('hdr')).toBe(labels.indexOf('upscale') + 1);
      expect(button()?.getAttribute('aria-haspopup')).toBe('menu');
      expect(button()?.title).toBe('Make an HDR copy');

      button()!.click();
      flushSync();
      expect(Array.from(document.querySelectorAll('[role="menu"] [data-action^="hdr-"]')).map((row) => row.getAttribute('data-action'))).toEqual(['hdr-natural', 'hdr-vivid']);
      menuRow('hdr-vivid')!.click();
      expect(onhdr).toHaveBeenCalledExactlyOnceWith(original, 'vivid');
    });

    it('is not offered on an HDR copy, which greys Extend with the server\'s reason instead', async () => {
      await open(copy);

      expect(button()).toBeNull();
      expect(document.querySelector('.viewer-bar [data-action="upscale"]')).toBeNull();
      expect(document.querySelector('.viewer-bar [data-action="extend"]')?.getAttribute('aria-disabled')).toBe('true');
    });

    it('is not offered on an image', async () => {
      await open(image);

      expect(button()).toBeNull();
    });
  });
});
