import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { GalleryAsset } from '$lib/types';

import AssetViewer from './AssetViewer.svelte';
import { viewerActionFor, viewerShortcutsFor } from './viewerShortcuts';
import { installFakeMedia, type FakeMedia } from '../../../test-utils/media';
import { mountComponent, settle } from '../../../test-utils/mount';
import { reactiveProps } from '../../../test-utils/reactiveProps.svelte';

// The touch layer follows the pointer; a test switches it on without a real media query.
const touch = vi.hoisted(() => ({ coarse: false, compact: false, short: false }));
vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  return {
    ...actual,
    layout: new Proxy(actual.layout, {
      get: (target, key) => (key === 'coarse' && touch.coarse) || (key === 'compact' && touch.compact) || (key === 'short' && touch.short) ? true : Reflect.get(target, key),
    }),
  };
});
const browse = vi.hoisted(() => ({ browseInfo: vi.fn() }));
vi.mock('$lib/api/browse', async (importOriginal) => ({ ...(await importOriginal<typeof import('$lib/api/browse')>()), browseInfo: browse.browseInfo }));

function makeAsset(overrides: Partial<GalleryAsset> = {}): GalleryAsset {
  return {
    id: 'out/asset-a.png',
    url: '/media/out/asset-a.png',
    thumbnail_url: '/media/out/asset-a.png',
    filename: 'asset-a.png',
    created_at: '2026-04-30T12:00:00Z',
    project: null,
    workflow: 'txt2img',
    prompt: 'Test asset',
    model: 'zit',
    media_type: 'image',
    file_path: '/outputs/out/asset-a.png',
    seed: 1234,
    has_reusable_config: true,
    reuse_workspace_url: '#/workspace?workflow=txt2img',
    ...overrides,
  };
}

const assetB = makeAsset({ id: 'out/asset-b.png', url: '/media/out/asset-b.png', filename: 'asset-b.png', prompt: 'Second asset' });
const clip = makeAsset({ id: 'out/clip.mp4', url: '/media/out/clip.mp4', thumbnail_url: '/thumbs/out/clip.mp4', filename: 'clip.mp4', media_type: 'video', workflow: 'txt2vid', file_path: '/outputs/out/clip.mp4' });

/** Dispatch a touch event with one finger at (x, y). */
function finger(node: Element, type: string, x: number, y: number): void {
  const point = { clientX: x, clientY: y, target: node } as unknown as Touch;
  const event = new Event(type, { bubbles: true, cancelable: true }) as TouchEvent;
  Object.defineProperty(event, 'touches', { value: type === 'touchend' ? [] : [point] });
  Object.defineProperty(event, 'changedTouches', { value: [point] });
  node.dispatchEvent(event);
}

describe('F for full screen: the key map', () => {
  const key = (k: string, init: Partial<KeyboardEvent> = {}) => ({ key: k, shiftKey: false, metaKey: false, ctrlKey: false, altKey: false, ...init });

  // T-1
  it('maps a plain or shifted F to full screen, leaves Ctrl, Cmd and Alt to the browser, and lists F', () => {
    expect(viewerActionFor(key('f'))).toBe('fullscreen');
    expect(viewerActionFor(key('F', { shiftKey: true }))).toBe('fullscreen');
    expect(viewerActionFor(key('f', { ctrlKey: true }))).toBeNull();
    expect(viewerActionFor(key('f', { metaKey: true }))).toBeNull();
    expect(viewerActionFor(key('f', { altKey: true }))).toBeNull();
    for (const media of ['image', 'video', 'audio'] as const) expect(viewerShortcutsFor(media).some((row) => row.keys.includes('F'))).toBe(true);
  });
});

describe('AssetViewer full screen', () => {
  // The Fullscreen API is not in jsdom: a stub keeps the one full-screen element and tells the page when it changes.
  let fs: Element | null;
  let requestFullscreen: ReturnType<typeof vi.fn>;
  let exitFullscreen: ReturnType<typeof vi.fn>;
  let media: FakeMedia;

  beforeEach(() => {
    localStorage.clear();
    fs = null;
    Object.defineProperty(document, 'fullscreenElement', { configurable: true, get: () => fs });
    requestFullscreen = vi.fn(async () => { fs = document.documentElement; document.dispatchEvent(new Event('fullscreenchange')); });
    exitFullscreen = vi.fn(async () => { fs = null; document.dispatchEvent(new Event('fullscreenchange')); });
    Object.defineProperty(document.documentElement, 'requestFullscreen', { configurable: true, value: requestFullscreen });
    Object.defineProperty(document, 'exitFullscreen', { configurable: true, value: exitFullscreen });
    Object.assign(touch, { coarse: false, compact: false, short: false });
    media = installFakeMedia();
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    browse.browseInfo.mockReset().mockResolvedValue({ fps: 24, frames: 144, start: 0 });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.assign(touch, { coarse: false, compact: false, short: false });
    Reflect.deleteProperty(document, 'fullscreenElement');
    Reflect.deleteProperty(document.documentElement, 'requestFullscreen');
    Reflect.deleteProperty(document, 'exitFullscreen');
    document.documentElement.removeAttribute('data-input');
  });

  function mountViewer(props: Record<string, unknown> = {}): ReturnType<typeof mountComponent> {
    const assets = (props.assets as GalleryAsset[] | undefined) ?? [makeAsset(), assetB];
    return mountComponent(AssetViewer, { assets, currentId: assets[0].id, open: true, onclose: vi.fn(), onnavigate: vi.fn(), onreuse: vi.fn(), ...props });
  }

  function press(key: string, init: KeyboardEventInit = {}, on: EventTarget = document): KeyboardEvent {
    const event = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
    on.dispatchEvent(event);
    flushSync();
    return event;
  }

  const viewer = () => document.querySelector<HTMLElement>('[data-testid="asset-viewer"]')!;
  const details = () => document.querySelector('#asset-viewer-details');
  const arrows = () => document.querySelectorAll('.viewer-nav');
  const bar = () => document.querySelector<HTMLElement>('.viewer-bar')!;

  // T-2
  it('hides the bar, arrows and details on F, and brings them back on F again, leaving the saved details alone', () => {
    localStorage.setItem('ziv-viewer-details-v1', 'true');
    mountViewer();
    expect(details()).not.toBeNull();
    expect(arrows()).toHaveLength(2);

    expect(press('f').defaultPrevented).toBe(true);

    expect(requestFullscreen).toHaveBeenCalledTimes(1);
    expect(viewer().dataset.full).toBe('true');
    expect(viewer().dataset.chrome).toBe('hidden');
    expect(arrows()).toHaveLength(0);
    expect(details()).toBeNull();
    expect(bar().inert).toBe(true);
    expect(localStorage.getItem('ziv-viewer-details-v1')).toBe('true');

    press('f');

    expect(exitFullscreen).toHaveBeenCalledTimes(1);
    expect(viewer().dataset.full).toBe('false');
    expect(viewer().dataset.chrome).toBe('shown');
    expect(details()).not.toBeNull();
    expect(arrows()).toHaveLength(2);
    expect(bar().inert).toBe(false);
    expect(localStorage.getItem('ziv-viewer-details-v1')).toBe('true');
  });

  // T-3
  it('ends the mode when the browser leaves full screen on its own', () => {
    mountViewer();
    press('f');
    expect(viewer().dataset.full).toBe('true');

    fs = null;
    document.dispatchEvent(new Event('fullscreenchange'));
    flushSync();

    expect(viewer().dataset.full).toBe('false');
    expect(viewer().dataset.chrome).toBe('shown');
  });

  // T-4
  it('leaves the mode on the first Escape and closes the viewer on the second', () => {
    const onclose = vi.fn();
    mountViewer({ onclose });
    press('f');

    press('Escape');

    expect(exitFullscreen).toHaveBeenCalledTimes(1);
    expect(viewer().dataset.full).toBe('false');
    expect(onclose).not.toHaveBeenCalled();

    press('Escape');

    expect(onclose).toHaveBeenCalledTimes(1);
  });

  // T-4b
  it('closes the shortcut list first, then leaves full screen, and closes the viewer on the third Escape', () => {
    const onclose = vi.fn();
    mountViewer({ onclose });
    press('f');
    press('?', { shiftKey: true });
    expect(document.querySelector('#asset-viewer-shortcuts')).not.toBeNull();

    press('Escape');

    expect(document.querySelector('#asset-viewer-shortcuts')).toBeNull();
    expect(viewer().dataset.full).toBe('true');
    expect(exitFullscreen).not.toHaveBeenCalled();

    press('Escape');

    expect(viewer().dataset.full).toBe('false');
    expect(exitFullscreen).toHaveBeenCalledTimes(1);
    expect(onclose).not.toHaveBeenCalled();

    press('Escape');

    expect(onclose).toHaveBeenCalledTimes(1);
  });

  // T-5
  it('leaves full screen when the viewer closes', () => {
    const props = reactiveProps({ assets: [makeAsset(), assetB], currentId: 'out/asset-a.png', open: true, onclose: vi.fn(), onnavigate: vi.fn(), onreuse: (): void => { props.open = false; } });
    mountComponent(AssetViewer, props);
    press('f');
    expect(requestFullscreen).toHaveBeenCalledTimes(1);

    press('r');
    flushSync();

    expect(exitFullscreen).toHaveBeenCalled();
    expect(fs).toBeNull();
  });

  // T-6
  describe('is ignored', () => {
    it('on a focused text field', () => {
      mountViewer();
      const input = document.createElement('input');
      document.body.appendChild(input);
      input.focus();

      press('f', {}, input);

      expect(requestFullscreen).not.toHaveBeenCalled();
      expect(viewer().dataset.full).toBe('false');
      input.remove();
    });

    it('with the More menu open', async () => {
      mountViewer();
      document.querySelector('.viewer-stage')!.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: 300, clientY: 200 }));
      await settle();
      expect(document.querySelector('[role="menu"]')).not.toBeNull();

      press('f');

      expect(requestFullscreen).not.toHaveBeenCalled();
      expect(viewer().dataset.full).toBe('false');
    });

    it('as a key repeat, which is swallowed', () => {
      mountViewer();

      const event = press('f', { repeat: true });

      expect(event.defaultPrevented).toBe(true);
      expect(requestFullscreen).not.toHaveBeenCalled();
      expect(viewer().dataset.full).toBe('false');
    });
  });

  // T-7
  it('leaves the mode on I and shows the details, saved as open', () => {
    mountViewer();
    expect(details()).toBeNull();
    press('f');

    press('i');

    expect(exitFullscreen).toHaveBeenCalledTimes(1);
    expect(viewer().dataset.full).toBe('false');
    expect(details()).not.toBeNull();
    expect(localStorage.getItem('ziv-viewer-details-v1')).toBe('true');
  });

  // T-8
  describe('on a touch device', () => {
    it('hides and shows the controls on a tablet, without browser full screen, and Escape shows them without closing', () => {
      touch.coarse = true;
      const onclose = vi.fn();
      mountViewer({ onclose });

      press('f');

      expect(requestFullscreen).not.toHaveBeenCalled();
      expect(viewer().dataset.chrome).toBe('hidden');

      press('Escape');

      expect(viewer().dataset.chrome).toBe('shown');
      expect(onclose).not.toHaveBeenCalled();
    });

    it('does nothing on a phone, and leaves the key alone', () => {
      Object.assign(touch, { coarse: true, compact: true });
      mountViewer();

      const event = press('f');

      expect(event.defaultPrevented).toBe(false);
      expect(requestFullscreen).not.toHaveBeenCalled();
      expect(viewer().dataset.chrome).toBe('shown');
    });
  });

  // T-9
  it('brings the controls back on a tap on a tablet that hid them and then opened the details', async () => {
    touch.coarse = true;
    vi.useFakeTimers();
    mountViewer({ assets: [makeAsset()] });
    const stage = document.querySelector('.viewer-stage')!;
    const tap = async () => {
      finger(stage, 'touchstart', 100, 100);
      finger(stage, 'touchend', 100, 100);
      await vi.advanceTimersByTimeAsync(400);
      flushSync();
    };

    await tap();
    expect(viewer().dataset.chrome).toBe('hidden');

    press('i');
    expect(details()).not.toBeNull();

    await tap();
    expect(viewer().dataset.chrome).toBe('shown');
  });

  // T-10
  it('still plays a video on Space right after F, with the focus on the page', async () => {
    mountViewer({ assets: [clip] });
    await settle();
    const video = document.querySelector<HTMLVideoElement>('video')!;
    media.load(video, 6);
    flushSync();

    press('f');
    // The bar went inert and took the focus from Close with it; jsdom may keep it there.
    (document.activeElement as HTMLElement | null)?.blur();
    expect(document.activeElement).toBe(document.body);

    const event = press(' ', {}, document.body);

    expect(event.defaultPrevented).toBe(true);
    expect(media.played).toContain(video);
    expect(document.querySelector('[data-media-player]')!.contains(document.activeElement)).toBe(true);
  });

  // T-11
  it('leaves Space on the page to the player outside full view, and keeps the focus off the player', async () => {
    mountViewer({ assets: [clip] });
    await settle();
    const video = document.querySelector<HTMLVideoElement>('video')!;
    media.load(video, 6);
    flushSync();
    // Something in the player was used last, so its own window handler answers a Space on the page.
    document.querySelector('[data-media-player]')!.dispatchEvent(new Event('pointerdown', { bubbles: true }));
    (document.activeElement as HTMLElement | null)?.blur();
    expect(document.activeElement).toBe(document.body);
    expect(viewer().dataset.full).toBe('false');
    // Added after the viewer's own listener, so it sees what the viewer did with the key.
    let preventedByViewer: boolean | null = null;
    const spy = (e: KeyboardEvent): void => { preventedByViewer = e.defaultPrevented; };
    document.addEventListener('keydown', spy);

    press(' ', {}, document.body);
    document.removeEventListener('keydown', spy);

    expect(preventedByViewer).toBe(false);
    expect(media.played).toContain(video);
    expect(document.querySelector('[data-media-player]')!.contains(document.activeElement)).toBe(false);
    expect(document.activeElement).toBe(document.body);
  });

  // T-12
  describe('puts the focus back on Close when full screen ends with the focus on the page', () => {
    const closeBtn = () => document.querySelector<HTMLButtonElement>('.vb-close button')!;
    const dropFocus = () => {
      // The bar went inert and took the focus from Close with it; jsdom may keep it there.
      (document.activeElement as HTMLElement | null)?.blur();
      expect(document.activeElement).toBe(document.body);
    };

    it('on F then F', async () => {
      mountViewer();
      await settle();
      press('f');
      dropFocus();

      press('f');
      await settle();

      expect(viewer().dataset.full).toBe('false');
      expect(document.activeElement).toBe(closeBtn());
    });

    it('when the browser leaves full screen on its own', async () => {
      mountViewer();
      await settle();
      press('f');
      dropFocus();

      fs = null;
      document.dispatchEvent(new Event('fullscreenchange'));
      flushSync();
      await settle();

      expect(viewer().dataset.full).toBe('false');
      expect(document.activeElement).toBe(closeBtn());
    });

    it('leaves a focus that is elsewhere alone', async () => {
      mountViewer();
      await settle();
      press('f');
      const other = document.createElement('button');
      document.body.appendChild(other);
      other.focus();

      press('f');
      await settle();

      expect(document.activeElement).toBe(other);
      other.remove();
    });
  });
});
