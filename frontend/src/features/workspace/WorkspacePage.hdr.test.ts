// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import { draft } from '$lib/state/draft.svelte';
import { galleryStore } from '$lib/state/gallery.svelte';
import { toasts } from '$lib/state/toasts.svelte';
import { ApiError } from '$lib/api/client';
import type { GalleryAsset, JobContext } from '$lib/types';

import WorkspacePage from './WorkspacePage.svelte';
import { makeAsset, makeContext, makeGalleryPage } from '../../test-utils/workspace';
import { createHost, mountWorkspacePage, resetWorkspaceTest, settle } from '../../test-utils/workspaceHarness';
import { galleryApiMocks, layoutProbe, workspaceApiMocks } from '../../test-utils/workspaceMocks';

vi.mock('$lib/state/layoutMode.svelte', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/state/layoutMode.svelte')>();
  const { layoutProbe } = await import('../../test-utils/workspaceMocks');
  return {
    ...actual,
    layout: {
      get mode() { return layoutProbe.compact ? 'compact' : 'wide'; },
      get compact() { return layoutProbe.compact; },
      get coarse() { return layoutProbe.compact; },
    },
  };
});

vi.mock('$lib/api/config', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/config')>();
  const { configApiMocks } = await import('../../test-utils/workspaceMocks');
  return { ...actual, updateConfig: configApiMocks.updateConfig };
});

vi.mock('$lib/api/extend', async () => {
  const { extendApiMocks } = await import('../../test-utils/workspaceMocks');
  return { inspectExtendSource: extendApiMocks.inspectExtendSource };
});

vi.mock('$lib/api/memory', async () => {
  const { memoryApiMocks } = await import('../../test-utils/workspaceMocks');
  return { checkMemory: memoryApiMocks.checkMemory };
});

vi.mock('$lib/api/workspace', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/workspace')>();
  const { workspaceApiMocks: mocks } = await import('../../test-utils/workspaceMocks');
  return {
    ...actual,
    getWorkspaceContext: mocks.getWorkspaceContext,
    getWorkspaceCoreContext: mocks.getWorkspaceCoreContext,
    submitGenerate: mocks.submitGenerate,
    planGenerate: mocks.planGenerate,
    getJobSnapshot: mocks.getJobSnapshot,
    parseUrlPrefill: mocks.parseUrlPrefill,
    checkReferencePaths: mocks.checkReferencePaths,
    listJobs: mocks.listJobs,
    clearQueue: mocks.clearQueue,
    cancelJob: mocks.cancelJob,
    skipFirstRun: mocks.skipFirstRun,
  };
});

vi.mock('$lib/api/gallery', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/gallery')>();
  const { galleryApiMocks } = await import('../../test-utils/workspaceMocks');
  return { ...actual, getGallery: galleryApiMocks.getGallery, deleteAssets: galleryApiMocks.deleteAssets, submitHdr: galleryApiMocks.submitHdr };
});

vi.mock('$lib/api/promptEnhance', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/promptEnhance')>();
  const { enhanceApiMocks } = await import('../../test-utils/workspaceMocks');
  return { ...actual, enhancePrompt: enhanceApiMocks.enhancePrompt };
});

vi.mock('$lib/api/browse', async () => (await import('../../test-utils/workspaceMocks')).browseApiMocks);

vi.mock('$lib/api/presets', async () => (await import('../../test-utils/workspaceMocks')).presetApiMocks);

vi.mock('$lib/api/models', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/models')>();
  const { modelApiMocks } = await import('../../test-utils/workspaceMocks');
  return { ...actual, getDownloads: modelApiMocks.getDownloads };
});

vi.mock('$lib/api/promptFiles', async () => {
  const { promptFileApiMocks } = await import('../../test-utils/workspaceMocks');
  return {
    inspectPromptFile: promptFileApiMocks.inspectPromptFile,
    writePromptFile: promptFileApiMocks.writePromptFile,
    appendPromptEntry: promptFileApiMocks.appendPromptEntry,
    createPromptFile: promptFileApiMocks.createPromptFile,
  };
});

let target: HTMLDivElement;
let app: Record<string, unknown> | null = null;

beforeEach(() => {
  resetWorkspaceTest();
  target = createHost();
});

afterEach(async () => {
  if (app) { await unmount(app); app = null; }
  target.remove();
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

const video = makeAsset({ id: 'out/sea.mp4', filename: 'sea.mp4', url: '/media/out/sea.mp4', thumbnail_url: '/media/out/sea.png', media_type: 'video', workflow: 'txt2vid', file_path: '/outputs/sea.mp4' });
const copy = makeAsset({ ...video, id: 'out/sea_hdr.mp4', filename: 'sea_hdr.mp4', details: { generation: { hdr: { look: 'natural' } } } });

async function mountWithHistory(assets: GalleryAsset[]): Promise<void> {
  galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage(assets));
  app = await mountWorkspacePage(makeContext({ history_assets: assets }), target);
}

const tileMenu = (filename: string) => target.querySelector<HTMLButtonElement>(`#ws-history-shell button[aria-label="More actions for ${filename}"]`);
const hdrRows = () => Array.from(document.querySelectorAll('[role="menu"] [data-action^="hdr-"]')).map((row) => row.getAttribute('data-action'));
const pick = (action: string) => document.querySelector<HTMLElement>(`[role="menu"] [data-action="${action}"]`)!.click();
const toastTexts = () => toasts.map((toast) => toast.message);

describe('WorkspacePage HDR', () => {
  it('offers Natural and Vivid on a video tile, and none on an HDR copy', async () => {
    await mountWithHistory([copy, video]);

    tileMenu('sea_hdr.mp4')!.click();
    flushSync();
    expect(hdrRows()).toEqual([]);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    flushSync();

    tileMenu('sea.mp4')!.click();
    flushSync();
    expect(hdrRows()).toEqual(['hdr-natural', 'hdr-vivid']);
  });

  it('posts the look picked from a tile and stays in the Workspace with the job on the page', async () => {
    galleryApiMocks.submitHdr.mockResolvedValue({ job_id: 'j', queue_position: null } as JobContext);
    await mountWithHistory([video]);

    tileMenu('sea.mp4')!.click();
    flushSync();
    pick('hdr-vivid');
    await settle();

    expect(galleryApiMocks.submitHdr).toHaveBeenCalledExactlyOnceWith('out/sea.mp4', 'vivid');
    expect(toastTexts()).toContain('Making an HDR copy of sea.mp4 (Vivid)');
    expect(target.querySelector('#ws-history-shell')).not.toBeNull();
  });

  it('offers HDR in the viewer, runs the pick and closes the viewer once the job is accepted', async () => {
    galleryApiMocks.submitHdr.mockResolvedValue({ job_id: 'j', queue_position: null } as JobContext);
    await mountWithHistory([video]);

    target.querySelector<HTMLButtonElement>('#ws-history-shell button[aria-label="View sea.mp4"]')!.click();
    await settle();
    const viewer = document.querySelector('[data-testid="asset-viewer"]');
    expect(viewer).not.toBeNull();
    viewer!.querySelector<HTMLButtonElement>('.viewer-bar [data-action="hdr"]')!.click();
    flushSync();
    expect(hdrRows()).toEqual(['hdr-natural', 'hdr-vivid']);
    pick('hdr-natural');
    await settle();

    expect(galleryApiMocks.submitHdr).toHaveBeenCalledExactlyOnceWith('out/sea.mp4', 'natural');
    expect(document.querySelector('[data-testid="asset-viewer"]')).toBeNull();
  });

  it('shows the server\'s reason and keeps the viewer open when the file is refused', async () => {
    galleryApiMocks.submitHdr.mockRejectedValue(new ApiError('Unprocessable', 422, 'sea.mp4 can’t be made HDR: it has a variable frame rate.'));
    await mountWithHistory([video]);

    target.querySelector<HTMLButtonElement>('#ws-history-shell button[aria-label="View sea.mp4"]')!.click();
    await settle();
    document.querySelector<HTMLButtonElement>('[data-testid="asset-viewer"] .viewer-bar [data-action="hdr"]')!.click();
    flushSync();
    pick('hdr-natural');
    await settle();

    expect(toastTexts()).toContain('HDR copy failed: sea.mp4 can’t be made HDR: it has a variable frame rate.');
    expect(document.querySelector('[data-testid="asset-viewer"]')).not.toBeNull();
  });
});
