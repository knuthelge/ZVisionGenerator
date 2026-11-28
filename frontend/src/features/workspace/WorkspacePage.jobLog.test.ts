// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '$lib/api/client';
import { requestJobOutputs } from '$lib/state/pendingJobOutputs.svelte';
import { toasts } from '$lib/state/toasts.svelte';
import type { GalleryAsset } from '$lib/types';

import WorkspacePage from './WorkspacePage.svelte';
import { makeAsset, makeContext } from '../../test-utils/workspace';
import { answerConfirm, createHost, mountWorkspacePage, resetWorkspaceTest, settle } from '../../test-utils/workspaceHarness';
import { galleryApiMocks, layoutProbe } from '../../test-utils/workspaceMocks';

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
  return { ...actual, getGallery: galleryApiMocks.getGallery, getGalleryAssets: galleryApiMocks.getGalleryAssets, deleteAssets: galleryApiMocks.deleteAssets, setStarred: galleryApiMocks.setStarred };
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
  galleryApiMocks.setStarred.mockImplementation(async (id, starred) => ({ id, starred }));
});

afterEach(async () => {
  if (app) { await unmount(app); app = null; }
  target.remove();
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

const asset = (name: string, overrides: Partial<GalleryAsset> = {}) =>
  makeAsset({ id: `out/${name}`, filename: name, url: `/media/out/${name}`, thumbnail_url: `/media/out/${name}`, ...overrides });

const shown = (): string | null | undefined => document.querySelector('#asset-viewer-title .file-name')?.getAttribute('title');
const viewer = (): HTMLElement | null => document.querySelector('[data-testid="asset-viewer"]');
const viewerButton = (action: string): HTMLButtonElement => document.querySelector<HTMLButtonElement>(`[data-testid="asset-viewer"] button[data-action="${action}"]`)!;

/** Mount the Workspace and ask for a Job log entry's files, as the Job log's file tile does. */
async function openJobFiles(files: GalleryAsset[], startId: string): Promise<void> {
  galleryApiMocks.getGalleryAssets.mockResolvedValue(files);
  app = await mountWorkspacePage(makeContext(), target);
  requestJobOutputs(files.map((file) => file.id), startId);
  await settle();
}

describe('WorkspacePage Job log files', () => {
  it('opens the viewer on the clicked file of the job, labelled This run', async () => {
    const [a, b] = [asset('a.png'), asset('b.png')];

    await openJobFiles([a, b], b.id);

    expect(galleryApiMocks.getGalleryAssets).toHaveBeenCalledWith([a.id, b.id]);
    expect(shown()).toBe('b.png');
    expect(document.querySelector('.vb-name small')?.textContent).toContain('This run');
    expect(document.querySelector('.vb-name small')?.textContent).toContain('2 of 2');
  });

  it('shows a toast and opens nothing when the files cannot be read', async () => {
    galleryApiMocks.getGalleryAssets.mockRejectedValue(new ApiError('Server error', 500, 'The files could not be read.'));
    app = await mountWorkspacePage(makeContext(), target);

    requestJobOutputs(['out/a.png'], 'out/a.png');
    await settle();

    expect(viewer()).toBeNull();
    expect(toasts.map((toast) => toast.message)).toContain('The files could not be read.');
  });

  it('drops a deleted file from the list, and closes the viewer when the last one goes', async () => {
    const [a, b] = [asset('a.png'), asset('b.png')];
    galleryApiMocks.deleteAssets.mockResolvedValue({ deleted: [], failed: [] });
    await openJobFiles([a, b], a.id);

    viewerButton('delete').click();
    await settle();
    await answerConfirm(true);

    expect(galleryApiMocks.deleteAssets).toHaveBeenCalledWith([a.id]);
    expect(shown()).toBe('b.png');
    expect(document.querySelector('.vb-name small')?.textContent).toContain('1 of 1');

    viewerButton('delete').click();
    await settle();
    await answerConfirm(true);

    expect(viewer()).toBeNull();
  });

  it('shows a file as starred once the star is saved', async () => {
    await openJobFiles([asset('a.png'), asset('b.png')], 'out/a.png');
    expect(viewerButton('star').getAttribute('aria-pressed')).toBe('false');

    viewerButton('star').click();
    await settle();

    expect(galleryApiMocks.setStarred).toHaveBeenCalledWith('out/a.png', true);
    expect(viewerButton('star').getAttribute('aria-pressed')).toBe('true');
  });
});
