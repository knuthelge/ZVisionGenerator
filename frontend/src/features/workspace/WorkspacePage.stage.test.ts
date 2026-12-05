// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '$lib/api/client';
import { reactiveProps } from '../../test-utils/reactiveProps.svelte';
import { draft } from '$lib/state/draft.svelte';
import { legacySource, sceneSource, sourceInfo } from '$lib/state/extend.fixtures';
import { galleryStore } from '$lib/state/gallery.svelte';
import { heldUploads } from '$lib/state/heldUploads.svelte';
import { jobStore } from '$lib/state/job.svelte';
import { hasPendingReference, requestReference } from '$lib/state/pendingReference.svelte';
import { requestJobSettings } from '$lib/state/pendingJobSettings.svelte';
import { requestPromptRun } from '$lib/state/pendingPromptRun';
import { toasts } from '$lib/state/toasts.svelte';
import { memoryUploadStore } from '$lib/state/uploadStore';
import type { EnhanceFrame, SettingsPreset, JobContext, PromptEnhancerContract, WorkspaceContext, GalleryAsset } from '$lib/types';

import WorkspacePage from './WorkspacePage.svelte';
import { chooseInBrowser, listingWith, placesFor } from '../../test-utils/pathBrowser';
import { lastEventSource } from '../../test-utils/eventSource';
import { makeAudioAsset, makeSpeechAsset } from '../../test-utils/audio';
import { EMPTY_AUDIO_MATRIX, makeAsset, makeContext, makeGalleryPage, makeImageDefaults, makeVideoDefaults } from '../../test-utils/workspace';
import { addFiles, answerConfirm, createHost, fakeDebounceTimers, field, holdInspection, mockClipboard, mountWorkspacePage, openEnhanceRun, resetWorkspaceTest, runEnhance, settle, type, waitDebounce } from '../../test-utils/workspaceHarness';
import { singleMemory } from '../../test-utils/memory';
import { browseApiMocks, enhanceApiMocks, extendApiMocks, galleryApiMocks, layoutProbe, memoryApiMocks, presetApiMocks, workspaceApiMocks } from '../../test-utils/workspaceMocks';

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
  return { ...actual, getGallery: galleryApiMocks.getGallery, deleteAssets: galleryApiMocks.deleteAssets };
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

// Every test starts from empty stores, reset API mocks, an empty server-side queue and a fresh host element.
beforeEach(() => {
  resetWorkspaceTest();
  target = createHost();
});

afterEach(async () => {
  vi.useRealTimers();
  if (app) { await unmount(app); app = null; }
  target.remove();
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

/** Mount the Workspace page on the host element and let it settle. */
async function mountWorkspace(context: WorkspaceContext): Promise<void> {
  app = await mountWorkspacePage(context, target);
}

describe('WorkspacePage center pane promotion (REC-UX-001)', () => {
  beforeEach(() => {
    workspaceApiMocks.submitGenerate.mockResolvedValue({
      job_id: 'job-promo',
      workflow: 'txt2img',
      prompt: 'Test prompt',
      model: 'zit',
      runs: 1,
      created_at: '2026-04-30T10:00:00Z',
    });
  });

  it('renders the full authoritative completed output grid and hides the JobCard', async () => {
    const context = makeContext();
    await mountWorkspace(context);

    const form = target.querySelector('form');
    form!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle();

    const submitButton = target.querySelector('#ws-submit') as HTMLButtonElement | null;
    // A running job no longer blocks Generate; it adds to the queue.
    expect(submitButton?.disabled).toBe(false);
    expect(submitButton?.textContent).toContain('Add to queue');

    const completedAsset = makeAsset({ id: 'out/first.png', filename: 'first.png' });
    const secondAsset = makeAsset({ id: 'out/second.png', url: '/media/out/second.png', filename: 'second.png' });
    const mockEventSource = lastEventSource();
    mockEventSource.emit('job_completed', { type: 'job_completed', job_id: 'job-promo', total_runs: 2, outputs: [completedAsset, secondAsset] });
    await settle();

    expect(target.textContent).toContain('Completed outputs');
    expect(target.querySelectorAll('.completed-output-grid .asset-tile')).toHaveLength(2);
    expect(target.querySelector(`.completed-output-grid img[src="${completedAsset.url}"]`)).not.toBeNull();
    expect(target.querySelector(`.completed-output-grid img[src="${secondAsset.url}"]`)).not.toBeNull();
    expect(target.textContent).not.toContain('Waiting for worker allocation...');
  });

  it('opens indexed completed outputs in the workspace lightbox and navigates the full list', async () => {
    const context = makeContext();
    await mountWorkspace(context);

    const staleHistoryAsset = makeAsset({
      id: 'out/stale.png',
      url: '/media/out/stale.png',
      thumbnail_url: '/media/out/stale-thumb.png',
      filename: 'stale.png',
      prompt: 'Stale history asset',
    });
    const completedAsset = makeAsset({
      id: 'out/completed.png',
      url: '/media/out/completed.png',
      thumbnail_url: '/media/out/completed-thumb.png',
      filename: 'completed.png',
      prompt: 'Fresh completed asset',
    });
    const secondAsset = makeAsset({
      id: 'out/completed-second.png',
      url: '/media/out/completed-second.png',
      thumbnail_url: '/media/out/completed-second-thumb.png',
      filename: 'completed-second.png',
      prompt: 'Second completed asset',
    });
    galleryStore.seed([staleHistoryAsset]);

    const form = target.querySelector('form');
    form!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle();

    const mockEventSource = lastEventSource();
    mockEventSource.emit('job_completed', { type: 'job_completed', job_id: 'job-promo', total_runs: 2, outputs: [completedAsset, secondAsset] });
    await settle();

    const secondButton = target.querySelector(`button[aria-label="View ${secondAsset.filename} fullscreen"]`);
    expect(secondButton).not.toBeNull();
    secondButton!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle();

    expect(target.querySelector('[data-testid="asset-viewer"]')).not.toBeNull();
    const lightboxImage = target.querySelector('[data-testid="viewer-image"]') as HTMLImageElement | null;
    expect(lightboxImage?.getAttribute('src')).toBe(secondAsset.url);
    expect(document.activeElement?.getAttribute('aria-label')).toBe('Close viewer');

    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
    await settle();
    expect((target.querySelector('[data-testid="viewer-image"]') as HTMLImageElement | null)?.getAttribute('src')).toBe(completedAsset.url);

    const closeButton = target.querySelector('[data-testid="asset-viewer"] button[aria-label="Close viewer"]');
    closeButton!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle();
    expect(document.activeElement).toBe(secondButton);
  });
});

describe('WorkspacePage viewers follow their asset by id', () => {
  const asset = (name: string) => makeAsset({ id: `out/${name}.png`, url: `/media/out/${name}.png`, thumbnail_url: `/media/out/${name}-thumb.png`, filename: `${name}.png` });
  const shown = () => (target.querySelector('[data-testid="viewer-image"]') as HTMLImageElement | null)?.getAttribute('src');

  it('keeps a completed output in view when an earlier output of the run is deleted', async () => {
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-ids', workflow: 'txt2img', prompt: 'p', model: 'zit', runs: 3, created_at: '2026-04-30T10:00:00Z' });
    await mountWorkspace(makeContext());
    target.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle();
    const [a, b, c] = [asset('a'), asset('b'), asset('c')];
    lastEventSource().emit('job_completed', { type: 'job_completed', job_id: 'job-ids', total_runs: 3, outputs: [a, b, c] });
    await settle();

    target.querySelector(`button[aria-label="View ${c.filename} fullscreen"]`)!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle();
    expect(shown()).toBe(c.url);

    jobStore.removeOutputs([a.id]);
    await settle();

    expect(shown()).toBe(c.url);
    expect(document.querySelector('.vb-name small')?.textContent).toContain('2 of 2');
  });

  it('keeps the History viewer on its asset when an earlier asset is deleted and older ones load', async () => {
    const [a, b, c] = [asset('a'), asset('b'), asset('c')];
    galleryApiMocks.getGallery
      .mockResolvedValueOnce({ ...makeGalleryPage([a, b, c]), total_pages: 2, total_count: 5 })
      .mockResolvedValue({ ...makeGalleryPage([asset('d'), asset('e')]), page: 2, total_pages: 2, total_count: 5 });
    await mountWorkspace(makeContext({ history_assets: [] }));
    (target.querySelector(`button[aria-label="View ${b.filename}"]`) as HTMLButtonElement).click();
    await settle();
    // Opening near the end of History loads the older page behind the viewer.
    expect(galleryStore.assets).toHaveLength(5);
    expect(shown()).toBe(b.url);

    galleryStore.removeAssets([a]);
    await settle();
    expect(galleryStore.assets).toHaveLength(4);
    expect(shown()).toBe(b.url);
  });

  it('keeps the phone viewer on its asset when a new one lands at the front of History', async () => {
    layoutProbe.compact = true;
    const [a, b] = [asset('a'), asset('b')];
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([a, b]));
    await mountWorkspace(makeContext({ history_assets: [] }));
    (target.querySelector('button[aria-label="Older output"]') as HTMLButtonElement).click();
    await settle();
    (target.querySelector(`.latest-region button[aria-label="View ${b.filename}"]`) as HTMLButtonElement).click();
    await settle();
    expect(document.querySelector('[data-testid="asset-viewer"]')?.getAttribute('data-compact')).toBe('true');
    expect(shown()).toBe(b.url);

    galleryStore.mergeOutputs([asset('new')]);
    await settle();

    expect(shown()).toBe(b.url);
    expect(document.querySelector('.vb-name small')?.textContent).toContain('3 of 3');
    expect(document.querySelector('.viewer-pane-prev img')?.getAttribute('src')).toBe(a.url);
  });
});

describe('WorkspacePage history viewer (REC-UX-002)', () => {

  it('clicking a history row opens the workspace viewer lightbox', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png' });
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([asset]));
    const context = makeContext({ history_assets: [] });
    await mountWorkspace(context);

    const historyRow = target.querySelector(`button[aria-label="View ${asset.filename}"]`) as HTMLButtonElement | null;
    expect(historyRow).not.toBeNull();

    historyRow!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    await settle();

    expect(target.querySelector('[data-testid="asset-viewer"]')).not.toBeNull();
  });

  it('stays on the open asset when a new one lands at the front of History', async () => {
    const first = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png' });
    const second = makeAsset({ id: 'out/second.png', url: '/media/out/second.png', filename: 'second.png' });
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([first, second]));
    await mountWorkspace(makeContext({ history_assets: [] }));

    (target.querySelector(`button[aria-label="View ${second.filename}"]`) as HTMLButtonElement).click();
    await settle();
    const shown = () => (target.querySelector('[data-testid="viewer-image"]') as HTMLImageElement | null)?.getAttribute('src');
    expect(shown()).toBe(second.url);

    const landed = makeAsset({ id: 'out/new.png', url: '/media/out/new.png', filename: 'new.png' });
    galleryStore.mergeOutputs([landed]);
    await settle();

    expect(galleryStore.assets[0].id).toBe(landed.id);
    expect(shown()).toBe(second.url);
  });

  it('keeps a take playing in the viewer when a new one lands at the front of History', async () => {
    const song = makeAudioAsset();
    const talk = makeSpeechAsset();
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([song, talk]));
    await mountWorkspace(makeContext({ history_assets: [] }));

    (target.querySelector(`button[aria-label="View ${talk.filename}"]`) as HTMLButtonElement).click();
    await settle();
    const player = () => document.querySelector('[data-testid="asset-viewer"] [data-media-player] audio') as HTMLAudioElement | null;
    const opened = player();
    expect(opened?.getAttribute('src')).toBe(talk.url);
    const paused: (HTMLMediaElement | null)[] = [];
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(function (this: HTMLMediaElement) { paused.push(this); });

    const landed = makeAudioAsset({ id: 'out/new.flac', url: '/media/out/new.flac', thumbnail_url: '/media/out/new.flac', filename: 'new.flac' });
    galleryStore.mergeOutputs([landed]);
    await settle();

    expect(galleryStore.assets.map((item) => item.id)).toEqual([landed.id, song.id, talk.id]);
    expect(player()).toBe(opened);
    expect(player()?.getAttribute('src')).toBe(talk.url);
    expect(paused).not.toContain(opened);
  });
});

describe('WorkspacePage asset actions and settings', () => {

  async function mountWithHistory(assets: GalleryAsset[]): Promise<void> {
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage(assets));
    workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(makeContext({ history_assets: assets }));
    app = flushSync(() => mount(WorkspacePage, { target }));
    await settle();
  }

  function historyTile(asset: GalleryAsset): HTMLElement {
    return target.querySelector(`#ws-history-shell article[aria-label="${asset.filename}"]`) as HTMLElement;
  }

  function openTileMenu(asset: GalleryAsset): void {
    (historyTile(asset).querySelector(`button[aria-label="More actions for ${asset.filename}"]`) as HTMLButtonElement).click();
    flushSync();
  }

  it('shows history as a filmstrip under the preview that collapses and remembers it', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png' });
    await mountWithHistory([asset]);

    expect(target.querySelector('.workspace-preview #ws-history-shell')).not.toBeNull();
    expect(historyTile(asset)).not.toBeNull();

    (target.querySelector('#ws-history-toggle') as HTMLButtonElement).click();
    await settle();
    expect(historyTile(asset)).toBeNull();
    expect(draft.state.historyCollapsed).toBe(true);
  });

  it('focuses the newest history tile with Alt+3, expanding a collapsed strip', async () => {
    const newest = makeAsset({ id: 'out/newest.png', url: '/media/out/newest.png', filename: 'newest.png' });
    const older = makeAsset({ id: 'out/older.png', url: '/media/out/older.png', filename: 'older.png' });
    draft.update('historyCollapsed', true);
    await mountWithHistory([newest, older]);

    const event = new KeyboardEvent('keydown', { key: '3', code: 'Digit3', altKey: true, bubbles: true, cancelable: true });
    document.dispatchEvent(event);
    await settle();

    expect(event.defaultPrevented).toBe(true);
    expect(draft.state.historyCollapsed).toBe(false);
    expect(document.activeElement?.getAttribute('aria-label')).toBe(`View ${newest.filename}`);
  });

  it('toggles the history strip with Alt+Shift+3, focusing the newest tile when it opens', async () => {
    const newest = makeAsset({ id: 'out/newest.png', url: '/media/out/newest.png', filename: 'newest.png' });
    await mountWithHistory([newest]);
    const press = (): void => { document.dispatchEvent(new KeyboardEvent('keydown', { key: '#', code: 'Digit3', altKey: true, shiftKey: true, bubbles: true, cancelable: true })); };

    press();
    await settle();
    expect(draft.state.historyCollapsed).toBe(true);
    press();
    await settle();
    expect(draft.state.historyCollapsed).toBe(false);
    expect(document.activeElement?.getAttribute('aria-label')).toBe(`View ${newest.filename}`);
    expect(draft.state.sidebarCollapsed).toBe(false);
  });

  it('focuses the history toggle with Alt+3 when there is no history', async () => {
    await mountWithHistory([]);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: '3', code: 'Digit3', altKey: true, bubbles: true, cancelable: true }));
    await settle();
    expect(document.activeElement?.id).toBe('ws-history-toggle');
  });

  it('reuses the settings of an asset in place without leaving the workspace, and forgets the applied preset', async () => {
    draft.setAppliedPreset('look');
    const asset = makeAsset({
      id: 'out/first.png',
      filename: 'first.png',
      has_reusable_config: true,
      reuse_workspace_url: '#/workspace?workflow=txt2img&prompt=reused+prompt&steps=17&seed=99',
    });
    await mountWithHistory([asset]);

    (historyTile(asset).querySelector(`button[aria-label="Reuse settings from ${asset.filename}"]`) as HTMLButtonElement).click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'txt2img', prompt: 'reused prompt', steps: 17, seed: 99 });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('reused prompt');
    expect((target.querySelector('#ws-steps') as HTMLInputElement).value).toBe('17');
    expect(draft.state.appliedPreset).toBeNull();
  });

  it('makes an image the img2img reference and submits its host path', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    await mountWithHistory([asset]);

    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();

    expect(draft.state.workflow).toBe('img2img');
    expect(draft.state.referenceImagePath).toBe('/outputs/out/first.png');
    // The start image row previews the file through the server, like a file from any other folder.
    expect(target.querySelector('[data-section="images"] img[src="/preview/reference_image/outputs/out/first.png"]')).not.toBeNull();
  });

  it('deletes an asset from history after confirmation', async () => {
    const first = makeAsset({ id: 'out/first.png', filename: 'first.png' });
    const second = makeAsset({ id: 'out/second.png', filename: 'second.png' });
    await mountWithHistory([first, second]);
    galleryApiMocks.deleteAssets.mockResolvedValue({ deleted: [], failed: [] });

    openTileMenu(second);
    (document.querySelector('[role="menu"] [data-action="delete"]') as HTMLButtonElement).click();
    await settle();
    expect(document.querySelector('[role="alertdialog"]')?.textContent).toContain('Delete "second.png"?');
    await answerConfirm(false);
    expect(galleryApiMocks.deleteAssets).not.toHaveBeenCalled();

    openTileMenu(second);
    (document.querySelector('[role="menu"] [data-action="delete"]') as HTMLButtonElement).click();
    await settle();
    await answerConfirm(true);

    expect(galleryApiMocks.deleteAssets).toHaveBeenCalledWith([second.id]);
    expect(galleryStore.assets.map((asset) => asset.id)).toEqual([first.id]);
    expect(historyTile(second)).toBeNull();
  });

  it('keeps an asset in history and reports an error when the server lists it as failed', async () => {
    const first = makeAsset({ id: 'out/first.png', filename: 'first.png' });
    await mountWithHistory([first]);
    galleryApiMocks.deleteAssets.mockResolvedValue({ deleted: [], failed: [{ id: first.id, detail: 'Could not delete the file: Permission denied' }] });

    openTileMenu(first);
    (document.querySelector('[role="menu"] [data-action="delete"]') as HTMLButtonElement).click();
    await settle();
    await answerConfirm(true);

    expect(galleryApiMocks.deleteAssets).toHaveBeenCalledWith([first.id]);
    expect(toasts.at(-1)).toMatchObject({ type: 'error', message: expect.stringContaining('Permission denied') });
    expect(galleryStore.assets.map((asset) => asset.id)).toEqual([first.id]);
  });

  it('marks settings that differ from the model default and resets one row at a time', async () => {
    await mountWithHistory([]);
    const stepsRow = () => (target.querySelector('#ws-steps') as HTMLInputElement).closest('.inspector-row') as HTMLElement;
    const changedCount = () => target.querySelector('[data-testid="changed-count"]')?.textContent ?? '0';

    expect(stepsRow().dataset.changed).toBe('false');
    expect(changedCount()).toBe('0');

    const steps = target.querySelector('#ws-steps') as HTMLInputElement;
    steps.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', shiftKey: true, bubbles: true }));
    await settle();

    expect(draft.state.steps).toBe(38);
    expect(stepsRow().dataset.changed).toBe('true');
    expect(changedCount()).toBe('1');

    (stepsRow().querySelector('button[aria-label="Reset Steps to default"]') as HTMLButtonElement).click();
    await settle();
    expect(draft.state.steps).toBe(28);
    expect(stepsRow().dataset.changed).toBe('false');
  });

  it('changes a number by dragging its label', async () => {
    await mountWithHistory([]);
    const label = target.querySelector('label[for="ws-steps"]') as HTMLElement;

    label.dispatchEvent(new MouseEvent('pointerdown', { clientX: 100, button: 0, bubbles: true }));
    label.dispatchEvent(new MouseEvent('pointermove', { clientX: 120, bubbles: true }));
    label.dispatchEvent(new MouseEvent('pointerup', { clientX: 120, bubbles: true }));
    await settle();

    expect(draft.state.steps).toBe(33);
    expect((target.querySelector('#ws-steps') as HTMLInputElement).value).toBe('33');
  });

  it('settles a typed width on a valid step when the field is committed', async () => {
    await mountWithHistory([]);
    const width = target.querySelector('#ws-width') as HTMLInputElement;
    width.value = '1000';
    width.dispatchEvent(new Event('input', { bubbles: true }));
    width.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();

    expect(width.value).toBe('1008');
    expect(draft.state).toMatchObject({ width: 1008, dimensionMode: 'custom' });
    expect(new FormData(target.querySelector('form')!).get('width')).toBe('1008');
  });

  it('places Use as images by tab, each in its own slot and without a toast', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    const held = new File(['img'], 'held.png', { type: 'image/png' });
    await mountWithHistory([asset]);
    heldUploads.setStart('video', held);

    // Within the Image tab the start image goes in place.
    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'img2img', referenceImagePath: '/outputs/out/first.png' });

    // The first frame opens the Video tab; the Image tab keeps its start image.
    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-video"]') as HTMLButtonElement).click();
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'img2vid', firstFramePath: '/outputs/out/first.png', referenceImagePath: '/outputs/out/first.png' });
    // The frame it replaced was an upload; the slot now holds the path alone.
    expect(heldUploads.start('video')).toBeNull();

    // The last frame stays on the Video tab.
    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-last-frame"]') as HTMLButtonElement).click();
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'img2vid', endImagePath: '/outputs/out/first.png' });

    expect(toasts).toEqual([]);
  });

  it('keeps the preset and settings of the tab a Use as opens', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    draft.update('workflow', 'txt2vid');
    await mountWithHistory([asset]);
    draft.patch({ steps: 7 });
    draft.setAppliedPreset('clip');
    draft.setTab('image');
    await settle();
    expect(draft.state.appliedPreset).toBeNull();

    // A Use as brings an image and no settings: the Video tab stays as it was left, preset included.
    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-video"]') as HTMLButtonElement).click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'img2vid', firstFramePath: '/outputs/out/first.png', steps: 7, appliedPreset: 'clip' });
  });

  it('Use as forgets the upload it replaces in the store, so it does not come back after a reload', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    const store = memoryUploadStore();
    heldUploads.useStore(store);
    await heldUploads.restore();
    await mountWithHistory([asset]);
    heldUploads.setStart('image', new File(['img'], 'held-start.png', { type: 'image/png' }));
    heldUploads.setStart('video', new File(['img'], 'held-first.png', { type: 'image/png' }));
    heldUploads.setLastFrame(new File(['img'], 'held-last.png', { type: 'image/png' }));
    await heldUploads.persisted();

    for (const action of ['reference-image', 'reference-video', 'reference-last-frame']) {
      openTileMenu(asset);
      (document.querySelector(`[role="menu"] [data-action="${action}"]`) as HTMLButtonElement).click();
      await settle();
    }
    await heldUploads.persisted();

    expect(await store.get('image')).toBeNull();
    expect(await store.get('video')).toBeNull();
  });

  it('Use as start image from Video keeps the scene and action of Video', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png', prompt: 'a red fox' });
    draft.update('workflow', 'txt2vid');
    await mountWithHistory([asset]);
    draft.patch({ scene: 'a castle', prompt: 'a knight rides in' });
    await settle();

    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'img2img', prompt: 'a red fox', referenceImagePath: '/outputs/out/first.png' });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('a red fox');

    draft.setTab('video');
    await settle();
    expect(draft.state).toMatchObject({ scene: 'a castle', prompt: 'a knight rides in' });
    expect((target.querySelector('#ws-scene') as HTMLTextAreaElement).value).toBe('a castle');
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('a knight rides in');
  });

  describe('Use as -> Reference', () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png', prompt: 'a red fox' });

    /** "zit" takes 3 references and "flux-lite" none; the Image tab lists the reference controls. */
    function referencesContext(): WorkspaceContext {
      const context = makeContext({
        history_assets: [asset],
        image_model_defaults: { zit: makeImageDefaults({ max_reference_images: 3 }), 'flux-lite': makeImageDefaults() },
      });
      for (const workflow of ['txt2img', 'img2img'] as const) context.workflow_contract.definitions[workflow].visible_controls.push('references', 'references_clear');
      return context;
    }

    async function mountReferences(context = referencesContext()): Promise<void> {
      galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([asset]));
      workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(context);
      app = flushSync(() => mount(WorkspacePage, { target }));
      await settle();
    }

    const toastMessages = (): string[] => toasts.map((toast) => toast.message);

    it('adds the next image, keeps the prompt and toasts Added as image 2', async () => {
      await mountReferences();
      draft.patch({ prompt: 'my prompt', referenceImagePaths: ['/in/a.png'] });
      await settle();

      openTileMenu(asset);
      const item = document.querySelector('[role="menu"] [data-action="reference-reference"]') as HTMLButtonElement;
      expect(item.hasAttribute('aria-disabled')).toBe(false);
      item.click();
      await settle();

      expect(draft.state).toMatchObject({ prompt: 'my prompt', referenceImagePaths: ['/in/a.png', '/outputs/out/first.png'] });
      expect(toasts).toMatchObject([{ message: 'Added as image 2', type: 'success' }]);
    });

    it('opens the Image tab from the Video tab and changes no text', async () => {
      draft.update('workflow', 'txt2vid');
      await mountReferences();
      draft.patch({ scene: 'my scene', prompt: 'my action' });
      await settle();

      openTileMenu(asset);
      (document.querySelector('[role="menu"] [data-action="reference-reference"]') as HTMLButtonElement).click();
      await settle();

      expect(draft.state).toMatchObject({ workflow: 'txt2img', model: 'zit', prompt: '', referenceImagePaths: ['/outputs/out/first.png'] });
      expect(toastMessages()).toEqual(['Added as image 1']);

      draft.setTab('video');
      await settle();
      expect(draft.state).toMatchObject({ scene: 'my scene', prompt: 'my action' });
    });

    it('shows why a full list takes no more and adds nothing', async () => {
      await mountReferences();
      draft.patch({ referenceImagePaths: ['/in/a.png', '/in/b.png', '/in/c.png'] });
      await settle();

      openTileMenu(asset);
      const full = document.querySelector('[role="menu"] [data-action="reference-reference"]') as HTMLButtonElement;
      expect(full.getAttribute('aria-disabled')).toBe('true');
      full.click();
      await settle();

      expect(draft.state.referenceImagePaths).toEqual(['/in/a.png', '/in/b.png', '/in/c.png']);
      // A tap on a greyed item says why, as a toast.
      expect(toastMessages()).toEqual(['all 3 in use']);
    });

    describe('on the Video tab with a model that takes references', () => {
      /** "h3" takes 2 references and lists the controls on every video workflow, Extend included. */
      function h3Context(): WorkspaceContext {
        const context = referencesContext();
        context.video_models = [{ id: 'h3', label: 'H3', type: 'video' }];
        context.video_model_defaults = { h3: makeVideoDefaults({ max_reference_images: 2 }) };
        context.current_video_model = 'h3';
        context.workflow_contract.values = [...context.workflow_contract.values, 'extend'];
        for (const workflow of ['txt2vid', 'img2vid', 'extend'] as const) context.workflow_contract.definitions[workflow].visible_controls.push('references', 'references_clear');
        return context;
      }

      const useAsReference = async (): Promise<HTMLButtonElement> => {
        openTileMenu(asset);
        return document.querySelector('[role="menu"] [data-action="reference-reference"]') as HTMLButtonElement;
      };

      it.each([['txt2vid', 'videoReferencePaths', 'extendReferencePaths'], ['extend', 'extendReferencePaths', 'videoReferencePaths']] as const)('adds to the list of %s only, stays on the tab and toasts the tag', async (workflow, own, other) => {
        draft.update('workflow', workflow);
        await mountReferences(h3Context());
        draft.patch({ scene: 'my scene', prompt: 'my action', referenceImagePaths: ['/in/image.png'] });
        await settle();

        const item = await useAsReference();
        expect(item.hasAttribute('aria-disabled')).toBe(false);
        item.click();
        await settle();

        expect(draft.state).toMatchObject({ workflow, model: 'h3', scene: 'my scene', prompt: 'my action', [own]: ['/outputs/out/first.png'], [other]: [], referenceImagePaths: ['/in/image.png'] });
        expect(toasts).toMatchObject([{ message: 'Added as <Picture 1>', type: 'success' }]);
      });

      it('numbers the next row from the Video list and shows it in the section', async () => {
        draft.update('workflow', 'txt2vid');
        await mountReferences(h3Context());
        draft.patch({ videoReferencePaths: ['/in/v1.png'] });
        await settle();

        (await useAsReference()).click();
        await settle();

        expect(draft.state.videoReferencePaths).toEqual(['/in/v1.png', '/outputs/out/first.png']);
        expect(toastMessages()).toEqual(['Added as <Picture 2>']);
        expect(target.querySelector('[data-section="images"]')?.textContent).toContain('<Picture 2>');
      });

      it('is disabled once the Video list holds the 2 the model takes, and says why', async () => {
        draft.update('workflow', 'txt2vid');
        await mountReferences(h3Context());
        draft.patch({ videoReferencePaths: ['/in/v1.png', '/in/v2.png'] });
        await settle();

        const full = await useAsReference();
        expect(full.getAttribute('aria-disabled')).toBe('true');
        full.click();
        await settle();

        expect(draft.state.videoReferencePaths).toEqual(['/in/v1.png', '/in/v2.png']);
        expect(toastMessages()).toEqual(['all 2 in use']);
      });

      it('leaves the Image tab as it is today, and counts its own list', async () => {
        await mountReferences(h3Context());
        draft.patch({ referenceImagePaths: ['/in/a.png'], videoReferencePaths: ['/in/v1.png', '/in/v2.png'] });
        await settle();

        (await useAsReference()).click();
        await settle();

        expect(draft.state).toMatchObject({ workflow: 'txt2img', referenceImagePaths: ['/in/a.png', '/outputs/out/first.png'], videoReferencePaths: ['/in/v1.png', '/in/v2.png'] });
        expect(toastMessages()).toEqual(['Added as image 2']);
      });

      it('adds a reference the Gallery asked for to the Video list once the draft is back', async () => {
        draft.update('workflow', 'txt2vid');
        requestReference('/outputs/out/first.png');

        await mountReferences(h3Context());

        expect(draft.state).toMatchObject({ workflow: 'txt2vid', videoReferencePaths: ['/outputs/out/first.png'], referenceImagePaths: [] });
        expect(toastMessages()).toEqual(['Added as <Picture 1>']);
      });
    });

    it('adds a reference the Gallery asked for once the restore has settled', async () => {
      let release: (value: null) => void = () => {};
      const gate = new Promise<null>((resolve) => { release = resolve; });
      const store = memoryUploadStore();
      heldUploads.useStore({ ...store, get: () => gate });
      requestReference('/outputs/out/first.png');

      await mountReferences();
      expect(draft.state.referenceImagePaths).toEqual([]);
      expect(hasPendingReference()).toBe(true);

      release(null);
      await settle();

      expect(draft.state.referenceImagePaths).toEqual(['/outputs/out/first.png']);
      expect(hasPendingReference()).toBe(false);
      expect(toastMessages()).toEqual(['Added as image 1']);
    });

    it('toasts the reason when the model cannot take a pending reference', async () => {
      draft.update('model', 'flux-lite');
      requestReference('/outputs/out/first.png');

      await mountReferences();

      expect(draft.state.referenceImagePaths).toEqual([]);
      expect(toasts).toMatchObject([{ message: 'flux-lite takes none', type: 'info' }]);
      expect(hasPendingReference()).toBe(false);
    });
  });

  it('shows video preset dimensions for the chosen ratio and size', async () => {
    workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(makeContext({
      video_ratios: ['16:9', '9:16'],
      video_size_options: { '16:9': ['m'], '9:16': ['m'] },
      video_size_dimensions: { '16:9': { m: [704, 448] }, '9:16': { m: [448, 704] } },
    }));
    draft.update('workflow', 'txt2vid');
    app = flushSync(() => mount(WorkspacePage, { target }));
    await settle();

    const ratio916 = Array.from(target.querySelectorAll<HTMLButtonElement>('[role="group"][aria-label="Aspect ratio"] button')).find((b) => b.textContent === '9:16')!;
    ratio916.click();
    await settle();

    expect((target.querySelector('#ws-width') as HTMLInputElement).value).toBe('448');
    expect((target.querySelector('#ws-height') as HTMLInputElement).value).toBe('704');
  });

  it('disables a reference target the current model cannot use', async () => {
    const asset = makeAsset({ id: 'out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    const context = makeContext({ history_assets: [asset] });
    context.image_model_defaults = { ...context.image_model_defaults, zit: { ...context.image_model_defaults!.zit, supports_img2img: false } };
    galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([asset]));
    workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(context);
    app = flushSync(() => mount(WorkspacePage, { target }));
    await settle();

    openTileMenu(asset);
    const forImage = document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement;
    expect(forImage.getAttribute('aria-disabled')).toBe('true');
    expect(forImage.title).not.toBe('');
    forImage.click();
    await settle();
    expect(draft.state.workflow).toBe('txt2img');
  });

  it('submits the chosen asset, not an earlier browsed file, after Use as reference', async () => {
    const asset = makeAsset({ id: 'out/first.png', url: '/media/out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    draft.update('workflow', 'img2img');
    await mountWithHistory([asset]);
    const submitSpy = workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-ref' } as JobContext);

    await addFiles(target, 'start', new File(['img'], 'browsed.png', { type: 'image/png' }));

    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();
    (target.querySelector('#ws-prompt') as HTMLTextAreaElement).value = 'a prompt';
    (target.querySelector('#ws-prompt') as HTMLTextAreaElement).dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    target.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle();

    const submitted = submitSpy.mock.calls.at(-1)![0];
    expect(submitted.has('image_file')).toBe(false);
    expect(submitted.get('image_path')).toBe('/outputs/out/first.png');
  });

  it('carries the asset prompt and keeps the settings when Use as reference switches the workflow', async () => {
    const asset = makeAsset({ id: 'out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png', prompt: 'a red fox' });
    await mountWithHistory([asset]);
    draft.patch({ prompt: 'old prompt', enhancedPrompt: 'old enhanced', steps: 9, runs: 40 });
    await settle();

    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'img2img', prompt: 'a red fox', enhancedPrompt: '', steps: 9, runs: 40, referenceImagePath: '/outputs/out/first.png' });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('a red fox');
  });

  it('resets W × H after a reused custom size back to a submittable preset', async () => {
    await mountWithHistory([]);
    draft.loadFromUrl({ ratio: '2:3', size: 'custom', width: '640', height: '480' }, makeContext());
    await settle();

    const row = (target.querySelector('#ws-width') as HTMLInputElement).closest('.inspector-row') as HTMLElement;
    (row.querySelector('button[aria-label="Reset W × H to default"]') as HTMLButtonElement).click();
    await settle();

    const submitted = new FormData(target.querySelector('form')!);
    expect(submitted.get('size')).toBe('m');
    expect(submitted.has('width')).toBe(false);
  });

  it('clears the reference when its asset is deleted', async () => {
    const asset = makeAsset({ id: 'out/first.png', filename: 'first.png', file_path: '/outputs/out/first.png' });
    await mountWithHistory([asset]);
    galleryApiMocks.deleteAssets.mockResolvedValue({ deleted: [], failed: [] });
    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="reference-image"]') as HTMLButtonElement).click();
    await settle();
    expect(draft.state.referenceImagePath).toBe('/outputs/out/first.png');

    openTileMenu(asset);
    (document.querySelector('[role="menu"] [data-action="delete"]') as HTMLButtonElement).click();
    await settle();
    await answerConfirm(true);

    expect(draft.state.referenceImagePath).toBeNull();
  });

  it('locks the seed to the latest output and unlocks it back to random', async () => {
    const asset = makeAsset({ id: 'out/first.png', filename: 'first.png', seed: 4242 });
    await mountWithHistory([asset]);
    const lock = () => target.querySelector('#ws-seed')!.closest('.inspector-value')!.querySelector('button[aria-pressed]') as HTMLButtonElement;

    lock().click();
    await settle();
    expect(draft.state.seed).toBe(4242);
    expect(lock().getAttribute('aria-pressed')).toBe('true');

    lock().click();
    await settle();
    expect(draft.state.seed).toBeNull();
  });

  describe('stepping through history on the stage', () => {
    const first = () => makeAsset({ id: 'out/first.png', filename: 'first.png' });
    const second = () => makeAsset({ id: 'out/second.png', filename: 'second.png' });
    const third = () => makeAsset({ id: 'out/third.png', filename: 'third.png' });
    const stageTile = () => target.querySelector('.latest-region article') as HTMLElement;
    const position = () => target.querySelector('[data-testid="stage-position"]');
    const arrow = (key: 'ArrowLeft' | 'ArrowRight') => {
      document.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
    };

    it('steps older with → and newer with ←, shows the position, and Latest returns', async () => {
      await mountWithHistory([first(), second(), third()]);
      expect(stageTile().getAttribute('aria-label')).toBe('first.png');
      expect(position()).toBeNull();

      arrow('ArrowRight');
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');
      expect(position()?.textContent).toContain('2');

      arrow('ArrowRight');
      arrow('ArrowRight');
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('third.png');

      arrow('ArrowLeft');
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');

      (position()!.querySelector('button') as HTMLButtonElement).click();
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('first.png');
      expect(position()).toBeNull();
    });

    it('stays on the viewed older output when a new one lands, and when an output newer than it is deleted', async () => {
      await mountWithHistory([first(), second(), third()]);
      arrow('ArrowRight');
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');

      galleryStore.mergeOutputs([makeAsset({ id: 'out/new.png', filename: 'new.png' })]);
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');
      expect(position()?.textContent).toContain('3');

      galleryStore.removeAssets([first()]);
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');
    });

    it('has Newer and Older buttons that disable at the ends', async () => {
      await mountWithHistory([first(), second()]);
      const newer = () => target.querySelector('button[aria-label="Newer output"]') as HTMLButtonElement;
      const older = () => target.querySelector('button[aria-label="Older output"]') as HTMLButtonElement;
      expect(newer().disabled).toBe(true);
      expect(older().disabled).toBe(false);

      older().click();
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('second.png');
      expect(older().disabled).toBe(true);
      expect(newer().disabled).toBe(false);
    });

    describe('with a video on the stage', () => {
      const clip = () => makeAsset({ id: 'out/clip.mp4', url: '/media/out/clip.mp4', thumbnail_url: '/thumbs/out/clip.mp4', filename: 'clip.mp4', media_type: 'video' });
      const slider = () => target.querySelector('.latest-region [role="slider"][aria-label="Playback position"]') as HTMLElement;
      const key = (name: string, on: EventTarget, init: KeyboardEventInit = {}) => {
        const event = new KeyboardEvent('keydown', { key: name, bubbles: true, cancelable: true, ...init });
        on.dispatchEvent(event);
        return event;
      };

      it('plays in the player, with no native controls', async () => {
        await mountWithHistory([clip(), second()]);

        expect(target.querySelector<HTMLVideoElement>('.latest-region video')?.controls).toBe(false);
        expect(target.querySelector('.latest-region [data-media-player]')?.getAttribute('data-size')).toBe('stage');
      });

      it('leaves the arrows to the player while it has focus, and steps history again without it', async () => {
        await mountWithHistory([clip(), second(), third()]);
        slider().focus();

        expect(key('ArrowRight', slider()).defaultPrevented).toBe(true);
        await settle();
        expect(stageTile().getAttribute('aria-label')).toBe('clip.mp4');

        slider().blur();
        arrow('ArrowRight');
        await settle();
        expect(stageTile().getAttribute('aria-label')).toBe('second.png');
      });

      it('still runs the page\'s other shortcuts with the focus in the player', async () => {
        await mountWithHistory([clip(), second()]);
        slider().focus();

        const event = key('2', slider(), { altKey: true, code: 'Digit2' });

        expect(event.defaultPrevented).toBe(true);
      });

      it('does not bind E, K, M or F on the stage', async () => {
        await mountWithHistory([clip(), second()]);
        slider().focus();

        for (const name of ['e', 'k', 'm', 'f']) expect(key(name, slider()).defaultPrevented).toBe(false);
      });
    });

    it('ignores the arrows while typing in a field', async () => {
      await mountWithHistory([first(), second()]);
      const prompt = target.querySelector('#ws-prompt') as HTMLTextAreaElement;
      prompt.focus();
      prompt.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
      await settle();
      expect(stageTile().getAttribute('aria-label')).toBe('first.png');
    });
  });
});

describe('WorkspacePage extend', () => {
  const SOURCE = '/clips/walk.mp4';
  const ENHANCER: PromptEnhancerContract = {
    matrix: {
      axes: [
        { key: 'style', label: 'Style', multi: false, video_only: false, audio_only: false, options: [{ slug: 'keep', label: 'Keep', description: '', group: null }], default: ['keep'] },
        { key: 'motion', label: 'Motion', multi: true, video_only: true, audio_only: false, options: [{ slug: 'action', label: 'Action', description: '', group: null }], default: ['action'] },
      ],
      defaults: { style: 'keep', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'same', motion: ['action'], sound: [], note: '' },
    },
    audio_matrix: EMPTY_AUDIO_MATRIX,
    model: 'owner/llm',
    revision: null,
    downloaded: true,
    download_size_label: null,
    default_max_words: 300,
    error: null,
  };

  /** A context whose contract lists `extend`, with the control list the server sends for it. */
  function makeExtendContext(options: { withExtend?: boolean } = {}): WorkspaceContext {
    const context = makeContext();
    if (options.withExtend !== false) context.workflow_contract.values = [...context.workflow_contract.values, 'extend'];
    context.workflow_contract.definitions.extend.visible_controls = [
      'workflow', 'model', 'preset', 'loras', 'prompt_source', 'prompt_scene', 'prompt_inline', 'prompt_enhance', 'prompt_enhance_auto',
      'prompt_file_path', 'prompt_file_option', 'prompt_file_preview', 'prompt_file_edit',
      'source_video', 'source_video_path', 'source_video_clear', 'extend_length', 'runs', 'steps', 'seed', 'audio', 'low_memory',
      'video_upscale_enabled', 'video_upscale_factor', 'video_upscale_review',
    ];
    context.prompt_enhancer = ENHANCER;
    return context;
  }

  beforeEach(() => {
    workspaceApiMocks.submitGenerate.mockResolvedValue({
      job_id: 'job-ext', workflow: 'extend', prompt: '', model: 'ltx-8', runs: 1, created_at: '2026-10-11T10:00:00Z',
    });
    browseApiMocks.browsePlaces.mockResolvedValue(placesFor('source_video'));
  });

  async function mountExtend(options: { context?: WorkspaceContext; params?: Record<string, string>; props?: Record<string, unknown> } = {}): Promise<void> {
    workspaceApiMocks.parseUrlPrefill.mockReturnValue(options.params ?? {});
    workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(options.context ?? makeExtendContext());
    if (!options.params) draft.update('workflow', 'extend');
    app = flushSync(() => mount(WorkspacePage, { target, props: options.props }));
    await settle();
  }

  const input = (id: string) => target.querySelector(`#${id}`) as HTMLInputElement;
  const button = (id: string) => target.querySelector(`#${id}`) as HTMLButtonElement;
  const text = (selector: string) => (target.querySelector(selector)?.textContent ?? '').replace(/\s+/g, ' ').trim();

  function typePath(value: string, key?: 'Enter' | 'change'): void {
    const el = input('ws-source-path');
    el.value = value;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    if (key === 'Enter') el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    if (key === 'change') el.dispatchEvent(new Event('change', { bubbles: true }));
  }

  /** Pick *path* in the path browser that Browse opens. */
  async function browseTo(path: string): Promise<void> {
    browseApiMocks.listDirectory.mockResolvedValue(listingWith(path));
    button('ws-source-browse').click();
    await settle();
    chooseInBrowser(path.slice(path.lastIndexOf('/') + 1));
    await settle();
  }

  /** Choose a source the way Browse does, and let the server describe it. */
  async function chooseSource(info = sceneSource(), path = SOURCE): Promise<void> {
    extendApiMocks.inspectExtendSource.mockResolvedValue(info);
    await browseTo(path);
  }

  async function submit(): Promise<FormData | undefined> {
    target.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    await settle();
    return workspaceApiMocks.submitGenerate.mock.calls.at(-1)?.[0] as FormData | undefined;
  }

  const lastInspect = () => extendApiMocks.inspectExtendSource.mock.calls.at(-1)?.[0] as Record<string, unknown>;

  describe('the tab', () => {
    it('tells the top bar which workflows the contract lists', async () => {
      const props = reactiveProps<{ workflows: string[] | null }>({ workflows: null });
      await mountExtend({ props });
      expect(props.workflows).toContain('extend');
    });
  });

  describe('with no source', () => {
    it('offers the path field and Browse for a source video, with Clear disabled', async () => {
      await mountExtend();
      expect(target.querySelector('[data-section="source-video"]')).not.toBeNull();
      expect(input('ws-source-path').name).toBe('source_video');
      expect(button('ws-source-browse').getAttribute('aria-label')).toBe('Browse for a source video');
      expect(button('ws-source-clear').disabled).toBe(true);
      expect(text('[data-section="source-video"] .inspector-summary')).toBe('None');
    });

    it('disables Generate with the reason linked to it, and leaves the length rows waiting', async () => {
      await mountExtend();
      expect(button('ws-submit').disabled).toBe(true);
      expect(text('#ws-generate-reason')).toBe('Choose a video to extend.');
      expect(button('ws-submit').getAttribute('aria-describedby')).toBe('ws-generate-reason');
      expect(input('ws-extend-seconds').disabled).toBe(true);
      expect(text('[data-testid="extend-frames"]')).toBe('—');
      expect(text('[data-testid="extend-total"]')).toBe('—');
    });

    it('has no Size, Duration, Reference image or image upscale controls, and offers the video Upscale', async () => {
      await mountExtend();
      for (const section of ['size', 'reference', 'upscale']) expect(target.querySelector(`[data-section="${section}"]`)).toBeNull();
      expect(target.querySelector('#ws-duration')).toBeNull();
      expect(target.querySelector('#ws-video-upscale')).not.toBeNull();
      expect(target.querySelector('[data-section="sampling"]')).not.toBeNull();
    });

    it('refuses to submit, says why and moves focus to the path field', async () => {
      await mountExtend();
      expect(await submit()).toBeUndefined();
      expect(workspaceApiMocks.submitGenerate).not.toHaveBeenCalled();
      expect(toasts.map((toast) => [toast.type, toast.message])).toContainEqual(['error', 'Choose a video to extend.']);
      await settle();
      expect(document.activeElement).toBe(input('ws-source-path'));
    });

    it('unfolds Settings to focus the path field when Generate is refused', async () => {
      draft.update('settingsCollapsed', true);
      await mountExtend();
      expect((target.querySelector('#ws-settings-body') as HTMLElement).hidden).toBe(true);

      expect(await submit()).toBeUndefined();
      await settle();

      expect(workspaceApiMocks.submitGenerate).not.toHaveBeenCalled();
      expect(draft.state.settingsCollapsed).toBe(false);
      expect((target.querySelector('#ws-settings-body') as HTMLElement).hidden).toBe(false);
      expect(document.activeElement).toBe(input('ws-source-path'));
    });

    it('disables Generate on the collapsed strip with the reason as its title', async () => {
      draft.update('sidebarCollapsed', true);
      await mountExtend();
      const generate = target.querySelector('[data-testid="sidebar-strip"] button[type="submit"]') as HTMLButtonElement;
      expect(generate.disabled).toBe(true);
      expect(generate.title).toBe('Generate: choose a video to extend');
    });

    it('keeps the placeholders for an empty extension and allows an empty Prompt', async () => {
      await mountExtend();
      expect(field('ws-prompt').placeholder).toBe('What happens next…');
      expect(field('ws-prompt').required).toBe(false);
      expect(field('ws-scene').placeholder).toBe('Who and where, look, style, camera. Kept for extensions.');
    });
  });

  describe('choosing a source', () => {
    it('asks the server about the picked path and shows what it says', async () => {
      await mountExtend();
      await chooseSource(sceneSource());

      expect(browseApiMocks.listDirectory).toHaveBeenCalledWith('source_video', '', expect.anything());
      expect(lastInspect()).toMatchObject({ path: SOURCE, extend_frames: null, model: 'ltx-8' });
      expect(draft.state.extendSourcePath).toBe(SOURCE);
      expect(text('[data-section="source-video"] .inspector-summary')).toBe('walk.mp4');
      expect(text('[data-testid="extend-source-facts"]')).toBe('512 × 288 · 24 fps · 4.04 s · 97 frames · Audio');
      expect(input('ws-source-path').value).toBe(SOURCE);
      expect(button('ws-source-clear').disabled).toBe(false);
      expect(button('ws-submit').disabled).toBe(false);
      expect(target.querySelector('#ws-generate-reason')).toBeNull();
    });

    it('shows the last frame of the clip as its thumbnail, for a clip inside the output folder or anywhere else', async () => {
      await mountExtend();
      const thumb = () => target.querySelector('[data-section="source-video"] [data-testid="slot-thumb"] img');
      await chooseSource(sceneSource({ duration_seconds: 4.04 }));
      expect(thumb()?.getAttribute('src')).toBe(`/preview/source_video${SOURCE}?frame=last`);
      expect(target.querySelector('[data-section="source-video"] [data-testid="slot-thumb"] video')).toBeNull();

      await chooseSource(sceneSource(), '/elsewhere/walk.mp4');
      expect(thumb()?.getAttribute('src')).toBe('/preview/source_video/elsewhere/walk.mp4?frame=last');
    });

    it('lists a rejected source\'s problems, keeps Generate off and points to the Source video section', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ problems: [{ code: 'off_grid', message: 'Its size, 500 × 300, isn\'t a multiple of 32.' }, { code: 'hdr', message: 'It is HDR or wide gamut.' }] }));

      const problems = target.querySelector('[data-testid="extend-source-problems"]');
      expect(problems?.textContent).toContain("This video can't be extended:");
      expect(Array.from(problems!.querySelectorAll('li')).map((item) => item.textContent)).toEqual(["Its size, 500 × 300, isn't a multiple of 32.", 'It is HDR or wide gamut.']);
      expect(button('ws-submit').disabled).toBe(true);
      expect(text('#ws-generate-reason')).toBe("This video can't be extended. See Source video.");
      expect(target.querySelector('#ws-source-help')?.getAttribute('aria-live')).toBe('polite');
    });

    it('reports a path with no video and keeps the reason Choose a video', async () => {
      await mountExtend();
      extendApiMocks.inspectExtendSource.mockRejectedValue(new ApiError('not found', 404, 'Source video not found: /nope.mp4'));
      await browseTo('/nope.mp4');

      expect(text('#ws-source-help')).toBe('No video at this path.');
      expect(input('ws-source-path').getAttribute('aria-invalid')).toBe('true');
      expect(input('ws-source-path').getAttribute('aria-describedby')).toBe('ws-source-help');
      expect(button('ws-submit').disabled).toBe(true);
      expect(text('#ws-generate-reason')).toBe('Choose a video to extend.');
    });

    it('clears the source and its facts but keeps the typed text', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-prompt', 'She turns away.');
      await settle();

      button('ws-source-clear').click();
      await settle();
      expect(draft.state.extendSourcePath).toBeNull();
      expect(draft.extendSource).toBeNull();
      expect(target.querySelector('[data-testid="extend-source-facts"]')).toBeNull();
      expect(input('ws-source-path').value).toBe('');
      expect(field('ws-scene').value).toBe('A woman on a rainy street.');
      expect(field('ws-prompt').value).toBe('She turns away.');
      expect(button('ws-submit').disabled).toBe(true);
    });

    it('inspects the source again when an exact Reuse brings back what a Reset cleared, so Generate is not left blocked', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      const before = draft.state;
      expect(button('ws-submit').disabled).toBe(false);
      const inspections = extendApiMocks.inspectExtendSource.mock.calls.length;

      button('ws-reset').click();
      await settle();
      expect(draft.state.extendSourcePath).toBeNull();
      expect(draft.extendSource).toBeNull();
      expect(button('ws-submit').disabled).toBe(true);

      requestJobSettings({ mode: 'video', workflow: 'extend', model: before.model, source_video: SOURCE, extend_frames: String(before.extendFrames), steps: String(before.steps), scene: 'A woman on a rainy street.', prompt_source: 'inline', prompt: 'She turns.' });
      await settle();

      expect(extendApiMocks.inspectExtendSource.mock.calls.length).toBeGreaterThan(inspections);
      expect(draft.state.extendSourcePath).toBe(SOURCE);
      expect(draft.extendSource).not.toBeNull();
      expect(button('ws-submit').disabled).toBe(false);
    });

    it('shows the moved-file message for a Reuse whose source is gone, and gives the moved path no facts', async () => {
      extendApiMocks.inspectExtendSource.mockRejectedValue(new ApiError('not found', 404, 'gone'));
      await mountExtend({ params: { workflow: 'extend', source_video: '/clips/old.mp4', missing_source_video: 'true', scene: 'A street.', prompt: 'She waves.' } });
      const moved = target.querySelector('[data-testid="extend-source-moved"]');
      expect(moved?.textContent).toContain('The source video has moved or been deleted; choose it again to extend.');
      expect(field('ws-scene').value).toBe('A street.');
      expect(field('ws-prompt').value).toBe('She waves.');
      expect(button('ws-submit').disabled).toBe(true);
      expect(input('ws-source-path').getAttribute('aria-invalid')).toBe('true');
    });
  });

  describe('Scene and Prompt', () => {
    it('fills the old prompt of a legacy source, warns right away and points the Scene placeholder at moving the description', async () => {
      await mountExtend();
      await chooseSource(legacySource());

      expect(field('ws-prompt').value).toBe('A woman stands in the rain and says "Hello".');
      expect(field('ws-scene').value).toBe('');
      expect(field('ws-scene').placeholder).toBe('Move the scene description here from the prompt (who, where, look). Then change the prompt to what happens next.');
      const warning = target.querySelector('[data-testid="original-prompt-warning"]') as HTMLElement;
      expect(warning.id).toBe('ws-prompt-original');
      expect(warning.textContent?.trim()).toBe('Still the original prompt. Change it to what happens next.');
      expect(warning.closest('[aria-live="polite"]')).not.toBeNull();
      expect(field('ws-prompt').getAttribute('aria-describedby')).toBe('ws-prompt-original');
      expect(button('ws-submit').disabled).toBe(false);
    });

    it('hides the warning once the Prompt is edited and still submits either way', async () => {
      await mountExtend();
      await chooseSource(legacySource());

      const unchanged = await submit();
      expect(unchanged?.get('prompt')).toBe('A woman stands in the rain and says "Hello".');

      type('ws-prompt', 'She walks away.');
      await settle();
      expect(target.querySelector('[data-testid="original-prompt-warning"]')).toBeNull();
      expect(field('ws-prompt').getAttribute('aria-describedby')).toBeNull();
      expect((await submit())?.get('prompt')).toBe('She walks away.');
    });

  });

  describe('the source flow', () => {
    it('lets a new source replace both boxes, edits included, and clears the Enhanced pair', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-scene', 'My own scene.');
      type('ws-prompt', 'My own action.');
      draft.patch({ enhancedScene: 'Enhanced scene.', enhancedPrompt: 'Enhanced action.' });
      await settle();

      await chooseSource(sceneSource({ path: '/clips/other.mp4', scene: 'Another scene.', prompt: 'Another action.' }), '/clips/other.mp4');
      expect(field('ws-scene').value).toBe('Another scene.');
      expect(field('ws-prompt').value).toBe('');
      expect(draft.state).toMatchObject({ enhancedScene: '', enhancedPrompt: '', enhancedFrom: null });
    });

    it('replaces the boxes when a different path is typed and checked', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-prompt', 'My own action.');

      extendApiMocks.inspectExtendSource.mockResolvedValue(legacySource({ path: '/clips/other.mp4' }));
      typePath('/clips/other.mp4', 'Enter');
      await settle();
      expect(lastInspect()).toMatchObject({ path: '/clips/other.mp4' });
      expect(field('ws-prompt').value).toBe('A woman stands in the rain and says "Hello".');
      expect(field('ws-scene').value).toBe('');
    });

    it('waits 300 ms after the last keystroke before checking a typed path', async () => {
      fakeDebounceTimers();
      await mountExtend();
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      typePath('/clips/w');
      typePath('/clips/walk.mp4');
      await settle();
      expect(extendApiMocks.inspectExtendSource).not.toHaveBeenCalled();

      await waitDebounce();
      expect(extendApiMocks.inspectExtendSource).toHaveBeenCalledTimes(1);
      expect(lastInspect()).toMatchObject({ path: '/clips/walk.mp4' });
    });

    it('keeps a typed path when the workflow changes before the check', async () => {
      await mountExtend();
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      typePath('/clips/walk.mp4');
      draft.update('workflow', 'txt2vid');
      await settle();
      expect(draft.state.extendSourcePath).toBe('/clips/walk.mp4');

      draft.update('workflow', 'extend');
      await settle();
      expect(lastInspect()).toMatchObject({ path: '/clips/walk.mp4' });
    });

    it('checks the path when the field is left', async () => {
      await mountExtend();
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      typePath(SOURCE, 'change');
      await settle();
      expect(extendApiMocks.inspectExtendSource).toHaveBeenCalledTimes(1);
    });

    it('does not submit the form when Enter is pressed in the path field', async () => {
      await mountExtend();
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      const event = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });
      input('ws-source-path').value = SOURCE;
      input('ws-source-path').dispatchEvent(new Event('input', { bubbles: true }));
      input('ws-source-path').dispatchEvent(event);
      expect(event.defaultPrevented).toBe(true);
    });

    it('checks the source again when the length changes, and asks the memory of the extension at the new length', async () => {
      fakeDebounceTimers();
      await mountExtend();
      await chooseSource(sceneSource());
      expect(extendApiMocks.inspectExtendSource).toHaveBeenCalledTimes(1);
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource({ extend_frames: 72 }));
      memoryApiMocks.checkMemory.mockResolvedValue(singleMemory('tight', { expected_seconds: 300 }));

      input('ws-extend-seconds').value = '3';
      input('ws-extend-seconds').dispatchEvent(new Event('change', { bubbles: true }));
      await settle();
      expect(draft.state.extendFrames).toBe(72);
      await waitDebounce();

      expect(extendApiMocks.inspectExtendSource).toHaveBeenCalledTimes(2);
      expect(lastInspect()).toEqual({ path: SOURCE, extend_frames: 72, model: expect.any(String) });
      expect(memoryApiMocks.checkMemory.mock.calls.at(-1)?.[0]).toMatchObject({ media: 'video', kind: 'extension', source: SOURCE, extend_frames: 72 });
      expect(target.querySelector('[data-testid="extend-time-note"]')?.textContent).toBe('About 5 min (estimated).');
    });

    it('checks a saved source once on load and leaves the text it was reused with', async () => {
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      await mountExtend({ params: { workflow: 'extend', source_video: SOURCE, extend_frames: '48', scene: 'My street.', prompt: 'She waves.' } });
      await settle();
      expect(extendApiMocks.inspectExtendSource).toHaveBeenCalledTimes(1);
      expect(lastInspect()).toMatchObject({ path: SOURCE, extend_frames: 48 });
      expect(field('ws-scene').value).toBe('My street.');
      expect(field('ws-prompt').value).toBe('She waves.');
      expect(button('ws-submit').disabled).toBe(false);
    });

  });

  describe('length', () => {
    it('shows Extend by with its frames and the total at the source frame rate', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      expect(input('ws-extend-seconds').value).toBe('2');
      expect(input('ws-extend-seconds').disabled).toBe(false);
      expect(text('[data-testid="extend-frames"]')).toBe('+48 frames');
      expect(text('[data-testid="extend-total"]')).toBe('6.04 s · 145 frames');
      expect(text('label[for="ws-extend-seconds"]')).toBe('Extend by (s)');
    });

    it('follows the point to continue from: the total counts the kept frames, and Generate sends the point', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ fps: 24, frame_count: 144, video_start: 0 }));
      expect(text('[data-testid="extend-total"]')).toBe('8.00 s · 192 frames');

      draft.setExtendFrom(76 / 24);
      await settle();

      expect(text('[data-testid="extend-keeps"]')).toBe('Keeps 3.2 s of 6.0 s');
      expect(text('[data-testid="extend-total"]')).toBe('5.21 s · 125 frames');
      expect(button('ws-submit').disabled).toBe(false);
      expect((await submit())?.get('extend_from')).toBe(String(76 / 24));
    });

    it('sends no point for the whole clip, and keeps Generate valid at the 25-frame stop', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ fps: 24, frame_count: 144, video_start: 0 }));
      expect((await submit())?.has('extend_from')).toBe(false);

      draft.setExtendFrom(1);
      await settle();

      expect(text('[data-testid="extend-cut-reason"]')).toContain('25 frames');
      expect(button('ws-submit').disabled).toBe(false);
    });

    it('snaps a typed length to 8-frame steps of the source frame rate', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ fps: 30, frame_count: 90 }));
      input('ws-extend-seconds').value = '2';
      input('ws-extend-seconds').dispatchEvent(new Event('change', { bubbles: true }));
      await settle();
      expect(draft.state.extendFrames).toBe(64);
      expect(input('ws-extend-seconds').value).toBe('2.13');
      expect(text('[data-testid="extend-frames"]')).toBe('+64 frames');
      expect(text('[data-testid="extend-total"]')).toBe('5.13 s · 154 frames');
    });

    it('judges the extension as set up and never blocks Generate, whatever the fit', async () => {
      fakeDebounceTimers();
      memoryApiMocks.checkMemory.mockResolvedValue(singleMemory('too_large', { title: 'The title of an extension' }));
      await mountExtend();
      await chooseSource(sceneSource());
      await waitDebounce();

      expect(memoryApiMocks.checkMemory.mock.calls.at(-1)?.[0]).toMatchObject({ kind: 'extension', source: SOURCE });
      const tag = target.querySelector('[data-testid="memory-tag"]');
      expect(tag?.querySelector('[data-status]')?.getAttribute('data-status')).toBe('too_large');
      expect(tag?.querySelector('[data-testid="memory-title"]')?.textContent).toBe('The title of an extension');
      expect(target.querySelector('[data-testid="extend-memory-note"]')).toBeNull();
      expect(button('ws-submit').disabled).toBe(false);
    });
  });

  describe('audio', () => {
    it('disables Audio for a silent source, keeps the preference and submits audio=false', async () => {
      draft.update('audio', true);
      await mountExtend();
      await chooseSource(sourceInfo({ has_audio: false }));

      const audio = input('ws-audio');
      expect(audio.disabled).toBe(true);
      expect(audio.checked).toBe(false);
      expect(draft.state.audio).toBe(true);
      expect(text('[data-section="video"] .inspector-summary')).not.toContain('Audio');
      expect((await submit())?.getAll('audio')).toEqual(['false']);
    });

    it('leaves Audio on for a source with sound', async () => {
      draft.update('audio', true);
      await mountExtend();
      await chooseSource(sourceInfo({ has_audio: true }));
      expect(input('ws-audio').disabled).toBe(false);
      expect(input('ws-audio').checked).toBe(true);
    });
  });

  describe('what Generate submits', () => {
    it('sends the source, the new frames and both text boxes, and none of the size or length fields', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-prompt', 'She waves.');
      await settle();

      const form = await submit();
      expect(form?.get('workflow')).toBe('extend');
      expect(form?.get('mode')).toBe('video');
      expect(form?.get('source_video')).toBe(SOURCE);
      expect(form?.get('extend_frames')).toBe('48');
      expect(form?.get('scene')).toBe('A woman on a rainy street.');
      expect(form?.get('prompt')).toBe('She waves.');
      for (const name of ['ratio', 'size', 'width', 'height', 'frames', 'image_path', 'upscale', 'video_upscale_factor', 'review']) expect(form?.has(name)).toBe(false);
    });

    it('sends the upscale factor, and Review when it is on, with the source', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      draft.update('videoUpscaleEnabled', true);
      draft.update('videoUpscaleReview', true);
      await settle();

      const form = await submit();

      expect(form?.get('source_video')).toBe(SOURCE);
      expect([form?.get('upscale'), form?.get('video_upscale_factor'), form?.get('review')]).toEqual(['2', '2', 'true']);
    });

    it('records a blank scene as blank, not as the source\'s scene', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-scene', '');
      await settle();
      expect((await submit())?.get('scene')).toBe('');
    });

    it('waits for a source still being checked, then submits, without a reason, a toast or a jump of focus', async () => {
      await mountExtend();
      const release = holdInspection();
      await browseTo(SOURCE);
      expect(button('ws-submit').disabled).toBe(true);
      expect(target.querySelector('#ws-generate-reason')).toBeNull();
      expect(target.querySelector('[data-section="source-video"] .spinner')).not.toBeNull();

      target.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
      await settle();
      expect(workspaceApiMocks.submitGenerate).not.toHaveBeenCalled();
      expect(toasts).toHaveLength(0);
      expect(document.activeElement).not.toBe(input('ws-source-path'));

      release(sceneSource());
      await settle();
      expect(button('ws-submit').disabled).toBe(false);
      expect(workspaceApiMocks.submitGenerate).toHaveBeenCalledTimes(1);
      expect((workspaceApiMocks.submitGenerate.mock.calls[0][0] as FormData).get('source_video')).toBe(SOURCE);
    });

    it('stays off the queue while the source is rejected', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ problems: [{ code: 'hdr', message: 'It is HDR or wide gamut.' }] }));
      expect(await submit()).toBeUndefined();
      expect(toasts.map((toast) => toast.message)).toContain("This video can't be extended. See Source video.");
    });
  });

  describe('with a settings preset', () => {
    const CLIP_PRESET: SettingsPreset = {
      slug: 'clip', name: 'Clip', mode: 'video', model: 'ltx-8',
      settings: { lora: '', ratio: '9:16', size: 's', width: null, height: null, runs: 1, steps: 6, frames: 49, audio: false, low_memory: true, video_upscale_factor: 2, review: true },
    };
    const presetButton = () => target.querySelector('[data-testid="preset-button"]') as HTMLButtonElement;

    async function applyClip(): Promise<void> {
      flushSync(() => presetButton().click());
      await settle();
      flushSync(() => (document.querySelector('[role="menu"][aria-label="Preset"] [data-action="preset:clip"]') as HTMLButtonElement).click());
      await settle();
    }

    it('applies every key of the preset, and the job is submitted with the same fields as without one', async () => {
      presetApiMocks.listPresets.mockResolvedValue([CLIP_PRESET]);
      const context = makeExtendContext();
      context.video_ratios = ['16:9', '9:16'];
      context.video_size_options = { '16:9': ['s', 'm'], '9:16': ['s', 'm'] };
      context.video_size_dimensions = { '16:9': { m: [704, 448], s: [512, 320] }, '9:16': { m: [448, 704], s: [320, 512] } };
      await mountExtend({ context });
      await chooseSource(sceneSource());
      type('ws-prompt', 'She waves.');
      await settle();

      await applyClip();

      expect(draft.state).toMatchObject({ steps: 6, ratio: '9:16', size: 's', audio: false, lowMemory: true, videoUpscaleEnabled: true, videoUpscaleReview: true, appliedPreset: 'clip' });
      const form = await submit();
      expect(form?.get('workflow')).toBe('extend');
      expect(form?.get('source_video')).toBe(SOURCE);
      expect(form?.get('prompt')).toBe('She waves.');
      expect(form?.get('steps')).toBe('6');
      for (const name of ['ratio', 'size', 'width', 'height', 'frames', 'image_path']) expect(form?.has(name)).toBe(false);
      expect([form?.get('upscale'), form?.get('video_upscale_factor'), form?.get('review')]).toEqual(['2', '2', 'true']);
    });
  });

  describe('Enhance', () => {
    it('is enabled with both boxes empty once a source can be extended, and sends the source and its audio', async () => {
      enhanceApiMocks.enhancePrompt.mockResolvedValue();
      draft.update('audio', true);
      await mountExtend();
      await chooseSource(sourceInfo({ has_audio: false }));

      await openEnhanceRun();
      const run = document.querySelector('#ws-enhance-run') as HTMLButtonElement;
      expect(run.disabled).toBe(false);
      run.click();
      await settle();

      const body = enhanceApiMocks.enhancePrompt.mock.calls[0]?.[0] as { mode: string; context: Record<string, unknown> };
      expect(body.mode).toBe('video');
      expect(body.context).toMatchObject({ source_video: SOURCE, extend_frames: 48, audio: false, reference_image: false });
    });

    it.each([
      ['no source is chosen', undefined, 'Choose a video to extend first.'],
      ['the source is rejected', sceneSource({ problems: [{ code: 'hdr', message: 'It is HDR or wide gamut.' }] }), 'Choose a video that can be extended first.'],
    ])('is disabled, with its own hint, when %s', async (_name, info, hint) => {
      await mountExtend();
      if (info) await chooseSource(info);
      await openEnhanceRun();
      expect((document.querySelector('#ws-enhance-run') as HTMLButtonElement).disabled).toBe(true);
      expect(document.querySelector('.enhance-popover')?.textContent).toContain(hint);
    });

    it('marks the Enhanced pair out of date when the length changes', async () => {
      enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
        (rest[0] as (frame: EnhanceFrame) => void)({ type: 'done', scene: 'A woman on a rainy street.', prompt: 'She waves slowly.', clamped: false });
      });
      await mountExtend();
      await chooseSource(sceneSource());
      await runEnhance();
      expect(draft.state.enhancedFrom).toMatchObject({ mode: 'video', sourceVideoPath: SOURCE, extendFrames: 48 });
      const enhanceLabel = () => target.querySelector('#ws-enhance-toggle')?.getAttribute('aria-label');
      expect(enhanceLabel()).toBeNull();

      draft.update('extendFrames', 72);
      await settle();
      // The Enhanced tab is open, so the warning is on the fix.
      expect(enhanceLabel()).toBe('Enhance (out of date)');
    });

    describe('Action only', () => {
      const rewrite = () => Array.from(document.querySelectorAll('#ws-enhance-panel [aria-labelledby="ws-enhance-rewrite-label"] [role="radio"]')) as HTMLButtonElement[];

      /** The server answers an action-only run with no scene part. */
      function answerActionOnly(): void {
        enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
          const onFrame = rest[0] as (frame: EnhanceFrame) => void;
          onFrame({ type: 'text', text: 'She waves sl', scene: '', prompt: 'She waves sl' });
          onFrame({ type: 'done', scene: '', prompt: 'She waves slowly.', clamped: false });
        });
      }

      it('is the default for an extension and is sent with the request', async () => {
        answerActionOnly();
        await mountExtend();
        await chooseSource(sceneSource());
        type('ws-prompt', 'She waves.');
        await settle();
        await openEnhanceRun();
        expect(rewrite().map((el) => el.getAttribute('aria-checked'))).toEqual(['false', 'true']);
        (document.querySelector('#ws-enhance-run') as HTMLButtonElement).click();
        await settle();
        expect(enhanceApiMocks.enhancePrompt.mock.calls[0]?.[0]).toMatchObject({ scene: 'A woman on a rainy street.', prompt: 'She waves.', settings: { parts: 'action' } });
        expect(draft.state.enhanceSettingsVideo?.partsByWorkflow?.extend).toBeUndefined();
      });

      it('fills only the Action while streaming and keeps the Scene placeholder', async () => {
        let release: () => void = () => undefined;
        const gate = new Promise<void>((resolve) => { release = resolve; });
        enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
          (rest[0] as (frame: EnhanceFrame) => void)({ type: 'text', text: 'She waves sl', scene: '', prompt: 'She waves sl' });
          await gate;
        });
        await mountExtend();
        await chooseSource(sceneSource());
        await runEnhance();
        expect(field('ws-enhanced-prompt').value).toBe('She waves sl');
        expect(field('ws-enhanced-prompt').getAttribute('aria-busy')).toBe('true');
        expect(field('ws-enhanced-scene').value).toBe('');
        expect(field('ws-enhanced-scene').placeholder).toBe('Not rewritten. Generate sends your scene.');
        release();
        await settle();
      });

    });
  });

  describe('restoring the clip text', () => {
    const link = (label: string) => Array.from(target.querySelectorAll('.label-extras button')).find((el) => el.textContent?.trim() === label) as HTMLButtonElement | undefined;
    it('offers the clip\'s scene only while the Scene differs, and restores it with the focus and no notice', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      expect(link("Use the clip's scene")).toBeUndefined();

      type('ws-scene', 'A woman on a sunny street.');
      await settle();
      const restore = link("Use the clip's scene")!;
      expect(restore.title).toBe('Replace your scene with the one recorded in the clip');
      restore.click();
      await settle();

      expect(field('ws-scene').value).toBe('A woman on a rainy street.');
      expect(draft.state.scene).toBe('A woman on a rainy street.');
      expect(target.textContent).not.toContain('restored from the clip');
      expect(document.activeElement).toBe(field('ws-scene'));
      expect(link("Use the clip's scene")).toBeUndefined();
    });

    it('clears the out-of-date mark when the clip\'s scene is restored', async () => {
      enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
        (rest[0] as (frame: EnhanceFrame) => void)({ type: 'done', scene: '', prompt: 'She waves slowly.', clamped: false });
      });
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-prompt', 'She waves.');
      await settle();
      await runEnhance();

      type('ws-scene', 'A woman on a sunny street.');
      await settle();
      const enhanceLabel = () => target.querySelector('#ws-enhance-toggle')?.getAttribute('aria-label');
      expect(enhanceLabel()).toBe('Enhance (out of date)');
      link("Use the clip's scene")!.click();
      await settle();
      expect(enhanceLabel()).toBeNull();
    });

    it('offers the clip\'s prompt for a legacy clip, beside Action, and brings back the original-prompt warning', async () => {
      await mountExtend();
      await chooseSource(legacySource());
      expect(link("Use the clip's prompt")).toBeUndefined();
      expect(link("Use the clip's scene")).toBeUndefined();

      type('ws-prompt', 'She walks away.');
      await settle();
      expect(target.querySelector('[data-testid="original-prompt-warning"]')).toBeNull();
      const restore = link("Use the clip's prompt")!;
      expect(restore.title).toBe("Replace your action with the clip's recorded prompt");
      restore.click();
      await settle();

      expect(field('ws-prompt').value).toBe('A woman stands in the rain and says "Hello".');
      expect(target.querySelector('[data-testid="original-prompt-warning"]')).not.toBeNull();
      expect(link("Use the clip's prompt")).toBeUndefined();
    });

    it('offers nothing outside an extension', async () => {
      await mountExtend();
      await chooseSource(sceneSource({ legacy: true }));
      type('ws-scene', 'Something else.');
      type('ws-prompt', 'She looks up.');
      await settle();
      expect(link("Use the clip's scene")).toBeDefined();
      expect(target.querySelector('[data-testid="original-prompt-warning"]')).not.toBeNull();

      draft.update('workflow', 'txt2vid');
      await settle();
      expect(link("Use the clip's scene")).toBeUndefined();
      expect(target.querySelector('[data-testid="original-prompt-warning"]')).toBeNull();
    });

  });

  describe('Copy CLI command', () => {
    let writeText: ReturnType<typeof vi.fn<(text: string) => Promise<void>>>;

    beforeEach(() => {
      writeText = mockClipboard();
    });

    it('copies the extension with the source, the length and the scene', async () => {
      await mountExtend();
      await chooseSource(sceneSource());
      type('ws-prompt', 'She waves.');
      await settle();
      button('ws-copy-cli').click();
      await settle();
      const command = writeText.mock.calls[0]?.[0] ?? '';
      expect(command).toContain('ziv video');
      expect(command).toContain('--extend /clips/walk.mp4 --extend-frames 48');
      expect(command).toContain("--prompt 'She waves.'");
      expect(command).toContain("--scene 'A woman on a rainy street.'");
      for (const flag of ['--ratio', '--size', '--frames', '--upscale', '--width']) expect(command).not.toContain(flag);
    });
  });

  describe('Extend from an asset', () => {
    const clip = (overrides: Partial<GalleryAsset> = {}): GalleryAsset =>
      makeAsset({
        id: 'out/walk.mp4', url: '/media/out/walk.mp4', thumbnail_url: '/media/out/walk.mp4', filename: 'walk.mp4', media_type: 'video', workflow: 'txt2vid',
        file_path: SOURCE, scene: 'A woman on a rainy street.', prompt: 'She looks up.', extend: { available: true, reason: null }, ...overrides,
      });

    async function mountWithClip(asset: GalleryAsset, workflow: 'txt2vid' | 'extend' = 'txt2vid'): Promise<void> {
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([asset]));
      workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue({ ...makeExtendContext(), history_assets: [asset] });
      draft.update('workflow', workflow);
      app = flushSync(() => mount(WorkspacePage, { target }));
      await settle();
    }

    const historyTile = (asset: GalleryAsset) => target.querySelector(`#ws-history-shell article[aria-label="${asset.filename}"]`) as HTMLElement;

    function openMenu(asset: GalleryAsset): void {
      (historyTile(asset).querySelector(`button[aria-label="More actions for ${asset.filename}"]`) as HTMLButtonElement).click();
      flushSync();
    }

    it('lists View, Reuse, Extend, Audio track, then the file row, in a history tile\'s panel', async () => {
      const asset = clip();
      await mountWithClip(asset);
      openMenu(asset);
      expect(Array.from(document.querySelectorAll('[role="menu"] [role="menuitem"]')).map((item) => item.getAttribute('data-action'))).toEqual(['view', 'reuse', 'extend', 'use-audio-track', 'hdr-natural', 'hdr-vivid', 'download', 'move', 'copy-prompt', 'delete']);
    });

    it('turns the Workspace to Extend with the clip as source, its scene in the boxes, and checks it', async () => {
      const asset = clip();
      await mountWithClip(asset);
      openMenu(asset);
      (document.querySelector('[role="menu"] [data-action="extend"]') as HTMLButtonElement).click();
      await settle();

      expect(draft.state).toMatchObject({ workflow: 'extend', extendSourcePath: SOURCE, scene: 'A woman on a rainy street.', prompt: '' });
      expect(target.querySelector('[data-testid="kind-control"] [data-value="extend"]')?.getAttribute('aria-pressed')).toBe('true');
      expect(lastInspect()).toMatchObject({ path: SOURCE });
      expect(input('ws-source-path').value).toBe(SOURCE);
      expect(text('[data-testid="extend-source-facts"]')).toContain('512 × 288');
      expect(toasts.map((toast) => toast.message)).toContain('walk.mp4 is now the source video');
    });

    it('leaves the text and settings of New video as they were', async () => {
      const asset = clip();
      await mountWithClip(asset);
      draft.patch({ scene: 'My scene.', prompt: 'My action.', steps: 4 });
      await settle();

      openMenu(asset);
      (document.querySelector('[role="menu"] [data-action="extend"]') as HTMLButtonElement).click();
      await settle();

      expect(draft.state.workflow).toBe('extend');
      expect(draft.state.savedText.video).toMatchObject({ scene: 'My scene.', prompt: 'My action.' });
      expect(draft.state.savedSettings.video).toMatchObject({ steps: 4 });
    });

    it('replaces the text of an earlier source when already on Extend', async () => {
      const asset = clip();
      await mountWithClip(asset, 'extend');
      draft.patch({ scene: 'Old scene.', prompt: 'Old action.', extendSourcePath: '/clips/old.mp4' });
      await settle();

      openMenu(asset);
      (document.querySelector('[role="menu"] [data-action="extend"]') as HTMLButtonElement).click();
      await settle();
      expect(draft.state).toMatchObject({ extendSourcePath: SOURCE, scene: 'A woman on a rainy street.', prompt: '' });
    });

    it('disables Extend with its reason in the menu when the video cannot be extended', async () => {
      const asset = clip({ extend: { available: false, reason: "HDR copies can't be extended. Extend the original." } });
      await mountWithClip(asset);
      openMenu(asset);
      const item = document.querySelector('[role="menu"] [data-action="extend"]') as HTMLElement;
      expect(item.getAttribute('aria-disabled')).toBe('true');
      expect(item.textContent).toContain("HDR copies can't be extended. Extend the original.");
      item.click();
      await settle();
      expect(draft.state.workflow).toBe('txt2vid');
    });

    it('extends from the viewer button and the E key, and closes the viewer', async () => {
      const asset = clip();
      await mountWithClip(asset);
      (historyTile(asset).querySelector(`button[aria-label="View ${asset.filename}"]`) as HTMLButtonElement).click();
      await settle();
      const viewerButton = document.querySelector('[data-testid="asset-viewer"] [data-action="extend"]') as HTMLButtonElement;
      expect(viewerButton).not.toBeNull();

      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'e', bubbles: true, cancelable: true }));
      await settle();
      expect(draft.state).toMatchObject({ workflow: 'extend', extendSourcePath: SOURCE });
      expect(document.querySelector('[data-testid="asset-viewer"]')).toBeNull();
    });

    it('has no Extend item for an image or where the server offers none', async () => {
      const image = makeAsset({ id: 'out/a.png', filename: 'a.png', file_path: '/outputs/a.png' });
      const video = clip({ id: 'out/b.mp4', filename: 'b.mp4', extend: null });
      galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage([image, video]));
      workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue({ ...makeExtendContext(), history_assets: [image, video] });
      app = flushSync(() => mount(WorkspacePage, { target }));
      await settle();
      for (const asset of [image, video]) {
        openMenu(asset);
        expect(document.querySelector('[role="menu"] [data-action="extend"]')).toBeNull();
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        flushSync();
      }
    });
  });

  describe('a prefill that opens Extend', () => {
    it('leaves the uploads of the Image and Video tabs alone, as Extend holds no image of its own', async () => {
      const png = (name: string) => new File(['img'], name, { type: 'image/png' });
      heldUploads.setStart('image', png('start.png'));
      heldUploads.setReferencesOf('image', [png('ref.png')]);
      heldUploads.setStart('video', png('first.png'));
      heldUploads.setLastFrame(png('last.png'));

      await mountExtend({ params: { workflow: 'extend', source_video: SOURCE } });

      expect(draft.state.workflow).toBe('extend');
      expect(heldUploads.start('image')?.name).toBe('start.png');
      expect(heldUploads.references).toHaveLength(1);
      expect(heldUploads.start('video')?.name).toBe('first.png');
      expect(heldUploads.lastFrame?.name).toBe('last.png');
    });
  });

  describe('with references', () => {
    const png = (name: string) => new File(['img'], name, { type: 'image/png' });
    const OTHER = '/clips/other.mp4';
    const sectionText = () => text('[data-section="images"]');

    /** An H3 that takes 2 references, with the controls on Extend as the server lists them. */
    function referencesExtendContext(): WorkspaceContext {
      const context = makeExtendContext();
      context.video_models = [{ id: 'h3', label: 'H3', type: 'video' }];
      context.video_model_defaults = { h3: makeVideoDefaults({ max_reference_images: 2 }) };
      context.current_video_model = 'h3';
      context.workflow_contract.definitions.extend.visible_controls.push('references', 'references_clear');
      return context;
    }

    const mountReferencesExtend = (params?: Record<string, string>) => mountExtend({ context: referencesExtendContext(), params });

    it('fills the Extend list from a source made with references, and shows the rows as pictures', async () => {
      await mountReferencesExtend();
      draft.patch({ referenceImagePaths: ['/in/image-tab.png'] });

      await chooseSource(sceneSource({ reference_images: ['/in/a.png', '/in/b.png'] }));

      expect(draft.state).toMatchObject({ extendReferencePaths: ['/in/a.png', '/in/b.png'], referenceImagePaths: ['/in/image-tab.png'], videoReferencePaths: [] });
      expect(text('[data-section="images"] .inspector-summary')).toContain('2 references');
      expect(sectionText()).toContain('<Picture 1>');
      expect(sectionText()).toContain('<Picture 2>');
      expect(sectionText()).not.toContain('Reference 1');
    });

    it('sends the Extend rows as `reference`, in order, and never the Image tab\'s or New\'s', async () => {
      await mountReferencesExtend();
      draft.patch({ referenceImagePaths: ['/in/image-tab.png'], videoReferencePaths: ['/in/new.png'] });
      await chooseSource(sceneSource({ reference_images: ['/in/a.png', '/in/b.png'] }));

      const form = await submit();

      expect(form?.getAll('reference')).toEqual(['/in/a.png', '/in/b.png']);
    });

    it('shows no section on a model without references, and keeps the list', async () => {
      await mountExtend();
      draft.patch({ extendReferencePaths: ['/in/a.png'] });
      await chooseSource(sceneSource());
      await settle();

      expect(target.querySelector('[data-section="images"]')).toBeNull();
      expect(draft.state.extendReferencePaths).toEqual(['/in/a.png']);
      expect((await submit())?.has('reference')).toBe(false);
    });

    it('keeps references the user added, an upload included, when another source is chosen', async () => {
      await mountReferencesExtend();
      await chooseSource(sceneSource({ reference_images: ['/in/a.png'] }));
      draft.update('extendReferencePaths', ['']);
      heldUploads.setReferencesOf('extend', [png('mine.png')]);
      await settle();

      await chooseSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png'] }), OTHER);

      expect(draft.state.extendReferencePaths).toEqual(['']);
      expect((await submit())?.getAll('reference').map((value) => (value as File).name)).toEqual(['mine.png']);
    });

    it('a prefill that opens Extend leaves New\'s list and its held uploads, and sends none of them', async () => {
      draft.update('workflow', 'txt2vid');
      draft.patch({ videoReferencePaths: ['', '/in/old.png'] });
      heldUploads.setReferencesOf('video', [png('old.png'), null]);

      await mountReferencesExtend({ workflow: 'extend', source_video: SOURCE });
      expect(draft.state.extendReferencePaths).toEqual([]);
      expect(heldUploads.extendReferences).toEqual([]);
      expect(draft.state.videoReferencePaths).toEqual(['', '/in/old.png']);
      expect(heldUploads.videoReferences.map((held) => held?.name ?? null)).toEqual(['old.png', null]);

      await chooseSource(sceneSource());
      expect((await submit())?.has('reference')).toBe(false);
    });

    it('a prefill that opens Extend drops the uploads held for Extend\'s old rows', async () => {
      draft.update('workflow', 'txt2vid');
      draft.patch({ extendReferencePaths: ['', '/in/old.png'] });
      heldUploads.setReferencesOf('extend', [png('old.png'), null]);

      await mountReferencesExtend({ workflow: 'extend', source_video: SOURCE });

      expect(draft.state.extendReferencePaths).toEqual([]);
      expect(heldUploads.extendReferences).toEqual([]);
    });
  });

  describe('a prompt sent from the Prompts page', () => {
    it('queues the run once the saved source has been checked', async () => {
      extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource());
      draft.update('workflow', 'extend');
      draft.update('extendSourcePath', SOURCE);
      requestPromptRun({ path: '/server/prompts.yaml', optionId: 'portrait:1' });
      await mountExtend();
      await settle();

      expect(workspaceApiMocks.submitGenerate).toHaveBeenCalledTimes(1);
      const form = workspaceApiMocks.submitGenerate.mock.calls[0][0] as FormData;
      expect(form.get('source_video')).toBe(SOURCE);
      expect(form.getAll('prompt_option_id')).toEqual(['portrait:1']);
    });

    it('refuses the run with a reason when no source is chosen', async () => {
      requestPromptRun({ path: '/server/prompts.yaml', optionId: 'portrait:1' });
      await mountExtend();
      await settle();

      expect(workspaceApiMocks.submitGenerate).not.toHaveBeenCalled();
      expect(toasts.map((toast) => toast.message)).toContain('Choose a video to extend.');
    });
  });
});
