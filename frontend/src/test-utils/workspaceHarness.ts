// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount } from '../../node_modules/svelte/src/index-client.js';
import { expect, vi } from 'vitest';

import WorkspacePage from '../features/workspace/WorkspacePage.svelte';
import { firstRun } from '../features/workspace/firstRun.svelte';
import { memoryCheck } from '$lib/state/memoryCheck.svelte';
import { INPUT_DEBOUNCE_MS } from '$lib/state/debounce';
import { downloadStore } from '$lib/state/downloads.svelte';
import { draft } from '$lib/state/draft.svelte';
import { extendInspection } from '$lib/state/extendInspection.svelte';
import type { sceneSource } from '$lib/state/extend.fixtures';
import { galleryStore } from '$lib/state/gallery.svelte';
import { jobStore } from '$lib/state/job.svelte';
import { workspaceMemory } from '$lib/state/pageMemory';
import { heldUploads } from '$lib/state/heldUploads.svelte';
import { pendingTriggers } from '$lib/state/loraTriggers.svelte';
import { toasts } from '$lib/state/toasts.svelte';
import { voicesStore } from '$lib/state/voices.svelte';
import { memoryUploadStore } from '$lib/state/uploadStore';
import type { WorkspaceContext } from '$lib/types';
import { makeGalleryPage } from './workspace';
import {
  browseApiMocks, configApiMocks, discoverApiMocks, enhanceApiMocks, extendApiMocks, galleryApiMocks, layoutProbe, modelApiMocks,
  EMPTY_JOB_PLAN, memoryApiMocks, presetApiMocks, promptFileApiMocks, recentPromptsApiMocks, voiceApiMocks, workspaceApiMocks,
} from './workspaceMocks';

// The timer that is real while a test fakes the debounce timers.
const realSetTimeout = globalThis.setTimeout;

/** Return every store and API mock to its starting state: empty stores, no server-side queue, one gallery page. */
export function resetWorkspaceTest(): void {
  layoutProbe.compact = false;
  layoutProbe.coarse = false;
  layoutProbe.tall = false;
  localStorage.clear();
  sessionStorage.clear();
  draft.reset();
  heldUploads.useStore(memoryUploadStore());
  workspaceMemory.forget();
  extendInspection.reset();
  memoryCheck.watch(null);
  galleryStore.reset();
  jobStore.clearJob();
  downloadStore.reset();
  pendingTriggers.reset();
  for (const mock of Object.values(discoverApiMocks)) mock.mockReset();
  discoverApiMocks.getCurated.mockImplementation(async (model) => ({ family: model.family, size: null, version: null, hf_enabled: false, entries: [] }));
  for (const mock of Object.values(presetApiMocks)) mock.mockReset();
  presetApiMocks.listPresets.mockResolvedValue([]);
  for (const mock of Object.values(voiceApiMocks)) mock.mockReset();
  voiceApiMocks.listVoices.mockResolvedValue([]);
  voiceApiMocks.getDesignState.mockResolvedValue({ batches: [], unpicked: 0 });
  voicesStore.reset();
  firstRun.reset();
  configApiMocks.updateConfig.mockClear();
  workspaceApiMocks.skipFirstRun.mockClear();
  modelApiMocks.getDownloads.mockReset();
  modelApiMocks.getDownloads.mockResolvedValue({ items: [] });
  modelApiMocks.deleteLora.mockReset();
  modelApiMocks.getDownloadPlan.mockReset();
  modelApiMocks.getDownloadPlan.mockResolvedValue({ label: 'Fast enhancer model', parts: [], total_bytes: 0, space: null, unchecked: false, licences: [] });
  toasts.splice(0, toasts.length);
  for (const mock of [
    workspaceApiMocks.getWorkspaceContext, workspaceApiMocks.getWorkspaceCoreContext, workspaceApiMocks.submitGenerate, workspaceApiMocks.planGenerate, workspaceApiMocks.getJobSnapshot,
    galleryApiMocks.getGallery, workspaceApiMocks.parseUrlPrefill, workspaceApiMocks.checkReferencePaths, workspaceApiMocks.listJobs, browseApiMocks.listDirectory, browseApiMocks.browsePlaces,
    promptFileApiMocks.inspectPromptFile, promptFileApiMocks.writePromptFile, promptFileApiMocks.appendPromptEntry, promptFileApiMocks.createPromptFile, extendApiMocks.inspectExtendSource, enhanceApiMocks.enhancePrompt,
    memoryApiMocks.checkMemory, galleryApiMocks.getGalleryAssets, galleryApiMocks.deleteAssets, galleryApiMocks.moveAssets, galleryApiMocks.setStarred, galleryApiMocks.submitHdr,
  ]) mock.mockReset();
  recentPromptsApiMocks.getRecentPrompts.mockReset();
  recentPromptsApiMocks.getRecentPrompts.mockResolvedValue({ entries: [] });
  recentPromptsApiMocks.clearRecentPrompts.mockReset();
  workspaceApiMocks.clearQueue.mockClear();
  workspaceApiMocks.cancelJob.mockClear();
  workspaceApiMocks.planGenerate.mockResolvedValue(EMPTY_JOB_PLAN);
  workspaceApiMocks.listJobs.mockResolvedValue({ active_job: null, queued_jobs: [] });
  workspaceApiMocks.parseUrlPrefill.mockReturnValue({});
  workspaceApiMocks.checkReferencePaths.mockResolvedValue([]);
  galleryApiMocks.getGallery.mockResolvedValue(makeGalleryPage());
}

/** Append a fresh host element for a page to the document. */
export function createHost(): HTMLDivElement {
  const host = document.createElement('div');
  document.body.appendChild(host);
  return host;
}

/** Mount the Workspace page on *target* once *context* is the server's answer; the caller keeps the handle to unmount it. */
export async function mountWorkspacePage(context: WorkspaceContext, target: HTMLElement): Promise<Record<string, unknown>> {
  workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(context);
  const app = flushSync(() => mount(WorkspacePage, { target }));
  await settle();
  return app;
}

/** Let pending promises, timers and effects run. */
export async function settle(): Promise<void> {
  await new Promise((resolve) => realSetTimeout(resolve, 0));
  await new Promise((resolve) => realSetTimeout(resolve, 0));
  await Promise.resolve();
  await Promise.resolve();
  flushSync();
}

/** Fake the timers the input debounce waits on, so a test steps past it without sleeping; `vi.useRealTimers()` ends it. */
export function fakeDebounceTimers(): void {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
}

/** Step past the input debounce of the memory check and the source check; needs `fakeDebounceTimers`. */
export async function waitDebounce(): Promise<void> {
  await vi.advanceTimersByTimeAsync(INPUT_DEBOUNCE_MS);
  await settle();
}

/** Answer the open confirmation dialog. */
export async function answerConfirm(confirmed: boolean): Promise<void> {
  const action = confirmed ? 'confirm' : 'cancel';
  (document.querySelector(`[role="alertdialog"] [data-action="${action}"]`) as HTMLButtonElement).click();
  await settle();
}

/** Pick prompt-file prompts through the Choose prompts dialog and confirm. */
export async function choosePrompts(container: ParentNode, ids: string[]): Promise<void> {
  (container.querySelector('[data-action="choose-prompts"]') as HTMLButtonElement).click();
  await settle();
  const chooser = document.querySelector('[data-testid="prompt-chooser"]') as HTMLElement;
  for (const box of Array.from(chooser.querySelectorAll<HTMLInputElement>('input[type="checkbox"]'))) {
    if (box.checked !== ids.includes(box.value)) box.click();
  }
  await settle();
  (document.querySelector('[data-action="confirm-prompts"]') as HTMLButtonElement).click();
  await settle();
}

/** Expect every rendered label to point at a control. */
export function expectRenderedLabelsToResolveControls(container: ParentNode): void {
  const explicitLabels = Array.from(container.querySelectorAll('label[for]')) as HTMLLabelElement[];
  expect(explicitLabels.length).toBeGreaterThan(0);
  for (const label of explicitLabels) {
    const control = label.control ?? container.querySelector(`[id="${label.htmlFor}"]`);
    expect(
      control,
      `Expected label "${label.textContent?.trim() ?? label.htmlFor}" to resolve control "${label.htmlFor}"`
    ).not.toBeNull();
  }

  const wrappedLabels = Array.from(container.querySelectorAll('label:not([for])')) as HTMLLabelElement[];
  for (const label of wrappedLabels) {
    expect(
      label.querySelector('input, select, textarea'),
      `Expected wrapped label "${label.textContent?.trim() ?? '(unnamed label)'}" to contain a control`
    ).not.toBeNull();
  }
}

export const field = (id: string) => document.querySelector(`#${id}`) as HTMLTextAreaElement;

/** Type *value* into the field with that id. */
export function type(id: string, value: string): void {
  const el = field(id);
  el.value = value;
  el.dispatchEvent(new Event('input', { bubbles: true }));
}

/** Open the Enhance popover and return its Enhance button. */
export async function openEnhanceRun(): Promise<HTMLButtonElement> {
  (document.querySelector('#ws-enhance-toggle') as HTMLButtonElement).click();
  await settle();
  return document.querySelector('#ws-enhance-run') as HTMLButtonElement;
}

/** Enhance with the current settings through the popover. */
export async function runEnhance(): Promise<void> {
  (await openEnhanceRun()).click();
  await settle();
}

/** Make the next source check wait until the returned function is called with the server's answer. */
export function holdInspection(): (info: ReturnType<typeof sceneSource>) => void {
  let release: (info: ReturnType<typeof sceneSource>) => void = () => undefined;
  extendApiMocks.inspectExtendSource.mockReturnValue(new Promise((resolve) => { release = resolve; }));
  return (info) => release(info);
}

/** Replace the clipboard with a spy and return it. */
export function mockClipboard(): ReturnType<typeof vi.fn<(text: string) => Promise<void>>> {
  const writeText = vi.fn<(text: string) => Promise<void>>(async () => undefined);
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  return writeText;
}

/** Dispatch a keydown from *from* and return it. */
export function pressKey(key: string, init: KeyboardEventInit = {}, from: EventTarget = document): KeyboardEvent {
  const event = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });
  from.dispatchEvent(event);
  return event;
}

/** Submit the page's form and return what Generate sent. */
export async function submitForm(target: ParentNode): Promise<FormData> {
  target.querySelector('form')!.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
  await settle();
  const [submitted] = workspaceApiMocks.submitGenerate.mock.calls.at(-1) ?? [];
  return submitted as FormData;
}

/** The slots of the Images section a test can fill. */
export type AddKind = 'start' | 'reference' | 'last';

// The slot rows of the Images section by kind: the start image (the first frame in Video), the empty reference row, the last frame.
const SLOT_IDS: Record<AddKind, string> = { start: 'ws-image', reference: 'ws-ref-add', last: 'ws-end-image' };

/** Open the server browser from a slot's Browse button in the Images section (choose in it with `chooseInBrowser`). */
export async function chooseSource(container: ParentNode, kind: AddKind): Promise<void> {
  flushSync(() => (container.querySelector(`#${SLOT_IDS[kind]}-browse`) as HTMLButtonElement).click());
  await settle();
}

/** Pick files for a slot through its file input, as its Upload button does. */
export async function addFiles(container: ParentNode, kind: AddKind, ...files: File[]): Promise<void> {
  const input = container.querySelector(`#${SLOT_IDS[kind]}-file`) as HTMLInputElement;
  Object.defineProperty(input, 'files', { configurable: true, value: files });
  input.dispatchEvent(new Event('change', { bubbles: true }));
  await settle();
}

/** Fire a drag event carrying *files* at *node*. */
export function dragFiles(node: Element, type: 'dragover' | 'drop' | 'dragleave', files: File[] = []): Event {
  const event = new Event(type, { bubbles: true, cancelable: true });
  Object.defineProperty(event, 'dataTransfer', { value: { types: ['Files'], files, dropEffect: 'none' } });
  node.dispatchEvent(event);
  return event;
}
