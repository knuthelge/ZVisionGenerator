// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '$lib/api/client';
import { draft } from '$lib/state/draft.svelte';
import { heldUploads } from '$lib/state/heldUploads.svelte';
import { downloadStore } from '$lib/state/downloads.svelte';
import { workspaceMemory } from '$lib/state/pageMemory';
import { requestJobSettings } from '$lib/state/pendingJobSettings.svelte';
import { toasts } from '$lib/state/toasts.svelte';
import type { EnhanceFrame, SettingsPreset, JobContext, JobMemory, WorkspaceContext, GalleryAsset } from '$lib/types';

import WorkspacePage from './WorkspacePage.svelte';
import { placesFor } from '../../test-utils/pathBrowser';
import { pickOption } from '../../test-utils/select';
import { FLUX_LICENCE, MATTE_LICENCE, makeAsset, makeContext, makeGalleryPage, makeIdeogramDefaults, makeImageDefaults, makeVideoDefaults, makeExtendModelsContext, withVideoEnhancer, EMPTY_AUDIO_MATRIX } from '../../test-utils/workspace';
import { createHost, fakeDebounceTimers, mountWorkspacePage, pressKey, resetWorkspaceTest, settle, submitForm, waitDebounce } from '../../test-utils/workspaceHarness';
import { sceneSource } from '$lib/state/extend.fixtures';
import { browseApiMocks, configApiMocks, enhanceApiMocks, extendApiMocks, galleryApiMocks, layoutProbe, modelApiMocks, presetApiMocks, memoryApiMocks, workspaceApiMocks } from '../../test-utils/workspaceMocks';
import { lowMemoryClip, memoryChain, memoryRow, singleMemory, withChain } from '../../test-utils/memory';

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

// jsdom decodes no pictures: every upload reads as 800×600, which the memory check judges at its real size, and a file on the server is sent by its path.
const pictureReads = vi.hoisted(() => ({ ready: true }));
vi.mock('$lib/state/referenceSizes.svelte', () => ({
  referenceSizes: {
    of: (rows: readonly { path: string; file: File | null }[]) => ({
      sizes: rows.filter((row) => row.file).map(() => ({ width: 800, height: 600 })),
      paths: rows.filter((row) => !row.file && row.path !== '').map((row) => row.path),
      ready: pictureReads.ready,
    }),
  },
}));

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

// Auto chain, on a machine that can extend: the row, its plan, the tag that shows how the job will run, the Low memory flip and the submit.

const tag = () => target.querySelector('[data-testid="memory-tag"]');
const tagWord = () => tag()?.querySelector('[data-status]')?.textContent?.replace('Memory:', '').trim();
const value = () => target.querySelector('[data-testid="chain-value"]');
const hint = () => target.querySelector('[data-testid="chain-hint"]');
const chainSwitch = () => target.querySelector<HTMLInputElement>('input[type="checkbox"][aria-label="Auto chain"]');
const timeNote = () => target.querySelector('[data-testid="clip-time-note"], [data-testid="extend-time-note"]');
const notes = () => Array.from(tag()?.querySelectorAll('[data-testid="memory-note"]') ?? []).map((note) => note.textContent);
const requests = () => memoryApiMocks.checkMemory.mock.calls.map((call) => call[0]);

/** H3's answer: one level; Too large as one clip, made in `parts` of one part that fits. */
function h3Answer(over: Partial<JobMemory> = {}, status: 'fits' | 'tight' | 'too_large' = 'too_large', chain: ReturnType<typeof memoryChain> | null | undefined = status === 'too_large' ? memoryChain(5, 97) : undefined): JobMemory {
  const base = singleMemory(status, { title: 'Memory for this clip', ...over });
  // A row that is not Too large carries no `chain` key unless the test names one (a job over the Longest part).
  base.rows = [chain === undefined ? base.rows[0] : withChain(base.rows[0], chain)];
  return base;
}

/** LTX's answer: Low memory Off is Too large and made in 5 parts at its own level (`offParts`, else it cannot be split), On is `on`. */
function ltxAnswer(current: 'on' | 'off', on: 'fits' | 'tight' | 'too_large' = 'fits', offParts = true, overrides: Partial<JobMemory> = {}): JobMemory {
  return lowMemoryClip(current, {
    off: withChain(memoryRow('off', 'too_large', 14, 40), offParts ? memoryChain(5, 41) : null),
    on: on === 'too_large' ? withChain(memoryRow('on', 'too_large', 12, 30), memoryChain(3, 57)) : memoryRow('on', on, 8, 20),
  }, overrides);
}

function extendContext(): WorkspaceContext {
  return makeExtendModelsContext();
}

/** The extend context with H3's Extend step (17 frames at 24 fps), the grid the Longest part rounds up on. */
function h3StepContext(): WorkspaceContext {
  const context = makeExtendModelsContext();
  context.video_model_defaults!.h3 = { ...context.video_model_defaults!.h3, extend_frame_step: 17 };
  return context;
}

async function mountKind(kind: 'new' | 'extend', model = 'h3', context: WorkspaceContext = extendContext()): Promise<void> {
  workspaceApiMocks.getWorkspaceCoreContext.mockResolvedValue(context);
  draft.update('workflow', kind === 'new' ? 'txt2vid' : 'extend');
  draft.update('model', model);
  if (kind === 'extend') {
    extendApiMocks.inspectExtendSource.mockResolvedValue(sceneSource({ path: '/out/walk.mp4' }));
    draft.patch({ extendSourcePath: '/out/walk.mp4', extendFrames: 48 });
  }
  fakeDebounceTimers();
  app = flushSync(() => mount(WorkspacePage, { target }));
  await settle();
  await waitDebounce();
}

async function setSwitch(on: boolean): Promise<void> {
  const input = chainSwitch()!;
  if (input.checked !== on) input.click();
  await settle();
}

describe('Auto chain: the row', () => {
  it.each(['new', 'extend'] as const)('is always there in %s where the model can extend, off by default, with nothing new beside it', async (kind) => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());

    await mountKind(kind);

    expect(chainSwitch()).not.toBeNull();
    expect(chainSwitch()!.checked).toBe(false);
    expect(chainSwitch()!.disabled).toBe(false);
    expect(value()).toBeNull();
    expect(hint()).toBeNull();
    expect(chainSwitch()!.closest('label')?.getAttribute('title')).toBe('When a video is too large to make in one go, or longer than Longest part, make it in parts, each continuing the last.');
    expect(target.querySelectorAll('input[name="auto_chain"]')).toHaveLength(0);  // the form's field is set from the switch at submit, not by the inputs
  });

  it('is not offered for a model that cannot extend', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());

    await mountKind('new', 'wan');

    expect(chainSwitch()).toBeNull();
  });

  it('is not offered where the machine lists no Extend kind', async () => {
    const context = makeExtendModelsContext();
    context.workflow_contract.values = context.workflow_contract.values.filter((workflow) => workflow !== 'extend');
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());

    await mountKind('new', 'h3', context);

    expect(chainSwitch()).toBeNull();
  });

  it('reads One clip, with no hint, for a job that fits, and keeps the time note', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ expected_seconds: 780 }, 'fits'));
    await mountKind('new');

    await setSwitch(true);

    expect(value()?.textContent).toBe('One clip');
    expect(hint()).toBeNull();
    expect(timeNote()?.textContent).toBe('About 13 min (estimated).');
  });

  it('reads N parts and drops the time note, which a job made in parts does not have', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ expected_seconds: 1900 }));
    await mountKind('new');
    expect(timeNote()?.textContent).toBe('About 32 min (estimated).');

    await setSwitch(true);

    expect(value()?.textContent).toBe('5 parts');
    expect(value()?.classList.contains('accent')).toBe(true);
    expect(hint()).toBeNull();
    expect(timeNote()).toBeNull();
    expect(chainSwitch()!.getAttribute('aria-describedby')).toBeNull();

    await setSwitch(false);

    expect(timeNote()?.textContent).toBe('About 32 min (estimated).');
  });

  it('says why a Too large job runs as one clip', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ parts_reason: 'end_image' }, 'too_large', null));
    await mountKind('new');

    await setSwitch(true);

    expect(value()?.textContent).toBe('One clip');
    expect(hint()?.textContent).toBe('A clip with a last frame can’t be made in parts, so this runs as one clip.');
  });

  it('plans an extension from its new seconds', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(4, 40)));
    await mountKind('extend');

    await setSwitch(true);

    expect(value()?.textContent).toBe('4 parts');
    expect(hint()).toBeNull();
    expect(target.querySelector('[data-testid="extend-total"]')!.compareDocumentPosition(chainSwitch()!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('dims the value while the answer is the previous model\'s, with the same text', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3');
    await setSwitch(true);
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 97)));

    draft.update('model', 'ltx-8');
    await settle();

    expect(value()?.getAttribute('aria-busy')).toBe('true');
    expect(value()?.textContent).toBe('5 parts');
    await waitDebounce();
    expect(value()?.hasAttribute('aria-busy')).toBe(false);
    expect(value()?.textContent).toBe('3 parts');
  });

  it('shows N parts in the Sampling summary only while chaining', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    const sampling = () => Array.from(target.querySelectorAll('.inspector-summary')).map((node) => node.textContent ?? '').find((text) => text.includes('steps')) ?? '';
    expect(sampling()).not.toContain('parts');

    await setSwitch(true);

    expect(sampling()).toMatch(/steps · 5 parts/);
    await setSwitch(false);
    expect(sampling()).not.toContain('parts');
  });

  it('marks the row changed once it is on, and puts it back with its reset', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    const row = () => chainSwitch()!.closest<HTMLElement>('.inspector-row')!;
    expect(row().dataset.changed).toBe('false');

    await setSwitch(true);
    expect(row().dataset.changed).toBe('true');
    row().querySelector<HTMLButtonElement>('.inspector-reset')!.click();
    await settle();

    expect(draft.state.autoChain).toBe(false);
    expect(chainSwitch()!.checked).toBe(false);
  });
});

describe('Auto chain: the memory tag', () => {
  it('says Fits · N parts while chaining, titles the popover for one part and names the count', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97, 'fits')));
    await mountKind('new');
    expect(tagWord()).toBe('Too large');

    await setSwitch(true);

    expect(tagWord()).toBe('Fits · 5 parts');
    expect(tag()?.querySelector('[data-testid="memory-title"]')?.textContent).toBe('Memory for one part of this clip');
    expect(notes()).toEqual(['Made in 5 parts with Auto chain. The table shows the largest part.']);
    expect(tag()?.querySelector('[data-status]')?.getAttribute('data-status')).toBe('fits');
  });

  it('points at the switch while it is off and the job could be split, and nowhere else', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');

    expect(tagWord()).toBe('Too large');
    expect(notes()).toEqual(['Turn on Auto chain to make it in 5 parts.']);
    await setSwitch(true);
    await setSwitch(false);
    expect(notes()).toEqual(['Turn on Auto chain to make it in 5 parts.']);
  });

  it('adds no note for a job that fits or one that cannot be split, switch off', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'fits'));
    await mountKind('new');
    expect(notes()).toEqual([]);
  });

  it('shows the Too large verdict as it is while the job cannot be split, even with the switch on', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ parts_reason: 'end_image' }, 'too_large', null));
    await mountKind('new');

    await setSwitch(true);

    expect(tagWord()).toBe('Too large');
    expect(notes()).toEqual([]);
  });

  it('asks the same question with the switch on and off', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    const asked = requests().length;

    await setSwitch(true);
    await waitDebounce();
    await setSwitch(false);
    await waitDebounce();

    expect(requests()).toHaveLength(asked);
    expect(JSON.stringify(requests())).not.toContain('chain');
  });

  it('sends end_image when a last frame goes with the clip', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    expect(requests().at(-1)).not.toHaveProperty('end_image');

    draft.patch({ firstFramePath: '/in/a.png', endImagePath: '/in/b.png' });
    await settle();
    await waitDebounce();

    expect(requests().at(-1)).toMatchObject({ end_image: true });
  });
});

describe('Auto chain: Low memory on LTX', () => {
  it('chains at the form\'s Low memory level even when Low memory on would fit, and does not touch the form', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(ltxAnswer('off'));
    draft.update('lowMemory', false);
    await mountKind('new', 'ltx-8');
    const asked = requests().length;
    expect(tagWord()).toBe('Too large');

    await setSwitch(true);

    expect(draft.state.lowMemory).toBe(false);
    expect(target.querySelector<HTMLInputElement>('#ws-low-memory')!.checked).toBe(false);
    expect(tagWord()).toBe('Fits · 5 parts');
    expect(value()?.textContent).toBe('5 parts');
    await waitDebounce();
    expect(requests()).toHaveLength(asked);
  });

  it('says to turn Low memory on when only Low memory on has parts that fit, and leaves the tag as it is', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(ltxAnswer('off', 'fits', false, { parts_reason: 'low_memory' }));
    draft.update('lowMemory', false);
    await mountKind('new', 'ltx-8');

    await setSwitch(true);

    expect(value()?.textContent).toBe('One clip');
    expect(hint()?.textContent).toBe('Turn on Low memory to make it fit.');
    expect(tagWord()).toBe('Too large');
    expect(draft.state.lowMemory).toBe(false);
  });

  it('chains at the row\'s level when Low memory on does not avoid Too large', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(ltxAnswer('off', 'too_large'));
    draft.update('lowMemory', false);
    await mountKind('new', 'ltx-8');

    await setSwitch(true);

    expect(value()?.textContent).toBe('5 parts');
    expect(tagWord()).toBe('Fits · 5 parts');
  });

  it.each([
    ['the job fits with Low memory off', lowMemoryClip('off', { off: memoryRow('off', 'fits', 8, 20), on: memoryRow('on', 'fits', 6, 18) })],
    ['the job is tight with Low memory off', lowMemoryClip('off', { off: memoryRow('off', 'tight', 9, 20), on: memoryRow('on', 'fits', 6, 18) })],
  ])('reads One clip with no hint when %s', async (_name, answer) => {
    memoryApiMocks.checkMemory.mockResolvedValue(answer);
    draft.update('lowMemory', false);
    await mountKind('new', 'ltx-8');

    await setSwitch(true);

    expect(value()?.textContent).toBe('One clip');
    expect(hint()).toBeNull();
    expect(draft.state.lowMemory).toBe(false);
  });

  it('never touches Low memory for H3, which has no such choice', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3');
    const before = draft.state.lowMemory;

    await setSwitch(true);

    expect(draft.state.lowMemory).toBe(before);
    expect(value()?.textContent).toBe('5 parts');
  });
});

describe('Auto chain: Generate', () => {
  async function generate(): Promise<FormData> {
    (target.querySelector('#ws-scene') as HTMLTextAreaElement | null)?.dispatchEvent(new Event('input', { bubbles: true }));
    draft.update('scene', 'A harbour.');
    await settle();
    return submitForm(target);
  }

  it('sends the switch alone for a New job the page shows made in parts: the server makes the plan', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 158)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new');
    await setSwitch(true);

    const form = await generate();

    expect(form.getAll('auto_chain')).toEqual(['true']);
    expect([form.has('parts'), form.has('first_frames')]).toEqual([false, false]);
    expect(form.get('frames')).toBe(String(draft.state.frameCount));
  });

  it('sends the switch alone for an extension the page shows made in parts', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(3, 56)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('extend');
    await setSwitch(true);

    const form = await generate();

    expect(form.getAll('auto_chain')).toEqual(['true']);
    expect([form.has('parts'), form.has('first_frames')]).toEqual([false, false]);
  });

  it('sends the switch alone while it is on and the job runs as one clip', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'fits'));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new');
    await setSwitch(true);

    const form = await generate();

    expect(form.getAll('auto_chain')).toEqual(['true']);
    expect([form.has('parts'), form.has('first_frames')]).toEqual([false, false]);
  });

  it('sends no switch while it is off, however large the job is: an absent field is off', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new');

    const form = await generate();

    expect([form.has('auto_chain'), form.has('parts'), form.has('first_frames')]).toEqual([false, false, false]);
  });

  it('sends none of it for a model that cannot extend', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new', 'wan');

    const form = await generate();

    expect([form.has('auto_chain'), form.has('parts'), form.has('first_frames')]).toEqual([false, false, false]);
  });

  it('sends the switch while a newer answer is still on its way, as it does with none', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 158)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new');
    await setSwitch(true);
    memoryApiMocks.checkMemory.mockImplementation(() => new Promise<JobMemory | null>(() => undefined));
    draft.update('frameCount', draft.state.frameCount + 24);
    await settle();
    await waitDebounce();

    const form = await generate();

    expect(form.getAll('auto_chain')).toEqual(['true']);
    expect(form.has('parts')).toBe(false);
  });
});

describe('Auto chain: Enhance', () => {
  it('writes for part 1 while the job is made in parts', async () => {
    enhanceApiMocks.enhancePrompt.mockResolvedValue();
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97)));
    draft.update('scene', 'A harbour.');
    draft.update('prompt', 'A man walks.');
    const context = withVideoEnhancer(extendContext());
    await mountKind('new', 'h3', context);
    await setSwitch(true);

    pressKey('e', { ctrlKey: true }, target.querySelector('#ws-prompt') as HTMLTextAreaElement);
    await settle();

    const body = enhanceApiMocks.enhancePrompt.mock.calls[0]?.[0] as { context: Record<string, unknown> };
    expect(body.context.frames).toBe(97);
  });

  it('writes for the whole length while the job is made in one go', async () => {
    enhanceApiMocks.enhancePrompt.mockResolvedValue();
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97)));
    draft.update('scene', 'A harbour.');
    draft.update('prompt', 'A man walks.');
    await mountKind('new', 'h3', withVideoEnhancer(extendContext()));

    pressKey('e', { ctrlKey: true }, target.querySelector('#ws-prompt') as HTMLTextAreaElement);
    await settle();

    const body = enhanceApiMocks.enhancePrompt.mock.calls[0]?.[0] as { context: Record<string, unknown> };
    expect(body.context.frames).toBe(draft.state.frameCount);
  });
});

describe('Auto chain: the phone', () => {
  const chip = (key: string) => target.querySelector<HTMLButtonElement>(`[data-chip="${key}"]`);
  const chipText = (key: string) => chip(key)?.querySelector('.setchip-v')?.textContent;
  const popover = () => target.querySelector<HTMLElement>('[data-testid="setting-popover"]');
  const allMark = () => target.querySelector('[aria-label="All settings"] .setchip-warn');

  beforeEach(() => {
    layoutProbe.compact = true;
    Element.prototype.animate = vi.fn(() => ({ cancel: vi.fn(), finished: Promise.resolve(), onfinish: null })) as unknown as Element['animate'];
  });

  afterEach(() => {
    layoutProbe.compact = false;
    delete (Element.prototype as Partial<Element>).animate;
  });

  it('names the parts on the Length chip, in the accent, only while chaining', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    expect(chipText('seconds')).toMatch(/^[\d.]+ s$/);
    expect(chip('seconds')!.querySelector('.setchip-warn')).toBeNull();

    draft.update('autoChain', true);
    await settle();

    expect(chipText('seconds')).toMatch(/^[\d.]+ s · 5 parts$/);
    expect(chip('seconds')!.querySelector('.setchip-v')!.classList.contains('on')).toBe(true);
  });

  it('names the parts of an extension as +seconds', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(4, 40)));
    await mountKind('extend');

    draft.update('autoChain', true);
    await settle();

    expect(chipText('extendSeconds')).toMatch(/^\+[\d.]+ s · 4 parts$/);
  });

  it('warns on All while the job is Too large, and not while a part fits', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97, 'fits')));
    await mountKind('new');
    expect(allMark()).not.toBeNull();

    draft.update('autoChain', true);
    await settle();
    expect(allMark()).toBeNull();

    draft.update('autoChain', false);
    await settle();
    expect(allMark()).not.toBeNull();
  });

  it('puts the switch and the plan in the Length sheet, after the frames and the time, with no time line once it chains', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ expected_seconds: 1900 }));
    await mountKind('new');
    chip('seconds')!.click();
    await settle();

    const sheetSwitch = () => popover()!.querySelector<HTMLInputElement>('input[aria-label="Auto chain"]')!;
    expect(sheetSwitch()).not.toBeNull();
    expect(sheetSwitch().checked).toBe(false);
    expect(popover()!.textContent).not.toContain('Made in');
    const timeLine = Array.from(popover()!.querySelectorAll('.ui-help')).find((line) => line.textContent === 'About 32 min (estimated).')!;

    sheetSwitch().click();
    await settle();

    expect(draft.state.autoChain).toBe(true);
    expect(popover()!.querySelector('.pop-plan')?.textContent).toBe('5 parts');
    expect(popover()!.querySelector('#pop-chain-hint')).toBeNull();
    expect(popover()!.querySelector('.pop-live')?.getAttribute('aria-live')).toBe('polite');
    // A job made in parts has no time estimate.
    expect(Array.from(popover()!.querySelectorAll('.ui-help')).some((line) => line.textContent === 'About 32 min (estimated).')).toBe(false);
    expect(timeLine.compareDocumentPosition(sheetSwitch()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(sheetSwitch().getAttribute('aria-describedby')).toBeNull();
  });

  it('has a Longest part stepper in the Length sheet while Auto chain is on, and none while it is off', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    chip('seconds')!.click();
    await settle();
    const phoneField = () => popover()!.querySelector<HTMLInputElement>('#pop-chain-part');
    expect(phoneField()).toBeNull();

    popover()!.querySelector<HTMLInputElement>('input[aria-label="Auto chain"]')!.click();
    await settle();

    expect(phoneField()).not.toBeNull();
    expect(phoneField()!.placeholder).toBe('Auto');
    const up = popover()!.querySelector<HTMLButtonElement>('#pop-chain-part ~ [data-step="up"]')!;
    up.dispatchEvent(new PointerEvent('pointerdown', { button: 0, bubbles: true }));
    up.dispatchEvent(new PointerEvent('pointerup', { button: 0, bubbles: true }));
    await settle();
    expect(draft.state.longestPart).not.toBeNull();
  });

  it('shows the cap in the Length sheet', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    draft.update('autoChain', true);
    draft.update('longestPart', 15);
    await settle();
    chip('seconds')!.click();
    await settle();

    expect(popover()!.querySelector<HTMLInputElement>('#pop-chain-part')!.value).toBe('15.58');
  });

  it('has the same row in the Extend length sheet', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(4, 40)));
    await mountKind('extend');
    chip('extendSeconds')!.click();
    await settle();

    popover()!.querySelector<HTMLInputElement>('input[aria-label="Auto chain"]')!.click();
    await settle();

    expect(popover()!.querySelector('.pop-plan')?.textContent).toBe('4 parts');
  });

  it('is reset by the Length sheet\'s Reset', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    draft.update('autoChain', true);
    await settle();
    chip('seconds')!.click();
    await settle();

    popover()!.querySelector<HTMLButtonElement>('button[aria-label="Reset"], .ui-sheet-head button')!.click();
    await settle();

    expect(draft.state.autoChain).toBe(false);
  });
});

describe('Auto chain: Longest part', () => {
  const field = () => target.querySelector<HTMLInputElement>('#ws-chain-part');
  const extendField = () => target.querySelector<HTMLInputElement>('#ws-extend-chain-part');
  const frames = (id = 'ws-chain') => target.querySelector(`[data-testid="${id}-part-frames"]`)?.textContent;

  async function type(input: HTMLInputElement, text: string): Promise<void> {
    input.value = text;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();
  }

  it('is a row under the switch only while Auto chain is on', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    expect(field()).toBeNull();

    await setSwitch(true);

    expect(field()).not.toBeNull();
    expect(field()!.placeholder).toBe('Auto');
    expect(field()!.value).toBe('');
    expect(chainSwitch()!.compareDocumentPosition(field()!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();

    await setSwitch(false);

    expect(field()).toBeNull();
  });

  it('shows the cap the typed seconds round up to, and keeps what was typed in the draft', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    await setSwitch(true);

    await type(field()!, '15');

    expect(draft.state.longestPart).toBe(15);
    expect(field()!.value).toBe('15.58');
    expect(frames()).toBe('374 frames');

    // Committing the shown cap again keeps the same number of steps.
    await type(field()!, '15.58');

    expect(field()!.value).toBe('15.58');
    expect(frames()).toBe('374 frames');
  });

  it('is emptied back to Auto', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    draft.update('autoChain', true);
    draft.update('longestPart', 10);
    await settle();

    await type(field()!, '');

    expect(draft.state.longestPart).toBeNull();
    expect(frames()).toBe('');
  });

  it('starts an arrow nudge from the shown Duration and stores two-decimal seconds', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    await setSwitch(true);
    const duration = Number((target.querySelector('#ws-duration') as HTMLInputElement).value);

    field()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true, cancelable: true }));
    await settle();

    const stored = draft.state.longestPart!;
    expect(stored).toBeGreaterThan(duration);
    expect(stored).toBe(Math.round(stored * 100) / 100);
  });

  it('sends the memory request and the submit its value only while Auto chain is on and a cap is set', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'fits', memoryChain(2, 374)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new', 'h3', h3StepContext());
    await setSwitch(true);
    expect(requests().at(-1)).not.toHaveProperty('longest_part');

    await type(field()!, '15');
    await waitDebounce();

    expect(requests().at(-1)).toMatchObject({ longest_part: 15 });
    expect(value()?.textContent).toBe('2 parts');
    expect(hint()).toBeNull();
    (target.querySelector('#ws-scene') as HTMLTextAreaElement | null)?.dispatchEvent(new Event('input', { bubbles: true }));
    draft.update('scene', 'A harbour.');
    await settle();
    expect((await submitForm(target)).getAll('longest_part')).toEqual(['15']);

    await setSwitch(false);
    await waitDebounce();

    expect(requests().at(-1)).not.toHaveProperty('longest_part');
    expect((await submitForm(target)).has('longest_part')).toBe(false);
  });

  it('sends no longest_part while Auto is empty', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'fits'));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new', 'h3', h3StepContext());
    await setSwitch(true);
    (target.querySelector('#ws-scene') as HTMLTextAreaElement | null)?.dispatchEvent(new Event('input', { bubbles: true }));
    draft.update('scene', 'A harbour.');
    await settle();

    expect((await submitForm(target)).has('longest_part')).toBe(false);
  });

  it('counts for the Auto chain row: its dot shows and its Reset clears it', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new', 'h3', h3StepContext());
    draft.update('autoChain', true);
    draft.update('longestPart', 15);
    await settle();

    const reset = target.querySelector<HTMLButtonElement>('button[aria-label="Reset Auto chain to default"]')!;
    reset.click();
    await settle();

    expect(draft.state.autoChain).toBe(false);
    expect(draft.state.longestPart).toBeNull();
  });

  it('rounds an Extend job\'s cap at the source\'s frame rate', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(4, 40)));
    await mountKind('extend', 'h3', h3StepContext());
    await setSwitch(true);

    await type(extendField()!, '5');

    expect(draft.state.longestPart).toBe(5);
    expect(requests().at(-1)).toMatchObject({ kind: 'extension' });
    expect(frames('ws-extend-chain')).toMatch(/^\d+ frames$/);
  });
});

describe('Auto chain: Load settings', () => {
  it('turns the switch on for a queued or logged job that was sent with it, in New and in Extend, and off for one sent without', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    expect(chainSwitch()!.checked).toBe(false);

    requestJobSettings({ mode: 'video', workflow: 'txt2vid', model: 'h3', prompt_source: 'inline', scene: 'A harbour.', prompt: 'waves', frames: '481', auto_chain: ['false', 'true'] });
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'txt2vid', autoChain: true });
    expect(chainSwitch()!.checked).toBe(true);

    requestJobSettings({ mode: 'video', workflow: 'extend', model: 'h3', prompt_source: 'inline', source_video: '/out/walk.mp4', extend_frames: '51', scene: 's', prompt: 'p', auto_chain: ['false', 'true'] });
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'extend', autoChain: true });
    expect(chainSwitch()!.checked).toBe(true);

    requestJobSettings({ mode: 'video', workflow: 'extend', model: 'h3', prompt_source: 'inline', source_video: '/out/walk.mp4', extend_frames: '51', scene: 's', prompt: 'p', auto_chain: 'false' });
    await settle();
    expect(draft.state).toMatchObject({ workflow: 'extend', autoChain: false });
    expect(chainSwitch()!.checked).toBe(false);
  });
});

describe('Auto chain: the list of parts', () => {
  const group = () => target.querySelector('[data-testid="parts-group"]');
  const rows = () => Array.from(target.querySelectorAll('[data-testid="part-row"]'));
  const box = (part: number) => target.querySelector<HTMLTextAreaElement>(`#ws-part-${part}`);
  const partOne = () => target.querySelector<HTMLTextAreaElement>('#ws-prompt');
  const warning = () => target.querySelector('[data-testid="part-quote-warning"]');
  const moveButton = () => target.querySelector<HTMLButtonElement>('[data-testid="move-to-part-1"]');
  const note = () => target.querySelector('#ws-parts-note');
  const submitButton = () => target.querySelector<HTMLButtonElement>('#ws-submit');

  async function type(textarea: HTMLTextAreaElement, text: string): Promise<void> {
    textarea.value = text;
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
  }

  async function generate(): Promise<FormData> {
    draft.update('scene', 'A harbour.');
    await settle();
    return submitForm(target);
  }

  it('shows Part 1 as the Action box and one box per later part while Auto chain makes the job in parts, in New and in Extend', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
    await mountKind('new');
    expect(group()).toBeNull();

    await setSwitch(true);

    expect(group()).not.toBeNull();
    expect(group()!.getAttribute('aria-label')).toBe('Parts');
    expect(rows()).toHaveLength(4);
    expect(rows()[0].contains(partOne())).toBe(true);
    expect(partOne()!.getAttribute('name')).toBe('prompt');
    expect([2, 3, 4].every((part) => box(part) !== null)).toBe(true);
    expect(box(1)).toBeNull();
    expect(box(2)!.hasAttribute('name')).toBe(false);
    expect(target.querySelector('#ws-parts-title')).toBeNull();
    await setSwitch(false);
    expect(group()).toBeNull();
    expect(partOne()).not.toBeNull();
  });

  it('shows the boxes for an extension', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(3, 40)));
    await mountKind('extend');

    await setSwitch(true);

    expect(rows()).toHaveLength(3);
  });

  it.each([
    ['one clip', async () => { memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'fits')); }],
    ['the memory answer still pending', async () => { memoryApiMocks.checkMemory.mockImplementation(() => new Promise<JobMemory | null>(() => undefined)); }],
  ] as const)('shows no list, but still sends next_part while Auto chain is on, with %s', async (_name, arrange) => {
    await arrange();
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    draft.update('nextParts', ['one', 'two']);
    await mountKind('new');
    await setSwitch(true);

    expect(group()).toBeNull();
    expect(note()).toBeNull();
    const form = await generate();

    expect(form.getAll('next_part')).toEqual(['one', 'two']);
  });

  it('sends no next_part with Auto chain off', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    draft.update('nextParts', ['one', 'two']);
    await mountKind('new');

    const form = await generate();

    expect(form.has('next_part')).toBe(false);
    expect(form.has('auto_chain')).toBe(false);
  });

  it('shows no list for a prompt file', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer());
    await mountKind('new');
    await setSwitch(true);
    expect(group()).not.toBeNull();

    draft.update('promptSource', 'file');
    await settle();

    expect(group()).toBeNull();
  });

  it('asks the memory check about a prompt file, and shows the reason it gives', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ parts_reason: 'prompt_file' }, 'too_large', null));
    await mountKind('new');
    await setSwitch(true);
    expect(requests().some((request) => request?.prompt_file === true)).toBe(false);

    draft.update('promptSource', 'file');
    await settle();
    await waitDebounce();

    expect(requests().some((request) => request?.prompt_file === true)).toBe(true);
    expect(hint()?.textContent).toBe('A prompt file runs each prompt as one clip.');
  });

  it('writes what is typed into the part, padded, and never into Part 1', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
    await mountKind('new');
    await setSwitch(true);

    await type(box(4)!, 'She leaves.');

    expect(draft.state.nextParts).toEqual(['', '', 'She leaves.']);
    expect(draft.state.prompt).toBe('');
  });

  it('sends one next_part per box up to the last filled one, trimmed, a blank between kept', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new');
    await setSwitch(true);
    draft.update('nextParts', [' She waves. ', '', 'She says "Bye."', '  ', '']);
    await settle();

    const form = await generate();

    expect(form.getAll('next_part')).toEqual(['She waves.', '', 'She says "Bye."']);
    expect(form.getAll('auto_chain')).toEqual(['true']);
  });

  it('sends the boxes of an extension too', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({ title: 'Memory for this extension' }, 'too_large', memoryChain(3, 56)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('extend');
    await setSwitch(true);
    draft.update('nextParts', ['Go on.']);
    await settle();

    const form = await generate();

    expect(form.getAll('next_part')).toEqual(['Go on.']);
  });

  it('keeps the text of boxes beyond the last part, names it on the last row and brings it back with more parts', async () => {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
    await mountKind('new', 'h3', extendContext());
    await setSwitch(true);
    draft.update('nextParts', ['', '', 'He says "Hi."']);
    await settle();

    expect(rows()).toHaveLength(3);
    expect(target.querySelectorAll('[data-testid="part-carried"]')).toHaveLength(1);
    expect(rows()[2].querySelector('[data-testid="part-carried"]')).not.toBeNull();
    expect(draft.state.nextParts[2]).toBe('He says "Hi."');
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
    draft.update('frameCount', draft.state.frameCount + 24);
    await settle();
    await waitDebounce();

    expect(rows()).toHaveLength(4);
    expect(box(4)!.value).toBe('He says "Hi."');
    expect(target.querySelector('[data-testid="part-carried"]')).toBeNull();
  });

  describe('Clear', () => {
    const clearButton = () => target.querySelector<HTMLButtonElement>('button[aria-label^="Clear"]')!;

    it('empties the scene, Part 1 and the later parts, and Undo brings them back', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['one'] });
      await mountKind('new');
      await setSwitch(true);

      clearButton().click();
      await settle();

      expect(draft.state).toMatchObject({ scene: '', prompt: '', nextParts: [] });
      target.querySelector<HTMLButtonElement>('#ws-prompt-clear-undo')!.click();
      await settle();

      expect(draft.state).toMatchObject({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['one'] });
    });

    it('is offered for later parts alone, and names the parts only while one holds text', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
      await mountKind('new');
      await setSwitch(true);
      const plain = clearButton().getAttribute('aria-label');

      draft.update('nextParts', ['one']);
      await settle();

      expect(clearButton().getAttribute('aria-label')).not.toBe(plain);
      draft.patch({ scene: '', prompt: '' });
      await settle();
      expect(clearButton()).not.toBeNull();
    });
  });

  describe('the note above Generate', () => {
    const describedBy = () => (submitButton()?.getAttribute('aria-describedby') ?? '').split(' ');

    it('shows while Part 1 stands alone, is joined to Generate and goes once a later box has text', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
      draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
      await mountKind('new');
      expect(note()).toBeNull();

      await setSwitch(true);

      expect(note()?.closest('.settings-footer')).not.toBeNull();
      expect(describedBy()).toContain('ws-parts-note');
      await type(box(3)!, 'She leaves.');

      expect(note()).toBeNull();
      expect(describedBy()).not.toContain('ws-parts-note');
    });

    it('tells a Scene alone from a lone Part 1, and warns about a missing Scene', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
      draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
      await mountKind('new');
      await setSwitch(true);
      const lone = note()!.textContent;

      draft.update('prompt', '');
      await settle();
      const sceneOnly = note()!.textContent;
      expect(sceneOnly).not.toBe(lone);

      draft.patch({ scene: '', nextParts: ['', 'She leaves.'] });
      await settle();
      const noScene = note()!.textContent;
      expect(noScene).not.toBe(lone);
      expect(noScene).not.toBe(sceneOnly);
    });

    it('is worked out from what Generate sends: an Enhanced Part 1 and Scene count', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
      draft.patch({ scene: '', prompt: '', enhancedScene: 'A harbour.', enhancedPrompt: '', enhancedFrom: { prompt: '', scene: '', mode: 'video' } });
      await mountKind('new', 'h3', withVideoEnhancer(extendContext()));
      await setSwitch(true);

      expect(note()).not.toBeNull();
      draft.update('enhancedPrompt', 'A man walks.');
      await settle();
      draft.update('nextParts', ['', 'She leaves.']);
      await settle();

      expect(note()).toBeNull();
    });

    it('is in the composer above Generate on a phone, once, with the bar reading Part 1', async () => {
      layoutProbe.compact = true;
      Element.prototype.animate = vi.fn(() => ({ cancel: vi.fn(), finished: Promise.resolve(), onfinish: null })) as unknown as Element['animate'];
      try {
        memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(4, 97)));
        draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
        await mountKind('new');
        expect(target.querySelector('.composer-label')?.textContent).toBe('Action');

        draft.update('autoChain', true);
        await settle();

        expect(target.querySelectorAll('#ws-parts-note')).toHaveLength(1);
        expect(target.querySelector('[data-testid="composer"] #ws-parts-note')).not.toBeNull();
        expect(target.querySelector('.composer-label')?.textContent).toBe('Part 1');
        expect(target.querySelector('#ws-submit-compact')?.getAttribute('aria-describedby')).toContain('ws-parts-note');
      } finally {
        layoutProbe.compact = false;
        delete (Element.prototype as Partial<Element>).animate;
      }
    });
  });

  describe('the quote warning', () => {
    it('shows under the Scene while the list does and the Scene holds a quote, and moves the quoted sentences to the end of Part 1 on click', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'A woman. She says "We made it." A harbour.', prompt: 'She smiles.' });
      await mountKind('new');
      expect(warning()).toBeNull();

      await setSwitch(true);
      expect(warning()).not.toBeNull();
      expect(warning()!.previousElementSibling).not.toBeNull();
      moveButton()!.click();
      await settle();

      expect(draft.state.scene).toBe('A woman. A harbour.');
      expect(draft.state.prompt).toBe('She smiles. She says "We made it."');
      expect(warning()).toBeNull();
    });

    it('does nothing until it is clicked', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'She says "Hi."' });
      await mountKind('new');

      await setSwitch(true);

      expect(draft.state.scene).toBe('She says "Hi."');
      expect(draft.state.prompt).toBe('');
    });

    it('is not shown for a quote in Part 1, with no quote, or while the job is one clip', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'A woman.', prompt: 'She says "Hi."' });
      await mountKind('new');
      await setSwitch(true);
      expect(warning()).toBeNull();

      await setSwitch(false);
      draft.update('scene', 'A woman who says "Hi."');
      await settle();
      expect(warning()).toBeNull();
    });

    it('follows the Enhanced tab: its Scene is the one checked and Part 1 the one that takes the quote', async () => {
      memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(3, 121)));
      draft.patch({ scene: 'A plain scene.', prompt: 'A plain action.', enhancedScene: 'A harbour. A man says "Hi." Dusk.', enhancedPrompt: 'He walks.', enhancedFrom: { prompt: 'A plain action.', scene: 'A plain scene.', mode: 'video' } });
      await mountKind('new', 'h3', withVideoEnhancer(extendContext()));
      await setSwitch(true);
      expect(warning()).toBeNull();

      target.querySelector<HTMLElement>('#ws-tab-enhanced')!.click();
      await settle();
      expect(warning()).not.toBeNull();
      moveButton()!.click();
      await settle();

      expect(draft.state.enhancedScene).toBe('A harbour. Dusk.');
      expect(draft.state.enhancedPrompt).toBe('He walks. A man says "Hi."');
      expect(draft.state.scene).toBe('A plain scene.');
      expect(draft.state.prompt).toBe('A plain action.');
    });
  });
});

describe('Auto chain: the Enhanced part boxes', () => {
  const rows = () => Array.from(target.querySelectorAll('[data-testid="part-row"]'));
  const mine = (part: number) => target.querySelector<HTMLTextAreaElement>(`#ws-part-${part}`)!;
  const enhanced = (part: number) => target.querySelector<HTMLTextAreaElement>(`#ws-enhanced-part-${part}`)!;
  const enhancedTab = () => target.querySelector<HTMLElement>('#ws-tab-enhanced')!;
  const myTab = () => target.querySelector<HTMLElement>('#ws-tab-prompt')!;
  const requestBody = () => enhanceApiMocks.enhancePrompt.mock.calls[0]?.[0] as { next_parts?: string[]; context: Record<string, unknown> };

  /** The server's answer: a status frame, then `done` with the scene, the prompt and a text for each later part (a blank one marks a box left empty). */
  function answer(done: { scene: string; prompt: string; next_parts: string[] }): void {
    enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
      const onFrame = rest[0] as (frame: EnhanceFrame) => void;
      onFrame({ type: 'status', phase: 'generating' });
      onFrame({ type: 'done', clamped: false, ...done });
    });
  }

  async function startParts(count = 4): Promise<void> {
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(count, 97)));
    workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-1' } as JobContext);
    await mountKind('new', 'h3', withVideoEnhancer(extendContext()));
    await setSwitch(true);
  }

  async function enhance(): Promise<void> {
    pressKey('e', { ctrlKey: true }, target.querySelector('#ws-prompt') as HTMLTextAreaElement);
    await settle();
  }

  async function type(textarea: HTMLTextAreaElement, text: string): Promise<void> {
    textarea.value = text;
    textarea.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
  }

  it('sends your boxes and every part length while the plan reads parts, and none for a clip', async () => {
    answer({ scene: 'A harbour at dusk.', prompt: 'He walks.', next_parts: ['', '', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['', 'He waves.'] });
    await startParts(4);

    await enhance();

    expect(requestBody().next_parts).toEqual(['', 'He waves.']);
    expect(requestBody().context.part_seconds).toEqual([4.04, 4.04, 4.04, 4.04]);
    expect(requestBody().context.frames).toBe(97);
  });

  it('sends neither next_parts nor part_seconds for a job that runs as one clip', async () => {
    answer({ scene: '', prompt: 'He walks.', next_parts: [] });
    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97)));
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['x'] });
    await mountKind('new', 'h3', withVideoEnhancer(extendContext()));

    await enhance();

    expect(requestBody()).not.toHaveProperty('next_parts');
    expect(requestBody().context).not.toHaveProperty('part_seconds');
  });

  it('fills the Enhanced boxes from done, leaves a blank one blank, and records what it was written from', async () => {
    answer({ scene: 'A harbour at dusk.', prompt: 'He walks the pier.', next_parts: ['', 'He waves back.', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['', 'He waves.'] });
    await startParts(4);

    await enhance();

    expect(draft.state.enhancedNextParts).toEqual(['', 'He waves back.', '']);
    expect(draft.state.enhancedFrom).toMatchObject({ nextParts: ['', 'He waves.'], parts: 4 });
    expect(draft.state.enhancedHistory[0].nextParts).toEqual(['', 'He waves back.', '']);
    expect(enhancedTab().getAttribute('aria-selected')).toBe('true');
    expect(enhanced(2).value).toBe('');
    expect(enhanced(3).value).toBe('He waves back.');
    expect(enhanced(2).getAttribute('placeholder')).toBe('Not rewritten. Generate sends yours.');
    expect(rows()).toHaveLength(4);
  });

  it('keeps your Scene when the answer sends none, and a Lone Action spread over every part is sent as written by Enhance', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['He turns.', 'He waves.', 'He leaves.'] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);

    await enhance();
    const form = await submitForm(target);

    expect(form.getAll('scene')).toEqual(['A harbour.']);
    expect(form.getAll('prompt')).toEqual(['He walks the pier.']);
    expect(form.getAll('next_part')).toEqual(['He turns.', 'He waves.', 'He leaves.']);
    expect(form.getAll('next_part_input')).toEqual(['', '', '']);
  });

  it('sends Enhanced boxes box by box and yours where the Enhanced box is blank, with one next_part_input per box', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['', 'He waves back.', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: [' He nods. ', 'He waves.', 'He leaves.'] });
    await startParts(4);

    await enhance();
    const form = await submitForm(target);

    expect(form.getAll('next_part')).toEqual(['He nods.', 'He waves back.', 'He leaves.']);
    expect(form.getAll('next_part_input')).toEqual(['He nods.', 'He waves.', 'He leaves.']);
  });

  it('greys your boxes whose Enhanced text is sent, and no other', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['', 'He waves back.', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', nextParts: ['He nods.', 'He waves.', ''] });
    await startParts(4);

    await enhance();
    myTab().click();
    await settle();

    expect([2, 3, 4].map((part) => mine(part).hasAttribute('data-unsent'))).toEqual([false, true, false]);
    expect(mine(2).hidden).toBe(false);
    expect(enhanced(2).hidden).toBe(true);
  });

  it('edits an Enhanced box by hand, which drops the record of how it was written and the stale mark follows your boxes', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['He turns.', 'He waves.', 'He leaves.'] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);
    await enhance();

    await type(enhanced(3), 'He waves twice.');

    expect(draft.state.enhancedNextParts).toEqual(['He turns.', 'He waves twice.', 'He leaves.']);
    expect(draft.state.enhancedHistory[0].nextParts).toEqual(['He turns.', 'He waves twice.', 'He leaves.']);
    expect(draft.state.enhancedFrom).not.toHaveProperty('record');
    expect(draft.state.enhancedFrom).toMatchObject({ parts: 4, nextParts: [] });

    draft.update('nextParts', ['She nods.']);
    await settle();
    expect(target.querySelector('#ws-enhance-toggle')?.getAttribute('aria-label')).toBe('Enhance (out of date)');
  });

  it('is out of date when the plan reads another number of parts', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['He turns.', 'He waves.', 'He leaves.'] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);
    await enhance();
    expect(target.querySelector('#ws-enhance-toggle')?.getAttribute('aria-label')).toBeNull();

    memoryApiMocks.checkMemory.mockResolvedValue(h3Answer({}, 'too_large', memoryChain(5, 97)));
    draft.update('frameCount', draft.state.frameCount + 24);
    await settle();
    await waitDebounce();

    expect(target.querySelector('#ws-enhance-toggle')?.getAttribute('aria-label')).toBe('Enhance (out of date)');
  });

  it('shows the boxes empty, read-only and busy while Enhance runs, and the status on the Enhanced Scene', async () => {
    let finish: () => void = () => undefined;
    enhanceApiMocks.enhancePrompt.mockImplementation((_body: unknown, ...rest: unknown[]) => new Promise<void>((resolve) => {
      (rest[0] as (frame: EnhanceFrame) => void)({ type: 'status', phase: 'generating' });
      finish = resolve;
    }));
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.', enhancedNextParts: ['old'] });
    await startParts(4);

    await enhance();

    for (const part of [2, 3, 4]) {
      expect(enhanced(part).readOnly).toBe(true);
      expect(enhanced(part).getAttribute('aria-busy')).toBe('true');
      expect(enhanced(part).value).toBe('');
      expect(enhanced(part).getAttribute('placeholder')).toBe('');
    }
    expect(target.querySelector<HTMLTextAreaElement>('#ws-enhanced-scene')!.getAttribute('placeholder')).toBe('Writing 4 parts…');
    finish();
    await settle();
    expect(enhanced(2).readOnly).toBe(false);
  });

  it('shows the failure line and your own boxes when the enhancer could not write each part', async () => {
    enhanceApiMocks.enhancePrompt.mockImplementation(async (_body: unknown, ...rest: unknown[]) => {
      (rest[0] as (frame: EnhanceFrame) => void)({ type: 'error', detail: 'The enhancer could not write a text for each part. Try again.' });
    });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);

    await enhance();

    expect(target.textContent).toContain('The enhancer could not write a text for each part. Try again.');
    expect(draft.state.enhancedNextParts).toEqual([]);
    expect(myTab().getAttribute('aria-selected')).toBe('true');
  });

  it('keeps Enhanced boxes through an emptied Enhanced Action, and Scratch empties all of the Enhanced text once everything is blank', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['He turns.', '', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);
    await enhance();

    await type(target.querySelector<HTMLTextAreaElement>('#ws-enhanced-prompt')!, '');
    expect(draft.state.enhancedNextParts).toEqual(['He turns.', '', '']);

    await type(enhanced(2), '');
    expect(draft.state.enhancedNextParts).toEqual([]);
    expect(draft.state.enhancedScratched).toBe(0);
  });

  it('clears the Enhanced boxes with Clear, and Undo brings them back', async () => {
    answer({ scene: '', prompt: 'He walks the pier.', next_parts: ['He turns.', '', ''] });
    draft.patch({ scene: 'A harbour.', prompt: 'A man walks.' });
    await startParts(4);
    await enhance();

    target.querySelector<HTMLButtonElement>('button[aria-label^="Clear"]')!.click();
    await settle();
    expect(draft.state.enhancedNextParts).toEqual([]);

    target.querySelector<HTMLButtonElement>('#ws-prompt-clear-undo')!.click();
    await settle();
    expect(draft.state.enhancedNextParts).toEqual(['He turns.', '', '']);
  });
});
