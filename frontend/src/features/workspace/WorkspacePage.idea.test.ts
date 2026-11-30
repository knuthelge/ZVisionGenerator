// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { draft } from '$lib/state/draft.svelte';
import type { WorkspaceContext } from '$lib/types';

import { makeContext, makeExtendModelsContext, withEnhancer, withIdea, withVideoEnhancer } from '../../test-utils/workspace';
import { createHost, mountWorkspacePage, pressKey, resetWorkspaceTest, settle, submitForm } from '../../test-utils/workspaceHarness';
import { enhanceApiMocks, layoutProbe, workspaceApiMocks } from '../../test-utils/workspaceMocks';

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


vi.mock('$lib/api/recentPrompts', async () => (await import('../../test-utils/workspaceMocks')).recentPromptsApiMocks);

vi.mock('$lib/api/browse', async () => (await import('../../test-utils/workspaceMocks')).browseApiMocks);

vi.mock('$lib/api/presets', async () => (await import('../../test-utils/workspaceMocks')).presetApiMocks);

vi.mock('$lib/api/models', async (importOriginal) => {
  const actual = await importOriginal<typeof import('$lib/api/models')>();
  const { modelApiMocks } = await import('../../test-utils/workspaceMocks');
  return { ...actual, getDownloads: modelApiMocks.getDownloads, getDownloadPlan: modelApiMocks.getDownloadPlan };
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
  workspaceApiMocks.submitGenerate.mockResolvedValue({ job_id: 'job-idea', workflow: 'txt2img', prompt: 'p', model: 'zit' } as never);
});

afterEach(async () => {
  if (app) { await unmount(app); app = null; }
  target.remove();
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

/** An image context that offers Idea: an enhancer model is configured and the four workflows list the control. */
const ideaContext = (): WorkspaceContext => withIdea(withVideoEnhancer(makeContext()));

async function mountWorkspace(context: WorkspaceContext): Promise<void> {
  app = await mountWorkspacePage(context, target);
}

/** Open the page, then set the draft: opening it starts from the context's own defaults. */
async function mountWith(patch: Parameters<typeof draft.patch>[0], context: WorkspaceContext = ideaContext()): Promise<void> {
  await mountWorkspace(context);
  // A workflow change first: it starts that tab's own prompt source.
  if (patch.workflow !== undefined) {
    draft.update('workflow', patch.workflow);
    await settle();
  }
  draft.patch(patch);
  await settle();
}

const sourceValues = () => Array.from(target.querySelectorAll('[aria-label="Prompt source"] [data-value]')).map((button) => button.getAttribute('data-value'));
const sourceLabels = () => Array.from(target.querySelectorAll('[aria-label="Prompt source"] [data-value]')).map((button) => button.textContent?.trim());
const postedSource = () => target.querySelector<HTMLInputElement>('input[name="prompt_source"]')?.value;
const click = async (selector: string) => {
  (document.querySelector(selector) as HTMLElement).click();
  await settle();
};

describe('the Prompt source switch', () => {
  it('reads Prompt, Idea, Prompt file on the workflows that offer Idea', async () => {
    for (const workflow of ['txt2img', 'img2img', 'txt2vid', 'img2vid'] as const) {
      await mountWith({ workflow });
      expect(sourceValues(), workflow).toEqual(['inline', 'idea', 'file']);
      expect(sourceLabels(), workflow).toEqual(['Prompt', 'Idea', 'Prompt file']);
      await unmount(app!);
      app = null;
      target.innerHTML = '';
    }
  });

  it('leaves Idea out without an enhancer model', async () => {
    const context = withIdea(makeContext());
    await mountWorkspace(context);
    expect(sourceValues()).toEqual(['inline', 'file']);
  });

  it('leaves Idea out on Extend, and posts Prompt there whatever the draft remembers', async () => {
    await mountWith({ workflow: 'extend', promptSource: 'idea' }, withIdea(withVideoEnhancer(makeExtendModelsContext())));
    expect(sourceValues()).toEqual(['inline', 'file']);
    expect(postedSource()).toBe('inline');
    expect(target.querySelector('[aria-label="Prompt source"] [data-value="inline"]')?.getAttribute('aria-pressed')).toBe('true');
    // The draft is never changed by the gate: the Video tab shows Idea again.
    expect(draft.state.promptSource).toBe('idea');
    draft.update('workflow', 'txt2vid');
    await settle();
    expect(postedSource()).toBe('idea');
  });

  it('stores the choice when Idea is picked', async () => {
    await mountWorkspace(ideaContext());
    await click('[aria-label="Prompt source"] [data-value="idea"]');
    expect(draft.state.promptSource).toBe('idea');
    expect(postedSource()).toBe('idea');
  });
});

describe('the idea and the prompt', () => {
  const typeInto = async (value: string) => {
    const box = target.querySelector('#ws-prompt') as HTMLTextAreaElement;
    box.value = value;
    box.dispatchEvent(new Event('input', { bubbles: true }));
    await settle();
    return box;
  };

  it('keeps a typed prompt through typing an idea and switching back, and an idea through the way back', async () => {
    await mountWorkspace(ideaContext());
    const box = await typeInto('a red fox');
    await click('[aria-label="Prompt source"] [data-value="idea"]');
    expect(box.value).toBe('');
    await typeInto('cosy cabins in the snow');
    expect(draft.state).toMatchObject({ prompt: 'a red fox', idea: 'cosy cabins in the snow' });

    await click('[aria-label="Prompt source"] [data-value="inline"]');
    expect(box.value).toBe('a red fox');
    await click('[aria-label="Prompt source"] [data-value="idea"]');
    expect(box.value).toBe('cosy cabins in the snow');
  });

  it('leaves the prompt alone when the idea is cleared', async () => {
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins', prompt: 'a red fox', enhancedPrompt: 'A red fox in snow.' });
    await click('[data-testid="clear-box"]');
    await click('[aria-label="Prompt source"] [data-value="inline"]');

    expect(draft.state).toMatchObject({ idea: '', prompt: 'a red fox', enhancedPrompt: 'A red fox in snow.' });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('a red fox');
  });
});

describe('the Idea box', () => {
  const inIdeaMode = (patch: Parameters<typeof draft.patch>[0] = {}) => mountWith({ promptSource: 'idea', idea: 'cosy cabins in the snow', ...patch });

  it('is one box headed Idea, with Options, Clear, Triggers and Recent prompts and no JSON caption, Save or tabs', async () => {
    await inIdeaMode({ enhancedPrompt: 'Enhanced text.' });

    expect(target.querySelector('.tab.solo')?.textContent?.trim()).toBe('Idea');
    expect(target.querySelector('#ws-tab-prompt')).toBeNull();
    expect(target.querySelector('#ws-tab-enhanced')).toBeNull();
    expect(target.querySelector('#ws-enhanced-prompt')).toBeNull();
    expect(target.querySelector('#ws-json-prompt-toggle')).toBeNull();
    expect(target.querySelector('#ws-save-prompt')).toBeNull();
    expect(target.querySelector('#ws-enhance-toggle')).toBeNull();
    expect(target.querySelector('#ws-enhance-toggle-idea')?.textContent).toContain('Options');
    expect(target.querySelector('#ws-enhance-toggle-idea')?.getAttribute('aria-label')).toBe('Idea options');
    expect(target.querySelector('[data-testid="clear-box"]')).not.toBeNull();
    expect(target.querySelector('#ws-recent-prompts')).not.toBeNull();
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).placeholder).toContain('What you');
  });

  it('asks for what happens on a video, and has no Scene or Parts box', async () => {
    await inIdeaMode({ workflow: 'txt2vid', scene: 'A forest.' });

    expect(target.querySelector('#ws-scene')).toBeNull();
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).placeholder).toContain('see happen');
  });

  it('needs a non-blank idea, whatever the scene holds', async () => {
    await inIdeaMode({ workflow: 'txt2vid', idea: '', prompt: 'a fox', scene: 'A forest.' });
    const idea = target.querySelector('#ws-prompt') as HTMLTextAreaElement;
    expect(idea.required).toBe(true);
    expect(idea.checkValidity()).toBe(false);

    draft.update('idea', 'a fox running through deep snow');
    await settle();
    expect(idea.required).toBe(false);
  });

  it('does nothing on Ctrl+E', async () => {
    await inIdeaMode();
    const idea = target.querySelector('#ws-prompt') as HTMLTextAreaElement;
    expect(pressKey('e', { ctrlKey: true }, idea).defaultPrevented).toBe(false);
    await settle();
    expect(enhanceApiMocks.enhancePrompt).not.toHaveBeenCalled();
  });

  it('clears only the idea', async () => {
    await inIdeaMode({ prompt: 'a fox', enhancedPrompt: 'Enhanced text.', scene: 'A forest.' });
    await click('[data-testid="clear-box"]');
    expect(draft.state).toMatchObject({ idea: '', prompt: 'a fox', enhancedPrompt: 'Enhanced text.', scene: 'A forest.' });
  });

  it('puts a recent prompt into the idea only', async () => {
    const { recentPromptsApiMocks } = await import('../../test-utils/workspaceMocks');
    recentPromptsApiMocks.getRecentPrompts.mockResolvedValue({ entries: [{ prompt: 'a red fox', scene: '', negative_prompt: '', format: 'text', mode: 'image', used_at: '2026-01-01T00:00:00Z' } as never] });
    await inIdeaMode({ prompt: 'a fox', enhancedPrompt: 'Enhanced text.' });
    await click('#ws-recent-prompts');
    await settle();
    (document.querySelector('[role="dialog"] [role="option"], [role="dialog"] li button') as HTMLElement | null)?.click();
    await settle();
    expect(draft.state).toMatchObject({ idea: 'a red fox', prompt: 'a fox', enhancedPrompt: 'Enhanced text.' });
  });
});

describe('Triggers and a video recent prompt in the Idea box', () => {
  it('puts a picked trigger word at the start of the idea and leaves the prompt alone', async () => {
    const context = ideaContext();
    context.loras = [{ name: 'tech', path: '/l/tech.safetensors', trigger: 't3chnic4lly' } as WorkspaceContext['loras'][number]];
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins', prompt: 'a fox', enhancedPrompt: 'Enhanced text.', loraString: 'tech:1' }, context);
    await click('#ws-triggers');
    (document.querySelector('[role="menu"][aria-label="Triggers"] [role="menuitemradio"]') as HTMLElement).click();
    await settle();

    expect(draft.state).toMatchObject({ idea: 't3chnic4lly, cosy cabins', prompt: 'a fox', enhancedPrompt: 'Enhanced text.' });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('t3chnic4lly, cosy cabins');
    // The idea is shown in the one visible box, which takes the focus.
    await vi.waitFor(() => expect(document.activeElement?.id).toBe('ws-prompt'));
  });

  it('puts the scene and the action of a video recent prompt into the idea, on two lines', async () => {
    const { recentPromptsApiMocks } = await import('../../test-utils/workspaceMocks');
    recentPromptsApiMocks.getRecentPrompts.mockResolvedValue({ entries: [{ prompt: 'She stirs a pot', scene: 'A cabin kitchen at dawn', negative_prompt: '', format: 'text', mode: 'video', used_at: '2026-01-01T00:00:00Z' } as never] });
    await mountWith({ workflow: 'txt2vid', promptSource: 'idea', idea: 'old idea', scene: 'kept scene', prompt: 'kept action' });
    await click('#ws-recent-prompts');
    await settle();
    (document.querySelector('[role="dialog"] [role="option"], [role="dialog"] li button') as HTMLElement | null)?.click();
    await settle();

    expect(draft.state).toMatchObject({ idea: 'A cabin kitchen at dawn\nShe stirs a pot', scene: 'kept scene', prompt: 'kept action' });
    expect((target.querySelector('#ws-prompt') as HTMLTextAreaElement).value).toBe('A cabin kitchen at dawn\nShe stirs a pot');
  });
});

describe('submitting an idea', () => {
  it('posts the idea and its options, and no scene, JSON prompt or auto-enhance', async () => {
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins in the snow', prompt: 'a fox', enhancedPrompt: 'Enhanced text.', enhanceAuto: true, jsonPromptEnabled: true, jsonPrompt: '{"a": 1}' }, ideaContext());
    const form = await submitForm(target);

    expect(form.get('prompt_source')).toBe('idea');
    expect(form.get('prompt')).toBe('cosy cabins in the snow');
    for (const field of ['scene', 'json_prompt', 'enhance_auto', 'enhance_model', 'prompt_input', 'enhance_record']) expect(form.has(field), field).toBe(false);
    const settings = JSON.parse(String(form.get('enhance_settings')));
    expect(settings).toMatchObject({ style: 'keep', length: 'same' });
    expect('parts' in settings).toBe(false);
  });

  it('posts no scene on a video, even with one in the draft', async () => {
    await mountWith({ workflow: 'txt2vid', promptSource: 'idea', idea: 'a fox running through deep snow', scene: 'A forest.', enhancedScene: 'An enhanced forest.' }, ideaContext());
    const form = await submitForm(target);

    expect(form.get('prompt_source')).toBe('idea');
    expect(form.get('prompt')).toBe('a fox running through deep snow');
    expect(form.has('scene')).toBe(false);
    expect('parts' in JSON.parse(String(form.get('enhance_settings')))).toBe(false);
  });

  it('posts enhance_model=smart when Smart is picked', async () => {
    const context = ideaContext();
    context.prompt_enhancer!.smart = { downloaded: true, download_size_label: null, unavailable: null };
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins', enhanceModel: 'smart' }, context);
    const form = await submitForm(target);

    expect(form.get('enhance_model')).toBe('smart');
  });

  it('never posts Idea on Extend, whatever the draft remembers', async () => {
    await mountWith({ workflow: 'extend', promptSource: 'idea', idea: 'a fox' }, withIdea(withVideoEnhancer(makeExtendModelsContext())));

    expect(postedSource()).toBe('inline');
    expect(target.querySelector('input[name="enhance_settings"]')).toBeNull();
  });

  it('posts Prompt mode as before: its own text, no idea options', async () => {
    await mountWith({ prompt: 'a fox' }, ideaContext());
    const form = await submitForm(target);

    expect(form.get('prompt_source')).toBe('inline');
    expect(form.get('prompt')).toBe('a fox');
    expect(form.has('enhance_settings')).toBe(false);
  });
});

describe('the Idea options panel', () => {
  const openOptions = async () => {
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins' }, ideaContext());
    await click('#ws-enhance-toggle-idea');
  };

  it('opens as a popover titled Idea options, with the axes and no run, auto toggle, Rewrite or Write as', async () => {
    await openOptions();
    const panel = document.querySelector('#ws-enhance-panel') as HTMLElement;

    expect(panel.getAttribute('role')).toBe('dialog');
    expect(panel.getAttribute('aria-label')).toBe('Idea options');
    expect(panel.querySelector('.enhance-heading')?.textContent).toBe('Idea options');
    expect(panel.querySelector('#ws-enhance-idea-style')).not.toBeNull();
    expect(panel.querySelector('#ws-enhance-idea-note')).not.toBeNull();
    expect(document.querySelector('#ws-enhance-run')).toBeNull();
    expect(document.querySelector('[id^="ws-enhance-auto"]')).toBeNull();
    expect(panel.textContent).not.toContain('Rewrite');
    expect(panel.textContent).not.toContain('Write as');
  });

  it('describes Keep as left to the idea', async () => {
    await openOptions();
    await click('#ws-enhance-idea-style');
    const keep = document.querySelector('[role="listbox"][aria-label="Style"] [data-slug="keep"]') as HTMLElement;
    expect(keep.textContent).toContain('Left to the idea');
  });

  it('shares each mode\'s remembered options with Enhance', async () => {
    await openOptions();
    await click('#ws-enhance-idea-style');
    await click('[role="listbox"][aria-label="Style"] [data-slug="photo"]');
    expect(draft.state.enhanceSettings).toMatchObject({ style: 'photo' });
    const form = await submitForm(target);
    expect(JSON.parse(String(form.get('enhance_settings')))).toMatchObject({ style: 'photo' });
  });

  it('opens as a sheet on a phone', async () => {
    layoutProbe.compact = true;
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins' }, ideaContext());
    (target.querySelector('.composer-summary') as HTMLButtonElement).click();
    await settle();
    await click('#ws-enhance-toggle-idea');

    const sheet = document.querySelector('#ws-enhance-panel')!.closest('[role="dialog"]') as HTMLElement;
    expect(sheet.getAttribute('aria-label') ?? sheet.textContent).toContain('Idea options');
    expect(document.querySelector('#ws-enhance-run')).toBeNull();
  });
});

describe('the folded composer on a phone', () => {
  it('is labelled Idea and reads the idea', async () => {
    layoutProbe.compact = true;
    await mountWith({ promptSource: 'idea', idea: 'cosy cabins in the snow', prompt: 'a fox', enhancedPrompt: 'Enhanced text.' }, ideaContext());

    expect(target.querySelector('.composer-label')?.textContent).toBe('Idea');
    expect(target.querySelector('.composer-line')?.textContent).toBe('cosy cabins in the snow');
  });

  it('keeps Enhanced as the label in Prompt mode', async () => {
    layoutProbe.compact = true;
    await mountWith({ prompt: 'a fox', enhancedPrompt: 'Enhanced text.' }, withEnhancer(makeContext()));

    expect(target.querySelector('.composer-label')?.textContent).toBe('Enhanced');
  });
});
