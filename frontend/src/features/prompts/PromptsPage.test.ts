import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { draft } from '$lib/state/draft.svelte';
import { takePromptRun } from '$lib/state/pendingPromptRun';
import { router } from '$lib/state/router.svelte';
import type { PromptDocument, PromptDocumentLoad, PromptDocumentPreview, PromptDocumentSaved } from '$lib/types';
import { loadUnsaved, saveUnsaved } from '$lib/state/promptFileStorage';

const api = vi.hoisted(() => ({
  loadPromptDocument: vi.fn(),
  savePromptDocument: vi.fn(),
  previewPromptDocument: vi.fn(),
  writePromptFile: vi.fn(),
  createPromptFile: vi.fn(),
}));

vi.mock('$lib/api/promptFiles', () => api);
vi.mock('$lib/state/toasts.svelte', () => ({ addToast: vi.fn() }));

import { addToast } from '$lib/state/toasts.svelte';
import PromptsPage from './PromptsPage.svelte';
import { buttonByText as button, mountComponent, settle } from '../../test-utils/mount';

const PATH = '/prompts/portraits.yaml';

function sample(): PromptDocument {
  return {
    snippets: [{ id: 'n0', name: 'light', value: { kind: 'text', text: 'soft light' } }],
    sets: [
      { id: 's0', name: 'portrait', entries: [
        { id: 's0.e0', prompt: { kind: 'text', text: 'a woman, $light, {red|blue} dress' }, scene: null, negative: null, active: true, enhance: null },
        { id: 's0.e1', prompt: { kind: 'text', text: 'a man' }, scene: null, negative: null, active: false, enhance: null },
      ] },
    ],
  };
}

function loaded(document: PromptDocument | null = sample(), extra: Partial<PromptDocumentLoad> = {}): PromptDocumentLoad {
  return {
    path: PATH,
    revision: 'r1',
    raw_text: 'portrait: …',
    ...(document ? { document } : {}),
    enhance_matrix: { axes: [], defaults: { style: 'keep', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'same', motion: [], sound: [], note: '' } },
    ...extra,
  };
}

function saved(document: PromptDocument, extra: Partial<PromptDocumentSaved> = {}): PromptDocumentSaved {
  return { path: PATH, revision: 'r2', raw_text: 'saved', document, ids: {}, option_id_map: {}, warnings: [], ...extra };
}

const PREVIEW: PromptDocumentPreview = {
  entries: { 's0.e0': { prompt: 'a woman, soft light, {red|blue} dress', negative: null } },
  problems: [],
  snippet_uses: { n0: 1 },
  rolled: null,
};

describe('PromptsPage', () => {
  let target: HTMLElement;

  async function mountPage(): Promise<void> {
    target = mountComponent(PromptsPage).target;
    await settle();
  }

  beforeEach(() => {
    localStorage.clear();
    draft.reset();
    for (const mock of Object.values(api)) mock.mockReset();
    vi.mocked(addToast).mockClear();
    api.loadPromptDocument.mockResolvedValue(loaded());
    api.previewPromptDocument.mockResolvedValue(PREVIEW);
    router.replace('prompts', { path: PATH });
  });

  afterEach(() => {
    document.querySelectorAll('[role="alertdialog"]').forEach((node) => node.closest('div')?.remove());
  });

  it('opens the file from the URL and shows its snippets, sets and preview', async () => {
    await mountPage();

    expect(api.loadPromptDocument).toHaveBeenCalledWith(PATH);
    expect(target.querySelector<HTMLInputElement>('input[aria-label="Set name"]')?.value).toBe('portrait');
    expect(target.querySelectorAll('[data-entry-id]')).toHaveLength(2);
    expect(target.querySelector('[aria-label="Preview"]')?.textContent).toContain('portrait:0');
    expect(target.textContent).toContain('1×');
  });

  it('turns an entry on and off with its Active switch and saves the change', async () => {
    api.savePromptDocument.mockImplementation(async ({ document }: { document: PromptDocument }) => saved(document));
    await mountPage();

    const switches = Array.from(target.querySelectorAll<HTMLInputElement>('input[role="switch"][aria-label="Active"]'));
    expect(switches.map((s) => s.checked)).toEqual([true, false]);
    switches[1].click();
    await settle();
    button('Save').click();
    await settle();

    const request = api.savePromptDocument.mock.calls[0][0];
    expect(request.document.sets[0].entries.map((entry: { active: boolean }) => entry.active)).toEqual([true, true]);
  });

  describe('scene', () => {
    function menuItem(label: string): HTMLElement {
      const found = Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((item) => item.textContent?.trim() === label);
      if (!found) throw new Error(`No menu item "${label}"`);
      return found;
    }

    async function chooseFromMenu(label: string): Promise<void> {
      target.querySelector<HTMLButtonElement>('[data-entry-id="s0.e0"] [aria-label="Prompt actions"]')!.click();
      await settle();
      menuItem(label).click();
      await settle();
    }

    it('adds a scene to an entry and saves it with the document', async () => {
      api.savePromptDocument.mockImplementation(async ({ document }: { document: PromptDocument }) => saved(document));
      await mountPage();
      expect(target.querySelector('[data-testid="entry-scene"]')).toBeNull();

      await chooseFromMenu('Add scene');
      expect(target.querySelectorAll('[data-testid="entry-scene"]')).toHaveLength(1);
      button('Save').click();
      await settle();

      const entries = api.savePromptDocument.mock.calls[0][0].document.sets[0].entries;
      expect(entries[0].scene).toEqual({ kind: 'text', text: '' });
      expect(entries[1].scene).toBeNull();
    });

    it('removes a scene again with the same action', async () => {
      const document = sample();
      document.sets[0].entries[0].scene = { kind: 'text', text: 'A rainy street at night.' };
      api.loadPromptDocument.mockResolvedValue(loaded(document));
      await mountPage();
      expect(target.querySelectorAll('[data-testid="entry-scene"]')).toHaveLength(1);

      await chooseFromMenu('Remove scene');
      expect(target.querySelector('[data-testid="entry-scene"]')).toBeNull();
      expect(target.querySelector('section[aria-label="Scene"]')).toBeNull();
    });

    it('previews the resolved scene of the selected entry', async () => {
      const document = sample();
      document.sets[0].entries[0].scene = { kind: 'text', text: '$light street' };
      api.loadPromptDocument.mockResolvedValue(loaded(document));
      api.previewPromptDocument.mockResolvedValue({ ...PREVIEW, entries: { 's0.e0': { prompt: 'a woman', negative: null, scene: 'soft light street' } } });
      await mountPage();

      expect(target.querySelector('section[aria-label="Scene"]')?.textContent).toContain('soft light street');
    });

  });

  it('saves edits and remaps the Workspace selection for the file', async () => {
    draft.patch({ promptFilePath: PATH, promptFileOptionIds: ['portrait:0'] });
    api.savePromptDocument.mockImplementation(async ({ document }: { document: PromptDocument }) => saved(document, { option_id_map: { 'portrait:0': 'portrait:1' } }));
    await mountPage();

    button('＋ New set').click();
    await settle();
    button('Save').click();
    await settle();

    expect(api.savePromptDocument).toHaveBeenCalledTimes(1);
    const request = api.savePromptDocument.mock.calls[0][0];
    expect(request).toMatchObject({ path: PATH, revision: 'r1' });
    expect(request.document.sets.map((set: { name: string }) => set.name)).toEqual(['portrait', 'new_set']);
    expect(request.force).toBeUndefined();
    expect(draft.state.promptFileOptionIds).toEqual(['portrait:1']);
  });

  it('moves an Image tab left on Edit to New when its file is used in the Workspace, keeping Edit\'s image and paint', async () => {
    draft.patch({ workflow: 'edit', prompt: 'a red door', editSourcePath: '/out/a.png', editMaskUpload: 'mask.png', editPaintedShare: 0.2 });
    await mountPage();

    button('Use in Workspace').click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'txt2img', promptSource: 'file', promptFilePath: PATH, editSourcePath: '/out/a.png', editMaskUpload: 'mask.png', editPaintedShare: 0.2 });
    expect(draft.state.savedText.edit?.prompt).toBe('a red door');
    expect(router.page).toBe('workspace');
  });

  it('notes New as the kind the Image tab opens on when it was left on Edit with another tab open', async () => {
    draft.patch({ workflow: 'txt2vid', imageKind: 'edit' });
    await mountPage();

    button('Use in Workspace').click();
    await settle();

    expect(draft.state).toMatchObject({ workflow: 'txt2vid', imageKind: 'new', promptSource: 'file' });
  });

  it('overwrites a file that changed on disk only after confirmation', async () => {
    api.savePromptDocument
      .mockRejectedValueOnce(new ApiError('conflict', 409, 'The prompt file changed on disk since it was opened.'))
      .mockImplementationOnce(async ({ document }: { document: PromptDocument }) => saved(document));
    await mountPage();

    button('＋ New set').click();
    await settle();
    button('Save').click();
    await settle();
    (document.querySelector('[role="alertdialog"] [data-action="confirm"]') as HTMLButtonElement).click();
    await settle();

    expect(api.savePromptDocument).toHaveBeenCalledTimes(2);
    expect(api.savePromptDocument.mock.calls[1][0]).toMatchObject({ force: true, base_text: 'portrait: …' });
  });

  it('opens a file that cannot be built in the repair view', async () => {
    api.loadPromptDocument.mockResolvedValueOnce(loaded(null, { problem: 'The file is not valid YAML: line 2', raw_text: 'portrait: [\n' }));
    api.writePromptFile.mockResolvedValue({ path: PATH, options: [] });
    await mountPage();

    expect(target.textContent).toContain('line 2');
    const box = target.querySelector<HTMLTextAreaElement>('textarea[aria-label="Prompt file text"]')!;
    expect(box.value).toBe('portrait: [\n');
    box.value = 'portrait: []\n';
    box.dispatchEvent(new Event('input', { bubbles: true }));
    button('Save and open').click();
    await settle();

    expect(api.writePromptFile).toHaveBeenCalledWith(PATH, 'portrait: []\n');
    expect(api.loadPromptDocument).toHaveBeenCalledTimes(2);
  });

  it('never saves the builder document from the repair view', async () => {
    api.loadPromptDocument.mockResolvedValueOnce(loaded()).mockResolvedValueOnce(loaded(null, { path: '/prompts/broken.yaml', problem: 'bad', raw_text: 'x: [\n', revision: 'r9' }));
    await mountPage();
    button('＋ New set').click();
    await settle();
    router.replace('prompts', { path: '/prompts/broken.yaml' });
    await settle();
    expect(target.textContent).toContain("can't be opened");

    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 's', metaKey: true, bubbles: true }));
    await settle();

    expect(api.savePromptDocument).not.toHaveBeenCalled();
    // The previous file's edits are kept under its own name, never under the broken file's.
    expect(loadUnsaved(PATH)).not.toBeNull();
    expect(loadUnsaved('/prompts/broken.yaml')).toBeNull();
    expect(target.querySelector('.file-dirty')).toBeNull();
  });

  it('keeps unsaved edits when switching files right away', async () => {
    const other = '/prompts/other.yaml';
    api.loadPromptDocument.mockResolvedValueOnce(loaded()).mockResolvedValueOnce(loaded(sample(), { path: other, revision: 'r5' }));
    await mountPage();
    button('＋ New set').click();
    await settle();

    router.replace('prompts', { path: other });
    await settle();

    expect(loadUnsaved(PATH)?.document.sets.map((set) => set.name)).toEqual(['portrait', 'new_set']);
  });

  it('shows every set of the next file open after folding one in the last', async () => {
    const other = '/prompts/other.yaml';
    api.loadPromptDocument.mockResolvedValueOnce(loaded()).mockResolvedValueOnce(loaded(sample(), { path: other, revision: 'r5' }));
    await mountPage();
    const caret = () => target.querySelector<HTMLButtonElement>('[data-set-id] .caret')!;
    caret().click();
    await settle();
    expect(caret().getAttribute('aria-expanded')).toBe('false');
    expect(target.querySelectorAll('[data-entry-id]')).toHaveLength(0);

    router.replace('prompts', { path: other });
    await settle();

    expect(caret().getAttribute('aria-expanded')).toBe('true');
    expect(target.querySelectorAll('[data-entry-id]')).toHaveLength(2);
  });

  it('shows the sets open again when the same file is reloaded', async () => {
    api.loadPromptDocument.mockResolvedValueOnce(loaded()).mockResolvedValueOnce(loaded());
    await mountPage();
    const caret = () => target.querySelector<HTMLButtonElement>('[data-set-id] .caret')!;
    caret().click();
    await settle();
    expect(caret().getAttribute('aria-expanded')).toBe('false');

    target.querySelector<HTMLButtonElement>('button[aria-label="Prompt file menu"]')!.click();
    await settle();
    Array.from(document.querySelectorAll<HTMLElement>('[role="menuitem"]')).find((item) => item.textContent?.includes('Reload from disk'))!.click();
    await settle();

    expect(api.loadPromptDocument).toHaveBeenCalledTimes(2);
    expect(caret().getAttribute('aria-expanded')).toBe('true');
  });

  it('queues one prompt in the Workspace from Generate this one', async () => {
    await mountPage();

    const generate = target.querySelector('[data-entry-id="s0.e0"]')!.querySelector<HTMLButtonElement>('button[aria-label="Generate this one"]')!;
    generate.click();
    await settle();

    expect(takePromptRun()).toEqual({ path: PATH, optionId: 'portrait:0' });
    expect(router.page).toBe('workspace');
    expect(target.querySelector('[data-entry-id="s0.e1"] button[aria-label="Generate this one"]')?.hasAttribute('disabled')).toBe(true);
  });

  it('offers to restore unsaved changes from an earlier visit', async () => {
    const edited = sample();
    edited.sets[0].name = 'people';
    saveUnsaved(PATH, { revision: 'r1', document: edited });
    await mountPage();

    button('Restore').click();
    await settle();

    expect(target.querySelector<HTMLInputElement>('input[aria-label="Set name"]')?.value).toBe('people');
    expect(target.textContent).toContain('Unsaved changes');
  });

  it('drops unsaved changes made on an older revision', async () => {
    saveUnsaved(PATH, { revision: 'old', document: sample() });
    await mountPage();

    expect(Array.from(target.querySelectorAll('button')).some((item) => item.textContent?.trim() === 'Restore')).toBe(false);
    expect(localStorage.getItem('ziv.promptBuilder.unsaved')).toBe('{}');
  });

  it('undoes a change with ⌘Z outside text fields', async () => {
    await mountPage();

    button('＋ New set').click();
    await settle();
    expect(target.querySelectorAll('input[aria-label="Set name"]')).toHaveLength(2);
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'z', metaKey: true, bubbles: true }));
    await settle();

    expect(target.querySelectorAll('input[aria-label="Set name"]')).toHaveLength(1);
  });

  describe('renaming and undo give no toast', () => {
    async function rename(selector: string, name: string): Promise<void> {
      const input = target.querySelector<HTMLInputElement>(selector)!;
      input.value = name;
      input.dispatchEvent(new Event('change', { bubbles: true }));
      await settle();
    }

    it('renames a set without a toast', async () => {
      await mountPage();

      await rename('input[aria-label="Set name"]', 'people');

      expect(target.querySelector<HTMLInputElement>('input[aria-label="Set name"]')?.value).toBe('people');
      expect(addToast).not.toHaveBeenCalled();
      expect(await savedDocument()).toMatchObject({ sets: [{ name: 'people' }] });
    });

    it('puts a refused set name back and says why', async () => {
      await mountPage();

      await rename('input[aria-label="Set name"]', '  ');

      expect(target.querySelector<HTMLInputElement>('input[aria-label="Set name"]')?.value).toBe('portrait');
      expect(addToast).toHaveBeenCalledTimes(1);
      expect(vi.mocked(addToast).mock.calls[0][1]).toBe('error');
    });

    async function savedDocument(): Promise<PromptDocument> {
      api.savePromptDocument.mockImplementation(async ({ document }: { document: PromptDocument }) => saved(document));
      button('Save').click();
      await settle();
      return api.savePromptDocument.mock.calls[0][0].document;
    }

    async function openSnippet(): Promise<void> {
      target.querySelector<HTMLButtonElement>('button[aria-label^="Edit snippet"]')!.click();
      await settle();
    }

    it('renames a used snippet and its references without a toast', async () => {
      await mountPage();
      await openSnippet();

      await rename('input[aria-label="Snippet name"]', 'glow');

      expect(target.querySelector<HTMLInputElement>('input[aria-label="Snippet name"]')?.value).toBe('glow');
      expect(addToast).not.toHaveBeenCalled();
      const document = await savedDocument();
      expect(document.snippets.map((snippet) => snippet.name)).toEqual(['glow']);
      expect(document.sets[0].entries[0].prompt).toEqual({ kind: 'text', text: 'a woman, $glow, {red|blue} dress' });
    });

    it('puts a refused snippet name back and says why', async () => {
      await mountPage();
      await openSnippet();

      await rename('input[aria-label="Snippet name"]', '1 bad');

      expect(target.querySelector<HTMLInputElement>('input[aria-label="Snippet name"]')?.value).toBe('light');
      expect(addToast).toHaveBeenCalledTimes(1);
      expect(vi.mocked(addToast).mock.calls[0][1]).toBe('error');
    });

    it('does nothing on ⌘Z when there is nothing to undo', async () => {
      await mountPage();
      const names = () => Array.from(target.querySelectorAll<HTMLInputElement>('input[aria-label="Set name"]')).map((input) => input.value);

      const event = new KeyboardEvent('keydown', { key: 'z', metaKey: true, bubbles: true, cancelable: true });
      document.body.dispatchEvent(event);
      await settle();

      expect(names()).toEqual(['portrait']);
      expect(target.querySelector('.file-dirty')).toBeNull();
      expect(addToast).not.toHaveBeenCalled();
    });
  });
});
