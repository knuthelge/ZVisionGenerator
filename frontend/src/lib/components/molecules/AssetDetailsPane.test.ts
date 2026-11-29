import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { GalleryAsset } from '$lib/types';

import { mountComponent, settle } from '../../../test-utils/mount';
import AssetDetailsPane from './AssetDetailsPane.svelte';
import { assetDetailSections, type DetailContext } from './assetDetails';

const asset = (overrides: Partial<GalleryAsset> = {}): GalleryAsset => ({
  id: 'out/pic.png', url: '/media/out/pic.png', thumbnail_url: '/thumbs/out/pic.png', filename: 'pic.png', created_at: '2026-11-27T21:14:03Z', project: 'Still-life',
  workflow: 'txt2img', prompt: 'a fox', model: 'zit', media_type: 'image', reuse_workspace_url: '', file_path: '/outputs/Still-life/pic.png', file_bytes: 4_800_000,
  width: 704, height: 704, seed: 4164659567, model_label: 'Z-Image Turbo',
  recorded: { workflow: 'txt2img', prompt: 'A white teapot', seed: 4164659567, steps: 4, guidance: 1, scheduler: 'beta', generation: { sharpen: 1, time: 8.4 } },
  ...overrides,
});

function mountPane(shown: GalleryAsset, onopen = vi.fn(), context: DetailContext = {}): { onopen: ReturnType<typeof vi.fn> } {
  mountComponent(AssetDetailsPane, { sections: assetDetailSections(shown, context), onopen });
  return { onopen };
}

const section = (id: string) => document.querySelector(`[data-testid="${id}"]`);
const head = (id: string) => document.querySelector<HTMLButtonElement>(`[data-section="${id}"] .inspector-head`)!;
const summary = (id: string) => document.querySelector(`[data-section="${id}"] .inspector-summary`)?.textContent;
const bodyHidden = (id: string) => document.querySelector<HTMLElement>(`[data-section="${id}"] .inspector-body`)!.hidden;

describe('AssetDetailsPane', () => {
  beforeEach(() => localStorage.clear());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });
  });

  it('lists the sections top to bottom: the Generation card, the texts, Made from, More settings and File', () => {
    mountPane(asset({ image_path: '/in/start.png' }));

    const ids = Array.from(document.body.querySelectorAll('[data-testid], [data-section]')).map((node) => node.getAttribute('data-testid') ?? node.getAttribute('data-section'));
    expect(ids).toEqual(['viewer-generation', 'viewer-prompt', 'viewer-source', 'viewer-more-settings', 'viewer-more-settings', 'viewer-file', 'viewer-file']);
  });

  it('puts the model, the size and the seed in the card, with the workflow word', () => {
    mountPane(asset());

    const { card: shown } = assetDetailSections(asset());
    expect([shown.kicker, shown.headline]).toEqual(['Text to image', 'Z-Image Turbo']);
    expect(shown.rows.map((row) => [row.label, row.value])).toEqual([['Size', '704 × 704'], ['Seed', '4164659567']]);
    const card = section('viewer-generation')!;
    expect(card.querySelector('h3')?.textContent).toBe(shown.headline);
    expect(Array.from(card.querySelectorAll('dt')).map((label) => label.textContent)).toEqual(shown.rows.map((row) => row.label));
    expect(card.querySelector('button[aria-label="Copy seed"]')).not.toBeNull();
  });

  it('starts More settings with Steps, Guidance and Scheduler, and says how many it holds', () => {
    mountPane(asset());

    const { moreSettings, moreSummary } = assetDetailSections(asset());
    expect(moreSettings.map((row) => row.label)).toEqual(['Steps', 'Guidance', 'Scheduler', 'Sharpen']);
    const labels = Array.from(document.querySelectorAll('[data-testid="viewer-more-settings"] dt')).map((label) => label.textContent);
    expect(labels).toEqual(moreSettings.map((row) => row.label));
    expect(summary('viewer-more-settings')).toBe(moreSummary);
  });

  it('summarises a single setting as the sections do', () => {
    const single = asset({ recorded: { workflow: 'txt2img', steps: 4 } });
    mountPane(single);

    const { moreSettings, moreSummary } = assetDetailSections(single);
    expect(moreSettings).toHaveLength(1);
    expect(summary('viewer-more-settings')).toBe(moreSummary);
  });

  it('hides More settings when nothing is left to list, with no heading and no "0 settings"', () => {
    mountPane(asset({ recorded: { workflow: 'txt2img', prompt: 'a fox', seed: 4164659567 } }));

    expect(section('viewer-more-settings')).toBeNull();
    expect(document.querySelector('[data-section="viewer-more-settings"]')).toBeNull();
  });

  it('summarises File by its size and date, and lists its facts', () => {
    mountPane(asset());

    const { file, fileSummary } = assetDetailSections(asset());
    expect(file.map((row) => row.label)).toEqual(['Project', 'File name', 'Folder', 'File size', 'Created', 'Generation time']);
    expect(summary('viewer-file')).toBe(fileSummary);
    const labels = Array.from(document.querySelectorAll('[data-testid="viewer-file"] dt')).map((label) => label.textContent);
    expect(labels).toEqual(file.map((row) => row.label));
  });

  it('folds More settings and File by their headings, keeping the summary and the choice', () => {
    mountPane(asset());
    expect([bodyHidden('viewer-more-settings'), bodyHidden('viewer-file')]).toEqual([false, false]);

    flushSync(() => head('viewer-more-settings').click());
    expect(bodyHidden('viewer-more-settings')).toBe(true);
    expect(head('viewer-more-settings').getAttribute('aria-expanded')).toBe('false');
    expect(summary('viewer-more-settings')).toBe(assetDetailSections(asset()).moreSummary);
    expect(bodyHidden('viewer-file')).toBe(false);
    expect(JSON.parse(localStorage.getItem('ziv-inspector-sections-v1')!)).toMatchObject({ 'viewer-more-settings': false });

    flushSync(() => head('viewer-more-settings').click());
    expect(bodyHidden('viewer-more-settings')).toBe(false);
  });

  it('copies a text from its heading line and marks it copied, then the mark goes', async () => {
    vi.useFakeTimers();
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('isSecureContext', true);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    mountPane(asset());

    const button = document.querySelector<HTMLButtonElement>('[data-testid="viewer-prompt"] button[aria-label="Copy prompt"]')!;
    button.click();
    await settle(0);
    expect(writeText).toHaveBeenCalledWith('A white teapot');
    expect(button.hasAttribute('data-copied')).toBe(true);

    await settle(1500);
    expect(button.hasAttribute('data-copied')).toBe(false);
  });

  it('copies the seed digits only', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    vi.stubGlobal('isSecureContext', true);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    mountPane(asset());

    document.querySelector<HTMLButtonElement>('button[aria-label="Copy seed"]')!.click();
    await settle();

    expect(writeText).toHaveBeenCalledWith('4164659567');
  });

  it('gives "Enhanced with" no copy button, and every other text one', () => {
    const enhance = { summary: 'Fast · Cinematic', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'a fox', scene_input: null } as const;
    mountPane(asset({ enhance }));

    expect(section('viewer-enhance')!.querySelector('button')).toBeNull();
    expect(section('viewer-prompt-input')!.querySelector('button[aria-label="Copy your prompt"]')).not.toBeNull();
  });

  it('names the sparkle line "Enhanced with" for a screen reader', () => {
    const enhance = { summary: 'Fast · Cinematic', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'a fox', scene_input: null } as const;
    mountPane(asset({ enhance }));

    expect(section('viewer-enhance')!.textContent).toMatch(/^\s*Enhanced with.*Fast · Cinematic/);
  });

  it('names the sparkle line for a prompt written from an idea, not "Enhanced"', () => {
    const enhance = { summary: 'Fast · From an idea', tier: 'fast', model: 'm', format: 'text', task: 'idea', settings: {}, prompt_input: null, scene_input: null } as const;
    mountPane(asset({ enhance }));

    const line = section('viewer-enhance')!.textContent ?? '';
    expect(line).toMatch(/^\s*Prompt written by the enhancer.*Fast · From an idea/);
    expect(line).not.toContain('Enhanced');
  });

  it('shows a file without settings as a kind and the size, with no lead, texts or settings', () => {
    const bare = asset({ recorded: {}, seed: null, model_label: null });
    mountPane(bare);

    const sections = assetDetailSections(bare);
    expect(sections.noSettings).toBe(true);
    expect([sections.card.lead, sections.texts, sections.moreSettings]).toEqual([[], [], []]);
    expect(sections.card.rows.map((row) => [row.label, row.value])).toEqual([['Size', '704 × 704']]);
    const card = section('viewer-generation')!;
    expect(card.querySelector('h3')?.textContent).toBe(sections.card.headline);
    expect(card.querySelector('h4')).toBeNull();
    expect(card.querySelector('[data-testid="viewer-enhance"]')).toBeNull();
    expect(section('viewer-prompt')).toBeNull();
    expect(section('viewer-more-settings')).toBeNull();
  });

  it('puts the kind and the model of a file in the band, the model as a heading', () => {
    mountPane(asset());

    const { card } = assetDetailSections(asset());
    expect([card.kicker, card.headline]).toEqual(['Text to image', 'Z-Image Turbo']);
    expect(section('viewer-generation')!.querySelector('h3')?.textContent).toBe(card.headline);
  });

  it('lists a LoRA with its weight, and one without a weight with an empty end', () => {
    mountPane(asset({ lora: '/l/detail.safetensors:0.8,/l/grain.safetensors' }));

    expect(assetDetailSections(asset({ lora: '/l/detail.safetensors:0.8,/l/grain.safetensors' })).card.loras).toEqual([{ name: 'detail', weight: '0.8' }, { name: 'grain', weight: null }]);
    const rows = Array.from(document.querySelectorAll('[aria-label="LoRAs"] li'));
    expect(rows.map((row) => Array.from(row.children).slice(1).map((cell) => cell.textContent))).toEqual([['detail', '0.8'], ['grain', '']]);
  });

  it('puts the prompt, a video\'s scene and action, and how the prompt was enhanced in the band, with the own words below it', () => {
    const enhance = { summary: 'Fast · Cinematic', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'a fox', scene_input: null } as const;
    mountPane(asset({ media_type: 'video', workflow: 'txt2vid', recorded: { workflow: 'txt2vid', scene: 'A bookshop.', prompt: 'The cat wakes.' }, enhance }));

    const shown = assetDetailSections(asset({ media_type: 'video', workflow: 'txt2vid', recorded: { workflow: 'txt2vid', scene: 'A bookshop.', prompt: 'The cat wakes.' }, enhance }));
    expect(shown.card.lead.map((block) => block.id)).toEqual(['scene', 'prompt']);
    expect(shown.card.enhance).toBe('Fast · Cinematic');
    const card = section('viewer-generation')!;
    expect(Array.from(card.querySelectorAll('[data-testid^="viewer-"]')).map((node) => node.getAttribute('data-testid'))).toEqual(['viewer-scene', 'viewer-prompt', 'viewer-enhance']);
    expect(card.querySelector('[data-testid="viewer-enhance"]')?.textContent).toContain(shown.card.enhance);
    expect(card.contains(section('viewer-prompt-input'))).toBe(false);
    expect(section('viewer-prompt-input')).not.toBeNull();
  });

  describe('Show all', () => {
    const LONG = 'A lone lighthouse on a basalt headland at blue hour. '.repeat(30).trim();
    const showAll = () => document.querySelector<HTMLButtonElement>('[data-testid="viewer-generation"] button[aria-controls]');

    // jsdom has no layout: a lead text reads as taller than its box exactly while the cut is on.
    let layoutCut = true;
    beforeEach(() => {
      layoutCut = true;
      Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get: () => 100 });
      Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get(this: HTMLElement) { return layoutCut && this.closest('.clamped') !== null ? 240 : 100; } });
    });
    afterEach(() => {
      Reflect.deleteProperty(HTMLElement.prototype, 'clientHeight');
      Reflect.deleteProperty(HTMLElement.prototype, 'scrollHeight');
    });

    const mountLong = () => mountPane(asset({ recorded: { workflow: 'txt2img', prompt: LONG } }));

    it('is offered when the text is cut, and not when it fits', () => {
      mountLong();
      expect(showAll()).not.toBeNull();

      document.body.replaceChildren();
      layoutCut = false;
      mountLong();
      expect(showAll()).toBeNull();
    });

    it('opens the text, reports it expanded while open, and cuts it again on the next press', () => {
      mountLong();
      const button = showAll()!;
      expect([button.getAttribute('aria-expanded'), document.getElementById(button.getAttribute('aria-controls')!)?.textContent]).toEqual(['false', expect.stringContaining('basalt')]);

      flushSync(() => button.click());
      expect(button.getAttribute('aria-expanded')).toBe('true');

      flushSync(() => button.click());
      expect(button.getAttribute('aria-expanded')).toBe('false');
    });

    it('can be reached with the keyboard', () => {
      mountLong();
      const button = showAll()!;

      expect(button.tagName).toBe('BUTTON');
      expect(button.tabIndex).toBeGreaterThanOrEqual(0);
      button.focus();
      expect(document.activeElement).toBe(button);
    });

    it('leaves the whole text to Copy while the text is cut', async () => {
      const writeText = vi.fn().mockResolvedValue(undefined);
      vi.stubGlobal('isSecureContext', true);
      Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
      mountLong();

      document.querySelector<HTMLButtonElement>('[data-testid="viewer-prompt"] button[aria-label="Copy prompt"]')!.click();
      await settle();

      expect(writeText).toHaveBeenCalledWith(LONG);
    });

    it('is offered for a file with no words only when its texts are cut', () => {
      mountPane(asset({ recorded: { workflow: 'upscale' }, model_label: null }));
      expect(showAll()).toBeNull();
    });
  });

  it('opens a source file that is in the gallery set, and shows the others as plain rows', () => {
    const start = asset({ id: 'out/start.png', file_path: '/in/start.png', width: 512, height: 768 });
    const shown = asset({ image_path: '/in/start.png', reference_images: ['/in/other.png'] });
    const { onopen } = mountPane(shown, vi.fn(), { assets: [shown, start] });

    const rows = Array.from(document.querySelectorAll('[data-testid="viewer-source"] [data-source]'));
    expect(rows.map((row) => row.tagName)).toEqual(['BUTTON', 'DIV']);
    expect(rows[0].querySelector('img')?.getAttribute('src')).toBe('/thumbs/out/pic.png');
    expect(rows[1].querySelector('img')).toBeNull();
    (rows[0] as HTMLButtonElement).click();
    expect(onopen).toHaveBeenCalledWith('out/start.png');
  });
});
