// @ts-expect-error Internal Svelte client helpers are the stable mount API in this jsdom test harness.
import { flushSync, mount, unmount } from '../../../node_modules/svelte/src/index-client.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { DownloadRequestResult } from '$lib/state/downloads.svelte';
import type { ModelOption } from '$lib/types';
import { imageMemory, singleMemory } from '../../test-utils/memory';
import FirstRunDialog from './FirstRunDialog.svelte';

const models: ModelOption[] = [
  { id: 'klein9b', label: 'FLUX.2 Klein 9B', type: 'image', download_size_label: '35 GB' },
  { id: 'zit', label: 'Z-Image Turbo', type: 'image', download_size_label: '33 GB' },
  { id: 'krea2', label: 'Krea 2 Turbo', type: 'image', download_size_label: null },
];

describe('FirstRunDialog', () => {
  let app: Record<string, unknown> | null = null;
  const ondownload = vi.fn<(model: ModelOption) => Promise<DownloadRequestResult>>();
  const onskip = vi.fn();
  const onclose = vi.fn();

  beforeEach(() => {
    ondownload.mockReset();
    ondownload.mockResolvedValue('queued');
    onskip.mockReset();
    onclose.mockReset();
    // jsdom has no Web Animations API, which the mascot's blend calls.
    Element.prototype.animate = vi.fn(() => ({ cancel: vi.fn(), finished: Promise.resolve(), onfinish: null })) as unknown as Element['animate'];
  });

  afterEach(async () => {
    if (app) { await unmount(app); app = null; }
    document.body.innerHTML = '';
    delete (Element.prototype as Partial<Element>).animate;
  });

  function open(props: { recommended?: string | null; models?: ModelOption[] } = {}): void {
    app = flushSync(() => mount(FirstRunDialog, {
      target: document.body,
      props: { models: props.models ?? models, recommended: 'recommended' in props ? props.recommended : 'klein9b', ondownload, onskip, onclose },
    }));
  }

  const radio = (id: string) => document.querySelector(`[data-testid="first-run-model-${id}"]`) as HTMLInputElement;
  const action = (name: string) => document.querySelector(`[data-action="${name}"]`) as HTMLButtonElement;
  const settle = async () => { await Promise.resolve(); await Promise.resolve(); flushSync(); };

  it('is a labelled dialog with one radio group holding every model', () => {
    open();

    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    expect(document.getElementById(dialog.getAttribute('aria-labelledby')!)?.textContent).toBeTruthy();
    expect(document.getElementById(dialog.getAttribute('aria-describedby')!)?.textContent).toBeTruthy();
    const radios = Array.from(document.querySelectorAll<HTMLInputElement>('input[type="radio"]'));
    expect(radios.map((input) => input.value)).toEqual(['klein9b', 'zit', 'krea2']);
    expect(new Set(radios.map((input) => input.name)).size).toBe(1);
  });

  it('preselects the recommended model and names it on the Download button', () => {
    open();

    expect(radio('klein9b').checked).toBe(true);
    expect(action('first-run-download').textContent).toContain('Download FLUX.2 Klein 9B');
  });

  it('preselects the first model when none is recommended', () => {
    open({ recommended: null });

    expect(radio('klein9b').checked).toBe(true);
    expect(document.querySelector('[data-testid="first-run-recommended"]')).toBeNull();
  });

  it('shows names and sizes but never an alias, and leaves out an unknown size', () => {
    open();

    const text = document.body.textContent ?? '';
    expect(text).toContain('≈35 GB');
    expect(text).toContain('≈33 GB');
    expect(text).not.toContain('klein9b');
    expect(text).not.toContain('krea2');
    expect(document.querySelectorAll('[data-testid="first-run-size"]')).toHaveLength(1);
  });

  describe('the memory words', () => {
    const withMemory = (status: 'fits' | 'tight' | 'too_large', overrides: Partial<ModelOption> = {}): ModelOption => ({
      id: 'klein9b', label: 'FLUX.2 Klein 9B', type: 'image', download_size_label: '35 GB', memory: singleMemory(status), ...overrides,
    });
    const line = () => document.querySelector('[data-testid="first-run-recommended-line"]') as HTMLElement | null;
    const lineText = () => line()?.textContent?.replace(/\s+/g, ' ').trim();

    it.each(['fits', 'tight', 'too_large'] as const)("marks the recommended card's memory word for a %s model, with the size beside it", (status) => {
      open({ models: [withMemory(status), ...models.slice(1)] });

      const words = line()!.querySelectorAll<HTMLElement>('[data-status]');
      expect(words).toHaveLength(1);
      expect(words[0].dataset.status).toBe(status);
      expect(lineText()).toContain('≈35 GB download');
    });

    it('shows the size alone on the card when no memory is known', () => {
      open({ models: [withMemory('fits', { memory: null }), ...models.slice(1)] });

      expect(lineText()).toBe('≈35 GB download');
      expect(line()!.querySelector('[data-status]')).toBeNull();
    });

    it('shows the sentence and no size when the size is unknown', () => {
      open({ models: [withMemory('tight', { download_size_label: null }), ...models.slice(1)] });

      expect(line()!.querySelector<HTMLElement>('[data-status]')?.dataset.status).toBe('tight');
      expect(lineText()).not.toContain('GB');
    });

    it("judges a model at its best level: Fits when any quantization fits, on the card and on a row", () => {
      open({ models: [withMemory('fits', { memory: imageMemory('none') }), { id: 'zit', label: 'Z-Image Turbo', type: 'image', download_size_label: '33 GB', memory: imageMemory('none') }] });

      expect(line()!.querySelector<HTMLElement>('[data-status]')?.dataset.status).toBe('fits');
      const word = radio('zit').closest('label')!.querySelector<HTMLElement>('[data-testid="first-run-word"]');
      expect(word?.dataset.status).toBe('fits');
      expect(word?.textContent).toContain('Fits');
    });

    it("shows each other row's word, coloured, before its size", () => {
      open({
        models: [
          withMemory('fits'),
          { id: 'zit', label: 'Z-Image Turbo', type: 'image', download_size_label: '33 GB', memory: singleMemory('too_large') },
          { id: 'krea2', label: 'Krea 2 Turbo', type: 'image', download_size_label: null, memory: singleMemory('tight') },
          { id: 'moss', label: 'MOSS-Image', type: 'image', download_size_label: '28 GB', memory: null },
        ],
      });

      const row = (id: string) => radio(id).closest('label') as HTMLElement;
      const word = (id: string) => row(id).querySelector<HTMLElement>('[data-testid="first-run-word"]');
      expect(word('zit')?.dataset.status).toBe('too_large');
      expect(word('zit')?.textContent).toContain('Too large');
      expect(word('krea2')?.dataset.status).toBe('tight');
      expect(row('krea2').querySelector('[data-testid="first-run-size"]')).toBeNull();
      expect(word('moss')).toBeNull();
      expect(row('moss').querySelector('[data-testid="first-run-size"]')?.textContent).toBe('≈28 GB');
      const size = row('zit').querySelector('[data-testid="first-run-size"]')!;
      expect(word('zit')!.compareDocumentPosition(size) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    });

    it('does not change which model is recommended or preselected', () => {
      open({ models: [withMemory('too_large'), ...models.slice(1)] });

      expect(radio('klein9b').checked).toBe(true);
      expect(document.querySelector('[data-testid="first-run-recommended"]')).not.toBeNull();
    });
  });

  it('downloads the model that was chosen', async () => {
    open();

    radio('zit').click();
    flushSync();
    expect(action('first-run-download').textContent).toContain('Download Z-Image Turbo');
    action('first-run-download').click();
    await settle();

    expect(ondownload).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ id: 'zit' }));
  });

  it('does nothing on Enter in the group', () => {
    open();
    const event = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true });

    radio('klein9b').dispatchEvent(event);

    expect(event.defaultPrevented).toBe(true);
    expect(ondownload).not.toHaveBeenCalled();
  });

  it('locks the choice and the buttons while the download is prepared, keeping Download focusable', async () => {
    let finish: (result: DownloadRequestResult) => void = () => undefined;
    ondownload.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    open();

    action('first-run-download').click();
    flushSync();

    expect((document.querySelector('[data-testid="first-run-models"]') as HTMLFieldSetElement).disabled).toBe(true);
    expect(action('first-run-download').getAttribute('aria-disabled')).toBe('true');
    expect(action('first-run-download').disabled).toBe(false);
    expect(action('first-run-skip').getAttribute('aria-disabled')).toBe('true');
    action('first-run-download').click();
    action('first-run-skip').click();
    expect(ondownload).toHaveBeenCalledOnce();
    expect(onskip).not.toHaveBeenCalled();

    finish('declined');
    await settle();

    expect((document.querySelector('[data-testid="first-run-models"]') as HTMLFieldSetElement).disabled).toBe(false);
    expect(action('first-run-download').getAttribute('aria-disabled')).toBeNull();
  });

  it('hands Skip to the caller', () => {
    open();

    action('first-run-skip').click();

    expect(onskip).toHaveBeenCalledOnce();
  });

  it('reports the backdrop as a close', () => {
    open();

    (document.querySelector('button[aria-label="Close dialog"]') as HTMLButtonElement).click();

    expect(onclose).toHaveBeenCalledOnce();
  });
});
