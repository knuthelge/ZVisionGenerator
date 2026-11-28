import { describe, expect, it } from 'vitest';

import type { ModelOption } from '$lib/types';
import { imageMemory } from '../../test-utils/memory';
import { modelMenuOptions } from './modelMenu';

const model = (overrides: Partial<ModelOption> = {}): ModelOption => ({ id: 'm', label: 'Model', type: 'image', downloaded: true, ...overrides });
const noStatus = () => null;

describe('modelMenuOptions', () => {
  it('gives a downloaded model one line: its name', () => {
    expect(modelMenuOptions([model({ memory: imageMemory('8') })], noStatus)).toEqual([{ value: 'm', label: 'Model' }]);
  });

  it('has no second line for a model whose download state is not known', () => {
    expect(modelMenuOptions([model({ downloaded: null })], noStatus)[0].hint).toBeUndefined();
  });

  it('puts the download size under a model that is not downloaded', () => {
    const [option] = modelMenuOptions([model({ downloaded: false, download_size_label: '24 GB' })], noStatus);

    expect(option).toEqual({ value: 'm', label: 'Model', hint: '24 GB download' });
  });

  it('takes the size of a video or audio model from its memory answer', () => {
    const memory = { ...imageMemory('8'), download_size_label: '104 GB' };
    expect(modelMenuOptions([model({ type: 'video', downloaded: false, memory })], noStatus)[0].hint).toBe('104 GB download');
  });

  it('says Not downloaded when the size is not known', () => {
    expect(modelMenuOptions([model({ downloaded: false, download_size_label: null })], noStatus)[0].hint).toBe('Not downloaded');
    expect(modelMenuOptions([model({ downloaded: false })], noStatus)[0].hint).toBe('Not downloaded');
  });

  it('shows the download\'s progress while one runs or waits, in place of the size', () => {
    const [option] = modelMenuOptions([model({ downloaded: false, download_size_label: '24 GB' })], () => 'Downloading 42%');

    expect(option.hint).toBe('Downloading 42%');
  });
});
