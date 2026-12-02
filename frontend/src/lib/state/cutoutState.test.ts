import { describe, expect, it } from 'vitest';

import type { GalleryAsset } from '$lib/types';
import { canCutOut } from './cutoutState';

const asset = { id: 'out/a.png', filename: 'a.png', media_type: 'image', file_path: '/outputs/out/a.png' } as GalleryAsset;

describe('canCutOut', () => {
  it('is true for an image with a file that is not a cut-out', () => {
    expect(canCutOut(asset)).toBe(true);
    expect(canCutOut({ ...asset, transparent: false })).toBe(true);
  });

  it.each([
    ['a cut-out', { transparent: true }],
    ['a video', { media_type: 'video' as const }],
    ['an audio take', { media_type: 'audio' as const }],
    ['an image without a file', { file_path: undefined }],
    ['an image with an empty path', { file_path: '' }],
  ])('is false for %s', (_name, overrides) => {
    expect(canCutOut({ ...asset, ...overrides })).toBe(false);
  });
});
