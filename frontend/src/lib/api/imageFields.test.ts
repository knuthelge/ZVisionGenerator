import { describe, expect, it } from 'vitest';

import { appendImageFields, hasImages } from './imageFields';
import type { SentImages } from '$lib/types';

const NONE: SentImages = { image: null, end: null, references: [] };

function entries(formData: FormData): [string, string][] {
  return [...formData.entries()].map(([key, value]) => [key, value instanceof File ? `file:${value.name}` : value]);
}

describe('appendImageFields', () => {
  it('sends a path as its path field and an upload as its file field', () => {
    const form = new FormData();
    appendImageFields(form, { image: '/in/a.png', end: new File(['x'], 'last.png'), references: [] });
    expect(entries(form)).toEqual([['image_path', '/in/a.png'], ['end_image_file', 'file:last.png']]);
  });

  it('sends the references as one repeated field in row order, a file or a path each, and skips an empty row', () => {
    const form = new FormData();
    appendImageFields(form, { ...NONE, references: [{ path: '/in/r1.png' }, { file: new File(['x'], 'r2.png'), path: '' }, { file: null, path: '' }, { path: '/in/r4.png' }] });
    expect(entries(form)).toEqual([['reference', '/in/r1.png'], ['reference', 'file:r2.png'], ['reference', '/in/r4.png']]);
  });

  it('adds nothing for no images', () => {
    const form = new FormData();
    appendImageFields(form, NONE);
    expect([...form.keys()]).toEqual([]);
  });
});

describe('hasImages', () => {
  it('is true for any image and false for none or for rows without a file or a path', () => {
    expect(hasImages(NONE)).toBe(false);
    expect(hasImages({ ...NONE, references: [{ file: null, path: '' }] })).toBe(false);
    expect(hasImages({ ...NONE, image: '/a.png' })).toBe(true);
    expect(hasImages({ ...NONE, end: new File(['x'], 'e.png') })).toBe(true);
    expect(hasImages({ ...NONE, references: [{ path: '/r.png' }] })).toBe(true);
  });
});
