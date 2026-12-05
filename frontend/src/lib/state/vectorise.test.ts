import { describe, expect, it } from 'vitest';

import {
  COLOURS_RANGE,
  DETAIL_RANGE,
  kindDefaults,
  LARGE_SVG_BYTES,
  SMOOTHNESS_RANGE,
  sizeLine,
  svgFileName,
  usesColours,
  vectoriseBody,
  VECTORISE_KINDS,
  type VectoriseKind,
} from './vectorise';

describe('kinds and defaults', () => {
  it('lists the four kinds, Illustration first', () => {
    expect(VECTORISE_KINDS.map((kind) => kind.id)).toEqual(['illustration', 'logo', 'line_art', 'poster']);
  });

  it.each<[VectoriseKind, number, number, number]>([
    ['illustration', 16, 7, 4],
    ['logo', 6, 5, 6],
    ['line_art', 2, 7, 4],
    ['poster', 64, 4, 4],
  ])('starts %s at colours %i, detail %i, smoothness %i', (kind, colours, detail, smoothness) => {
    expect(kindDefaults(kind)).toEqual({ colours, detail, smoothness });
  });

  it('keeps every default inside its range', () => {
    for (const { id } of VECTORISE_KINDS) {
      const { colours, detail, smoothness } = kindDefaults(id);
      expect(colours).toBeGreaterThanOrEqual(COLOURS_RANGE.min);
      expect(colours).toBeLessThanOrEqual(COLOURS_RANGE.max);
      expect(detail).toBeGreaterThanOrEqual(DETAIL_RANGE.min);
      expect(detail).toBeLessThanOrEqual(DETAIL_RANGE.max);
      expect(smoothness).toBeGreaterThanOrEqual(SMOOTHNESS_RANGE.min);
      expect(smoothness).toBeLessThanOrEqual(SMOOTHNESS_RANGE.max);
    }
  });

  it('hands out a copy, so a caller cannot change the defaults', () => {
    const defaults = kindDefaults('logo');
    defaults.colours = 40;
    expect(kindDefaults('logo').colours).toBe(6);
  });

  it('has the ranges of the server', () => {
    expect(COLOURS_RANGE).toEqual({ min: 2, max: 64 });
    expect(DETAIL_RANGE).toEqual({ min: 0, max: 10 });
    expect(SMOOTHNESS_RANGE).toEqual({ min: 0, max: 10 });
  });

  it('turns Colours off for Line art only', () => {
    expect(VECTORISE_KINDS.filter((kind) => !usesColours(kind.id)).map((kind) => kind.id)).toEqual(['line_art']);
  });
});

describe('vectoriseBody', () => {
  it('maps the asset, the kind and the three values to the request fields', () => {
    expect(vectoriseBody('a.png', 'poster', { colours: 64, detail: 4, smoothness: 4 })).toEqual({
      asset_id: 'a.png',
      kind: 'poster',
      colours: 64,
      detail: 4,
      smoothness: 4,
    });
  });
});

describe('svgFileName', () => {
  it.each([
    ['photo.png', 'photo.svg'],
    ['photo.jpg', 'photo.svg'],
    ['photo.webp', 'photo.svg'],
    ['a.b.png', 'a.b.svg'],
    ['no-extension', 'no-extension.svg'],
    ['.hidden', '.hidden.svg'],
  ])('turns %s into %s', (name, expected) => {
    expect(svgFileName(name)).toBe(expected);
  });
});

describe('sizeLine', () => {
  it('counts shapes and sizes the file', () => {
    expect(sizeLine(56, 18 * 1024)).toBe('56 shapes · 18 KB');
  });

  it('says "1 shape" for one', () => {
    expect(sizeLine(1, 900)).toBe('1 shape · 900 B');
  });

  it('writes megabytes for a large file', () => {
    expect(sizeLine(8827, 1.3 * 1024 * 1024)).toBe('8827 shapes · 1.3 MB');
  });
});

describe('LARGE_SVG_BYTES', () => {
  it('is one megabyte', () => {
    expect(LARGE_SVG_BYTES).toBe(1024 * 1024);
  });
});
