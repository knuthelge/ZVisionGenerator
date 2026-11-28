import { describe, expect, it } from 'vitest';

import type { GalleryAsset } from '$lib/types';
import { filterAdmits, matchesQuery, viewAdmits } from './galleryFilter';

describe('filterAdmits', () => {
  const image = { media_type: 'image' as const, project: 'A' };
  const topVideo = { media_type: 'video' as const, project: null };

  it('admits everything with all media', () => {
    expect([filterAdmits('all', image), filterAdmits('all', topVideo)]).toEqual([true, true]);
  });

  it('admits one kind of media', () => {
    expect([filterAdmits('image', image), filterAdmits('image', topVideo)]).toEqual([true, false]);
  });

  it('admits only the files in no project with Not in a project, whatever the media', () => {
    expect([filterAdmits('no_project', image), filterAdmits('no_project', topVideo)]).toEqual([false, true]);
  });
});

describe('viewAdmits', () => {
  const starredImage = { media_type: 'image' as const, project: null, starred: true };
  const plainImage = { media_type: 'image' as const, project: null };
  const starredVideo = { media_type: 'video' as const, project: 'A', starred: true };

  it.each([
    ['image', false, starredImage, true],
    ['image', false, plainImage, true],
    ['image', false, starredVideo, false],
    ['all', true, starredImage, true],
    ['all', true, plainImage, false],
    ['all', true, { ...plainImage, starred: false }, false],
    ['image', true, starredVideo, false],
    ['video', true, starredVideo, true],
    ['no_project', true, starredImage, true],
    ['no_project', true, starredVideo, false],
    ['no_project', true, plainImage, false],
  ] as const)('with the filter %s and the star toggle %s admits %j: %s', (filter, starred, asset, admitted) => {
    expect(viewAdmits(filter, starred, asset)).toBe(admitted);
  });
});

describe('matchesQuery', () => {
  const file = { prompt: 'A Lighthouse at dusk', filename: 'prompt_2026-11-28.png', enhance: { prompt_input: 'a tower on a cliff' } as GalleryAsset['enhance'] };

  it.each([
    ['dusk', true],
    ['LIGHTHOUSE', true],
    ['  lighthouse  ', true],
    ['tower on', true],
    ['2026-11', true],
    ['harbour', false],
  ])('searching %j matches the prompt, the own prompt or the file name: %s', (query, matched) => {
    expect(matchesQuery(file, query)).toBe(matched);
  });

  it('reads the scene, the own scene of an enhanced file and a song\'s lyrics too', () => {
    const video = { prompt: 'The camera pans.', scene: 'A lighthouse at dusk', filename: 'clip.mp4', enhance: { prompt_input: null, scene_input: 'a tower by the sea' } as GalleryAsset['enhance'] };
    const song = { prompt: 'upbeat synth-pop', lyrics: '[verse]\nHello there', filename: 'song.flac' };

    expect([matchesQuery(video, 'lighthouse'), matchesQuery(video, 'Tower BY the sea'), matchesQuery(video, 'harbour')]).toEqual([true, true, false]);
    expect([matchesQuery(song, 'hello THERE'), matchesQuery(song, 'chorus')]).toEqual([true, false]);
  });

  it('folds case the way the server does, so a German sharp s matches its spelling out', () => {
    expect(matchesQuery({ prompt: 'Straße am Hafen' }, 'STRASSE')).toBe(true);
    expect(matchesQuery({ prompt: 'STRASSE' }, 'straße')).toBe(true);
  });

  it('matches everything with a blank query', () => {
    expect([matchesQuery(file, ''), matchesQuery(file, '   '), matchesQuery({}, '')]).toEqual([true, true, true]);
  });

  it('reads a file with no prompt, no own prompt or no enhance record as having nothing to match', () => {
    expect(matchesQuery({ filename: 'a.png', enhance: null }, 'tower')).toBe(false);
    expect(matchesQuery({}, 'tower')).toBe(false);
  });
});

describe('viewAdmits with a search', () => {
  const lighthouse = { media_type: 'image' as const, project: null, starred: true, prompt: 'A lighthouse', filename: 'a.png' };

  it('admits only the files that match, and still applies the filter and the star toggle', () => {
    expect(viewAdmits('image', false, lighthouse, 'light')).toBe(true);
    expect(viewAdmits('image', false, lighthouse, 'harbour')).toBe(false);
    expect(viewAdmits('video', false, lighthouse, 'light')).toBe(false);
    expect(viewAdmits('all', true, { ...lighthouse, starred: false }, 'light')).toBe(false);
  });

  it('admits every file the filter admits when no search is given', () => {
    expect(viewAdmits('image', false, lighthouse)).toBe(true);
    expect(viewAdmits('image', false, lighthouse, '')).toBe(true);
  });
});
