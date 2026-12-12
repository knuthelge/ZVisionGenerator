import { describe, it, expect } from 'vitest';
import {
  canSubmitText,
  effectiveEnhanceSettings,
  entryEnhanceSpec,
  enhanceContext,
  enhanceImages,
  enhancePhaseMessage,
  enhancedSourceFor,
  anyEnhancedUsed,
  actionOnlyBlocked,
  defaultParts,
  effectiveFormat,
  effectiveTier,
  isJsonCaption,
  prettyCaption,
  submittedCaption,
  enhancedPartUsed,
  hasAudio,
  ideaSettingsPayload,
  enhancedStaleReason,
  rememberedParts,
  runParts,
  settingsPayload,
  submittedPair,
  submittedNextParts,
  enhancedBoxUsed,
  submittedPrompt,
  withRememberedParts,
  workflowMode,
  DEFAULT_ENHANCE_SETTINGS,
  enhanceSettingsKey,
  isDefaultEnhanceSettings,
  CUSTOM_PALETTE,
  restoredEnhanceSettings,
  reusedEnhance,
} from './promptEnhance';
import { createNdjsonParser } from '$lib/api/promptEnhance';
import { EMPTY_AUDIO_MATRIX } from '../../test-utils/workspace';
import type { DraftState, EnhanceFrame, EnhanceSettings, PromptEnhancerContract } from '$lib/types';

function state(overrides: Partial<DraftState> = {}): DraftState {
  return {
    workflow: 'txt2img',
    promptSource: 'inline',
    prompt: 'a fox',
    scene: '',
    jsonPromptEnabled: false,
    enhanceAuto: false,
    enhancedPrompt: '',
    enhancedScene: '',
    nextParts: [],
    enhancedNextParts: [],
    autoChain: false,
    enhancedFrom: null,
    enhanceSettings: null,
    extendFrom: null,
    ...overrides,
  } as DraftState;
}

const SETTINGS: EnhanceSettings = { style: 'keep', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'same', motion: [], sound: [], note: '' };

describe('Fast/Smart and Text/JSON', () => {
  const contract = (smart: PromptEnhancerContract['smart']): PromptEnhancerContract =>
    ({ matrix: { axes: [], defaults: SETTINGS }, audio_matrix: EMPTY_AUDIO_MATRIX, model: 'fast/m', revision: null, downloaded: true, download_size_label: null, default_max_words: 300, smart, error: null }) as PromptEnhancerContract;

  it('runs Smart only when chosen and available', () => {
    const available = contract({ downloaded: false, download_size_label: '19 GB', unavailable: null });
    expect(effectiveTier(state({ enhanceModel: 'smart' }), available)).toBe('smart');
    expect(effectiveTier(state({ enhanceModel: 'fast' }), available)).toBe('fast');
    expect(effectiveTier(state({ enhanceModel: 'smart' }), contract({ downloaded: false, download_size_label: null, unavailable: 'Needs about 9 GB of memory.' }))).toBe('fast');
    expect(effectiveTier(state({ enhanceModel: 'smart' }), contract(null))).toBe('fast');
  });

  it('writes JSON only for image models that take JSON captions', () => {
    expect(effectiveFormat(state({ enhanceFormat: 'json' }), true)).toBe('json');
    expect(effectiveFormat(state({ enhanceFormat: 'json' }), false)).toBe('text');
    expect(effectiveFormat(state({ enhanceFormat: 'json', workflow: 'txt2vid' }), true)).toBe('text');
  });

  it('detects and lays out captions', () => {
    expect(isJsonCaption('{"high_level_description":"x"}')).toBe(true);
    expect(isJsonCaption('{a|b} fox')).toBe(false);
    expect(prettyCaption('{"a":1}')).toBe('{\n  "a": 1\n}');
    expect(prettyCaption('a fox')).toBe('a fox');
  });

  it('submits an Enhanced caption as the JSON prompt', () => {
    expect(submittedCaption(state({ enhancedPrompt: '{\n  "a": 1\n}' }))).toBe('{\n  "a": 1\n}');
    expect(submittedCaption(state({ enhancedPrompt: 'A fox in snow.' }))).toBeNull();
    expect(submittedCaption(state({ enhancedPrompt: '{"a":1}', enhanceAuto: true }))).toBeNull();
    expect(submittedCaption(state({ enhancedPrompt: '{"a":1}', workflow: 'txt2vid' }))).toBeNull();
  });

});

describe('submission rule', () => {
  it.each([
    [{}, false, 'a fox'],
    [{ enhancedPrompt: 'A fox in snow.' }, true, 'A fox in snow.'],
    [{ enhancedPrompt: '   ' }, false, 'a fox'],
    [{ enhancedPrompt: 'A fox in snow.', promptSource: 'file' as const }, false, 'a fox'],
    [{ enhancedPrompt: 'A fox in snow.', jsonPromptEnabled: true }, false, 'a fox'],
    [{ enhancedPrompt: 'A fox in snow.', enhanceAuto: true }, false, 'a fox'],
  ])('%o → override %s', (overrides, active, prompt) => {
    expect(anyEnhancedUsed(state(overrides))).toBe(active);
    expect(submittedPrompt(state(overrides))).toBe(prompt);
  });
});

describe('later boxes (Auto chain)', () => {
  const chained = { workflow: 'txt2vid' as const, autoChain: true, prompt: 'She walks.', nextParts: ['', 'Mine 3', ''], enhancedNextParts: ['Enhanced 2', '', 'Enhanced 4'] };

  it('picks each box on its own: Enhanced where it has text, yours otherwise', () => {
    expect(submittedNextParts(state(chained))).toEqual(['Enhanced 2', 'Mine 3', 'Enhanced 4']);
    expect(submittedNextParts(state({ ...chained, nextParts: [] }))).toEqual(['Enhanced 2', '', 'Enhanced 4']);
    expect(submittedNextParts(state({ ...chained, enhancedNextParts: [] }))).toEqual(['', 'Mine 3', '']);
  });

  it('sends the boxes beyond the Enhanced ones blank once the rewrite covers them', () => {
    const written = { prompt: 'She walks.', scene: '', mode: 'video' as const, nextParts: ['', '', 'Mine 4'], parts: 3 };
    const overflow = { ...chained, nextParts: ['', '', 'Mine 4'], enhancedNextParts: ['Enhanced 2', 'Enhanced 3'], enhancedFrom: written };

    expect(submittedNextParts(state(overflow))).toEqual(['Enhanced 2', 'Enhanced 3', '']);
    // Without a written-for part count, or with no Enhanced box used, your overflow box stays.
    expect(submittedNextParts(state({ ...overflow, enhancedFrom: null }))).toEqual(['Enhanced 2', 'Enhanced 3', 'Mine 4']);
    expect(submittedNextParts(state({ ...overflow, enhancedNextParts: ['', ''] }))).toEqual(['', '', 'Mine 4']);
  });

  it.each([
    ['no Enhanced text', { enhancedNextParts: [] }, false],
    ['a box with text', {}, true],
    ['a blank box only', { enhancedNextParts: ['  ', ''] }, false],
    ['Auto chain off', { autoChain: false }, false],
    ['Enhance each image on', { enhanceAuto: true }, false],
    ['a prompt file', { promptSource: 'file' as const }, false],
    ['an image', { workflow: 'txt2img' as const }, false],
  ])('counts the boxes as used with %s: %s', (_name, overrides, used) => {
    expect(anyEnhancedUsed(state({ ...chained, ...overrides }))).toBe(used);
  });

  it('marks a box as used only when its own Enhanced text has text', () => {
    const boxes = state(chained);
    expect([0, 1, 2].map((index) => enhancedBoxUsed(boxes, index))).toEqual([true, false, true]);
  });

  it('sends part_seconds in the context only while the plan reads two or more parts', () => {
    const video = state({ workflow: 'txt2vid', ratio: '16:9', frameCount: 97, fps: 24 });
    expect(enhanceContext(video, true, null, false, 0, false, 97, [4, 4, 3])).toMatchObject({ frames: 97, part_seconds: [4, 4, 3] });
    expect(enhanceContext(video, true, null, false, 0, false, 97, null)).not.toHaveProperty('part_seconds');
    expect(enhanceContext(video, true, null, false, 0, false, 97, [8])).not.toHaveProperty('part_seconds');
    const extending = state({ workflow: 'extend', extendSourcePath: '/a.mp4', extendFrames: 160 });
    expect(enhanceContext(extending, true, true, false, 0, false, 40, [4, 4])).toMatchObject({ extend_frames: 40, part_seconds: [4, 4] });
  });

  it('records your boxes and the part count a run was written for', () => {
    expect(enhancedSourceFor(state({ ...chained, scene: 'A pier.' }), 4)).toEqual({ prompt: 'She walks.', scene: 'A pier.', mode: 'video', nextParts: ['', 'Mine 3', ''], parts: 4 });
    expect(enhancedSourceFor(state({ ...chained, scene: 'A pier.' }))).toEqual({ prompt: 'She walks.', scene: 'A pier.', mode: 'video' });
  });

  it('says Writing N parts for a run that writes a text for each part', () => {
    expect(enhancePhaseMessage('generating', null, false, 4)).toBe('Writing 4 parts…');
    expect(enhancePhaseMessage('generating', null, false, 0)).toBe('Enhancing…');
    expect(enhancePhaseMessage('loading', null, false, 4)).toBe('Loading enhancer…');
  });
});

describe('enhancedStaleReason with later boxes', () => {
  const written = { prompt: 'She walks.', scene: '', mode: 'video' as const, nextParts: ['', 'Mine 3'], parts: 3 };
  const base = { workflow: 'txt2vid' as const, autoChain: true, prompt: 'She walks.', nextParts: ['', 'Mine 3'], enhancedPrompt: 'x', enhancedNextParts: ['a', 'b'], enhancedFrom: written };

  it('says nothing while the boxes and the part count match', () => {
    expect(enhancedStaleReason(state(base), 3)).toBeNull();
    expect(enhancedStaleReason(state({ ...base, nextParts: ['', 'Mine 3', ''] }), 3)).toBeNull();
  });

  it('names Parts when your boxes changed', () => {
    expect(enhancedStaleReason(state({ ...base, nextParts: ['Mine 2', 'Mine 3'] }), 3)).toBe('Your Parts changed since this was written.');
    expect(enhancedStaleReason(state({ ...base, prompt: 'She runs.', nextParts: ['Mine 2', 'Mine 3'] }), 3)).toBe('Your Action and Parts changed since this was written.');
  });

  it('names the number of parts when the plan reads another count, or a clip', () => {
    expect(enhancedStaleReason(state(base), 4)).toBe('The number of parts changed since this was written.');
    expect(enhancedStaleReason(state(base), null)).toBe('The number of parts changed since this was written.');
  });

  it('does not judge the count of a text written for a clip, and counts boxes as Enhanced text', () => {
    expect(enhancedStaleReason(state({ ...base, enhancedFrom: { prompt: 'She walks.', scene: '', mode: 'video' } }), 4)).toBeNull();
    expect(enhancedStaleReason(state({ ...base, enhancedPrompt: '', enhancedNextParts: ['a', ''] }), 4)).toBe('The number of parts changed since this was written.');
    expect(enhancedStaleReason(state({ ...base, enhancedPrompt: '', enhancedNextParts: [] }), 4)).toBeNull();
  });
});

describe('enhancedStaleReason', () => {
  const made = { prompt: 'a fox', scene: '', mode: 'image' as const };
  const video = { workflow: 'txt2vid' as const, enhancedPrompt: 'x', enhancedScene: 'y' };

  it.each([
    ['the prompt changed in an image', { prompt: 'a cat', enhancedPrompt: 'x', enhancedFrom: made }, 'Your Prompt changed since this was written.'],
    ['the action changed in a video', { ...video, prompt: 'a cat', enhancedFrom: { ...made, mode: 'video' as const } }, 'Your Action changed since this was written.'],
    ['the scene changed in a video', { ...video, scene: 'a hall', enhancedFrom: { ...made, mode: 'video' as const } }, 'Your Scene changed since this was written.'],
    ['the scene and the action changed in a video', { ...video, scene: 'a hall', prompt: 'a cat', enhancedFrom: { ...made, mode: 'video' as const } }, 'Your Scene and Action changed since this was written.'],
    ['the workflow went from image to video', { ...video, enhancedFrom: made }, 'The workflow changed since this was written.'],
    ['the extension changed', { workflow: 'extend' as const, enhancedPrompt: 'x', enhancedFrom: { ...made, mode: 'video' as const, sourceVideoPath: '/a.mp4' }, extendSourcePath: '/b.mp4' }, 'The extension changed since this was written.'],
  ])('names what changed when %s', (_name, overrides, reason) => {
    expect(enhancedStaleReason(state(overrides))).toBe(reason);
  });

  it('says nothing while the text matches, for hand-typed text and for an empty box', () => {
    expect(enhancedStaleReason(state({ enhancedPrompt: 'x', enhancedFrom: made }))).toBeNull();
    expect(enhancedStaleReason(state({ prompt: 'a cat', enhancedPrompt: 'x', enhancedFrom: null }))).toBeNull();
    expect(enhancedStaleReason(state({ prompt: 'a cat', enhancedPrompt: '', enhancedFrom: made }))).toBeNull();
  });

  it('says nothing with Enhance each image on: no Enhanced text is sent, so none is out of date', () => {
    const changed = { prompt: 'a cat', enhancedPrompt: 'x', enhancedFrom: made };
    expect(enhancedStaleReason(state(changed))).not.toBeNull();
    expect(enhancedStaleReason(state({ ...changed, enhanceAuto: true }))).toBeNull();
  });
});

describe('sound, direction and context', () => {
  it('sends sound only for video with audio', () => {
    const settings = { ...SETTINGS, motion: ['action'], sound: ['music'], note: 'at dusk' };
    expect(settingsPayload(settings, 'video', true)).toMatchObject({ motion: ['action'], sound: ['music'], note: 'at dusk' });
    expect(settingsPayload(settings, 'video', false)).not.toHaveProperty('sound');
    expect(settingsPayload(settings, 'image', true)).not.toHaveProperty('sound');
    expect(settingsPayload(settings, 'image').note).toBe('at dusk');
  });

  it('fills sound and note when the saved settings lack them', () => {
    const saved = { style: 'anime', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: [], length: 'same', motion: [] } as unknown as EnhanceSettings;
    const result = effectiveEnhanceSettings(state({ enhanceSettings: saved }), undefined);
    expect(result).toMatchObject({ style: 'anime', sound: [], note: '' });
  });

  it('describes the video job', () => {
    const video = state({ workflow: 'img2vid', ratio: '9:16', dimensionMode: 'ratio', width: 704, height: 448, frameCount: 97, fps: 24, audio: true });
    expect(enhanceContext(video)).toEqual({ ratio: '9:16', width: null, height: null, frames: 97, fps: 24, audio: true, reference_image: true, references: 0, end_image: false });
    expect(hasAudio(video)).toBe(true);
  });

  it('tells the enhancer about a last frame for a video job only', () => {
    const video = state({ workflow: 'img2vid', frameCount: 97, fps: 24 });
    expect(enhanceContext(video, true, null, true).end_image).toBe(true);
    expect(enhanceContext(video).end_image).toBe(false);
    expect(enhanceContext(state({ workflow: 'img2img' }), true, null, true).end_image).toBe(false);
  });

  it('writes for part 1 while the job is made in parts: a clip\'s frames, an extension\'s new frames', () => {
    const video = state({ workflow: 'txt2vid', frameCount: 481, fps: 24 });
    expect(enhanceContext(video, true, null, false, 0, false, 97)).toMatchObject({ frames: 97 });
    expect(enhanceContext(video, true, null, false, 0, false, null)).toMatchObject({ frames: 481 });
    expect(enhanceContext(video)).toMatchObject({ frames: 481 });
    const extending = state({ workflow: 'extend', extendSourcePath: '/in/c.mp4', extendFrames: 160, model: 'ltx-8' });
    expect(enhanceContext(extending, true, true, false, 0, false, 40)).toMatchObject({ extend_frames: 40 });
    expect(enhanceContext(extending, true, true)).toMatchObject({ extend_frames: 160 });
    expect(enhanceContext(state({ workflow: 'txt2img' }), true, null, false, 0, false, 97).frames).toBeNull();
  });

  it('has no audio where the video backend writes none', () => {
    const video = state({ workflow: 'txt2vid', frameCount: 97, fps: 24, audio: true });
    expect(hasAudio(video, false)).toBe(false);
    expect(enhanceContext(video, false).audio).toBe(false);
  });

  it('has no generated sound while an audio track is in effect, and says so in the context', () => {
    const video = state({ workflow: 'txt2vid', audio: true });
    expect(hasAudio(video, true, null, true)).toBe(false);
    expect(enhanceContext(video, true, null, false, 0, true)).toMatchObject({ audio: false, audio_track: true });
    expect(enhanceContext(video)).not.toHaveProperty('audio_track');
    const extending = state({ workflow: 'extend', audio: true, extendSourcePath: '/in/c.mp4' });
    expect(enhanceContext(extending, true, true, false, 0, true)).toMatchObject({ audio: false, audio_track: true });
    expect(enhanceContext(extending, true, true)).toMatchObject({ audio: true });
    expect(enhanceContext(extending, true, true)).not.toHaveProperty('audio_track');
  });

  it('describes the image job without video facts', () => {
    const image = state({ workflow: 'txt2img', ratio: '2:3', dimensionMode: 'custom', width: 1024, height: 576, frameCount: 97, fps: 24, audio: true });
    expect(enhanceContext(image)).toEqual({ ratio: '2:3', width: 1024, height: 576, frames: null, fps: null, audio: false, reference_image: false, references: 0, end_image: false });
  });
});

describe('images sent with an enhancement', () => {
  const sent = { image: '/in/a.png', end: '/in/z.png', references: [{ path: '/in/r1.png' }, { path: '/in/r2.png' }] };

  it('sends the start image, the last frame and the counted references of a video job', () => {
    const context = enhanceContext(state({ workflow: 'img2vid', frameCount: 97, fps: 24 }), true, null, true, 1);
    expect(enhanceImages(context, sent)).toEqual({ image: '/in/a.png', end: '/in/z.png', references: [{ path: '/in/r1.png' }] });
  });

  it('leaves out images the job does not use', () => {
    const context = enhanceContext(state({ workflow: 'txt2img' }), true, null, false, 0);
    expect(enhanceImages(context, sent)).toBeUndefined();
    expect(enhanceImages(enhanceContext(state({ workflow: 'img2img' })), sent)).toEqual({ image: '/in/a.png', end: null, references: [] });
  });

  it('sends the counted references of an extension and no start or last image', () => {
    const extending = state({ workflow: 'extend', extendSourcePath: '/in/c.mp4', extendFrames: 48 });
    expect(enhanceImages(enhanceContext(extending, true, true, false, 1), sent)).toEqual({ image: null, end: null, references: [{ path: '/in/r1.png' }] });
    expect(enhanceImages(enhanceContext(extending, true, true, false, 0), sent)).toBeUndefined();
  });

  it('sends none without images', () => {
    expect(enhanceImages(enhanceContext(state({ workflow: 'img2img' })), undefined)).toBeUndefined();
  });
});

describe('enhancePhaseMessage', () => {
  it('says the enhancer is looking at the images while it describes them', () => {
    expect(enhancePhaseMessage('describing', null)).toBe('Looking at the images…');
  });
});

describe('entryEnhanceSpec', () => {
  const cameraOnly = { enhance: 'camera=orbit', enhance_image: null, enhance_caption: 'style=keep' };

  it('applies a prompt-file entry as the run does', () => {
    expect(entryEnhanceSpec(cameraOnly, 'video', false)).toBe('camera=orbit');
    expect(entryEnhanceSpec(cameraOnly, 'image', false)).toBeNull();
    expect(entryEnhanceSpec(cameraOnly, 'image', true)).toBe('style=keep');
    expect(entryEnhanceSpec({ enhance: null, enhance_image: null, enhance_caption: null }, 'image', true)).toBeNull();
  });
});

describe('settings helpers', () => {
  it('strips motion for images', () => {
    expect(settingsPayload({ ...SETTINGS, motion: ['secondary'], camera: 'orbit' }, 'image')).toEqual({ style: 'keep', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], details: [], length: 'same' });
    expect(settingsPayload({ ...SETTINGS, camera: 'orbit', pace: 'fast' }, 'video')).toMatchObject({ camera: 'orbit', pace: 'fast' });
    expect(settingsPayload({ ...SETTINGS, motion: ['secondary'] }, 'video').motion).toEqual(['secondary']);
  });

  it('falls back to contract defaults without sharing arrays', () => {
    const contract = { matrix: { axes: [], defaults: { style: 'keep', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: ['lighting'], length: 'same', motion: ['action'], sound: [], note: '' } } } as unknown as PromptEnhancerContract;
    const settings = effectiveEnhanceSettings(state(), contract);
    expect(settings.details).toEqual(['lighting']);
    expect(settings.details).not.toBe(contract.matrix.defaults.details);
    expect(effectiveEnhanceSettings(state({ enhanceSettings: SETTINGS }), contract)).toEqual(SETTINGS);
  });

  it('fills axes missing from saved settings with contract defaults', () => {
    const contract = { matrix: { axes: [], defaults: { style: 'keep', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: ['lighting'], length: 'same', motion: ['action'], sound: [], note: '' } } } as unknown as PromptEnhancerContract;
    const saved = { style: 'photo', details: [], length: 'longer', motion: [], sound: [], note: '' } as unknown as EnhanceSettings;
    expect(effectiveEnhanceSettings(state({ enhanceSettings: saved }), contract)).toEqual({ ...saved, mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep' });
  });

  it('drops saved values the server no longer offers', () => {
    const option = (slug: string) => ({ slug, label: slug, description: '', group: null });
    const axes = [
      { key: 'style', label: 'Style', multi: false, video_only: false, audio_only: false, options: [option('keep'), option('photo')], default: ['keep'] },
      { key: 'motion', label: 'Describe', multi: true, video_only: true, audio_only: false, options: [option('action'), option('secondary')], default: [] },
    ];
    const contract = { matrix: { axes, defaults: { style: 'keep', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: [], length: 'same', motion: [], sound: [], note: '' } } } as unknown as PromptEnhancerContract;
    const saved = { ...SETTINGS, style: 'gone', motion: ['action', 'pacing'] };
    const settings = effectiveEnhanceSettings(state({ workflow: 'txt2vid', enhanceSettingsVideo: saved }), contract);
    expect(settings.style).toBe('keep');
    expect(settings.motion).toEqual(['action']);
  });

  it('maps workflows to modes', () => {
    expect(workflowMode('img2img')).toBe('image');
    expect(workflowMode('img2vid')).toBe('video');
    expect(workflowMode('extend')).toBe('video');
  });

});

describe('createNdjsonParser', () => {
  it('handles frames split across chunks and a trailing line without newline', () => {
    const frames: EnhanceFrame[] = [];
    const parser = createNdjsonParser((frame) => frames.push(frame));
    parser.push('{"type":"status","pha');
    parser.push('se":"loading"}\n{"type":"text","text":"A fox"}\n\n');
    parser.push('{"type":"done","prompt":"A fox.","clamped":false}');
    expect(frames).toHaveLength(2);
    parser.flush();
    expect(frames.map((frame) => frame.type)).toEqual(['status', 'text', 'done']);
  });

  it('ignores malformed lines', () => {
    const frames: EnhanceFrame[] = [];
    const parser = createNdjsonParser((frame) => frames.push(frame));
    parser.push('not json\n{"type":"error","detail":"x"}\n');
    expect(frames).toEqual([{ type: 'error', detail: 'x' }]);
  });
});

describe('scene and prompt pair', () => {
  const video = (overrides: Partial<DraftState> = {}) => state({ workflow: 'txt2vid', ...overrides });

  it.each([
    ['txt2vid', 'A castle.', '', true],
    ['txt2vid', '', 'A knight rides in.', true],
    ['txt2vid', '  ', '  ', false],
    ['img2vid', 'A castle.', '', true],
    ['txt2img', 'A castle.', '', false],
    ['txt2img', '', 'a fox', true],
  ] as const)('%s with scene %j and prompt %j can run text: %s', (workflow, scene, prompt, expected) => {
    expect(canSubmitText(state({ workflow, scene, prompt }))).toBe(expected);
  });

  it('uses the Enhanced text of each part whose Enhanced box has text', () => {
    expect(enhancedPartUsed(video({ enhancedScene: 'A castle at dusk.' }), 'scene')).toBe(true);
    expect(enhancedPartUsed(video({ enhancedScene: 'A castle at dusk.' }), 'action')).toBe(false);
    expect(enhancedPartUsed(video({ enhancedPrompt: 'A knight rides in.' }), 'action')).toBe(true);
    expect(enhancedPartUsed(video({ enhancedPrompt: 'A knight rides in.' }), 'scene')).toBe(false);
    expect(anyEnhancedUsed(video({ enhancedScene: ' ', enhancedPrompt: ' ' }))).toBe(false);
    // An image never carries a scene, so a stray Enhanced scene does not switch its text.
    expect(anyEnhancedUsed(state({ workflow: 'txt2img', enhancedScene: 'A castle.' }))).toBe(false);
  });

  it.each([
    ['neither part enhanced', {}, { scene: 'A castle.', prompt: 'a knight' }],
    ['both parts enhanced', { enhancedScene: 'A castle at dusk.', enhancedPrompt: 'A knight rides in.' }, { scene: 'A castle at dusk.', prompt: 'A knight rides in.' }],
    ['only the action enhanced', { enhancedPrompt: 'A knight rides in.' }, { scene: 'A castle.', prompt: 'A knight rides in.' }],
    ['only the scene enhanced', { enhancedScene: 'A castle at dusk.' }, { scene: 'A castle at dusk.', prompt: 'a knight' }],
    ['a blank Enhanced scene', { enhancedScene: '  ', enhancedPrompt: 'A knight rides in.' }, { scene: 'A castle.', prompt: 'A knight rides in.' }],
    ['file source', { enhancedScene: 'x', enhancedPrompt: 'y', promptSource: 'file' as const }, { scene: 'A castle.', prompt: 'a knight' }],
    ['auto-enhance', { enhancedScene: 'x', enhancedPrompt: 'y', enhanceAuto: true }, { scene: 'A castle.', prompt: 'a knight' }],
    ['a JSON caption', { enhancedScene: 'x', enhancedPrompt: 'y', jsonPromptEnabled: true }, { scene: 'A castle.', prompt: 'a knight' }],
  ])('submits each part enhanced or as written: %s', (_name, overrides, expected) => {
    expect(submittedPair(video({ scene: 'A castle.', prompt: 'a knight', ...overrides }))).toEqual(expected);
  });

  it('never submits a scene for an image', () => {
    expect(submittedPair(state({ workflow: 'txt2img', scene: 'ignored', prompt: 'a fox' }))).toEqual({ scene: '', prompt: 'a fox' });
  });

  describe('Rewrite', () => {
    it('defaults to Action only for an extension and Image to Video, and Scene and action for Text to Video', () => {
      expect(defaultParts('extend')).toBe('action');
      expect(defaultParts('img2vid')).toBe('action');
      expect(defaultParts('txt2vid')).toBe('both');
      expect(rememberedParts(state({ workflow: 'extend' }))).toBe('action');
      expect(rememberedParts(state({ workflow: 'img2vid' }))).toBe('action');
      expect(rememberedParts(state({ workflow: 'txt2vid' }))).toBe('both');
    });

    it('rewrites both parts of an Image to Video run while its Scene is blank', () => {
      expect(runParts(state({ workflow: 'img2vid', scene: '', prompt: 'She waves.' }))).toBe('both');
      expect(runParts(state({ workflow: 'img2vid', scene: 'A fox on a hill.', prompt: 'She waves.' }))).toBe('action');
    });

    it('remembers the choice for each video workflow apart', () => {
      const settings = withRememberedParts({ ...SETTINGS }, 'extend', 'both');
      expect(rememberedParts(state({ workflow: 'extend', enhanceSettingsVideo: settings }))).toBe('both');
      expect(rememberedParts(state({ workflow: 'txt2vid', enhanceSettingsVideo: settings }))).toBe('both');
      const action = withRememberedParts(settings, 'txt2vid', 'action');
      expect(rememberedParts(state({ workflow: 'txt2vid', enhanceSettingsVideo: action }))).toBe('action');
      expect(rememberedParts(state({ workflow: 'extend', enhanceSettingsVideo: action }))).toBe('both');
      expect(rememberedParts(state({ workflow: 'img2vid', enhanceSettingsVideo: action }))).toBe('action');
      expect(rememberedParts(state({ workflow: 'img2vid', enhanceSettingsVideo: withRememberedParts(action, 'img2vid', 'both') }))).toBe('both');
    });

    it('falls back to both while the Scene is blank, without changing the remembered choice', () => {
      const remembered = state({ workflow: 'extend', scene: '  ', prompt: 'She waves.' });
      expect(actionOnlyBlocked(remembered)).toBe(true);
      expect(runParts(remembered)).toBe('both');
      expect(rememberedParts(remembered)).toBe('action');
      expect(runParts({ ...remembered, scene: 'A street.' })).toBe('action');
      expect(runParts(video({ scene: 'A castle.' }))).toBe('both');
    });

    it('does not fall back for prompt-file entries, which bring their own scenes', () => {
      const file = state({ workflow: 'extend', scene: '', promptSource: 'file' });
      expect(actionOnlyBlocked(file)).toBe(false);
      expect(runParts(file)).toBe('action');
    });

    it('is sent with a video payload and left out for images and for the browser-only memory', () => {
      const settings = { ...SETTINGS, parts: 'action' as const };
      expect(settingsPayload(settings, 'video')).toEqual({ style: 'keep', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'same', parts: 'action', motion: [] });
      expect(settingsPayload(SETTINGS, 'video')).not.toHaveProperty('parts');
    });
  });

  describe('staleness', () => {
    const enhanced = { enhancedScene: 'A castle at dusk.', enhancedPrompt: 'A knight rides in.' };
    const made = { scene: 'A castle.', prompt: 'a knight', mode: 'video' as const };

    it.each([
      ['scene, prompt and workflow match what was enhanced', { scene: 'A castle.', prompt: 'a knight', ...enhanced, enhancedFrom: made }, false],
      ['the scene changes', { scene: 'A harbour.', prompt: 'a knight', ...enhanced, enhancedFrom: made }, true],
      ['the prompt changes', { scene: 'A castle.', prompt: 'a queen', ...enhanced, enhancedFrom: made }, true],
      ['the workflow mode changes', { workflow: 'txt2img' as const, prompt: 'a knight', enhancedPrompt: 'x', enhancedFrom: made }, true],
      ['only an Enhanced scene exists and the scene changes', { scene: 'A harbour.', enhancedScene: 'A castle at dusk.', enhancedFrom: { ...made, prompt: 'a fox' } }, true],
    ])('is stale only when the text it was made from changed: %s', (_name, overrides, stale) => {
      const reason = enhancedStaleReason(video(overrides));
      if (stale) expect(reason).not.toBeNull();
      else expect(reason).toBeNull();
    });
  });
});

describe('extend', () => {
  const extending = (overrides: Partial<DraftState> = {}) => state({
    workflow: 'extend', prompt: '', scene: '', audio: true, fps: 24, frameCount: 97, ratio: '16:9', dimensionMode: 'ratio', width: 848, height: 480,
    extendSourcePath: '/clips/walk.mp4', extendFrames: 48, model: 'ltx-2.3', ...overrides,
  });

  it('describes the job by its source and new frames, with no frame shape or reference image', () => {
    expect(enhanceContext(extending())).toEqual({
      ratio: null, width: null, height: null, frames: null, fps: null, audio: true, reference_image: false, references: 0,
      source_video: '/clips/walk.mp4', extend_frames: 48, model: 'ltx-2.3',
    });
  });

  it('carries the number of reference rows, as any video job does', () => {
    expect(enhanceContext(extending(), true, null, false, 2).references).toBe(2);
    expect(enhanceContext(state({ workflow: 'txt2vid' }), true, null, false, 2).references).toBe(2);
  });

  it('names the selected video model so the server applies its extend step', () => {
    expect(enhanceContext(extending({ model: 'h3-turbo', extendFrames: 51 }))).toMatchObject({ model: 'h3-turbo', extend_frames: 51 });
    expect(enhanceContext(extending({ model: '' })).model).toBeNull();
    expect(enhanceContext(state({ workflow: 'txt2vid', model: 'h3-turbo' }))).not.toHaveProperty('model');
  });

  it('has no audio where the backend writes none or the source is silent', () => {
    expect(enhanceContext(extending(), false).audio).toBe(false);
    expect(enhanceContext(extending(), true, false).audio).toBe(false);
    expect(enhanceContext(extending(), true, true).audio).toBe(true);
    expect(hasAudio(extending({ audio: false }))).toBe(false);
  });

  it('sends the point an extension continues from only when one is set', () => {
    expect(enhanceContext(extending({ extendFrom: 3.5 }))).toMatchObject({ extend_from: 3.5 });
    expect(enhanceContext(extending({ extendFrom: 0 }))).toMatchObject({ extend_from: 0 });
    expect(enhanceContext(extending({ extendFrom: null }))).not.toHaveProperty('extend_from');
    expect(enhanceContext(state({ workflow: 'txt2vid', extendFrom: 3.5 }))).not.toHaveProperty('extend_from');
  });

  it('adds no source facts to the context of other workflows', () => {
    expect(enhanceContext(state({ workflow: 'txt2vid' }))).not.toHaveProperty('source_video');
  });

  it('allows an empty scene and prompt, which continue naturally', () => {
    expect(canSubmitText(extending())).toBe(true);
    expect(canSubmitText(state({ workflow: 'txt2vid', prompt: '', scene: '' }))).toBe(false);
    expect(canSubmitText(state({ workflow: 'txt2img', prompt: ' ' }))).toBe(false);
  });

  describe('staleness', () => {
    const enhanced = () => extending({ prompt: 'She waves.', enhancedPrompt: 'She waves slowly.', enhancedFrom: enhancedSourceFor(extending({ prompt: 'She waves.' })) });

    it('records the source and length the Enhanced text was made for', () => {
      expect(enhancedSourceFor(extending({ prompt: 'She waves.', scene: 'A street.' }))).toEqual({
        prompt: 'She waves.', scene: 'A street.', mode: 'video', sourceVideoPath: '/clips/walk.mp4', extendFrames: 48, extendFrom: null,
      });
      expect(enhancedSourceFor(state({ workflow: 'txt2vid', prompt: 'p' }))).toEqual({ prompt: 'p', scene: '', mode: 'video' });
      expect(enhancedSourceFor(state({ workflow: 'txt2img', prompt: 'p', scene: 'ignored' }))).toEqual({ prompt: 'p', scene: '', mode: 'image' });
    });

    it.each([
      ['the source and length are the same', {}, false],
      ['the source changes', { extendSourcePath: '/clips/other.mp4' }, true],
      ['the length changes', { extendFrames: 56 }, true],
      ['the cut point moves', { extendFrom: 3.5 }, true],
      ['the workflow is another video workflow, whose text stays apart from Extend\'s', { workflow: 'txt2vid' as const }, false],
    ])('is out of date only when %s', (_name, overrides, stale) => {
      const reason = enhancedStaleReason({ ...enhanced(), ...overrides });
      if (stale) expect(reason).not.toBeNull();
      else expect(reason).toBeNull();
    });

    it('is out of date when the cut point moves after Enhance, and again current when it moves back', () => {
      const cut = extending({ prompt: 'She waves.', extendFrom: 3.5 });
      const made = { ...cut, enhancedPrompt: 'She waves slowly.', enhancedFrom: enhancedSourceFor(cut) };
      expect(enhancedStaleReason(made)).toBeNull();
      expect(enhancedStaleReason({ ...made, extendFrom: 4 })).not.toBeNull();
      expect(enhancedStaleReason({ ...made, extendFrom: null })).not.toBeNull();
      expect(enhancedStaleReason({ ...made, extendFrom: 3.5 })).toBeNull();
    });

    it('is out of date when text made for another video workflow is used to extend', () => {
      const made = state({ workflow: 'txt2vid', prompt: 'She waves.', enhancedPrompt: 'x', enhancedFrom: enhancedSourceFor(state({ workflow: 'txt2vid', prompt: 'She waves.' })) });
      expect(enhancedStaleReason(made)).toBeNull();
      expect(enhancedStaleReason({ ...made, workflow: 'extend', extendSourcePath: '/clips/walk.mp4', extendFrames: 48 })).not.toBeNull();
    });

    it('is not out of date for a video record that carries no extension source', () => {
      const old = state({ workflow: 'txt2vid', prompt: 'p', enhancedPrompt: 'x', enhancedFrom: { prompt: 'p', mode: 'video', scene: '' } });
      expect(enhancedStaleReason(old)).toBeNull();
    });
  });
});

describe('options per mode', () => {
  it('keeps image and video options apart', () => {
    const image = { ...SETTINGS, style: 'photo' };
    const video = { ...SETTINGS, style: 'cinematic', camera: 'orbit' };
    expect(effectiveEnhanceSettings(state({ workflow: 'txt2img', enhanceSettings: image, enhanceSettingsVideo: video }), undefined).style).toBe('photo');
    expect(effectiveEnhanceSettings(state({ workflow: 'img2vid', enhanceSettings: image, enhanceSettingsVideo: video }), undefined)).toMatchObject({ style: 'cinematic', camera: 'orbit' });
    expect(enhanceSettingsKey('img2img')).toBe('enhanceSettings');
    expect(enhanceSettingsKey('extend')).toBe('enhanceSettingsVideo');
  });

  it('tells default options from picked ones, ignoring the remembered Rewrite choices', () => {
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, partsByWorkflow: { txt2vid: 'action' } })).toBe(true);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, note: '  ' })).toBe(true);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, theme: 'zen' })).toBe(false);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, details: ['lighting'] })).toBe(false);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, note: 'at dusk' })).toBe(false);
  });
});

describe('shot, angle and palette', () => {
  const OWN = ['#1B3A4B', '#e07a5f'];

  it('starts on Keep for shot, angle and palette with no colors, and names the Custom palette', () => {
    expect(CUSTOM_PALETTE).toBe('custom');
    expect(DEFAULT_ENHANCE_SETTINGS).toMatchObject({ shot: 'keep', angle: 'keep', palette: 'keep', colors: [] });
  });

  it('counts a picked shot, angle, palette or colour as not default', () => {
    expect(isDefaultEnhanceSettings(DEFAULT_ENHANCE_SETTINGS)).toBe(true);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, shot: 'wide' })).toBe(false);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, angle: 'low' })).toBe(false);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, palette: 'earth' })).toBe(false);
    expect(isDefaultEnhanceSettings({ ...DEFAULT_ENHANCE_SETTINGS, colors: OWN })).toBe(false);
  });

  it('gives each run its own colors array and fills the new keys of older saved settings', () => {
    const contract = { matrix: { axes: [], defaults: { ...DEFAULT_ENHANCE_SETTINGS, colors: [] } } } as unknown as PromptEnhancerContract;
    const result = effectiveEnhanceSettings(state({ enhanceSettings: null }), contract);
    expect(result.colors).toEqual([]);
    expect(result.colors).not.toBe(contract.matrix.defaults.colors);

    const saved = { style: 'anime', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: [], length: 'same', motion: [], sound: [], note: '' } as unknown as EnhanceSettings;
    expect(effectiveEnhanceSettings(state({ enhanceSettings: saved }), contract)).toMatchObject({ shot: 'keep', angle: 'keep', palette: 'keep', colors: [] });
  });

  it('sends the colors only with the Custom palette', () => {
    expect(settingsPayload({ ...SETTINGS, palette: 'earth', colors: OWN }, 'image').colors).toEqual([]);
    expect(settingsPayload({ ...SETTINGS, palette: 'keep', colors: OWN }, 'video').colors).toEqual([]);
    expect(settingsPayload({ ...SETTINGS, palette: CUSTOM_PALETTE, colors: OWN }, 'image').colors).toEqual(OWN);
    expect(settingsPayload({ ...SETTINGS, palette: CUSTOM_PALETTE, colors: OWN }, 'video').colors).toEqual(OWN);
  });

  it('sends shot, angle, palette and colors for an image', () => {
    expect(settingsPayload({ ...SETTINGS, shot: 'wide', angle: 'low', palette: 'earth' }, 'image')).toMatchObject({ shot: 'wide', angle: 'low', palette: 'earth', colors: [] });
  });

  it('restores the Custom palette and its colors from a stored record', () => {
    const settings = { palette: CUSTOM_PALETTE, colors: OWN, shot: 'wide' };
    expect(restoredEnhanceSettings(JSON.stringify(settings), 'txt2img')).toMatchObject(settings);
    const reused = reusedEnhance(JSON.stringify({ settings, model: 'owner/llm', format: 'text' }), 'txt2img');
    expect(reused?.settings).toMatchObject(settings);
    expect(reused?.record.settings).toEqual(settings);
  });
});

describe('Idea mode', () => {
  const idea = (overrides: Partial<DraftState> = {}) => state({ promptSource: 'idea', ...overrides });

  it('needs a non-blank idea to run, whatever the scene holds', () => {
    expect(canSubmitText(idea({ workflow: 'txt2vid', scene: 'A castle.', idea: '' }), true)).toBe(false);
    expect(canSubmitText(idea({ workflow: 'txt2vid', scene: 'A castle.', idea: '  ' }), true)).toBe(false);
    expect(canSubmitText(idea({ workflow: 'txt2vid', scene: '', idea: 'cosy cabins' }), true)).toBe(true);
    expect(canSubmitText(idea({ workflow: 'txt2img', idea: '' }), true)).toBe(false);
    // A written prompt does not stand in for the idea.
    expect(canSubmitText(idea({ workflow: 'txt2img', prompt: 'a fox', idea: '' }), true)).toBe(false);
    // Without the flag the text rules are the ones of Prompt mode.
    expect(canSubmitText(state({ workflow: 'txt2vid', scene: 'A castle.', prompt: '' }))).toBe(true);
  });

  it('never sends Enhanced text, however much the draft holds', () => {
    const held = idea({ workflow: 'txt2vid', prompt: 'cosy cabins', scene: 'A castle.', enhancedPrompt: 'A knight rides in.', enhancedScene: 'A castle at dusk.' });
    expect(enhancedPartUsed(held, 'scene')).toBe(false);
    expect(enhancedPartUsed(held, 'action')).toBe(false);
    expect(anyEnhancedUsed(held)).toBe(false);
    expect(submittedPair(held)).toEqual({ scene: 'A castle.', prompt: 'cosy cabins' });
    expect(submittedPrompt(idea({ enhancedPrompt: 'A fox in snow.', prompt: 'cosy cabins' }))).toBe('cosy cabins');
    expect(submittedCaption(idea({ enhancedPrompt: '{"a":1}' }))).toBeNull();
  });

  it('sends the options without the Rewrite choice', () => {
    const settings: EnhanceSettings = { ...SETTINGS, style: 'photo', motion: ['action'], parts: 'action', partsByWorkflow: { txt2vid: 'both' }, note: 'at dusk' };
    expect(ideaSettingsPayload(settings, 'video')).toMatchObject({ style: 'photo', camera: 'keep', pace: 'keep', motion: ['action'], note: 'at dusk' });
    expect(ideaSettingsPayload(settings, 'video')).not.toHaveProperty('parts');
    expect(ideaSettingsPayload(settings, 'video')).not.toHaveProperty('partsByWorkflow');
    expect(settingsPayload(settings, 'video')).toHaveProperty('parts', 'action');
    expect(ideaSettingsPayload(settings, 'image')).not.toHaveProperty('motion');
    expect(ideaSettingsPayload({ ...settings, sound: ['music'] }, 'video', true)).toMatchObject({ sound: ['music'] });
    expect(ideaSettingsPayload({ ...settings, sound: ['music'] }, 'video', false)).not.toHaveProperty('sound');
  });
});
