import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AUDIO_MODELS, withAudio } from '../../test-utils/audio';
import { makeContext } from '../../test-utils/workspace';
import { defaultsFor, draft, SETTING_KEYS } from './draft.svelte';
import { sourceInfo } from './extend.fixtures';
import { downloadStore } from './downloads.svelte';
import { generateBlock } from './generateBlock.svelte';
import { heldUploads } from './heldUploads.svelte';
import { referencePathsKey } from './references';
import { FIELD_SCOPE, keysOf, RESET_SCOPE, REUSE_SCOPE } from './resetScope';
import { voiceConsent } from './voiceConsent.svelte';
import { isAudioWorkflow, navTab, videoKindOf } from './workspaceTab';
import type { AudioWorkflow, DownloadItem, DraftState, EnhanceSettings, WorkspaceContext, WorkspaceTab, Workflow } from '$lib/types';
import { openKind } from '../../test-utils/draftKind';

const base = makeContext();
const ctx: WorkspaceContext = withAudio({
  ...base,
  loras: [{ name: 'detail', path: '/loras/detail.safetensors' }],
  workflow_contract: { ...base.workflow_contract, values: [...base.workflow_contract.values, 'extend'] },
});

const file = (name: string): File => new File(['x'], name);

/** Open the tab a workflow belongs to the way the top bar and the Workspace do: pick it, then re-hydrate for it. */
function openTab(workflow: Workflow | AudioWorkflow): void {
  const kind = videoKindOf(workflow);
  if (kind === null) draft.setTab(navTab(workflow));
  else {
    draft.setTab('video');
    openKind('video', kind, ctx);
  }
  draft.onTabChange(ctx);
  if (isAudioWorkflow(workflow)) draft.setAudioKind(workflow, ctx);
}

const EMPTY = { text: '', from: null, history: [] };

const SETTINGS: EnhanceSettings = { style: 'cinematic', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'longer', motion: [], sound: [], note: '' };

/** A distinctive value for every field of the draft; the compiler fails when a field is missing. */
const MARKED: DraftState = {
  workflow: 'img2img', promptSource: 'file', prompt: 'a prompt', idea: 'an idea', scene: 'a scene', nextParts: ['one', '', 'three'], jsonPromptEnabled: true, jsonPrompt: '{"a":1}', firstSigma: 0.4, negativePrompt: 'blurry',
  promptFilePath: '/prompts/set.yaml', promptFileOptionIds: ['one', 'two'], promptFileLoaded: { path: '/prompts/set.yaml', count: 2 },
  model: 'zit', ratio: '16:9', dimensionMode: 'custom', size: 'l', steps: 17, guidance: 2.5, width: 1000, height: 600, runs: 4, seed: 42,
  loraString: 'detail:0.8', lorasByFamily: { 'model:ltx-8': 'detail:0.5' }, 
  referenceImagePath: '/refs/ref.png', referenceImageUpload: 'start.png', firstFramePath: '/refs/first.png', firstFrameUpload: 'first.png',
  referenceImagePaths: ['/refs/a.png', '/refs/b.png'], videoReferencePaths: ['/refs/v1.png', '/refs/v2.png'], extendReferencePaths: ['/refs/e1.png'], missingReferencePaths: ['/refs/b.png'], endImagePath: '/refs/end.png', endImageUpload: 'end.png',
  editSourcePath: '/out/edit.png', editSourceUpload: 'edit.png', editMode: 'extend', editMaskUpload: 'mask.png', editPaintedShare: 0.2, editExtendSide: 'top', editExtendAmount: 320, editRepaint: true,
  audioTrackPath: '/audio/song.mp3', audioTrackUpload: 'memo.m4a', audioTrackStart: 90,
  extendAudioTrackPath: '/audio/other.mp3', extendAudioTrackUpload: 'extend.m4a', extendAudioTrackStart: 12,
  referenceImageStrength: 0.9, frameCount: 33, fps: 30, audio: false, lowMemory: false, autoChain: true, longestPart: 15, upscaleEnabled: true, upscaleFactor: 4, quantize: 4,
  historyCollapsed: true, sidebarCollapsed: true, settingsCollapsed: true, lyricsAsText: true, lastGeneratedAt: '2026-01-01T00:00:00Z', version: 3, scheduler: 'beta',
  postprocessSharpenEnabled: false, postprocessSharpenAmount: 0.6, postprocessContrastEnabled: true, postprocessContrastAmount: 1.3,
  postprocessSaturationEnabled: true, postprocessSaturationAmount: 1.2, postprocessTransparent: true,
  upscaleDenoise: 0.3, upscaleSteps: 12, upscaleGuidance: 1.5, upscaleSharpen: false, upscaleReview: true,
  videoUpscaleEnabled: true, videoUpscaleFactor: 4, videoUpscaleReview: true,
  enhancedPrompt: 'enhanced prompt', enhancedScene: 'enhanced scene', enhancedNextParts: ['enhanced one'], enhancedFrom: { prompt: 'a prompt', scene: 'a scene', mode: 'image' },
  enhancedHistory: [{ prompt: 'plain rewrite', scene: '', from: { prompt: 'a prompt', scene: 'a scene', mode: 'image' } }],
  enhancedScratched: null,
  savedText: { video: { prompt: 'an action', idea: '', scene: 'a video scene', nextParts: [], negativePrompt: '', jsonPromptEnabled: false, jsonPrompt: '', enhancedPrompt: '', enhancedScene: '', enhancedNextParts: [], enhancedFrom: null, enhancedHistory: [], enhancedScratched: null } },
  savedSettings: { video: { steps: 31, model: 'ltx-8' } },
  enhanceSettings: SETTINGS, enhanceSettingsVideo: { ...SETTINGS, style: 'dreamy', partsByWorkflow: {} }, enhanceAuto: true, enhanceModel: 'smart', describeTier: 'smart', enhanceFormat: 'json',
  extendSourcePath: '/clips/source.mp4', extendFrames: 16, extendFrom: 3.208333, missingSourceVideo: true, extendPrefill: { path: '/clips/source.mp4', scene: 's', prompt: 'p' },
  appliedPreset: 'look', videoKind: 'new', imageKind: 'edit', audioKind: 'speech', audioModels: { music: 'yue2', speech: 'qwen3_tts', sound: 'sa3' },
  audioStyle: 'a style', lyrics: '[verse]\nla', speechText: 'some text', soundPrompt: 'rain', audioSeconds: 30,
  audioTempo: 96, audioKey: 'F#m', musicSeconds: 45, soundType: 'effect',
  speechDelivery: { emotion: 'sad', manner: 'whisper', pace: 'slow', pitch: 'low', expressiveness: 'high' },
  voiceMode: 'recording', speechSpeaker: 'vivian', savedVoice: 'narrator', voicePath: '/voices/me.wav', voiceUpload: 'me.wav', voiceText: 'hello',
  audioRewrites: { style: EMPTY, sound: { text: 'Heavy rain.', from: { input: 'rain', model: 'sa3', task: 'sound' }, history: [] }, text: EMPTY },
  lyricsVersions: [{ text: 'my words', mine: true }, { text: 'better words', mine: false }], lyricsCurrent: 1,
  enhanceSettingsAudio: { sound: { space: 'forest' }, style: null },
  audioDescribe: { music: { text: 'a sad song', marked: ['tempo'], filled: { tempo: '84' }, undo: null, folded: true }, speech: { text: '', marked: [], filled: {}, undo: null, folded: null } },
};

/** What each tab's draft looks like when that tab is open: its workflow and the model of its mode. */
const OPEN: Record<WorkspaceTab, Partial<DraftState>> = {
  image: {},
  edit: { workflow: 'edit' },
  video: { workflow: 'img2vid', model: 'ltx-8', quantize: null, videoKind: 'new' },
  extend: { workflow: 'extend', model: 'ltx-8', quantize: null, videoKind: 'extend' },
  audio: { workflow: 'speech', model: 'qwen3_tts' },
};

const TEXT_WORKFLOW: Record<WorkspaceTab, string> = { image: 'txt2img', edit: 'edit', video: 'txt2vid', extend: 'extend', audio: 'speech' };

const AUDIO_TAB_KEYS = ['audioKind', 'audioModels', 'audioStyle', 'lyrics', 'speechText', 'soundPrompt', 'audioSeconds', 'audioTempo', 'audioKey', 'musicSeconds', 'soundType', 'speechDelivery', 'voiceMode', 'speechSpeaker', 'savedVoice', 'voicePath', 'voiceUpload', 'voiceText', 'audioRewrites', 'lyricsVersions', 'lyricsCurrent', 'enhanceSettingsAudio', 'audioDescribe'] as const;

beforeEach(() => {
  localStorage.clear();
  draft.reset();
  voiceConsent.reset();
});

afterEach(() => vi.restoreAllMocks());

describe('FIELD_SCOPE', () => {
  it('has a scope for every field the live draft holds, and for nothing else', () => {
    draft.hydrateFromContext(ctx, null);

    expect(Object.keys(FIELD_SCOPE).sort()).toEqual(Object.keys(draft.state).sort());
  });

  it('puts the saved voice in the voice scope with the rest of the Speech voice, so the Audio Reset clears it and nothing else does', () => {
    expect(FIELD_SCOPE.savedVoice).toBe('voice');
    expect(keysOf(RESET_SCOPE.audio)).toContain('savedVoice');
    for (const tab of ['image', 'video', 'extend'] as const) expect(keysOf(RESET_SCOPE[tab])).not.toContain('savedVoice');
  });

  it('lists only scopes a tab can reset or a transition keeps', () => {
    for (const tab of Object.keys(RESET_SCOPE) as WorkspaceTab[]) {
      expect(keysOf(RESET_SCOPE[tab]).length).toBeGreaterThan(0);
      // Every tab holds a Batch and Seed in the draft while it is open, so each Reset puts them back.
      expect(keysOf(RESET_SCOPE[tab])).toEqual(expect.arrayContaining(['runs', 'seed']));
    }
  });
});

describe('Reset on each tab', () => {
  /** Hold a file for each tab and tick the speaker's consent, so a Reset shows what it forgets. */
  function holdUploads(): void {
    heldUploads.setStart('image', file('start.png'));
    heldUploads.setEditSource(file('edit.png'));
    heldUploads.setStart('video', file('first.png'));
    heldUploads.setTrack('extend', file('extend.m4a'));
    heldUploads.setVoice(file('me.wav'));
    voiceConsent.ticked = true;
  }

  const held = () => ({ image: heldUploads.startImage, edit: heldUploads.editSource, video: heldUploads.firstFrame, extend: heldUploads.extendAudioTrack, audio: heldUploads.voice });

  it.each(['image', 'edit', 'video', 'extend', 'audio'] as WorkspaceTab[])('on %s changes its own scope to the defaults and leaves every other field as it was', (tab) => {
    draft.hydrateFromContext(ctx, null);
    draft.applyExtendSource(sourceInfo(), ctx);
    draft.patch({ ...MARKED, ...OPEN[tab] });
    holdUploads();
    const before = { ...draft.state };
    // An Extend Reset clears the source, so its defaults are those of a tab with none.
    const expected = tab === 'extend' ? defaultsFor(ctx, { ...before, extendSourcePath: null, extendPrefill: null, extendFrames: null }, null) : defaultsFor(ctx, before, draft.extendSource);

    draft.resetSelections(ctx);

    const own = new Set(keysOf(RESET_SCOPE[tab]));
    for (const key of Object.keys(FIELD_SCOPE) as (keyof DraftState)[]) {
      if (own.has(key)) expect(draft.state[key], `${key} takes its default`).toStrictEqual(expected[key]);
      else if (FIELD_SCOPE[key] !== 'derived') expect(draft.state[key], `${key} is left alone`).toStrictEqual(before[key]);
    }
    expect(draft.state.workflow).toBe(TEXT_WORKFLOW[tab]);
    // Only the open tab forgets the files it held.
    const owner: Record<WorkspaceTab, string | null> = { image: 'image', edit: 'edit', video: 'video', extend: 'extend', audio: 'audio' };
    for (const [name, value] of Object.entries(held())) expect(value === null, `${name} upload`).toBe(name === owner[tab]);
    expect(voiceConsent.ticked).toBe(tab !== 'audio');
  });

  it.each([['video', 'txt2vid', 'extend'], ['extend', 'extend', 'video']] as const)('on %s clears its own reference list and held uploads, and leaves the other kind\'s and the Image tab\'s', (list, workflow, other) => {
    const key = referencePathsKey(list);
    const otherKey = referencePathsKey(other);
    draft.hydrateFromContext(ctx, null);
    openTab(workflow);
    draft.patch({ [key]: ['/refs/own1.png', ''], [otherKey]: ['/refs/other.png'], referenceImagePaths: ['/refs/a.png'] });
    heldUploads.setReferencesOf(list, [null, file('own2.png')]);
    heldUploads.setReferencesOf(other, [file('other.png')]);
    heldUploads.setReferencesOf('image', [file('image.png')]);

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ [key]: [], [otherKey]: ['/refs/other.png'], referenceImagePaths: ['/refs/a.png'] });
    expect(heldUploads.referencesOf(list)).toEqual([]);
    expect(heldUploads.referencesOf(other).map((held) => held?.name)).toEqual(['other.png']);
    expect(heldUploads.references.map((held) => held?.name)).toEqual(['image.png']);
  });

  it('on Image leaves the Video and Extend lists and their held uploads', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ videoReferencePaths: ['/refs/v1.png'], extendReferencePaths: ['/refs/e1.png'], referenceImagePaths: ['/refs/a.png'] });
    heldUploads.setReferencesOf('video', [file('v1.png')]);
    heldUploads.setReferencesOf('extend', [file('e1.png')]);

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ videoReferencePaths: ['/refs/v1.png'], extendReferencePaths: ['/refs/e1.png'], referenceImagePaths: [] });
    expect(heldUploads.videoReferences).toHaveLength(1);
    expect(heldUploads.extendReferences).toHaveLength(1);
  });

  it('puts the image model\'s own defaults on the Image tab', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ steps: 3, guidance: 9, referenceImageStrength: 0.9, runs: 5, seed: 7 });

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ steps: 28, guidance: 6.2, referenceImageStrength: 0.5, runs: 1, seed: null });
  });

  it('puts a chosen saved voice back on the default built-in voice, and drops the held recording with it', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ ...OPEN.audio });
    draft.setSavedVoice('narrator');
    heldUploads.setVoice(file('me.wav'));

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ voiceMode: 'builtin', savedVoice: null, speechSpeaker: null });
    expect(heldUploads.voice).toBeNull();
  });

  it('keeps the model, LoRAs, quantization, prompt, prompt file and layout', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ ...MARKED, ...OPEN.extend });
    const before = { ...draft.state };

    draft.resetSelections(ctx);

    for (const key of ['model', 'loraString', 'quantize', 'prompt', 'scene', 'nextParts', 'enhancedPrompt', 'promptFilePath', 'promptSource', 'sidebarCollapsed', 'historyCollapsed', 'lyricsAsText'] as const) {
      expect(draft.state[key], key).toStrictEqual(before[key]);
    }
  });
});

describe('what a Reset leaves alone (M1, P2, P3, P4)', () => {
  it('M1: an Image or Video Reset leaves the whole Audio tab and the held voice', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ ...MARKED });
    heldUploads.setVoice(file('me.wav'));
    voiceConsent.ticked = true;
    const audio = Object.fromEntries(AUDIO_TAB_KEYS.map((key) => [key, draft.state[key]]));

    draft.resetSelections(ctx);
    openTab('txt2vid');
    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject(audio);
    expect(heldUploads.voice?.name).toBe('me.wav');
    expect(voiceConsent.ticked).toBe(true);
  });

  it('P2: an Image Reset leaves the Video tab on the kind it was on', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('extend');
    openTab('txt2img');

    draft.resetSelections(ctx);
    draft.setTab('video');
    draft.onTabChange(ctx);

    expect(draft.state).toMatchObject({ workflow: 'extend', videoKind: 'extend' });
  });

  it('P3: a Video Reset on Extend stays on Extend', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('extend');

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ workflow: 'extend', videoKind: 'extend' });
  });

  it('P4: a Reset clears the enhancement options of its own mode only, and keeps the enhancer, format and auto choice', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ enhanceSettings: SETTINGS, enhanceSettingsVideo: { ...SETTINGS, partsByWorkflow: {} }, enhanceAuto: true, enhanceModel: 'smart', enhanceFormat: 'json' });

    draft.resetSelections(ctx);
    expect(draft.state).toMatchObject({ enhanceSettings: null, enhanceSettingsVideo: { style: 'cinematic' }, enhanceAuto: true, enhanceModel: 'smart', enhanceFormat: 'json' });

    draft.patch({ enhanceSettings: SETTINGS });
    openTab('txt2vid');
    draft.resetSelections(ctx);
    expect(draft.state).toMatchObject({ enhanceSettings: { style: 'cinematic' }, enhanceSettingsVideo: null, enhanceAuto: true, enhanceModel: 'smart', enhanceFormat: 'json' });
  });
});

describe('the Lyrics view', () => {
  it('stays as it was through an Audio Reset', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('music');
    draft.patch({ lyricsAsText: true });

    draft.resetSelections(ctx);

    expect(draft.state.lyricsAsText).toBe(true);
  });

  it('stays as it was through an exact Reuse of a song, and of an image', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('music');
    draft.patch({ lyricsAsText: true });

    draft.loadFromUrl({ workflow: 'music', model: 'yue2', prompt: 'calm piano', lyrics: '[verse]\nla', reuse: 'true' }, ctx, { exact: true });
    expect(draft.state).toMatchObject({ lyrics: '[verse]\nla', lyricsAsText: true });

    draft.loadFromUrl({ workflow: 'txt2img', prompt: 'a lake', reuse: 'true' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.lyricsAsText).toBe(true);
  });

  it('belongs to no scope a Reset or a Reuse puts back', () => {
    for (const scopes of [...Object.values(RESET_SCOPE), ...Object.values(REUSE_SCOPE)]) {
      expect(keysOf(scopes)).not.toContain('lyricsAsText');
    }
  });
});

describe('Reset on the Extend kind', () => {
  const LONG = (): ReturnType<typeof sourceInfo> => sourceInfo({ path: '/clips/source.mp4', audio_track_path: '/audio/source.mp3', audio_track_end: 10 });
  const SOURCE_KEYS = ['extendSourcePath', 'missingSourceVideo', 'extendPrefill', 'extendFrom'] as const;

  function withSource(): void {
    draft.hydrateFromContext(ctx, null);
    openTab('extend');
    draft.setExtendSourcePath('/clips/source.mp4');
    draft.applyExtendSource(LONG(), ctx);
  }

  it('clears the source video with its point, its length and its track, and keeps the text and the model', () => {
    withSource();
    draft.setExtendFrom(3.2);
    draft.patch({ extendFrames: 16, extendAudioTrackPath: '/audio/chosen.mp3', extendAudioTrackStart: 2, scene: 'A scene', prompt: 'An action', loraString: 'detail:0.8' });
    const model = draft.state.model;

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({
      workflow: 'extend', extendSourcePath: null, missingSourceVideo: false, extendPrefill: null, extendFrom: null, extendFrames: null,
      extendAudioTrackPath: null, extendAudioTrackStart: 0, scene: 'A scene', prompt: 'An action', model, loraString: 'detail:0.8',
    });
    expect(draft.extendSource).toBeNull();
  });

  it('clears a source that has gone missing, and one that was never described', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('extend');
    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/gone.mp4', missing_source_video: 'true' }, ctx, { replaceSlots: true });
    expect(draft.state.missingSourceVideo).toBe(true);

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ extendSourcePath: null, missingSourceVideo: false, extendPrefill: null });
  });

  it('lets a Reuse or a Load settings put the source back afterwards', () => {
    withSource();
    draft.resetSelections(ctx);

    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/source.mp4', extend_from: '3.2', reuse: 'true' }, ctx, { replaceSlots: true, exact: true });

    expect(draft.state).toMatchObject({ extendSourcePath: '/clips/source.mp4', extendFrom: 3.2 });
  });

  it('leaves the Extend source of the other tabs\' Resets alone', () => {
    withSource();
    draft.setExtendFrom(3.2);
    const before = Object.fromEntries(SOURCE_KEYS.map((key) => [key, draft.state[key]]));

    for (const workflow of ['txt2img', 'txt2vid', 'music'] as const) {
      openTab(workflow);
      draft.resetSelections(ctx);
      expect(Object.fromEntries(SOURCE_KEYS.map((key) => [key, draft.state[key]])), workflow).toStrictEqual(before);
    }
  });

  it('puts the point back to the whole clip when only the point was moved, with the source cleared too', () => {
    withSource();
    draft.setExtendFrom(3.2);
    expect(draft.state.extendAudioTrackStart).toBeLessThan(10);

    draft.resetSelections(ctx);

    expect(draft.state).toMatchObject({ extendFrom: null, extendSourcePath: null, extendAudioTrackPath: null });
  });
});

describe('round trips between the tabs (G3, M2, M3)', () => {
  it('M2: the LoRAs and the quantization survive a visit to the Audio tab', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ loraString: 'detail:0.8', quantize: 4 });

    openTab('music');
    openTab('txt2img');

    expect(draft.state).toMatchObject({ workflow: 'txt2img', model: 'zit', loraString: 'detail:0.8', quantize: 4 });
  });

  it('M2: the Video tab\'s LoRAs survive a visit to the Audio tab too', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('txt2vid');
    draft.patch({ loraString: 'detail:0.6' });

    openTab('sound');
    openTab('txt2vid');

    expect(draft.state).toMatchObject({ workflow: 'txt2vid', loraString: 'detail:0.6' });
  });

  it('the Image settings and the applied preset survive a visit to the Audio tab', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ steps: 17, ratio: '16:9', size: 'l', scheduler: 'beta', upscaleEnabled: true, upscaleFactor: 4 });
    draft.setAppliedPreset('look');

    openTab('music');
    openTab('txt2img');

    expect(draft.state).toMatchObject({ workflow: 'txt2img', model: 'zit', steps: 17, ratio: '16:9', size: 'l', scheduler: 'beta', upscaleEnabled: true, upscaleFactor: 4, appliedPreset: 'look' });
  });

  it('the Video settings and the applied preset survive a visit to the Audio tab', () => {
    draft.hydrateFromContext(ctx, null);
    openTab('txt2vid');
    draft.patch({ steps: 11, frameCount: 33, audio: false, videoUpscaleEnabled: true, videoUpscaleFactor: 4 });
    draft.setAppliedPreset('clip');

    openTab('speech');
    openTab('txt2vid');

    expect(draft.state).toMatchObject({ workflow: 'txt2vid', steps: 11, frameCount: 33, audio: false, videoUpscaleEnabled: true, videoUpscaleFactor: 4, appliedPreset: 'clip' });
  });

  it('Video, Audio, Image takes the Image defaults and forgets the Video preset', () => {
    draft.hydrateFromContext(ctx, null);
    const imageDefaults = defaultsFor(ctx, draft.state, null);
    openTab('txt2vid');
    draft.patch({ steps: 11, frameCount: 33 });
    draft.setAppliedPreset('clip');

    openTab('music');
    openTab('txt2img');

    expect(draft.state).toMatchObject({ workflow: 'txt2img', steps: imageDefaults.steps, size: imageDefaults.size, appliedPreset: null });
  });

  it('M3: the image quantization survives a visit to the Video tab, and a Reset keeps it', () => {
    draft.hydrateFromContext(ctx, null);
    draft.update('quantize', 4);

    openTab('txt2vid');
    expect(draft.state.quantize).toBeNull();
    openTab('txt2img');
    expect(draft.state).toMatchObject({ model: 'zit', quantize: 4 });

    draft.resetSelections(ctx);
    expect(draft.state.quantize).toBe(4);
  });

  it('M3: it survives Image, Audio, Video, Image as well', () => {
    draft.hydrateFromContext(ctx, null);
    draft.update('quantize', 8);

    openTab('speech');
    openTab('txt2vid');
    openTab('txt2img');

    expect(draft.state.quantize).toBe(8);
  });

  it('keeps each tab\'s own state across Image, Video, Audio and back', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ loraString: 'detail:0.8', quantize: 4, prompt: 'an image' });
    openTab('extend');
    draft.setExtendSourcePath('/clips/source.mp4');
    openTab('speech');
    draft.patch({ speechText: 'say this', voiceMode: 'recording', voicePath: '/voices/me.wav', voiceText: 'hi' });
    draft.setAudioKind('music', ctx);
    draft.patch({ audioStyle: 'calm' });

    openTab('txt2img');
    expect(draft.state).toMatchObject({ prompt: 'an image', loraString: 'detail:0.8', quantize: 4 });
    draft.setTab('video');
    draft.onTabChange(ctx);
    expect(draft.state).toMatchObject({ workflow: 'extend', videoKind: 'extend', extendSourcePath: '/clips/source.mp4' });
    openTab('music');
    expect(draft.state).toMatchObject({ workflow: 'music', audioStyle: 'calm', speechText: 'say this', voicePath: '/voices/me.wav', voiceText: 'hi', audioModels: { music: 'yue2', speech: 'qwen3_tts', sound: '' } });
  });

  it('M2: each mode gets its own LoRAs back after a visit to Audio from the other mode', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ loraString: 'detail:0.8' });
    openTab('txt2vid');
    draft.patch({ loraString: 'detail:0.6' });

    openTab('music');
    openTab('txt2img');
    expect(draft.state.loraString).toBe('detail:0.8');
    openTab('txt2vid');
    expect(draft.state.loraString).toBe('detail:0.6');
  });
});

describe('Generate\'s LoRA gate (M4)', () => {
  const downloading = { id: 'd1', kind: 'lora', name: 'ghost', label: 'LoRA ghost', state: 'running', message: null, bytes_done: 40, bytes_total: 100 } as DownloadItem;

  it('holds an image or video Generate back for a LoRA still downloading, and never an audio one', () => {
    vi.spyOn(downloadStore, 'items', 'get').mockReturnValue([downloading]);
    const loraString = 'ghost:0.8';

    expect(generateBlock({ workflow: 'txt2img', loraString }, ctx.loras).blocked).toBe(true);
    expect(generateBlock({ workflow: 'txt2vid', loraString }, ctx.loras).blocked).toBe(true);
    for (const workflow of ['music', 'speech', 'sound'] as const) expect(generateBlock({ workflow, loraString }, ctx.loras).blocked).toBe(false);
  });
});

describe('the speaker\'s tick follows the voice (G4)', () => {
  function speechWithTickedVoice(): void {
    draft.hydrateFromContext(ctx, null);
    openTab('speech');
    draft.setVoice({ path: '/voices/me.wav' });
    draft.update('voiceText', 'hello');
    voiceConsent.ticked = true;
  }

  it('is kept by a music or a sound Reuse, which never touch the voice', () => {
    speechWithTickedVoice();

    draft.loadFromUrl({ workflow: 'music', model: 'yue2', prompt: 'calm piano', lyrics: '' }, ctx);
    draft.loadFromUrl({ workflow: 'sound', model: 'sa3', prompt: 'rain', seconds: '8' }, ctx);

    expect(draft.state).toMatchObject({ voiceMode: 'recording', voicePath: '/voices/me.wav', voiceText: 'hello' });
    expect(voiceConsent.ticked).toBe(true);
  });

  it('is cleared by a prefill that replaces the voice, and by a new recording', () => {
    speechWithTickedVoice();
    draft.loadFromUrl({ workflow: 'speech', model: 'qwen3_tts', prompt: 'Welcome', voice_path: '/voices/other.wav', voice_text: 'Hi' }, ctx);
    expect(voiceConsent.ticked).toBe(false);

    voiceConsent.ticked = true;
    draft.setVoice({ path: '/voices/third.wav' });
    expect(voiceConsent.ticked).toBe(false);
  });
});

describe('SETTING_KEYS', () => {
  it('holds every field the settings and shared scopes own, so each can be compared with its default', () => {
    const missing = keysOf(['settings', 'shared']).filter((key) => !(SETTING_KEYS as readonly string[]).includes(key));

    expect(missing).toEqual([]);
  });
});

describe('the length of a sound', () => {
  it('is Auto (0) by default, so it is not shown as changed, and stays so when the sound kind opens', () => {
    const open = (workflow: AudioWorkflow) => ({ ...draft.state, workflow, audioKind: workflow, audioModels: { music: 'yue2', speech: 'qwen3_tts', sound: 'sa3' }, model: { music: 'yue2', speech: 'qwen3_tts', sound: 'sa3' }[workflow] });
    expect(defaultsFor(ctx, open('sound'), null).audioSeconds).toBe(0);

    draft.reset();
    draft.hydrateFromContext(ctx);
    draft.setAudioKind('sound', ctx);

    expect(draft.state.audioSeconds).toBe(0);
    expect(draft.state.audioSeconds).toBe(defaultsFor(ctx, draft.state, null).audioSeconds);
  });
});

