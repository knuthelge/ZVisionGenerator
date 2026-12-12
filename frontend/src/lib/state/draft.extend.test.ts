import { beforeEach, describe, expect, it } from 'vitest';

import { makeEditContext, makeExtendModelsContext } from '../../test-utils/workspace';
import { changedSettings, draft, settingDefaultsFor } from './draft.svelte';
import { sceneSource, sourceInfo } from './extend.fixtures';
import { heldUploads } from './heldUploads.svelte';
import { enhancedStaleReason } from './promptEnhance';
import { memoryUploadStore } from './uploadStore';
import { modelsOf } from './workflowModels';
import type { DraftState, EnhanceSettings, SettingsPreset, WorkspaceContext } from '$lib/types';
import { openKind } from '../../test-utils/draftKind';

const SETTINGS: EnhanceSettings = { style: 'cinematic', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', colors: [], camera: 'keep', pace: 'keep', details: [], length: 'longer', motion: [], sound: [], note: '' };
const NEW_TEXT = { scene: 'A castle at dusk.', prompt: 'A knight rides in.', enhancedScene: 'A grey castle.', enhancedPrompt: 'The knight rides in slowly.' };

let ctx: WorkspaceContext;

/** The fields New video holds, read while New video is open. */
const NEW_KEYS: (keyof DraftState)[] = ['scene', 'prompt', 'enhancedScene', 'enhancedPrompt', 'model', 'loraString', 'steps', 'ratio', 'size', 'frameCount', 'audio', 'lowMemory', 'runs', 'seed', 'appliedPreset', 'promptSource', 'promptFilePath', 'enhanceSettingsVideo'];

/** What New video holds in the open draft. */
function newKept(): Record<string, unknown> {
  return Object.fromEntries(NEW_KEYS.map((key) => [key, draft.state[key]]));
}

/** New video on LTX, set up with text, a LoRA, settings, a preset and its own prompt file and Enhancer options. */
function setUpNewVideo(): void {
  draft.hydrateFromContext(ctx, null);
  draft.setTab('video');
  draft.onTabChange(ctx);
  draft.hydrateFromContext(ctx, 'ltx-8');
  draft.patch({
    ...NEW_TEXT, loraString: 'soft:0.5', steps: 5, audio: false, lowMemory: false, frameCount: 97, runs: 3, seed: 11, appliedPreset: 'look',
    promptSource: 'file', promptFilePath: '/prompts/new.yaml', promptFileOptionIds: ['a:0'], enhanceSettingsVideo: { ...SETTINGS, style: 'dreamy' },
  });
}

beforeEach(() => {
  localStorage.clear();
  draft.reset();
  heldUploads.useStore(memoryUploadStore());
  ctx = makeExtendModelsContext();
  ctx.loras = [{ name: 'soft', path: '/loras/soft.safetensors' }, { name: 'detail', path: '/loras/detail.safetensors' }];
});

describe('Extend, apart from New video', () => {
  it('keeps its own text, and leaves New\'s Scene, Prompt and Enhanced text as they were', () => {
    setUpNewVideo();
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ workflow: 'extend', scene: '', prompt: '', enhancedScene: '', enhancedPrompt: '' });
    draft.patch({ scene: 'A hall.', prompt: 'She runs.' });

    openKind('video', 'new', ctx);
    expect(draft.state).toMatchObject({ workflow: 'txt2vid', ...NEW_TEXT });
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ scene: 'A hall.', prompt: 'She runs.' });
  });

  it('opens on the default model that can extend, with that model\'s defaults, and offers only models that can', () => {
    setUpNewVideo();
    draft.hydrateFromContext(ctx, 'wan');

    openKind('video', 'extend', ctx);

    expect(modelsOf(ctx, 'extend').map((model) => model.id)).toEqual(['ltx-8', 'h3']);
    expect(draft.state).toMatchObject({ workflow: 'extend', model: 'ltx-8', steps: 8, runs: 1, seed: null, loraString: '', appliedPreset: null });
    openKind('video', 'new', ctx);
    expect(draft.state).toMatchObject({ workflow: 'txt2vid', model: 'wan', steps: 20 });
  });

  it('keeps New\'s model, LoRAs, settings and preset when a clip is chosen, and brings the clip\'s text, model and LoRAs to Extend only', () => {
    setUpNewVideo();
    const before = newKept();
    openKind('video', 'extend', ctx);

    draft.setExtendSourcePath('/clips/walk.mp4');
    draft.applyExtendSource(sceneSource({ model: 'h3', lora: 'detail:0.7' }), ctx, { replaceText: true });

    expect(draft.state).toMatchObject({ workflow: 'extend', scene: 'A woman on a rainy street.', model: 'h3', loraString: 'detail:0.7', steps: 12 });
    openKind('video', 'new', ctx);
    expect(newKept()).toEqual(before);
    expect(draft.state).toMatchObject({ model: 'ltx-8', loraString: 'soft:0.5', appliedPreset: 'look' });
  });

  it('leaves New\'s settings alone for the Gallery\'s Extend link, and gives Extend the clip\'s model', () => {
    setUpNewVideo();
    const before = newKept();
    const params = { workflow: 'extend', source_video: '/clips/walk.mp4', model: 'h3', lora: 'detail:0.7' };

    // The steps of the Workspace's prefill: the workflow first, then the model (without keeping settings), then the params.
    draft.loadFromUrl({ workflow: 'extend' }, ctx);
    draft.hydrateFromContext(ctx, 'h3', { keepSettings: false });
    draft.loadFromUrl(params, ctx, { replaceSlots: true });

    expect(draft.state).toMatchObject({ workflow: 'extend', model: 'h3', extendSourcePath: '/clips/walk.mp4' });
    openKind('video', 'new', ctx);
    expect(newKept()).toEqual(before);
  });

  it('is put back by a Reset without touching New, and New\'s Reset leaves Extend alone', () => {
    setUpNewVideo();
    const before = newKept();
    openKind('video', 'extend', ctx);
    draft.patch({ steps: 3, runs: 4, seed: 9, appliedPreset: 'mine', enhanceSettingsVideo: { ...SETTINGS, style: 'noir' } });

    draft.resetSelections(ctx);
    expect(draft.state).toMatchObject({ workflow: 'extend', steps: 8, runs: 1, seed: null, appliedPreset: null, enhanceSettingsVideo: null });
    openKind('video', 'new', ctx);
    expect(newKept()).toEqual(before);

    draft.resetSelections(ctx);
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ steps: 8, runs: 1, seed: null });
    draft.patch({ steps: 6, runs: 2 });
    openKind('video', 'new', ctx);
    draft.resetSelections(ctx);
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ steps: 6, runs: 2 });
  });

  it('is filled by a Reuse or a Load settings of an Extend take, and New is not', () => {
    setUpNewVideo();
    const before = newKept();

    draft.loadFromUrl({ workflow: 'extend' }, ctx);
    draft.hydrateFromContext(ctx, 'h3');
    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/walk.mp4', model: 'h3', lora: 'detail:0.7', steps: '6', seed: '4', scene: 's', prompt: 'p' }, ctx, { replaceSlots: true, exact: true });

    expect(draft.state).toMatchObject({ workflow: 'extend', model: 'h3', loraString: 'detail:0.7', steps: 6, seed: 4, scene: 's', prompt: 'p' });
    openKind('video', 'new', ctx);
    expect(newKept()).toEqual(before);
  });

  it('takes a preset into Extend only', () => {
    setUpNewVideo();
    const before = newKept();
    openKind('video', 'extend', ctx);

    draft.applyPreset(ctx, { slug: 'fast', name: 'Fast', mode: 'video', model: 'h3', settings: { steps: 4, frames: 25, ratio: '16:9', size: 'm' } } as SettingsPreset);

    expect(draft.state).toMatchObject({ workflow: 'extend', model: 'h3', steps: 4, appliedPreset: 'fast' });
    openKind('video', 'new', ctx);
    expect(newKept()).toEqual(before);
  });

  it('shows no stale notice on New for an Enhanced pair written in Extend', () => {
    setUpNewVideo();
    openKind('video', 'extend', ctx);
    draft.setExtendSourcePath('/clips/walk.mp4');
    draft.patch({ extendFrames: 48, prompt: 'She waves.', enhancedPrompt: 'She waves slowly.', enhancedFrom: { prompt: 'She waves.', scene: '', mode: 'video', sourceVideoPath: '/clips/walk.mp4', extendFrames: 48, extendFrom: null } });
    expect(enhancedStaleReason(draft.state)).toBeNull();

    openKind('video', 'new', ctx);

    expect(draft.state).toMatchObject(NEW_TEXT);
    expect(enhancedStaleReason(draft.state)).toBeNull();
  });

  it('keeps Batch and Seed of each tab and kind apart', () => {
    draft.hydrateFromContext(ctx, null);
    draft.patch({ runs: 2, seed: 5 });
    draft.setTab('video');
    draft.onTabChange(ctx);
    expect(draft.state).toMatchObject({ runs: 1, seed: null });
    draft.patch({ runs: 4, seed: 9 });
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ runs: 1, seed: null });
    draft.patch({ runs: 7, seed: 77 });

    openKind('video', 'new', ctx);
    expect(draft.state).toMatchObject({ runs: 4, seed: 9 });
    draft.setTab('image');
    draft.onTabChange(ctx);
    expect(draft.state).toMatchObject({ runs: 2, seed: 5 });
    draft.setTab('video');
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ runs: 7, seed: 77 });
  });

  it('keeps its prompt source, prompts file and Enhancer options apart from New\'s', () => {
    setUpNewVideo();
    openKind('video', 'extend', ctx);
    expect(draft.state).toMatchObject({ promptSource: 'inline', promptFilePath: null, promptFileOptionIds: [], enhanceSettingsVideo: null });
    draft.patch({ promptSource: 'file', promptFilePath: '/prompts/extend.yaml', enhanceSettingsVideo: { ...SETTINGS, style: 'noir' } });

    openKind('video', 'new', ctx);
    expect(draft.state).toMatchObject({ promptSource: 'file', promptFilePath: '/prompts/new.yaml', promptFileOptionIds: ['a:0'], enhanceSettingsVideo: { style: 'dreamy' } });
    openKind('video', 'extend', ctx);
    draft.setTab('image');
    expect(draft.state).toMatchObject({ promptSource: 'inline', promptFilePath: null });
    draft.setTab('video');
    expect(draft.state).toMatchObject({ workflow: 'extend', promptFilePath: '/prompts/extend.yaml', enhanceSettingsVideo: { style: 'noir' } });
  });

  it('gives a machine that cannot extend New\'s own text back', () => {
    setUpNewVideo();
    openKind('video', 'extend', ctx);
    draft.patch({ scene: 'A hall.', prompt: 'She runs.' });
    const without = { ...ctx, workflow_contract: { ...ctx.workflow_contract, values: ctx.workflow_contract.values.filter((workflow) => workflow !== 'extend') } };

    draft.hydrateFromContext(without, null, { keepSettings: true });

    expect(draft.state).toMatchObject({ workflow: 'txt2vid', videoKind: 'new', ...NEW_TEXT, model: 'ltx-8', loraString: 'soft:0.5' });
  });
});

describe('Extend and Edit, each with a Batch and Seed of its own', () => {
  it('keep them when the Image tab left on Edit and the Video tab left on Extend are opened from one another', () => {
    const editable = makeEditContext();
    const both: WorkspaceContext = { ...ctx, image_models: editable.image_models, image_model_defaults: editable.image_model_defaults };
    draft.hydrateFromContext(both, 'klein');
    draft.patch({ runs: 2, seed: 5 });
    openKind('image', 'edit', both);
    draft.patch({ runs: 3, seed: 33 });
    draft.setTab('video');
    draft.onTabChange(both);
    openKind('video', 'extend', both);
    draft.patch({ runs: 7, seed: 77 });

    draft.setTab('image');
    expect(draft.state).toMatchObject({ workflow: 'edit', runs: 3, seed: 33 });
    draft.setTab('video');
    expect(draft.state).toMatchObject({ workflow: 'extend', runs: 7, seed: 77 });
    draft.setTab('image');
    openKind('image', 'new', both);
    expect(draft.state).toMatchObject({ workflow: 'txt2img', runs: 2, seed: 5 });
  });
});

describe('Extend carries the source\'s references over', () => {
  const SOURCE = '/clips/walk.mp4';
  const OTHER = '/clips/other.mp4';
  const file = (name: string): File => new File(['x'], name, { type: 'image/png' });

  /** An Extend tab with a source chosen and described, as the viewer's Extend leaves it before the answer arrives. */
  beforeEach(() => {
    draft.hydrateFromContext(ctx, null);
    draft.setTab('video');
    openKind('video', 'extend', ctx);
    draft.setExtendSourcePath(SOURCE);
  });

  it('fills an empty Extend list from the source and records it as the prefill', () => {
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png', '/in/b.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/a.png', '/in/b.png']);
    expect(draft.state.extendPrefill?.references).toEqual(['/in/a.png', '/in/b.png']);
  });

  it('leaves the Image tab\'s list alone', () => {
    draft.patch({ referenceImagePaths: ['/in/image.png'] });

    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);

    expect(draft.state.referenceImagePaths).toEqual(['/in/image.png']);
  });

  it('leaves New\'s list and its held uploads alone, whether the source has references or not', () => {
    draft.patch({ videoReferencePaths: ['/in/new.png'] });
    heldUploads.setReferencesOf('video', [file('new.png')]);

    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);
    expect(draft.state.videoReferencePaths).toEqual(['/in/new.png']);

    draft.setExtendSourcePath(OTHER);
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: [] }), ctx);
    expect(draft.state.extendReferencePaths).toEqual([]);
    expect(draft.state.videoReferencePaths).toEqual(['/in/new.png']);
    expect(heldUploads.videoReferences.map((held) => held?.name)).toEqual(['new.png']);
  });

  it('replaces the previous source\'s own references when another source is chosen, and empties them for one without', () => {
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);

    draft.setExtendSourcePath(OTHER);
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png', '/in/d.png'] }), ctx);
    expect(draft.state.extendReferencePaths).toEqual(['/in/c.png', '/in/d.png']);

    draft.setExtendSourcePath(SOURCE);
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: [] }), ctx);
    expect(draft.state.extendReferencePaths).toEqual([]);
    expect(draft.state.extendPrefill?.references).toEqual([]);
  });

  it('keeps a list the user chose, and keeps recording the previous source\'s', () => {
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);
    draft.update('extendReferencePaths', ['/in/mine.png']);

    draft.setExtendSourcePath(OTHER);
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/mine.png']);
    expect(draft.state.extendPrefill?.references).toEqual(['/in/a.png']);
  });

  it('keeps references chosen before any source was described', () => {
    draft.update('extendReferencePaths', ['/in/mine.png']);

    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/mine.png']);
  });

  it('refills a list the user emptied, like an empty one', () => {
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);
    draft.update('extendReferencePaths', []);

    draft.setExtendSourcePath(OTHER);
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/c.png']);
  });

  it('forgets the held uploads of the rows it replaces, and keeps those of a list it keeps', () => {
    heldUploads.setReferencesOf('extend', [file('old.png')]);
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);
    expect(heldUploads.extendReferences).toEqual([]);

    draft.update('extendReferencePaths', ['']);
    heldUploads.setReferencesOf('extend', [file('mine.png')]);
    draft.setExtendSourcePath(OTHER);
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png'] }), ctx);
    expect(draft.state.extendReferencePaths).toEqual(['']);
    expect(heldUploads.extendReferences.map((held) => held?.name)).toEqual(['mine.png']);
  });

  it('a later answer for the same source refreshes the facts and leaves the list alone', () => {
    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);
    draft.update('extendReferencePaths', ['/in/a.png', '/in/b.png']);

    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/a.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/a.png', '/in/b.png']);
  });

  it('the viewer\'s Extend empties the list before the source is described, and the answer then fills it', () => {
    draft.update('extendReferencePaths', ['/in/mine.png']);
    heldUploads.setReferencesOf('extend', [file('mine.png')]);

    draft.loadFromUrl({ workflow: 'extend', source_video: OTHER, extend_frames: '48' }, ctx, { replaceSlots: true });
    expect(draft.state.extendReferencePaths).toEqual([]);

    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: ['/in/c.png'] }), ctx);
    expect(draft.state.extendReferencePaths).toEqual(['/in/c.png']);
  });

  it('the viewer\'s Extend on a clip without references leaves New\'s list and its held uploads alone', () => {
    draft.patch({ videoReferencePaths: ['/in/new.png'] });
    heldUploads.setReferencesOf('video', [file('new.png')]);

    draft.loadFromUrl({ workflow: 'extend', source_video: OTHER, extend_frames: '48' }, ctx, { replaceSlots: true });
    draft.applyExtendSource(sceneSource({ path: OTHER, reference_images: [] }), ctx);

    expect(draft.state.videoReferencePaths).toEqual(['/in/new.png']);
    expect(heldUploads.videoReferences.map((held) => held?.name)).toEqual(['new.png']);
  });

  it('an Extend link that does not replace the slots leaves the list', () => {
    draft.update('extendReferencePaths', ['/in/mine.png']);

    draft.loadFromUrl({ workflow: 'extend', source_video: OTHER }, ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/mine.png']);
  });

  it('a Reuse of an extension that ran with references brings them, and the inspection that follows keeps them', () => {
    draft.loadFromUrl({ workflow: 'extend', source_video: SOURCE, extend_frames: '48', scene: 'A street.', reference_path: ['/in/a.png', '/in/b.png'] }, ctx, { replaceSlots: true });
    expect(draft.state.extendReferencePaths).toEqual(['/in/a.png', '/in/b.png']);

    draft.applyExtendSource(sceneSource({ path: SOURCE, reference_images: ['/in/other.png'] }), ctx);

    expect(draft.state.extendReferencePaths).toEqual(['/in/a.png', '/in/b.png']);
    expect(draft.state.videoReferencePaths).toEqual([]);
  });

  it('a Reuse of a New clip with references sets New\'s list and leaves the Extend list alone', () => {
    draft.patch({ extendReferencePaths: ['/in/ext.png'] });
    heldUploads.setReferencesOf('extend', [file('ext.png')]);

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', reference_path: ['/in/a.png'] }, ctx, { replaceSlots: true });

    expect(draft.state.videoReferencePaths).toEqual(['/in/a.png']);
    expect(draft.state.extendReferencePaths).toEqual(['/in/ext.png']);
    expect(heldUploads.extendReferences.map((held) => held?.name)).toEqual(['ext.png']);
  });
});

describe('Auto chain, a setting each kind keeps for itself', () => {
  it('is off by default and kept apart in New and Extend', () => {
    setUpNewVideo();
    expect(draft.state.autoChain).toBe(false);
    draft.update('autoChain', true);

    openKind('video', 'extend', ctx);
    expect(draft.state.autoChain).toBe(false);
    draft.update('autoChain', true);
    openKind('video', 'new', ctx);
    expect(draft.state.autoChain).toBe(true);
    draft.update('autoChain', false);
    openKind('video', 'extend', ctx);

    expect(draft.state.autoChain).toBe(true);
  });

  it('is put back to off by a Reset of its kind only', () => {
    setUpNewVideo();
    draft.update('autoChain', true);
    openKind('video', 'extend', ctx);
    draft.update('autoChain', true);

    draft.resetSelections(ctx);
    expect(draft.state.autoChain).toBe(false);
    openKind('video', 'new', ctx);

    expect(draft.state.autoChain).toBe(true);
  });

  it('is named as a changed setting while it is on, and as the model default while it is off', () => {
    setUpNewVideo();
    expect(changedSettings(draft.state, settingDefaultsFor(ctx, draft.state))).not.toHaveProperty('autoChain');
    draft.update('autoChain', true);

    expect(changedSettings(draft.state, settingDefaultsFor(ctx, draft.state))).toMatchObject({ autoChain: true });
  });

  it('opens on with the Reuse param of a file made in parts, in both kinds, and stays off for one that names none', () => {
    setUpNewVideo();
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '481', auto_chain: '1' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.autoChain).toBe(true);

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '97' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.autoChain).toBe(false);

    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/walk.mp4', extend_frames: '160', auto_chain: '1' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ workflow: 'extend', autoChain: true });
    openKind('video', 'new', ctx);
    expect(draft.state.autoChain).toBe(false);
  });

  it('sets the Longest part from the Reuse param, and Auto from a named empty one', () => {
    setUpNewVideo();
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '481', auto_chain: '1', longest_part: '15.58' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ autoChain: true, longestPart: 15.58 });

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '481', auto_chain: '1', longest_part: '' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ autoChain: true, longestPart: null });

    // A file made in one go names no Longest part, so the kind keeps its own.
    draft.update('longestPart', 10);
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '97' }, ctx, { replaceSlots: true });
    expect(draft.state.longestPart).toBe(10);
  });

  it('keeps the Longest part per kind and puts it back with a Reset of its kind', () => {
    setUpNewVideo();
    draft.update('longestPart', 15);
    openKind('video', 'extend', ctx);
    expect(draft.state.longestPart).toBeNull();
    draft.update('longestPart', 5);
    draft.resetSelections(ctx);
    expect(draft.state.longestPart).toBeNull();
    openKind('video', 'new', ctx);

    expect(draft.state.longestPart).toBe(15);
  });

  it('sets Upscale as the video was made from the Reuse param: on with the factor, off when it names none', () => {
    setUpNewVideo();
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '97', video_upscale_factor: '2' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ videoUpscaleEnabled: true, videoUpscaleFactor: 2 });

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '97', video_upscale_factor: '' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.videoUpscaleEnabled).toBe(false);

    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/walk.mp4', extend_frames: '160', video_upscale_factor: '2' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ workflow: 'extend', videoUpscaleEnabled: true, videoUpscaleFactor: 2 });
  });

  it('leaves Upscale alone when the Reuse param names none, as for a file upscale', () => {
    setUpNewVideo();
    draft.patch({ videoUpscaleEnabled: true, videoUpscaleFactor: 4 });
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', frames: '97' }, ctx, { replaceSlots: true });

    expect(draft.state).toMatchObject({ videoUpscaleEnabled: true, videoUpscaleFactor: 4 });
  });

  it('skips Upscale for a model that hides it (H3 on macOS)', () => {
    const hidden = makeExtendModelsContext();
    hidden.video_model_defaults!.h3 = { ...hidden.video_model_defaults!.h3, hidden_controls: ['video_upscale_enabled', 'video_upscale_factor', 'video_upscale_review'] };
    draft.hydrateFromContext(hidden, null);
    draft.setTab('video');
    draft.onTabChange(hidden);
    draft.hydrateFromContext(hidden, 'h3');
    draft.loadFromUrl({ workflow: 'txt2vid', model: 'h3', scene: 'A street.', frames: '97', video_upscale_factor: '4' }, hidden, { replaceSlots: true, exact: true });

    // Nothing was applied: Upscale stays off and the factor stays the model's own.
    expect(draft.state.videoUpscaleEnabled).toBe(false);
    expect(draft.state.videoUpscaleFactor).toBe(2);
  });
});

describe('the later parts, text each kind keeps for itself', () => {
  it('are kept apart in New and Extend', () => {
    setUpNewVideo();
    draft.update('nextParts', ['new one', 'new two']);

    openKind('video', 'extend', ctx);
    expect(draft.state.nextParts).toEqual([]);
    draft.update('nextParts', ['extend one']);
    openKind('video', 'new', ctx);
    expect(draft.state.nextParts).toEqual(['new one', 'new two']);
    openKind('video', 'extend', ctx);

    expect(draft.state.nextParts).toEqual(['extend one']);
  });

  it('survive a Reset', () => {
    setUpNewVideo();
    draft.update('nextParts', ['one', '', 'three']);

    draft.resetSelections(ctx);

    expect(draft.state.nextParts).toEqual(['one', '', 'three']);
  });

  it('come back from a Reuse with the Enhanced boxes box by box, and the Enhanced text is not out of date', () => {
    setUpNewVideo();
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', prompt: 'He walks.', enhanced_prompt: 'He walks on.', auto_chain: '1', next_part: ['He nods.', 'He waves.'], enhanced_next_part: ['', 'He waves back.'] }, ctx, { replaceSlots: true, exact: true });

    expect(draft.state).toMatchObject({ nextParts: ['He nods.', 'He waves.'], enhancedNextParts: ['', 'He waves back.'], enhancedFrom: { prompt: 'He walks.', nextParts: ['He nods.', 'He waves.'] } });

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', prompt: 'He walks.', auto_chain: '1', next_part: ['He nods.'] }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ enhancedNextParts: [], enhancedFrom: null });
  });

  it('come back from a Reuse with the later parts of the file, positions kept, and empty when it names none', () => {
    setUpNewVideo();
    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', auto_chain: '1', next_part: ['She waves.', '', 'She leaves.'] }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.nextParts).toEqual(['She waves.', '', 'She leaves.']);

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', auto_chain: '1', next_part: 'Only one' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.nextParts).toEqual(['Only one']);

    draft.loadFromUrl({ workflow: 'txt2vid', scene: 'A street.', auto_chain: '1' }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state.nextParts).toEqual([]);

    draft.loadFromUrl({ workflow: 'extend', source_video: '/clips/walk.mp4', extend_frames: '160', auto_chain: '1', next_part: ['Go on.'] }, ctx, { replaceSlots: true, exact: true });
    expect(draft.state).toMatchObject({ workflow: 'extend', nextParts: ['Go on.'] });
  });
});
