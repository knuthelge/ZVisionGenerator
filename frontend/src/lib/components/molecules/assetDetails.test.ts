import { describe, expect, it } from 'vitest';

import type { GalleryAsset } from '$lib/types';

import { AUDIO_SETTINGS, makeAudioAsset, makeSpeechAsset } from '../../../test-utils/audio';
import { assetDetailSections, describeUpscale, keyLabel, loraRows } from './assetDetails';

describe('describeUpscale', () => {
  it('leads with the factor and names the method, model and softness of a SeedVR2 upscale', () => {
    const text = describeUpscale({ factor: 2, method: 'seedvr2', model: 'seedvr2-7b', quantize: 8, softness: 0.2 });
    expect(text).toBe('2× · SeedVR2 · seedvr2-7b q8 · softness 0.2');
  });

  it('names an LTX video upscale with its model and steps', () => {
    expect(describeUpscale({ factor: 2, method: 'ltx', model: 'ltx-4', steps: 2, seed: 42 })).toBe('2× · LTX · ltx-4 · 2 steps');
  });

  it('names a creative upscale and keeps its settings', () => {
    expect(describeUpscale({ factor: 4, method: 'creative', denoise: 0.4, steps: 3 })).toBe('4× · creative · denoise 0.4 · 3 steps');
  });

  it('describes files recorded without a method by the factor and settings alone', () => {
    expect(describeUpscale({ factor: 2, denoise: 0.4 })).toBe('2× · denoise 0.4');
    expect(describeUpscale(undefined)).toBe('');
  });
});

describe('keyLabel', () => {
  it('turns snake, kebab and camel case into sentence case', () => {
    expect(keyLabel('first_sigma')).toBe('First sigma');
    expect(keyLabel('firstSigma')).toBe('First sigma');
    expect(keyLabel('output-format')).toBe('Output format');
    expect(keyLabel('tiling')).toBe('Tiling');
  });
});

describe('loraRows', () => {
  it('lists every LoRA with its name and weight, and a LoRA without a weight with none', () => {
    const lora = '/Users/me/.ziv/loras/style.safetensors:0.8,C:\\loras\\detail.safetensors:1,legacy';
    expect(loraRows(lora)).toEqual([
      { name: 'style', weight: '0.8' },
      { name: 'detail', weight: '1' },
      { name: 'legacy', weight: null },
    ]);
  });
});

const image = (recorded: Record<string, unknown> | undefined, overrides: Partial<GalleryAsset> = {}): GalleryAsset => ({
  id: 'out/pic.png', url: '/media/out/pic.png', thumbnail_url: '/thumbs/out/pic.png', filename: 'pic.png', created_at: '2026-11-27T21:14:03Z', project: null,
  workflow: 'txt2img', prompt: 'a fox', model: 'zit', media_type: 'image', reuse_workspace_url: '', recorded, ...overrides,
});
const clip = (recorded: Record<string, unknown> | undefined, overrides: Partial<GalleryAsset> = {}): GalleryAsset =>
  image(recorded, { id: 'out/c.mp4', url: '/media/out/c.mp4', thumbnail_url: '/thumbs/out/c.mp4', filename: 'c.mp4', workflow: 'img2vid', media_type: 'video', ...overrides });
const rowsOf = (sections: { moreSettings: { label: string; value: string }[] }) => sections.moreSettings.map((row) => [row.label, row.value]);

describe('the Generation card of an image', () => {
  const asset = image({ workflow: 'txt2img', model: 'zit', seed: 4164659567, steps: 4 }, {
    model_label: 'Z-Image Turbo', seed: 4164659567, width: 704, height: 704, ratio: '1:1', size: 's', lora: '/l/detail.safetensors:0.8,/l/ink.safetensors:0.45', file_bytes: 612_000,
  });

  it('names the workflow, the model by its display name and the LoRAs with their weights', () => {
    const { card } = assetDetailSections(asset);
    expect([card.icon, card.kicker, card.headline]).toEqual(['image', 'Text to image', 'Z-Image Turbo']);
    expect(card.loras).toEqual([{ name: 'detail', weight: '0.8' }, { name: 'ink', weight: '0.45' }]);
  });

  it('lists the real pixel size with ratio and resolution step, then the seed with the digits to copy', () => {
    const { rows } = assetDetailSections(asset).card;
    expect(rows).toEqual([
      { label: 'Size', value: '704 × 704', note: '1:1 · S' },
      { label: 'Seed', value: '4164659567', copy: '4164659567' },
    ]);
  });

  it('shows only the pixel size when the ratio no longer describes the file', () => {
    const { rows } = assetDetailSections(image({ workflow: 'txt2img' }, { width: 300, height: 500, ratio: null, size: 'm' })).card;
    expect(rows).toEqual([{ label: 'Size', value: '300 × 500' }]);
  });

  it('gives no row for a value the file did not record', () => {
    const card = assetDetailSections(image({ workflow: 'upscale' }, { width: 64, height: 32 })).card;
    expect(card.rows.map((row) => row.label)).toEqual(['Size']);
    expect(card.loras).toEqual([]);
  });

  it('names an upscale by the workflow it records', () => {
    expect(assetDetailSections(image({ workflow: 'upscale' }, { model_label: 'FLUX.2 Klein 4B' })).card).toMatchObject({ kicker: 'Upscale', headline: 'FLUX.2 Klein 4B' });
  });

  it('does not list the Steps and Guidance in the card', () => {
    const { rows } = assetDetailSections(image({ steps: 4, guidance: 1 }, { steps: 4, guidance: 1 })).card;
    expect(rows.map((row) => row.label)).not.toEqual(expect.arrayContaining(['Steps', 'Guidance']));
  });
});

describe('the Generation card of a video', () => {
  const asset = clip({ workflow: 'img2vid', model: 'ltx-8', frame_count: 121, seed: 883120457 }, { model_label: 'LTX-2.3 Distilled', width: 1280, height: 704, frame_count: 121, fps: 24, seed: 883120457 });

  it('lists the size, the length with frames and frame rate, then the seed', () => {
    const { card } = assetDetailSections(asset);
    expect([card.icon, card.kicker, card.headline]).toEqual(['film', 'Image to video', 'LTX-2.3 Distilled']);
    expect(card.rows).toEqual([
      { label: 'Size', value: '1280 × 704' },
      { label: 'Length', value: '5.0 s · 121 frames · 24 fps' },
      { label: 'Seed', value: '883120457', copy: '883120457' },
    ]);
  });

  it('leaves out the parts of the length the file does not give', () => {
    const length = (overrides: Partial<GalleryAsset>) => assetDetailSections(clip({ workflow: 'txt2vid' }, overrides)).card.rows.find((row) => row.label === 'Length');
    expect(length({ frame_count: 49, fps: null })?.value).toBe('49 frames');
    expect(length({ fps: 24, frame_count: null })?.value).toBe('24 fps');
    expect(length({})).toBeUndefined();
  });
});

describe('the texts below the card', () => {
  const labels = (asset: GalleryAsset) => assetDetailSections(asset).texts.map((block) => [block.label, block.text]);

  it('lists the negative prompt, and not the prompt that leads in the card', () => {
    expect(labels(image({ prompt: 'a fox', negative_prompt: 'blurry' }))).toEqual([['Negative prompt', 'blurry']]);
  });

  it('lists nothing for a blank prompt', () => {
    expect(labels(image({ workflow: 'txt2img', prompt: '  ', negative_prompt: null }))).toEqual([]);
  });

  it('keeps the own prompt an enhanced prompt came from below the card, unless it is the same text', () => {
    const enhance = { summary: 'Fast · Cinematic', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'a knight', scene_input: null } as const;
    const sections = assetDetailSections(image({ prompt: 'A knight rides in.' }, { enhance }));
    expect(sections.card.lead.map((block) => [block.id, block.label])).toEqual([['prompt', 'Prompt']]);
    expect(sections.card.enhance).toBe('Fast · Cinematic');
    expect(sections.texts.map((block) => [block.id, block.label, block.text])).toEqual([['prompt-input', 'Your prompt', 'a knight']]);
    const same = assetDetailSections(image({ prompt: 'a knight' }, { enhance }));
    expect(same.card.enhance).toBe('Fast · Cinematic');
    expect(same.texts).toEqual([]);
  });

  it('marks a prompt the enhancer wrote from an idea, which records no own text of the user', () => {
    const idea = { summary: 'Fast · From an idea · Cinematic', tier: 'fast', model: 'm', format: 'text', settings: {}, task: 'idea', prompt_input: null, scene_input: null } as const;
    const sections = assetDetailSections(image({ prompt: 'Cosy cabins under snow at dusk.' }, { enhance: idea }));
    expect(sections.card).toMatchObject({ enhance: 'Fast · From an idea · Cinematic', enhanceKind: 'idea' });
    expect(sections.card.lead.map((block) => block.text)).toEqual(['Cosy cabins under snow at dusk.']);
    expect(sections.texts).toEqual([]);
  });

  it('marks a rewrite of the user\'s text, and a file with no record, as enhanced', () => {
    const enhance = { summary: 'Fast', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'a knight', scene_input: null } as const;
    expect(assetDetailSections(image({ prompt: 'A knight.' }, { enhance })).card.enhanceKind).toBe('enhanced');
    expect(assetDetailSections(image({ prompt: 'A knight.' })).card.enhanceKind).toBe('enhanced');
  });

  it('lists a video\'s later parts below the card, after its own scene and prompt', () => {
    const enhance = { summary: 'Fast', tier: 'fast', model: 'm', format: 'text', settings: {}, prompt_input: 'knight', scene_input: 'castle' } as const;
    const asset = clip({ scene: 'A cosy bookshop.', prompt: 'The camera drifts.', negative_prompt: 'blur', next_parts: ['Dust floats.', 'An ear flicks.'] }, { enhance });
    expect(labels(asset)).toEqual([['Your scene', 'castle'], ['Your prompt', 'knight'], ['Negative prompt', 'blur'], ['Part 2', 'Dust floats.'], ['Part 3', 'An ear flicks.']]);
  });

  describe('a scene changed at a later part', () => {
    const parts = (recorded: Record<string, unknown>) => labels(clip({ prompt: 'One.', ...recorded }));

    it('shows the new scene before the part it starts at, and nothing where the scene stays', () => {
      expect(parts({ scene: 'A', next_parts: ['p2', 'p3'], next_scenes: ['A', 'B'] })).toEqual([['Part 2', 'p2'], ['Scene from part 3', 'B'], ['Part 3', 'p3']]);
    });

    it('shows a blank scene as None', () => {
      expect(parts({ scene: 'A', next_parts: ['p2', 'p3'], next_scenes: ['', ''] })).toEqual([['Scene from part 2', 'None'], ['Part 2', 'p2'], ['Part 3', 'p3']]);
    });

    it('shows it once even when the part\'s own text is blank', () => {
      expect(parts({ scene: 'A', next_parts: ['', ''], next_scenes: ['B', 'B'] })).toEqual([['Scene from part 2', 'B']]);
    });

    it('changes nothing for a file without it, and does not list it under More settings', () => {
      expect(parts({ scene: 'A', next_parts: ['p2'] })).toEqual([['Part 2', 'p2']]);
      const sections = assetDetailSections(clip({ scene: 'A', prompt: 'One.', next_parts: ['p2'], next_scenes: ['B'] }));
      expect(sections.moreSettings.map((row) => row.label)).not.toContain('Next scenes');
      expect(sections.texts.map((block) => block.id)).toEqual(['scene-part-2', 'part-2']);
    });
  });

  it('lists no text below the card for a file without settings', () => {
    expect(labels(image({}, { prompt: 'pic' }))).toEqual([]);
    expect(assetDetailSections(makeAudioAsset({ kind: null })).texts).toEqual([]);
  });
});

describe('the lead of the Generation card', () => {
  const lead = (asset: GalleryAsset) => assetDetailSections(asset).card.lead.map((block) => [block.id, block.label, block.text]);
  const enhance = { summary: 'Fast · Style · Folk', tier: 'fast', prompt_input: 'sad folk', scene_input: null, settings: {}, model: 'm', format: 'text' } as const;

  it('is the prompt of an image, and nothing for a blank prompt', () => {
    expect(lead(image({ prompt: 'a fox', negative_prompt: 'blurry' }))).toEqual([['prompt', 'Prompt', 'a fox']]);
    expect(lead(image({ workflow: 'txt2img', prompt: '  ' }))).toEqual([]);
  });

  it('is a video\'s scene and action together, and the prompt alone when there is no scene', () => {
    expect(lead(clip({ scene: 'A cosy bookshop.', prompt: 'The camera drifts.' }))).toEqual([['scene', 'Scene', 'A cosy bookshop.'], ['prompt', 'Action', 'The camera drifts.']]);
    expect(lead(clip({ prompt: 'A castle.' }))).toEqual([['prompt', 'Prompt', 'A castle.']]);
  });

  it('labels the prompt of a video made in parts Part 1, with or without a scene', () => {
    expect(lead(clip({ scene: 'A cosy bookshop.', prompt: 'The camera drifts.', next_parts: ['Dust floats.'] }))).toEqual([['scene', 'Scene', 'A cosy bookshop.'], ['prompt', 'Part 1', 'The camera drifts.']]);
    expect(lead(clip({ prompt: 'The camera drifts.', parts: 3 }))).toEqual([['prompt', 'Part 1', 'The camera drifts.']]);
  });

  it('is the one Scene block of a video whose prompt equals its scene, or that has no prompt', () => {
    expect(lead(clip({ scene: 'A castle.', prompt: 'A castle.' }))).toEqual([['scene', 'Scene', 'A castle.']]);
    expect(lead(clip({ scene: 'A castle.' }))).toEqual([['scene', 'Scene', 'A castle.']]);
  });

  it('is the text of a speech take, the style of a song and the prompt of a sound', () => {
    expect(lead(makeSpeechAsset()).map(([, label]) => label)).toEqual(['Text']);
    expect(lead(makeAudioAsset()).map(([, label]) => label)).toEqual(['Style']);
    expect(lead(makeAudioAsset({ kind: 'sound' })).map(([, label]) => label)).toEqual(['Prompt']);
  });

  it('leaves a song\'s lyrics below the card, where they never lead', () => {
    const sections = assetDetailSections(makeAudioAsset());
    expect(sections.texts.map((block) => block.label)).toEqual(['Lyrics']);
    expect(sections.texts[0].text).toContain('Streetlights hum a quiet tune');
  });

  it('is empty for a song with lyrics and no style, whose lyrics stay below', () => {
    const sections = assetDetailSections(makeAudioAsset({ prompt: '' }));
    expect(sections.card.lead).toEqual([]);
    expect(sections.texts.map((block) => block.label)).toEqual(['Lyrics']);
  });

  it('splits an enhanced take like an enhanced image: the summary in the card, the own words below', () => {
    const sections = assetDetailSections(makeAudioAsset({ enhance }));
    expect(sections.card.lead.map((block) => block.label)).toEqual(['Style']);
    expect(sections.card.enhance).toBe('Fast · Style · Folk');
    expect(sections.texts.map((block) => block.label)).toEqual(['Your prompt', 'Lyrics']);
  });

  it('is the whole of a prompt that is a JSON caption, like any other prompt', () => {
    const caption = JSON.stringify({ subject: 'a fox', style: { mood: 'calm' } }, null, 2);
    expect(lead(image({ prompt: caption }))).toEqual([['prompt', 'Prompt', caption]]);
  });

  it('is empty for an upscale or an HDR copy whose source had no words, and for a file without settings', () => {
    expect(assetDetailSections(image({ workflow: 'upscale' })).card.lead).toEqual([]);
    expect(assetDetailSections(clip({ generation: { hdr: { look: 'natural' } } })).card.lead).toEqual([]);
    expect(assetDetailSections(image({}, { prompt: 'pic' })).card.lead).toEqual([]);
    expect(assetDetailSections(makeAudioAsset({ kind: null })).card.lead).toEqual([]);
  });
});

describe('the kicker and the headline of the Generation card', () => {
  const band = (asset: GalleryAsset) => {
    const { kicker, headline } = assetDetailSections(asset).card;
    return [kicker, headline];
  };

  it('puts the workflow over the model for a picture, an edit and a video', () => {
    expect(band(image({ workflow: 'txt2img' }, { model_label: 'FLUX.2 Klein 4B' }))).toEqual(['Text to image', 'FLUX.2 Klein 4B']);
    expect(band(image({ workflow: 'img2img' }, { model_label: 'MOSS-Image Turbo' }))).toEqual(['Image to image', 'MOSS-Image Turbo']);
    expect(band(image({ workflow: 'edit' }, { model_label: 'FLUX.2 Klein 9B' }))).toEqual(['Edit image', 'FLUX.2 Klein 9B']);
    expect(band(clip({ workflow: 'img2vid' }, { model_label: 'LTX-2.3 8-bit' }))).toEqual(['Image to video', 'LTX-2.3 8-bit']);
  });

  it('shows the raw model name when the catalog does not know it', () => {
    expect(band(image({ workflow: 'txt2img' }, { model_label: 'my-models/flux2-klein-9b-custom-merge-v3' }))).toEqual(['Text to image', 'my-models/flux2-klein-9b-custom-merge-v3']);
  });

  it('keeps the upscale as the kicker and the source\'s model as the headline when the source had settings', () => {
    expect(band(image({ workflow: 'upscale' }, { model_label: 'FLUX.2 Klein 4B' }))).toEqual(['Upscale', 'FLUX.2 Klein 4B']);
  });

  it('makes the workflow the headline and the kind of file the kicker when there is no model', () => {
    expect(band(image({ workflow: 'upscale' }))).toEqual(['Image', 'Upscale']);
    expect(band(clip({ workflow: 'upscale' }))).toEqual(['Video', 'Upscale']);
  });

  it('keeps the workflow and model of an HDR copy, and never uses HDR as the kicker', () => {
    const copy = clip({ workflow: 'txt2vid', generation: { hdr: { look: 'vivid' } } }, { model_label: 'LTX-2.3 4-bit' });
    expect(band(copy)).toEqual(['Text to video', 'LTX-2.3 4-bit']);
    expect(rowsOf(assetDetailSections(copy))).toContainEqual(['HDR look', 'Vivid']);
  });

  it('calls an HDR copy whose source had no settings an HDR copy of a video', () => {
    expect(band(clip({ generation: { hdr: { look: 'natural' } } }))).toEqual(['Video', 'HDR copy']);
  });

  it('names a take by its kind over its model, and by its kind alone when no model is known', () => {
    expect(band(makeSpeechAsset({ model_label: 'Qwen3-TTS 1.7B' }))).toEqual(['Speech', 'Qwen3-TTS 1.7B']);
    expect(band(makeAudioAsset({ model_label: 'YuE2 3B' }))).toEqual(['Music', 'YuE2 3B']);
    expect(band(makeAudioAsset({ model_label: '', model: '' }))).toEqual(['Audio', 'Music']);
  });

  it('says No settings recorded under the kind of a file without settings', () => {
    expect(band(image({}))).toEqual(['Image', 'No settings recorded']);
    expect(band(clip({}))).toEqual(['Video', 'No settings recorded']);
    expect(band(makeAudioAsset({ kind: null }))).toEqual(['Audio', 'No settings recorded']);
  });
});

describe('Made from', () => {
  const rows = (asset: GalleryAsset, assets: GalleryAsset[] = []) => assetDetailSections(asset, { assets }).madeFrom;

  it('lists a start image with its strength, then references numbered when there are several', () => {
    const asset = image({ workflow: 'img2img', image_strength: 0.65 }, { image_path: '/in/start.png', reference_images: ['/in/a.png', '/in/b.png'] });
    expect(rows(asset).map((row) => [row.role, row.name])).toEqual([['Start image · strength 0.65', 'start.png'], ['Reference 1', 'a.png'], ['Reference 2', 'b.png']]);
    expect(rows(image({ workflow: 'img2img' }, { reference_images: ['/in/a.png'] }))[0].role).toBe('Reference');
  });

  it('lists the first and last frame of a clip', () => {
    const asset = clip({ workflow: 'img2vid' }, { image_path: '/in/start.png', end_image_path: '/in/end.png' });
    expect(rows(asset).map((row) => [row.role, row.name])).toEqual([['First frame', 'start.png'], ['Last frame', 'end.png']]);
    expect(rows(clip({ workflow: 'img2vid' }, { image_path: '/in/start.png' })).map((row) => row.role)).toEqual(['First frame']);
  });

  it('lists the audio track of a clip with the span it used, or where the span starts', () => {
    const track = (end: number | null) => rows(clip({ workflow: 'txt2vid' }, { audio_track_path: '/music/song.mp3', audio_track_start: 90, audio_track_end: end }))[0];
    expect([track(94.2).role, track(94.2).name, track(94.2).icon]).toEqual(['Audio track · 1:30–1:34.2', 'song.mp3', 'music']);
    expect(track(null).role).toBe('Audio track · from 1:30');
  });

  it('gives a file in the gallery set its thumbnail, size and id, and any other file an icon', () => {
    const start = image({ workflow: 'txt2img' }, { id: 'out/start.png', thumbnail_url: '/thumbs/start.png', file_path: '/in/start.png', width: 512, height: 768 });
    const asset = image({ workflow: 'img2img' }, { image_path: '/in/start.png', reference_images: ['/in/gone.png'] });
    const [inSet, outside] = rows(asset, [asset, start]);
    expect(inSet).toMatchObject({ thumbnailUrl: '/thumbs/start.png', size: '512×768', assetId: 'out/start.png' });
    expect(outside).toMatchObject({ thumbnailUrl: null, size: null, assetId: null, icon: 'image' });
  });

  it('names the file an upscale or an edit started from, which opens when it is in the gallery set', () => {
    const source = image({}, { id: 'out/source.png', thumbnail_url: '/thumbs/source.png' });
    const upscaled = image({ workflow: 'upscale', source: { path: '/o/source.png', width: 832, height: 1216 } }, { details: { source: { path: '/o/source.png', width: 832, height: 1216, id: 'out/source.png' } } });
    expect(rows(upscaled, [upscaled, source])[0]).toMatchObject({ role: 'Source file', name: 'source.png', size: '832×1216', assetId: 'out/source.png', thumbnailUrl: '/thumbs/source.png' });
    expect(rows(upscaled)[0]).toMatchObject({ assetId: null, thumbnailUrl: null, size: '832×1216' });
  });

  it('names the clip an extension continued, with where in it the new frames start, and opens it when it is in the gallery set', () => {
    const source = clip({}, { id: 'out/walk.mp4', thumbnail_url: '/thumbs/out/walk.mp4', file_path: '/o/walk.mp4', width: 704, height: 480 });
    const extended = clip({ workflow: 'extend', source_video: '~/o/walk.mp4', extend_frames: 96, extend_from: 2.5 }, { source_video: '/o/walk.mp4', extend_frames: 96 });
    expect(rows(extended, [extended, source])).toEqual([
      { id: 'source-video', role: 'Source video · from 0:02.5', name: 'walk.mp4', size: '704×480', icon: 'film', thumbnailUrl: '/thumbs/out/walk.mp4', assetId: 'out/walk.mp4' },
    ]);
    const fromTheEnd = clip({ workflow: 'extend', source_video: '~/o/walk.mp4' }, { source_video: '/o/walk.mp4' });
    expect(rows(fromTheEnd)[0]).toMatchObject({ role: 'Source video', name: 'walk.mp4', icon: 'film', assetId: null, thumbnailUrl: null });
  });

  it('shows the source of an extension once: More settings keeps neither the path nor the point, and labels the frames it added', () => {
    const extended = clip({ workflow: 'extend', source_video: '~/o/walk.mp4', extend_frames: 96, extend_from: 2.5 }, { source_video: '/o/walk.mp4' });
    expect(rowsOf(assetDetailSections(extended))).toEqual([['Frames added', '96']]);
  });

  it('lists nothing for a take or a file without sources', () => {
    expect(rows(makeAudioAsset())).toEqual([]);
    expect(rows(image({ workflow: 'txt2img' }))).toEqual([]);
  });
});

describe('More settings', () => {
  it('starts with Steps, Guidance, Scheduler and Quantize in that order, then the other known settings, then the unknown ones in recorded order', () => {
    const recorded = {
      first_sigma: 1.005,
      scheduler: 'beta',
      generation: { sharpen: 0.8, quantize: 8, upscale: { factor: 2, method: 'seedvr2', denoise: 0.4 }, transparent: true, output_format: 'png' },
      guidance: 3.5,
      steps: 8,
      tiling: { overlap: 64 },
    };
    expect(rowsOf(assetDetailSections(image(recorded)))).toEqual([
      ['Steps', '8'], ['Guidance', '3.5'], ['Scheduler', 'beta'], ['Quantize', '8-bit'],
      ['Upscale', '2× · SeedVR2 · denoise 0.4'], ['Sharpen', '0.8'], ['Transparent background', 'On'], ['Format', 'PNG'],
      ['First sigma', '1.005'], ['Tiling · Overlap', '64'],
    ]);
  });

  it('names the look of an HDR copy and the sound of a clip', () => {
    const sections = assetDetailSections(clip({ workflow: 'txt2vid', generation: { hdr: { look: 'vivid' }, audio: true } }));
    expect(rowsOf(sections)).toEqual([['HDR look', 'Vivid'], ['Audio', 'On']]);
  });

  it('lists a key the app does not know by a label made from its name, with its plain value', () => {
    expect(rowsOf(assetDetailSections(image({ some_new_knob: 3, flag: false, note: 'x' })))).toEqual([['Some new knob', '3'], ['Flag', 'Off'], ['Note', 'x']]);
  });

  it('reads a nested block as Block · Key, to any depth', () => {
    expect(rowsOf(assetDetailSections(image({ edit: { mode: 'extend', extend: { side: 'left', amount: 128 } } })))).toEqual([
      ['Edit · Mode', 'extend'], ['Edit · Extend · Side', 'left'], ['Edit · Extend · Amount', '128'],
    ]);
  });

  it('joins a list of plain values into one value, and numbers a list of blocks', () => {
    const sections = assetDetailSections(image({ tags: ['a', 'b', 3], parts: [{ frames: 49, seed: 1 }, { frames: 41 }] }));
    expect(rowsOf(sections)).toEqual([['Tags', 'a, b, 3'], ['Part 1 · Frames', '49'], ['Part 1 · Seed', '1'], ['Part 2 · Frames', '41']]);
  });

  it('lists the family like any other key the app does not give a row of its own', () => {
    expect(rowsOf(assetDetailSections(image({ model_family: 'flux2' })))).toEqual([['Model family', 'flux2']]);
  });

  it('never lists the schema or the workflow of a source', () => {
    const sections = assetDetailSections(image({ schema: 'zvisiongenerator.config.v1', source: { workflow: 'txt2img', note: 'kept' } }));
    expect(rowsOf(sections)).toEqual([['Source · Note', 'kept']]);
  });

  it('does not list a value shown above under its own label', () => {
    const asset = image(
      { schema: 's', workflow: 'txt2img', prompt: 'a fox', negative_prompt: 'x', model: 'zit', seed: 7, width: 64, height: 32, ratio: '2:1', size: 's', lora: 'a:1', image_path: '/in/s.png', image_strength: 0.5, generation: { time: 4, quantize: 8, upscale: { factor: 2 } }, quantize: 8 },
      { seed: 7, width: 64, height: 32, ratio: '2:1', size: 's', lora: 'a:1', image_path: '/in/s.png', model_label: 'Zit' },
    );
    expect(rowsOf(assetDetailSections(asset))).toEqual([['Quantize', '8-bit'], ['Upscale', '2×'], ['Quantize', '8']]);
  });

  it('lists a recorded size the file no longer has, so the generation size is not lost', () => {
    const sections = assetDetailSections(image({ width: 512, height: 768 }, { width: 300, height: 500 }));
    expect(rowsOf(sections)).toEqual([['Width', '512'], ['Height', '768']]);
  });

  it('leaves out null, blank, empty-list and empty-block values, but keeps a zero', () => {
    const sections = assetDetailSections(image({ a: null, b: '', c: [], d: {}, e: { f: null, g: [''] }, h: 0 }));
    expect(rowsOf(sections)).toEqual([['H', '0']]);
  });

  it('keeps a known key whose value does not fit its wording as a plain row', () => {
    expect(rowsOf(assetDetailSections(image({ steps: 'many', generation: { sharpen: 'strong' } })))).toEqual([['Steps', 'many'], ['Generation · Sharpen', 'strong']]);
  });

  it('counts the settings in the summary', () => {
    expect(assetDetailSections(image({ sharpen_x: 1 })).moreSummary).toBe('1 setting');
    expect(assetDetailSections(image({ a: 1, b: 2, c: 3 })).moreSummary).toBe('3 settings');
  });

  it('is empty when every recorded value is shown elsewhere', () => {
    const sections = assetDetailSections(image({ schema: 's', workflow: 'txt2img', prompt: 'a fox', seed: 3 }, { seed: 3 }));
    expect(sections.moreSettings).toEqual([]);
    expect(sections.noSettings).toBe(false);
  });

  it('names the sound type and the delivery of a take', () => {
    const label = AUDIO_SETTINGS.sound_types.find((type) => type.id === 'ambience')!.label;
    const sound = assetDetailSections(makeAudioAsset({ kind: 'sound', sound_type: 'ambience' }), { vocabulary: AUDIO_SETTINGS });
    expect(rowsOf(sound)).toContainEqual(['Sound type', label]);
    const excited = AUDIO_SETTINGS.vibes.find((vibe) => vibe.id === 'excited-host')!;
    const speech = assetDetailSections(makeSpeechAsset({ ...excited.delivery }), { vocabulary: AUDIO_SETTINGS });
    expect(rowsOf(speech)).toContainEqual(['Delivery', excited.label]);
  });
});

describe('a file without recorded settings', () => {
  it('shows its size and says so, with nothing else but the file', () => {
    const sections = assetDetailSections(image({}, { width: 32, height: 32, seed: null, model_label: null }));
    expect(sections.noSettings).toBe(true);
    expect(sections.card).toMatchObject({ kicker: 'Image', headline: 'No settings recorded', loras: [], lead: [], enhance: null, rows: [{ label: 'Size', value: '32 × 32' }] });
    expect([sections.texts, sections.madeFrom, sections.moreSettings]).toEqual([[], [], []]);
  });

  it('shows a video without settings with its length as well as its size', () => {
    const rows = assetDetailSections(clip({}, { width: 1920, height: 1080, frame_count: 372, fps: 30 })).card.rows;
    expect(rows.map((row) => [row.label, row.value])).toEqual([['Size', '1920 × 1080'], ['Length', '12.4 s · 372 frames · 30 fps']]);
  });

  it('shows a take without settings with no facts at all', () => {
    expect(assetDetailSections(makeAudioAsset({ kind: null })).card.rows).toEqual([]);
  });

  it('is the same for a file whose recorded settings are absent', () => {
    expect(assetDetailSections(image(undefined)).noSettings).toBe(true);
    expect(assetDetailSections(makeAudioAsset({ kind: null })).noSettings).toBe(true);
  });
});

describe('the File facts', () => {
  const file = (asset: GalleryAsset) => Object.fromEntries(assetDetailSections(asset).file.map((row) => [row.label, row.value]));

  it('lists the project (or No project), the file name, the folder, the size, the creation time and the generation time', () => {
    const asset = image({ generation: { time: 8.4 } }, { project: 'Still-life', file_path: '/outputs/Still-life/pic.png', file_bytes: 612_000 });
    expect(file(asset)).toMatchObject({ Project: 'Still-life', 'File name': 'pic.png', Folder: '/outputs/Still-life', 'File size': '612 KB', 'Generation time': '8.4 s' });
    expect(file(asset).Created).toBe(new Date('2026-11-27T21:14:03Z').toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' }));
    expect(file(image({}))).toMatchObject({ Project: 'No project' });
  });

  it('gives no row for a size, folder or time that is not known', () => {
    expect(Object.keys(file(image({})))).toEqual(['Project', 'File name', 'Created']);
  });

  it('sets the name and the folder in monospace', () => {
    const rows = assetDetailSections(image({}, { file_path: '/o/pic.png' })).file;
    expect(rows.filter((row) => row.mono).map((row) => row.label)).toEqual(['File name', 'Folder']);
  });

  it('summarises the size and the date', () => {
    const summary = assetDetailSections(image({}, { file_bytes: 4_800_000 })).fileSummary;
    expect(summary).toBe(`5 MB · ${new Date('2026-11-27T21:14:03Z').toLocaleDateString(undefined, { dateStyle: 'medium' })}`);
    expect(assetDetailSections(image({})).fileSummary).toBe(new Date('2026-11-27T21:14:03Z').toLocaleDateString(undefined, { dateStyle: 'medium' }));
  });

  it('adds the format a take is read from its file', () => {
    expect(file(makeAudioAsset({ duration: 120, sample_rate: 24000, channels: 1 }))).toMatchObject({ Format: 'FLAC · 24 kHz · mono', 'File size': '1 MB' });
  });
});

describe('the Generation card of an audio take', () => {
  const card = (asset: GalleryAsset, vocabulary = AUDIO_SETTINGS) => assetDetailSections(asset, { vocabulary }).card;
  const facts = (asset: GalleryAsset, vocabulary = AUDIO_SETTINGS): Record<string, string> => Object.fromEntries(card(asset, vocabulary).rows.map((row) => [row.label, row.value]));

  it('names the kind, the model and lists the length and the seed', () => {
    const take = makeAudioAsset({ cut: true, duration: 360 });
    expect([card(take).icon, card(take).kicker, card(take).headline]).toEqual(['music', 'Music', 'yue2']);
    expect(facts(take)).toEqual({ Length: '6:00 (cut at the cap)', Seed: '4127' });
  });

  it('names the model by the label the server or this machine gives it', () => {
    expect(card(makeAudioAsset({ model_label: 'YuE2 3B' })).headline).toBe('YuE2 3B');
  });

  it('joins the tempo and the key of a song in one row, with the key named as the client names it', () => {
    expect(facts(makeAudioAsset({ tempo: 92, key: 'Am' }))['Tempo · Key']).toBe('92 BPM · A minor');
    expect(facts(makeAudioAsset({ tempo: 120, key: 'F#m' }))['Tempo · Key']).toBe('120 BPM · F♯ minor');
  });

  it('shows only the part of Tempo · Key the song set, and nothing for a song that set neither', () => {
    expect(facts(makeAudioAsset({ tempo: 92, key: null }))).toMatchObject({ Tempo: '92 BPM' });
    expect(facts(makeAudioAsset({ tempo: null, key: 'C' }))).toMatchObject({ Key: 'C major' });
    expect(Object.keys(facts(makeAudioAsset({ tempo: null, key: null })))).not.toEqual(expect.arrayContaining(['Tempo', 'Key', 'Tempo · Key']));
  });

  it('names the saved voice a speech take followed while it exists, and falls back to the recording once the voice is gone', () => {
    const recorded = { has_reference_voice: true, reuse_workspace_url: '#/workspace?workflow=speech&voice_path=%2Fdata%2Fvoices%2Fnarrator.wav&voice_text=Hi.' };

    expect(facts(makeSpeechAsset({ ...recorded, voice_name: 'Narrator' }))['Voice']).toBe('Narrator');
    expect(facts(makeSpeechAsset({ ...recorded, voice_name: null }))['Voice']).toBe('narrator.wav');
    expect(facts(makeSpeechAsset({ voice_name: null, reuse_workspace_url: '#/workspace?workflow=speech&speaker=ryan' }))['Voice']).toBe('ryan');
    expect(facts(makeSpeechAsset({ voice_name: null }))).not.toHaveProperty('Voice');
  });

  it('shows the notes of a take as one quiet Note row, and none for a take without', () => {
    const rows = card(makeAudioAsset({ notes: ["YuE2 couldn't plan with this tempo and key.", 'The voice stays.'] })).rows;
    expect(rows.find((row) => row.label === 'Note')).toEqual({ label: 'Note', value: "YuE2 couldn't plan with this tempo and key. The voice stays.", quiet: true });
    expect(facts(makeAudioAsset({ notes: [] }))).not.toHaveProperty('Note');
  });

  it('has no card content for a file without this app\'s settings', () => {
    expect(card(makeAudioAsset({ kind: null })).rows).toEqual([]);
  });

  it('does not list a take\'s recorded length, voice and notes again in More settings', () => {
    const take = makeSpeechAsset({ voice_name: 'Narrator', notes: ['n'], seed: 4 });
    const recorded = { workflow: 'speech', kind: 'speech', model: 'qwen3_tts', prompt: 'x', seed: 4, speaker: 'vivian', voice_path: '~/v.wav', voice_text: 'Hello.', seconds: 5, generation: { time: 6, duration: 21, parts: 2, notes: ['n'] } };
    expect(rowsOf(assetDetailSections({ ...take, recorded }, { vocabulary: AUDIO_SETTINGS }))).toEqual([['Voice text', 'Hello.'], ['Seconds', '5'], ['Generation · Parts', '2']]);
  });
});
