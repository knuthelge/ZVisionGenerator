import { describe, expect, it } from 'vitest';

import audioCases from '../../../../tests/fixtures/audio_cli_cases.json';
import editCases from '../../../../tests/fixtures/edit_cli_cases.json';
import { cliCommand, cliOutputDir, formSettings, shellQuote } from './cliCommand';
import type { JobSettings } from '$lib/types';

describe('shellQuote', () => {
  it('leaves plain words bare and single-quotes everything else', () => {
    expect(shellQuote('2:3')).toBe('2:3');
    expect(shellQuote('/models/z-image@main')).toBe('/models/z-image@main');
    expect(shellQuote('a red fox')).toBe("'a red fox'");
    expect(shellQuote("the fox's den")).toBe("'the fox'\\''s den'");
    expect(shellQuote('$HOME')).toBe("'$HOME'");
    expect(shellQuote('')).toBe("''");
  });
});

describe('cliOutputDir', () => {
  const folders = { root: '/out', projectPath: '/out/A', extendFolder: '/out/B' };

  it('names the Extend source folder first, then the project, then the root', () => {
    expect(cliOutputDir(folders)).toBe('/out/B');
    expect(cliOutputDir({ ...folders, extendFolder: null })).toBe('/out/A');
    expect(cliOutputDir({ root: '/out', projectPath: null, extendFolder: undefined })).toBe('/out');
  });

  it('is null when nothing is known', () => {
    expect(cliOutputDir({})).toBeNull();
  });
});

describe('formSettings', () => {
  it('keeps repeated fields as lists and records uploads by file name', () => {
    const form = new FormData();
    form.append('mode', 'image');
    form.append('audio', 'on');
    form.append('audio', 'false');
    form.append('image_file', new File(['x'], 'ref.png'));

    expect(formSettings(form)).toEqual({ mode: 'image', audio: ['on', 'false'], image_file: 'ref.png' });
  });
});

describe('cliCommand', () => {

  it('builds an image command with every submitted setting', () => {
    const { command, caveats } = cliCommand({
      mode: 'image', workflow: 'img2img', model: 'zit', quantize: '8', prompt_source: 'inline', prompt: 'a lake at dawn',
      ratio: '2:3', size: 'm', runs: '3', steps: '9', guidance: '3.5', seed: '42', scheduler: 'beta', lora: 'style:0.7',
      image_path: '/refs/lake.png', image_strength: '0.6',
      sharpen_enabled: 'true', sharpen_amount: '0.8', contrast_enabled: 'true', contrast_amount: '1.1', saturation_enabled: 'false',
      upscale: '2', upscale_denoise: '0.3', upscale_steps: '', upscale_guidance: '', upscale_sharpen: 'false',
    }, { outputDir: '/home/me/ziv out' });

    expect(command).toBe(
      "ziv image --model zit --quantize 8 --prompt 'a lake at dawn' --ratio 2:3 --size m --runs 3 --steps 9 --guidance 3.5"
      + ' --scheduler beta --seed 42 --lora style:0.7 --image /refs/lake.png --image-strength 0.6'
      + ' --sharpen 0.8 --contrast 1.1 --upscale 2 --upscale-denoise 0.3 --no-upscale-sharpen'
      + " --output '/home/me/ziv out'",
    );
    expect(caveats).toEqual([]);
  });

  it('leaves out settings that match the CLI defaults', () => {
    const { command } = cliCommand({
      mode: 'image', model: 'zit', prompt: 'a lake', runs: '1', seed: '', scheduler: '', first_sigma: '',
      sharpen_enabled: 'true', contrast_enabled: 'false', saturation_enabled: 'false', upscale_sharpen: 'true',
    });

    expect(command).toBe('ziv image --model zit --prompt \'a lake\'');
  });

  it('writes the upscale pre-sharpen only when it differs from the model default', () => {
    const krea = (upscaleSharpen: string) => cliCommand(
      { mode: 'image', model: 'krea2', prompt: 'a', upscale: '2', upscale_sharpen: upscaleSharpen },
      { upscaleSharpenDefault: false },
    ).command;

    expect(krea('false')).toBe('ziv image --model krea2 --prompt a --upscale 2');
    expect(krea('true')).toBe('ziv image --model krea2 --prompt a --upscale 2 --upscale-sharpen');
  });

  it('turns default-on post-processing off and default-off post-processing on', () => {
    const { command } = cliCommand({ mode: 'image', prompt: 'a', sharpen_enabled: 'false', saturation_enabled: 'true' });

    expect(command).toBe('ziv image --prompt a --no-sharpen --saturation');
  });

  it('adds --transparent for an image submitted with Transparent on', () => {
    const { command } = cliCommand({ mode: 'image', prompt: 'a', transparent: 'true', saturation_enabled: 'true', upscale: '2' });

    expect(command).toBe('ziv image --prompt a --saturation --transparent --upscale 2');
  });

  it('leaves out --transparent when it is off, absent, or the job is a video', () => {
    expect(cliCommand({ mode: 'image', prompt: 'a', transparent: 'false' }).command).not.toContain('--transparent');
    expect(cliCommand({ mode: 'image', prompt: 'a' }).command).not.toContain('--transparent');
    expect(cliCommand({ mode: 'video', workflow: 'txt2vid', prompt: 'a', transparent: 'true' }).command).not.toContain('--transparent');
  });

  it('uses a custom width and height instead of the ratio preset', () => {
    const { command } = cliCommand({ mode: 'image', prompt: 'a', ratio: '2:3', size: 'm', width: '1024', height: '768' });

    expect(command).toBe('ziv image --prompt a --width 1024 --height 768');
  });

  it('sends a structured JSON caption without prompt enhancement', () => {
    const { command } = cliCommand({ mode: 'image', json_prompt: '{"high_level_description": "a lake"}', enhance_auto: 'true' });

    expect(command).toBe('ziv image --json-prompt \'{"high_level_description": "a lake"}\'');
  });

  it('reports a negative prompt the CLI cannot take inline', () => {
    const { command, caveats } = cliCommand({ mode: 'image', prompt: 'a lake', negative_prompt: 'blur' });

    expect(command).toBe("ziv image --prompt 'a lake'");
    expect(caveats).toEqual(['negative_prompt']);
  });

  it('runs a prompts file and reports it only when some of its prompts were chosen', () => {
    const settings = { mode: 'image', prompt_source: 'file', prompts_file: '/p/prompts.yaml', prompt_option_id: ['a:0', 'b:1'], prompt: 'ignored' };

    expect(cliCommand(settings, { promptFileOptionCount: 2 })).toEqual({ command: 'ziv image --prompts-file /p/prompts.yaml', caveats: [] });
    expect(cliCommand(settings, { promptFileOptionCount: 3 }).caveats).toEqual(['prompt_options']);
    expect(cliCommand(settings).caveats).toEqual(['prompt_options']);
  });

  it('refuses settings without a prompt instead of falling back to the default prompts file', () => {
    expect(() => cliCommand({ mode: 'image', prompt_source: 'inline', prompt: '  ' })).toThrow(Error);
    expect(() => cliCommand({ mode: 'image', json_prompt: '', prompt: 'hidden' })).toThrow('JSON caption');
    expect(() => cliCommand({ mode: 'image', prompt_source: 'file', prompts_file: '' })).toThrow(Error);
  });

  it('names an uploaded reference image over a typed path, as the server does, and reports it', () => {
    const { command, caveats } = cliCommand({ mode: 'image', prompt: 'a', image_path: '/a/old.png', image_file: 'my ref.png', image_strength: '0.5' });

    expect(command).toBe("ziv image --prompt a --image 'my ref.png' --image-strength 0.5");
    expect(caveats).toEqual(['uploaded_image']);
  });

  it('lists the references in prompt order after the start image', () => {
    const settings = { mode: 'image', prompt: 'a', image_path: '/in/start.png', image_strength: '0.6', reference: ['/in/a.png', '/in/b c.png'] };

    expect(cliCommand(settings)).toEqual({ command: "ziv image --prompt a --image /in/start.png --image-strength 0.6 --reference '/in/a.png,/in/b c.png'", caveats: [] });
    expect(cliCommand({ mode: 'video', prompt: 'a', reference: ['/in/a.png', '/in/b.png'] }).command).toBe('ziv video --prompt a --reference /in/a.png,/in/b.png');
    expect(cliCommand({ mode: 'video', prompt: 'a', reference: ['/in/a.png'] }).command).toContain('--reference /in/a.png');
    expect(cliCommand({ mode: 'video', prompt: 'a' }).command).not.toContain('--reference');
    expect(cliCommand({ mode: 'image', prompt: 'a', reference: ' ' }).command).not.toContain('--reference');
  });

  it('names an uploaded reference by file name, in its place, and reports it', () => {
    const form = new FormData();
    form.append('prompt', 'a');
    form.append('reference', '/in/a.png');
    form.append('reference', new File(['x'], 'mine.png', { type: 'image/png' }));
    const settings = formSettings(form);

    expect(settings).toMatchObject({ reference: ['/in/a.png', 'mine.png'], reference_upload: 'true' });
    expect(cliCommand({ mode: 'image', ...settings })).toEqual({ command: 'ziv image --prompt a --reference /in/a.png,mine.png', caveats: ['uploaded_image'] });
  });

  it('names the last frame after the first, for video only', () => {
    const video = { mode: 'video', workflow: 'img2vid', prompt: 'a', image_path: '/in/start.png', end_image_path: '/in/end.png' };

    expect(cliCommand(video).command).toBe('ziv video --prompt a --image /in/start.png --end-image /in/end.png');
    expect(cliCommand({ ...video, workflow: 'extend', source_video: '/in/c.mp4' }).command).not.toContain('--end-image');
    expect(cliCommand({ mode: 'image', prompt: 'a', end_image_path: '/in/end.png' }).command).not.toContain('--end-image');
  });

  it('names an uploaded last frame over a typed path and reports it once', () => {
    const { command, caveats } = cliCommand({ mode: 'video', prompt: 'a', image_path: '/in/start.png', end_image_path: '/in/old.png', end_image_file: 'my end.png' });
    expect(command).toBe("ziv video --prompt a --image /in/start.png --end-image 'my end.png'");
    expect(caveats).toEqual(['uploaded_image']);

    const both = cliCommand({ mode: 'video', prompt: 'a', image_file: 'first.png', end_image_file: 'last.png' });
    expect(both.caveats).toEqual(['uploaded_image']);
  });

  it('names the audio track and where it starts, for a clip and for an extension', () => {
    const clip = { mode: 'video', workflow: 'img2vid', prompt: 'a', image_path: '/in/start.png', audio_track_path: '/in/song.mp3', audio_track_start: '90' };
    expect(cliCommand(clip)).toEqual({ command: 'ziv video --prompt a --image /in/start.png --audio-file /in/song.mp3 --audio-start 90', caveats: [] });

    const extension = { mode: 'video', workflow: 'extend', source_video: '/in/c.mp4', scene: 's', audio_track_path: '/in/song.mp3', audio_track_start: '6.65' };
    expect(cliCommand(extension).command).toBe('ziv video --extend /in/c.mp4 --scene s --audio-file /in/song.mp3 --audio-start 6.65');
  });

  it('names Start at 0 on an extension, where a missing --audio-start continues the source track', () => {
    const extension = { mode: 'video', workflow: 'extend', source_video: '/in/c.mp4', scene: 's', audio_track_path: '/in/song.mp3', audio_track_start: '0' };
    expect(cliCommand(extension).command).toBe('ziv video --extend /in/c.mp4 --scene s --audio-file /in/song.mp3 --audio-start 0');
  });

  it('leaves out Start at 0, which is the default, and the track of an image job', () => {
    expect(cliCommand({ mode: 'video', prompt: 'a', audio_track_path: '/in/song.mp3', audio_track_start: '0' }).command).toBe('ziv video --prompt a --audio-file /in/song.mp3');
    expect(cliCommand({ mode: 'image', prompt: 'a', audio_track_path: '/in/song.mp3', audio_track_start: '9' }).command).not.toContain('--audio');
  });

  it('names an uploaded track by file name over a typed path, and reports it', () => {
    const form = new FormData();
    form.append('mode', 'video');
    form.append('prompt', 'a');
    form.append('audio_track_file', new File(['x'], 'my memo.m4a', { type: 'audio/mp4' }));
    form.append('audio_track_path', '/in/old.mp3');
    form.append('audio_track_start', '2');

    expect(cliCommand(formSettings(form))).toEqual({ command: "ziv video --prompt a --audio-file 'my memo.m4a' --audio-start 2", caveats: ['uploaded_audio'] });
  });

  it('serializes auto-enhance options to the SPEC grammar, with motion only for video', () => {
    const settings = { style: 'photo', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: ['lighting', 'camera'], length: 'longer', motion: ['action'] };

    expect(cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify(settings) }).command)
      .toBe('ziv image --prompt a --enhance style=photo,mood=keep,theme=keep,details=lighting+camera,length=longer');
    expect(cliCommand({ mode: 'video', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify(settings) }).command)
      .toBe('ziv video --prompt a --enhance style=photo,mood=keep,theme=keep,details=lighting+camera,length=longer,camera=keep,pace=keep,motion=action');
    expect(cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true' }).command).toBe('ziv image --prompt a --enhance');
  });

  it('writes the theme, camera, pace and sound, and the direction as --enhance-note', () => {
    const settings = { style: 'cinematic', theme: 'noir', details: [], length: 'same', camera: 'orbit', pace: 'slow', motion: ['action'], sound: ['ambient'], note: 'in the rain' };
    const { command } = cliCommand({ mode: 'video', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify(settings) });
    expect(command).toContain('--enhance style=cinematic,theme=noir,details=,length=same,camera=orbit,pace=slow,motion=action,sound=ambient');
    expect(command).toContain('--enhance-note');
    expect(command).toContain('in the rain');
    const image = cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify(settings) }).command;
    expect(image).not.toMatch(/camera=|pace=|motion=|sound=/);
  });

  it('writes the shot, angle and palette after the theme', () => {
    const settings = { style: 'photo', theme: 'noir', shot: 'wide', angle: 'low', palette: 'earth', details: [], length: 'same' };
    expect(cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify(settings) }).command)
      .toBe('ziv image --prompt a --enhance style=photo,theme=noir,shot=wide,angle=low,palette=earth,details=,length=same');
  });

  it('writes the Custom palette colors last, without the #, and only for Custom', () => {
    const base = { style: 'photo', shot: 'keep', angle: 'keep', details: [], length: 'same' };
    const run = (extra: object, mode = 'image') => cliCommand({ mode, prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify({ ...base, ...extra }) }).command;
    expect(run({ palette: 'custom', colors: ['#1B3A4B', '#e07a5f'] })).toBe('ziv image --prompt a --enhance style=photo,shot=keep,angle=keep,palette=custom,details=,length=same,colors=1B3A4B+e07a5f');
    expect(run({ palette: 'custom', colors: ['#1B3A4B'], camera: 'orbit' }, 'video')).toMatch(/camera=orbit,colors=1B3A4B$/);
    expect(run({ palette: 'earth', colors: ['#1B3A4B'] })).not.toContain('colors=');
    expect(run({ palette: 'custom', colors: [] })).not.toContain('colors=');
  });

  it('names the Smart enhancer and JSON captions', () => {
    expect(cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true', enhance_model: 'smart', enhance_format: 'json' }).command)
      .toBe('ziv image --prompt a --enhance --enhance-model smart --enhance-format json');
    expect(cliCommand({ mode: 'video', prompt: 'a', enhance_auto: 'true', enhance_model: 'smart', enhance_format: 'json' }).command)
      .toBe('ziv video --prompt a --enhance --enhance-model smart');
  });

  it('writes JSON captions for a prompt file without auto-enhance with the format alone', () => {
    expect(cliCommand({ mode: 'image', prompt_source: 'file', prompts_file: '/p/prompts.yaml', enhance_format: 'json' }).command)
      .toBe('ziv image --prompts-file /p/prompts.yaml --enhance-format json');
  });

  it('spells out the Rewrite choice only where it is not the default of the workflow', () => {
    const settings = (parts: string) => JSON.stringify({ style: 'keep', mood: 'keep', theme: 'keep', camera: 'keep', pace: 'keep', details: ['lighting'], length: 'same', motion: ['action'], parts });
    const video = { mode: 'video', prompt: 'a', enhance_auto: 'true' };
    expect(cliCommand({ ...video, enhance_settings: settings('both') }).command).toBe('ziv video --prompt a --enhance style=keep,mood=keep,theme=keep,details=lighting,length=same,camera=keep,pace=keep,motion=action');
    expect(cliCommand({ ...video, enhance_settings: settings('action') }).command).toContain('--enhance parts=action,style=keep');
    const extend = { ...video, workflow: 'extend', source_video: '/clips/walk.mp4' };
    expect(cliCommand({ ...extend, enhance_settings: settings('action') }).command).not.toContain('parts=');
    expect(cliCommand({ ...extend, enhance_settings: settings('both') }).command).toContain('parts=both');
    // An image has no scene to keep.
    expect(cliCommand({ mode: 'image', prompt: 'a', enhance_auto: 'true', enhance_settings: settings('action') }).command).not.toContain('parts=');
  });

  describe('scene', () => {
    it('adds --scene for video beside the prompt', () => {
      expect(cliCommand({ mode: 'video', prompt: 'a knight rides in', scene: 'A castle at dusk.' }).command)
        .toBe("ziv video --prompt 'a knight rides in' --scene 'A castle at dusk.'");
    });

    it('runs a scene alone without a --prompt', () => {
      expect(cliCommand({ mode: 'video', prompt: '', scene: 'A castle at dusk.' }).command).toBe("ziv video --scene 'A castle at dusk.'");
    });

    it('needs a scene or a prompt for video', () => {
      expect(() => cliCommand({ mode: 'video', prompt: ' ', scene: ' ' })).toThrow(Error);
    });

    it('passes the default scene beside a prompts file, but never without a file', () => {
      expect(cliCommand({ mode: 'video', prompt_source: 'file', prompts_file: '/p/city.yaml', scene: 'A rainy city.' }).command)
        .toBe("ziv video --prompts-file /p/city.yaml --scene 'A rainy city.'");
      expect(() => cliCommand({ mode: 'video', prompt_source: 'file', prompts_file: '', scene: 'A rainy city.' })).toThrow(Error);
    });

    it('leaves a blank scene out, and ignores a scene for images', () => {
      expect(cliCommand({ mode: 'video', prompt: 'a', scene: '  ' }).command).toBe('ziv video --prompt a');
      expect(cliCommand({ mode: 'image', prompt: 'a', scene: 'A castle.' }).command).toBe('ziv image --prompt a');
    });
  });

  it('builds a video command with frames, toggles, and upscale', () => {
    const { command } = cliCommand({
      mode: 'video', workflow: 'img2vid', model: 'ltx', prompt: 'waves', ratio: '16:9', size: 'm', frames: '97', steps: '8',
      image_path: '/refs/sea.png', image_strength: '0.5', guidance: '3', quantize: '8',
      audio: 'false', low_memory: ['on', 'false'], upscale: '2', video_upscale_factor: '2',
    });

    expect(command).toBe('ziv video --model ltx --prompt waves --ratio 16:9 --size m --frames 97 --steps 8 --image /refs/sea.png --no-audio --upscale 2');
  });

  describe('Auto chain', () => {
    const clip = { mode: 'video', workflow: 'txt2vid', model: 'h3', prompt: 'waves', frames: '481', steps: '8' };
    const extend = { mode: 'video', workflow: 'extend', source_video: '/clips/walk.mp4', extend_frames: '160', model: 'ltx', steps: '8', prompt: 'She waves.' };

    it('writes --auto-chain for a new clip when the switch is on', () => {
      expect(cliCommand({ ...clip, auto_chain: ['false', 'true'] }).command).toBe('ziv video --model h3 --prompt waves --frames 481 --steps 8 --auto-chain');
    });

    it('writes --auto-chain for an extension when the switch is on', () => {
      expect(cliCommand({ ...extend, auto_chain: 'true' }).command).toBe('ziv video --extend /clips/walk.mp4 --extend-frames 160 --model ltx --prompt \'She waves.\' --steps 8 --auto-chain');
    });

    it('writes one --next-part per part box after --auto-chain, a blank box as an empty flag', () => {
      const { command } = cliCommand({ ...clip, auto_chain: 'true', next_part: ['She waves.', '', 'She says "Bye."'] });

      expect(command).toBe('ziv video --model h3 --prompt waves --frames 481 --steps 8 --auto-chain --next-part \'She waves.\' --next-part \'\' --next-part \'She says "Bye."\'');
    });

    it('writes --longest-part after --auto-chain, and only with the switch on', () => {
      expect(cliCommand({ ...clip, auto_chain: 'true', longest_part: '10' }).command).toBe('ziv video --model h3 --prompt waves --frames 481 --steps 8 --auto-chain --longest-part 10');
      expect(cliCommand({ ...clip, auto_chain: 'true', longest_part: '' }).command).not.toContain('--longest-part');
      expect(cliCommand({ ...clip, longest_part: '10' }).command).not.toContain('--longest-part');
    });

    it('writes nothing while the switch is off or absent', () => {
      expect(cliCommand({ ...clip, auto_chain: 'false' }).command).not.toContain('--auto-chain');
      expect(cliCommand({ ...clip }).command).not.toContain('--auto-chain');
    });

    it('writes none for an image job', () => {
      expect(cliCommand({ mode: 'image', model: 'zit', prompt: 'a lake', auto_chain: 'true' }).command).not.toContain('--auto-chain');
    });
  });

  it('adds --review for an upscale that pauses for review', () => {
    const base = { mode: 'image', model: 'zit', prompt: 'a lake', upscale: '2' };
    expect(cliCommand({ ...base, review: 'true' }).command).toContain('--upscale 2 --review');
    expect(cliCommand(base).command).not.toContain('--review');
    // The Workspace never posts review without upscale, but a stray field must not make the CLI refuse the command.
    expect(cliCommand({ mode: 'image', model: 'zit', prompt: 'a lake', review: 'true' }).command).not.toContain('--review');
  });

  it('adds --review to a video command that pauses for review, with or without an upscale', () => {
    const base = { mode: 'video', model: 'ltx', prompt: 'waves', video_upscale_factor: '2', upscale: '2' };
    expect(cliCommand({ ...base, review: 'true' }).command).toBe('ziv video --model ltx --prompt waves --upscale 2 --review');
    expect(cliCommand(base).command).not.toContain('--review');
    expect(cliCommand({ mode: 'video', model: 'ltx', prompt: 'waves', review: 'true' }).command).toBe('ziv video --model ltx --prompt waves --review');
  });

  describe('extend', () => {
    const extend = { mode: 'video', workflow: 'extend', source_video: '/clips/walk one.mp4', extend_frames: '48', model: 'ltx', steps: '8' };

    it('continues the source with the new frames and leaves out the size and length flags', () => {
      const { command } = cliCommand({
        ...extend, prompt: 'She turns and waves.', scene: 'A rainy street.',
        ratio: '16:9', size: 'm', width: '848', height: '480', frames: '97', image_path: '/refs/a.png',
        audio: 'false',
      });

      expect(command).toBe("ziv video --extend '/clips/walk one.mp4' --extend-frames 48 --model ltx --prompt 'She turns and waves.' --scene 'A rainy street.' --steps 8 --no-audio");
    });

    it('adds --upscale, and --review when it pauses for review, to an extension', () => {
      const upscaled = { ...extend, prompt: 'She waves.', video_upscale_factor: '2', upscale: '2' };

      expect(cliCommand(upscaled).command).toBe("ziv video --extend '/clips/walk one.mp4' --extend-frames 48 --model ltx --prompt 'She waves.' --steps 8 --upscale 2");
      expect(cliCommand({ ...upscaled, review: 'true' }).command).toBe("ziv video --extend '/clips/walk one.mp4' --extend-frames 48 --model ltx --prompt 'She waves.' --steps 8 --upscale 2 --review");
      expect(cliCommand({ ...extend, prompt: 'She waves.', review: 'true' }).command).toBe("ziv video --extend '/clips/walk one.mp4' --extend-frames 48 --model ltx --prompt 'She waves.' --steps 8 --review");
    });

    it('continues from a point when one is set, and from the end when none is', () => {
      expect(cliCommand({ ...extend, extend_from: '3.208333', prompt: 'She waves.' }).command).toContain("--extend '/clips/walk one.mp4' --extend-from 3.208333 --extend-frames 48");
      expect(cliCommand({ ...extend, prompt: 'She waves.' }).command).not.toContain('--extend-from');
    });

    it('leaves --prompt out when the prompt is empty and still runs without any text', () => {
      expect(cliCommand({ ...extend, prompt: '', scene: '' }).command).toBe("ziv video --extend '/clips/walk one.mp4' --extend-frames 48 --model ltx --steps 8");
      expect(cliCommand({ ...extend, prompt: '', scene: 'A rainy street.' }).command).toContain("--scene 'A rainy street.'");
    });

    it('sends an empty --scene or --prompt where the CLI would fill them from the source', () => {
      const blank = { ...extend, prompt: '', scene: '' };
      expect(cliCommand(blank, { extendSource: { scene: 'A rainy street.', legacy: false } }).command).toContain(" --scene ''");
      expect(cliCommand(blank, { extendSource: { scene: 'A rainy street.', legacy: false } }).command).not.toContain('--prompt');
      expect(cliCommand(blank, { extendSource: { scene: null, legacy: true } }).command).toContain(" --prompt ''");
      expect(cliCommand(blank, { extendSource: { scene: null, legacy: true } }).command).not.toContain('--scene');
      expect(cliCommand(blank, { extendSource: { scene: null, legacy: false } }).command).not.toMatch(/--(prompt|scene)/);
    });

    it('refuses an extension without a source', () => {
      expect(() => cliCommand({ mode: 'video', workflow: 'extend', prompt: 'a', source_video: ' ' })).toThrow('video to extend');
    });
  });
});

describe('cliCommand for audio', () => {
  // The same cases run through `ziv audio` in tests/audio/test_audio_cli.py, which checks each command makes the form's job.
  it.each(audioCases)('builds the command for $name', ({ settings, command }) => {
    expect(cliCommand(settings as unknown as JobSettings)).toEqual({ command, caveats: [] });
  });

  it('names the Enhanced text as the prompt of an enhanced take, as image and video do: the command makes that text without enhancing again', () => {
    const record = JSON.stringify({ settings: { space: 'large-hall' }, model: 'org/fast', format: 'text', task: 'sound' });
    const enhanced = { mode: 'audio', workflow: 'sound', model: 'sa3', prompt: 'Heavy rain on a tin roof', prompt_input: 'rain on a roof', enhance_record: record, seed: '3' };

    expect(cliCommand(enhanced)).toEqual({ command: "ziv audio --model sa3 --kind sound --prompt 'Heavy rain on a tin roof' --seed 3", caveats: [] });
  });

  it('adds --voice-consent only when the form carries the tick', () => {
    const cloned = { mode: 'audio', workflow: 'speech', model: 'qwen3_tts', prompt: 'Hi', voice_path: '/v/me.wav', voice_text: 'Hello' };

    expect(cliCommand({ ...cloned, voice_consent: ['false', 'on'] }).command).toContain('--voice-consent');
    expect(cliCommand({ ...cloned, voice_consent: 'false' }).command).not.toContain('--voice-consent');
    expect(cliCommand(cloned).command).not.toContain('--voice-consent');
  });

  it('names a saved voice by its slug alone: no transcript, no consent flag, no speaker or delivery', () => {
    const saved = { mode: 'audio', workflow: 'speech', model: 'qwen3_tts', prompt: 'Hi', saved_voice: 'narrator' };

    expect(cliCommand(saved)).toEqual({ command: 'ziv audio --model qwen3_tts --kind speech --prompt Hi --voice narrator', caveats: [] });
    expect(cliCommand({ ...saved, speaker: 'ryan', emotion: 'afraid', voice_path: '/v/me.wav', voice_text: 'Hello', voice_consent: ['false', 'on'] }).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt Hi --voice narrator');
    expect(cliCommand({ ...saved, workflow: 'sound', model: 'sa3' }).command).not.toContain('--voice');
  });

  it('sends lyrics with music, the length with music and sound and a voice with speech only', () => {
    const extras = { lyrics: '[verse]', seconds: '12', voice_path: '/v/me.wav', voice_text: 'Hello', voice_consent: 'on' };

    expect(cliCommand({ mode: 'audio', workflow: 'music', model: 'm', prompt: 'p', ...extras }).command).toBe("ziv audio --model m --kind music --prompt p --lyrics '[verse]' --seconds 12");
    expect(cliCommand({ mode: 'audio', workflow: 'sound', model: 's', prompt: 'p', ...extras }).command).toBe('ziv audio --model s --kind sound --prompt p --seconds 12');
    expect(cliCommand({ mode: 'audio', workflow: 'speech', model: 'h', prompt: 'p', ...extras }).command).toBe('ziv audio --model h --kind speech --prompt p --voice /v/me.wav --voice-text Hello --voice-consent');
  });

  it('names the tempo and key of a song, and leaves them out on Auto or for another kind', () => {
    const song = { mode: 'audio', workflow: 'music', model: 'yue2', prompt: 'p', tempo: '92', key: 'F#m' };

    expect(cliCommand(song).command).toBe("ziv audio --model yue2 --kind music --prompt p --tempo 92 --key 'F#m'");
    expect(cliCommand({ ...song, tempo: '', key: '' }).command).toBe('ziv audio --model yue2 --kind music --prompt p');
    expect(cliCommand({ ...song, workflow: 'sound', model: 'sa3' }).command).toBe('ziv audio --model sa3 --kind sound --prompt p');
    expect(cliCommand({ ...song, workflow: 'speech', model: 'qwen3_tts' }).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt p');
  });

  it('names the delivery values that differ from neutral, for a built-in voice only', () => {
    const delivered = { mode: 'audio', workflow: 'speech', model: 'qwen3_tts', prompt: 'Hi', speaker: 'ryan', emotion: 'afraid', manner: 'natural', pace: 'very-slow', pitch: 'high', expressiveness: 'normal' };

    expect(cliCommand(delivered).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt Hi --speaker ryan --emotion afraid --pace very-slow --pitch high');
    expect(cliCommand({ ...delivered, voice_path: '/v/me.wav', voice_text: 'Hello' }).command).not.toContain('--emotion');
    expect(cliCommand({ ...delivered, workflow: 'music', model: 'yue2' }).command).not.toContain('--pace');
  });

  it('names the sound type unless it is Auto, and the length only when one is chosen', () => {
    const sound = { mode: 'audio', workflow: 'sound', model: 'sa3', prompt: 'p', seconds: '', sound_type: 'one-shot' };

    expect(cliCommand(sound).command).toBe('ziv audio --model sa3 --kind sound --prompt p --sound-type one-shot');
    expect(cliCommand({ ...sound, seconds: '3', sound_type: 'auto' }).command).toBe('ziv audio --model sa3 --kind sound --prompt p --seconds 3');
    expect(cliCommand({ ...sound, workflow: 'music', model: 'yue2' }).command).not.toContain('--sound-type');
  });

  it('adds --speaker for a built-in voice and leaves it out when a recording is followed or for another kind', () => {
    const voiced = { mode: 'audio', workflow: 'speech', model: 'qwen3_tts', prompt: 'Hi', speaker: 'vivian' };

    expect(cliCommand(voiced).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt Hi --speaker vivian');
    expect(cliCommand({ ...voiced, voice_path: '/v/me.wav', voice_text: 'Hello' }).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt Hi --voice /v/me.wav --voice-text Hello');
    expect(cliCommand({ ...voiced, workflow: 'music', model: 'yue2' }).command).toBe('ziv audio --model yue2 --kind music --prompt Hi');
    expect(cliCommand({ ...voiced, speaker: '' }).command).toBe('ziv audio --model qwen3_tts --kind speech --prompt Hi');
  });

  it('names an uploaded recording by file name and says so', () => {
    const form = new FormData();
    for (const [key, value] of Object.entries({ mode: 'audio', workflow: 'speech', model: 'qwen3_tts', prompt: 'Hi', voice_text: 'Hello', voice_consent: 'on' })) form.append(key, value);
    form.append('voice_file', new File(['x'], 'my voice.wav', { type: 'audio/wav' }));
    form.append('voice_path', '/old/me.wav');

    expect(cliCommand(formSettings(form))).toEqual({
      command: "ziv audio --model qwen3_tts --kind speech --prompt Hi --voice 'my voice.wav' --voice-text Hello --voice-consent",
      caveats: ['uploaded_voice'],
    });
  });

  it('adds the batch, the seed and the output folder', () => {
    const { command } = cliCommand({ mode: 'audio', workflow: 'sound', model: 'sa3', prompt: 'rain', seconds: '5', runs: '3', seed: '8' }, { outputDir: '/out' });

    expect(command).toBe('ziv audio --model sa3 --kind sound --prompt rain --seconds 5 --runs 3 --seed 8 --output /out');
  });

  it.each([
    ['music', 'Write a style first.'],
    ['speech', 'Write the text to read first.'],
    ['sound', 'Describe the sound first.'],
  ])('refuses a %s job without its text', (workflow, message) => {
    expect(() => cliCommand({ mode: 'audio', workflow, model: 'm', prompt: '  ' })).toThrow(message);
  });

  it('refuses a recording without its transcript', () => {
    expect(() => cliCommand({ mode: 'audio', workflow: 'speech', model: 'h', prompt: 'Hi', voice_path: '/v/me.wav' })).toThrow('Write what the recording says first.');
  });
});

describe('cliCommand for an edit', () => {
  // The same cases run through `ziv-image` in tests/image/test_edit_copy_cli.py, which checks each command asks for the form's edit.
  it.each(editCases)('builds the command for $name', ({ settings, command, caveats }) => {
    expect(cliCommand(settings as unknown as JobSettings, { outputDir: '/out' })).toEqual({ command, caveats });
  });

  it('names an uploaded picture by its file name, with the caveat, and saves where the Web UI does', () => {
    const form = new FormData();
    form.append('mode', 'image');
    form.append('workflow', 'edit');
    form.append('edit_source_file', new File(['x'], 'my photo.png', { type: 'image/png' }));
    form.append('prompt', 'a');
    expect(cliCommand(formSettings(form), { outputDir: '/out' })).toEqual({ command: "ziv image --edit 'my photo.png' --prompt a --output /out", caveats: ['uploaded_image'] });
  });

  it('leaves out everything an edit does not use, whatever else the settings carry', () => {
    const edit = { mode: 'image', workflow: 'edit', edit_source_path: '/in/a.png', prompt: 'a', ratio: '2:3', size: 'm', guidance: '3', scheduler: 'beta', sharpen_enabled: 'true', upscale: '2' };
    expect(cliCommand(edit).command).toBe('ziv image --edit /in/a.png --prompt a');
  });

  it('refuses a command without a picture or without a prompt', () => {
    expect(() => cliCommand({ mode: 'image', workflow: 'edit', prompt: 'a' })).toThrow('Choose an image to edit first.');
    expect(() => cliCommand({ mode: 'image', workflow: 'edit', edit_source_path: '/in/a.png' })).toThrow('Write a prompt first.');
  });

  it('leaves a New image\'s command as it was', () => {
    expect(cliCommand({ mode: 'image', workflow: 'txt2img', prompt: 'a fox', edit_source_path: '/in/a.png' }).command).toBe("ziv image --prompt 'a fox'");
  });
});

describe('cliCommand for an idea job', () => {
  const options = { style: 'film', mood: 'keep', theme: 'keep', shot: 'keep', angle: 'keep', palette: 'keep', details: [], length: 'same', note: 'cosy and warm' };
  const idea = { mode: 'image', prompt_source: 'idea', prompt: 'cosy cabins in the snow', enhance_settings: JSON.stringify(options) };

  it('gives --idea with the options and the direction in place of --prompt', () => {
    expect(cliCommand(idea).command).toBe("ziv image --idea 'cosy cabins in the snow' --enhance style=film,mood=keep,theme=keep,shot=keep,angle=keep,palette=keep,details=,length=same --enhance-note 'cosy and warm'");
    expect(cliCommand(idea).command).not.toContain('--prompt');
  });

  it('keeps the enhancer choice and the batch', () => {
    const { command } = cliCommand({ ...idea, runs: '5', enhance_model: 'smart', enhance_settings: JSON.stringify({ style: 'film' }) });
    expect(command).toBe("ziv image --idea 'cosy cabins in the snow' --runs 5 --enhance style=film --enhance-model smart");
  });

  it('leaves --enhance out when no option is set', () => {
    expect(cliCommand({ mode: 'image', prompt_source: 'idea', prompt: 'a fox' }).command).toBe("ziv image --idea 'a fox'");
  });

  it('gives a video idea its options and no --prompt', () => {
    const video = { mode: 'video', prompt_source: 'idea', prompt: 'a fox runs', auto_chain: 'true', enhance_settings: JSON.stringify({ style: 'film', camera: 'orbit', pace: 'keep', motion: ['action'] }) };
    const { command } = cliCommand(video);
    expect(command).toBe("ziv video --idea 'a fox runs' --auto-chain --enhance style=film,camera=orbit,pace=keep,motion=action");
    expect(command).not.toContain('--prompt');
  });

  it('asks for an idea when it is blank', () => {
    expect(() => cliCommand({ mode: 'image', prompt_source: 'idea', prompt: '  ' })).toThrow('Write an idea first.');
    expect(() => cliCommand({ mode: 'video', prompt_source: 'idea', prompt: '' })).toThrow('Write an idea first.');
  });

  it('leaves an Enhance job as it was', () => {
    expect(cliCommand({ mode: 'image', prompt_source: 'inline', prompt: 'a', enhance_auto: 'true', enhance_settings: JSON.stringify({ style: 'film' }) }).command).toBe('ziv image --prompt a --enhance style=film');
  });
});
