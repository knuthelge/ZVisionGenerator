import type { ExtendSourceInfo, JobSettings } from '$lib/types';
import { CUSTOM_PALETTE } from './promptEnhance';
import { DEFAULT_SPEECH_DELIVERY, DELIVERY_FIELDS } from './audioDraft';
import { checked, first, isIdeaSettings, numberOrNull, values } from './jobSettings';

/** A submitted setting the CLI cannot express exactly; the copied command differs from the Web job there. */
export type CliCaveat =
  /** The CLI takes negative prompts only from a prompts file. */
  | 'negative_prompt'
  /** The CLI runs every prompt in the file, and only some of them were chosen. */
  | 'prompt_options'
  /** The first or last frame was uploaded from the browser; the command names the uploaded file, not its path. */
  | 'uploaded_image'
  /** The audio track was uploaded from the browser; the command names the uploaded file, not its path. */
  | 'uploaded_audio'
  /** The voice recording was uploaded from the browser; the command names the uploaded file, not its path. */
  | 'uploaded_voice'
  /** The edit has painted paint; the command names a placeholder mask, which the CLI needs as a PNG file of the painted area. */
  | 'edit_mask';

export interface CliCommand {
  /** One shell line, with every argument quoted for a POSIX shell. */
  command: string;
  caveats: CliCaveat[];
}

export interface CliCommandOptions {
  /** Directory the Web UI writes to; passed as `--output` so CLI results land in the same gallery. */
  outputDir?: string | null;
  /** How many prompts the chosen prompts file holds; unknown counts as more than were chosen. */
  promptFileOptionCount?: number | null;
  /**
   * Extend only: what the source video recorded. `ziv video --extend` fills a missing `--scene` from the source's scene
   * and a missing `--prompt` from a legacy source's prompt, so a blank Scene or Prompt is then sent as an empty flag.
   */
  extendSource?: Pick<ExtendSourceInfo, 'scene' | 'legacy'> | null;
  /** The model's default for pre-sharpening before an upscale's refine pass; the CLI applies it when no flag is given. */
  upscaleSharpenDefault?: boolean;
}

/** Where a copied command saves: the Extend source's folder, else the picked project's folder, else the output root. */
export function cliOutputDir(folders: { root?: string | null; projectPath?: string | null; extendFolder?: string | null }): string | null {
  return folders.extendFolder || folders.projectPath || folders.root || null;
}

const SAFE_ARG = /^[A-Za-z0-9_\-+=.,:/@%]+$/;

/** Quote an argument for a POSIX shell; plain words stay bare. */
export function shellQuote(arg: string): string {
  if (SAFE_ARG.test(arg)) return arg;
  return `'${arg.replaceAll("'", `'\\''`)}'`;
}

/**
 * Collect a form's text fields as job settings; an uploaded file is recorded by its file name.
 *
 * A file among the repeated `reference` values is also marked by `reference_upload`, because its name and a typed path are
 * both text.
 */
export function formSettings(form: FormData): JobSettings {
  const settings: Record<string, string[]> = {};
  for (const [key, value] of form.entries()) {
    if (key === 'reference' && typeof value !== 'string') settings.reference_upload = ['true'];
    (settings[key] ??= []).push(typeof value === 'string' ? value : value.name);
  }
  return Object.fromEntries(Object.entries(settings).map(([key, list]) => [key, list.length === 1 ? list[0] : list]));
}

/** Return a field's first value, or undefined when it is missing or blank. */
function text(settings: JobSettings, key: string): string | undefined {
  const value = first(settings, key)?.trim();
  return value ? value : undefined;
}

// The `--enhance` SPEC keys in the server's order; the video-only ones are written for video jobs only.
const ENHANCE_SPEC_KEYS = ['style', 'mood', 'theme', 'shot', 'angle', 'palette', 'details', 'length'];
const VIDEO_ENHANCE_SPEC_KEYS = ['camera', 'pace', 'motion', 'sound'];

/**
 * Serialize submitted enhancement options to the `--enhance` SPEC grammar (`parts`, `camera`, `pace`, `motion` and
 * `sound` only for video, `colors` only with the Custom palette), with the direction apart: the SPEC cannot hold it, `--enhance-note` does.
 */
function enhanceSpec(raw: string | undefined, isVideo: boolean, isExtend: boolean): { spec: string; note: string } {
  if (!raw) return { spec: '', note: '' };
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    return { spec: '', note: '' };
  }
  const parts: string[] = [];
  // The CLI rewrites an extension's action only and any other video's scene and action unless told otherwise, so only the other choice is spelled out.
  if (isVideo && parsed.parts !== undefined && parsed.parts !== (isExtend ? 'action' : 'both')) parts.push(`parts=${String(parsed.parts)}`);
  for (const key of [...ENHANCE_SPEC_KEYS, ...(isVideo ? VIDEO_ENHANCE_SPEC_KEYS : [])]) {
    const value = parsed[key];
    if (value === undefined || value === null) continue;
    parts.push(`${key}=${Array.isArray(value) ? value.join('+') : String(value)}`);
  }
  // The Custom palette's own colours are written without '#', which the SPEC grammar does not take.
  if (parsed.palette === CUSTOM_PALETTE && Array.isArray(parsed.colors) && parsed.colors.length > 0) {
    parts.push(`colors=${parsed.colors.map((color) => String(color).replace(/^#/, '')).join('+')}`);
  }
  return { spec: parts.join(','), note: typeof parsed.note === 'string' ? parsed.note.trim() : '' };
}

/** Append the flags for an optional-amount toggle (`--sharpen [X]` / `--no-sharpen`) relative to its CLI default. */
function amountToggle(args: string[], settings: JobSettings, name: string, defaultOn: boolean): void {
  if (settings[`${name}_enabled`] === undefined) return;
  const enabled = first(settings, `${name}_enabled`) === 'true';
  const amount = numberOrNull(first(settings, `${name}_amount`));
  if (!enabled) {
    if (defaultOn) args.push(`--no-${name}`);
  } else if (amount !== null) {
    args.push(`--${name}`, String(amount));
  } else if (!defaultOn) {
    args.push(`--${name}`);
  }
}

/**
 * Build the `ziv image` / `ziv video` / `ziv audio` command that matches the settings a Workspace form would submit.
 *
 * Settings that equal the CLI's own defaults are left out; settings the CLI cannot express are listed as caveats.
 *
 * @throws {Error} When the settings carry no prompt, prompt caption, or prompts file, since the CLI would then fall
 *   back to its default `prompts.yaml`; for an audio job, when the text or a recording's transcript is missing.
 */
export function cliCommand(settings: JobSettings, options: CliCommandOptions = {}): CliCommand {
  if (first(settings, 'mode') === 'audio') return audioCliCommand(settings, options);
  if (first(settings, 'mode') === 'image' && first(settings, 'workflow') === 'edit') return editCliCommand(settings, options);
  const isVideo = first(settings, 'mode') === 'video';
  // An extension continues a chosen video and takes its size, frame rate and length from it.
  const isExtend = isVideo && first(settings, 'workflow') === 'extend';
  const args: string[] = ['ziv', isVideo ? 'video' : 'image'];
  const caveats: CliCaveat[] = [];
  const flag = (name: string, value: string | undefined): void => {
    if (value !== undefined) args.push(name, value);
  };

  if (isExtend) {
    const source = text(settings, 'source_video');
    if (source === undefined) throw new Error('Choose a video to extend first.');
    args.push('--extend', source);
    flag('--extend-from', text(settings, 'extend_from'));
    flag('--extend-frames', text(settings, 'extend_frames'));
  }

  flag('--model', text(settings, 'model'));
  if (!isVideo) flag('--quantize', text(settings, 'quantize'));

  // Prompt: inline text, a structured JSON caption (sent only in caption mode, even when blank), or a prompts file.
  // A video's scene may stand in for a blank inline prompt; in prompt-file mode it is the default scene for entries without one.
  // An idea job writes a prompt for every image or clip from its idea (the `prompt` field): `--idea` takes it in place of `--prompt`. The form never sends a scene, part lines or a JSON caption with an idea; the server refuses a scene, a JSON caption and auto-enhance.
  const isIdea = isIdeaSettings(settings);
  const isJson = settings.json_prompt !== undefined;
  const isFile = !isJson && first(settings, 'prompt_source') === 'file';
  const scene = isVideo && !isJson ? text(settings, 'scene') : undefined;
  const [promptFlag, promptValue] = isJson ? ['--json-prompt', text(settings, 'json_prompt')]
    : isFile ? ['--prompts-file', text(settings, 'prompts_file')]
    : [isIdea ? '--idea' : '--prompt', text(settings, 'prompt')];
  // An extension may continue with neither: the source's scene carries it.
  if (promptValue === undefined && (isFile || isIdea || (scene === undefined && !isExtend))) {
    throw new Error(isJson ? 'Write a JSON caption first.' : isFile ? 'Choose a prompts file first.' : isIdea ? 'Write an idea first.' : isVideo ? 'Write a scene or an action first.' : 'Write a prompt first.');
  }
  if (promptValue !== undefined) args.push(promptFlag, promptValue);
  else if (isExtend && !isFile && options.extendSource?.legacy) args.push('--prompt', '');
  flag('--scene', scene);
  if (isExtend && !isJson && scene === undefined && options.extendSource?.scene) args.push('--scene', '');
  if (isFile && values(settings, 'prompt_option_id').length < (options.promptFileOptionCount ?? Infinity)) caveats.push('prompt_options');
  if (!isJson && !isFile && text(settings, 'negative_prompt') !== undefined) caveats.push('negative_prompt');

  // Size: a custom width and height stand on their own; otherwise the ratio and preset. An extension has neither: it takes both from its source.
  const width = text(settings, 'width');
  const height = text(settings, 'height');
  if (!isExtend && (width !== undefined || height !== undefined)) {
    flag('--width', width);
    flag('--height', height);
  } else if (!isExtend) {
    flag('--ratio', text(settings, 'ratio'));
    flag('--size', text(settings, 'size'));
  }
  if (isVideo && !isExtend) flag('--frames', text(settings, 'frames'));

  const runs = numberOrNull(first(settings, 'runs'));
  if (runs !== null && runs !== 1) args.push('--runs', String(runs));
  flag('--steps', text(settings, 'steps'));
  if (!isVideo) {
    flag('--guidance', text(settings, 'guidance'));
    flag('--scheduler', text(settings, 'scheduler'));
    const sigma = numberOrNull(first(settings, 'first_sigma'));
    if (sigma !== null) args.push('--first-sigma', String(sigma));
  }
  flag('--seed', text(settings, 'seed'));
  flag('--lora', text(settings, 'lora'));

  // Reference image: an upload wins over a typed path, as on the server. It has no host path, so the command names it.
  const upload = isExtend ? undefined : text(settings, 'image_file');
  const imagePath = isExtend ? undefined : upload ?? text(settings, 'image_path');
  if (upload !== undefined) caveats.push('uploaded_image');
  flag('--image', imagePath);
  // The last frame follows the same rule; the CLI takes it only with a first frame, and the server refuses it otherwise.
  if (isVideo && !isExtend) {
    const endUpload = text(settings, 'end_image_file');
    if (endUpload !== undefined && !caveats.includes('uploaded_image')) caveats.push('uploaded_image');
    flag('--end-image', endUpload ?? text(settings, 'end_image_path'));
  }
  if (!isVideo && imagePath !== undefined) flag('--image-strength', text(settings, 'image_strength'));
  // References go as one comma-separated list in prompt order; an uploaded one is named by its file name, with the same caveat.
  const references = values(settings, 'reference').map((value) => value.trim()).filter(Boolean);
  if (references.length > 0) {
    args.push('--reference', references.join(','));
    if (settings.reference_upload !== undefined && !caveats.includes('uploaded_image')) caveats.push('uploaded_image');
  }

  // The audio track follows the same rule: an upload wins over a typed path and has no host path, so the command names it.
  // A track is the clip's sound, so the form sends no Audio switch beside it. Start at 0 is the CLI's default, except on
  // --extend, where a missing --audio-start continues the source's track, so an extension always names its start.
  const audioUpload = isVideo ? text(settings, 'audio_track_file') : undefined;
  const audioFile = audioUpload ?? (isVideo ? text(settings, 'audio_track_path') : undefined);
  if (audioFile !== undefined) {
    if (audioUpload !== undefined) caveats.push('uploaded_audio');
    flag('--audio-file', audioFile);
    const start = numberOrNull(first(settings, 'audio_track_start'));
    if (start !== null && (start !== 0 || isExtend)) args.push('--audio-start', String(start));
  }

  if (isVideo) {
    if (settings.audio !== undefined && !checked(settings, 'audio')) args.push('--no-audio');
    if (settings.low_memory !== undefined && !checked(settings, 'low_memory')) args.push('--no-low-memory');
    // The Auto chain switch as set, whether or not this job needed parts: the command makes the same plan itself when the job is too large.
    if (checked(settings, 'auto_chain')) {
      args.push('--auto-chain');
      flag('--longest-part', text(settings, 'longest_part'));
    }
    // One flag per part box, positions kept: a blank box stays as an empty flag.
    for (const line of values(settings, 'next_part')) args.push('--next-part', line);
    const upscale = text(settings, 'video_upscale_factor') ?? text(settings, 'upscale');
    flag('--upscale', upscale);
    if (upscale !== undefined && checked(settings, 'review')) args.push('--review');
  } else {
    amountToggle(args, settings, 'sharpen', true);
    amountToggle(args, settings, 'contrast', false);
    amountToggle(args, settings, 'saturation', false);
    if (checked(settings, 'transparent')) args.push('--transparent');
    const upscale = text(settings, 'upscale');
    if (upscale !== undefined) {
      args.push('--upscale', upscale);
      flag('--upscale-denoise', text(settings, 'upscale_denoise'));
      flag('--upscale-steps', text(settings, 'upscale_steps'));
      flag('--upscale-guidance', text(settings, 'upscale_guidance'));
      const sharpen = first(settings, 'upscale_sharpen');
      const sharpenDefault = options.upscaleSharpenDefault ?? true;
      if (sharpen === 'false' && sharpenDefault) args.push('--no-upscale-sharpen');
      if (sharpen === 'true' && !sharpenDefault) args.push('--upscale-sharpen');
      if (checked(settings, 'review')) args.push('--review');
    }
  }

  // Auto-enhance rewrites every prompt before the model loads; JSON captions are never enhanced.
  if (!isJson && checked(settings, 'enhance_auto')) {
    const { spec, note } = enhanceSpec(first(settings, 'enhance_settings'), isVideo, isExtend);
    args.push('--enhance');
    if (spec) args.push(spec);
    if (note) args.push('--enhance-note', note);
  }
  // An idea always writes its prompts, so `--enhance` is only spelled out for its options (the CLI takes none as the defaults); it never takes `--enhance-format`.
  if (isIdea) {
    const { spec, note } = enhanceSpec(first(settings, 'enhance_settings'), isVideo, false);
    if (spec) args.push('--enhance', spec);
    if (note) args.push('--enhance-note', note);
  }
  // The enhancer and format are sent only when the job enhances (auto-enhance or prompt-file entries) and differ from the defaults.
  if (!isJson && text(settings, 'enhance_model') === 'smart') args.push('--enhance-model', 'smart');
  if (!isJson && !isVideo && text(settings, 'enhance_format') === 'json') args.push('--enhance-format', 'json');

  if (options.outputDir) args.push('--output', options.outputDir);
  return { command: args.map(shellQuote).join(' '), caveats };
}

/** Return a field's first value exactly as typed, or undefined when it is missing or blank (the text of a take keeps its spaces). */
function untrimmed(settings: JobSettings, key: string): string | undefined {
  const value = first(settings, key);
  return value?.trim() ? value : undefined;
}

const AUDIO_PROMPT_ERRORS: Record<string, string> = {
  music: 'Write a style first.',
  speech: 'Write the text to read first.',
  sound: 'Describe the sound first.',
};

/**
 * Build the `ziv audio` command for a music, speech or sound job.
 *
 * The kind is always named with `--kind`. Lyrics, Tempo and Key go with music only, the Sound Type with sound only, the length
 * with sound and with music of a model that sets it (the form sends none otherwise), and a voice with speech only, as the form
 * shows them. A setting on Auto (blank) or at its default (a sound type of `auto`, a delivery value of neutral) is left out. A
 * recording from a file or a gallery take is named by its path; `--voice-consent` follows the form's tick, which a take made
 * in a built-in voice never shows. A built-in voice is `--speaker` with its delivery, and a recording replaces both. A saved voice is
 * `--voice` with its slug alone, as its record holds the transcript and the consent.
 *
 * @throws {Error} When the text is blank, or a voice recording has no transcript.
 */
function audioCliCommand(settings: JobSettings, options: CliCommandOptions): CliCommand {
  const kind = text(settings, 'workflow') ?? 'music';
  const args: string[] = ['ziv', 'audio'];
  const caveats: CliCaveat[] = [];
  const flag = (name: string, value: string | undefined): void => {
    if (value !== undefined) args.push(name, value);
  };

  flag('--model', text(settings, 'model'));
  args.push('--kind', kind);
  const prompt = untrimmed(settings, 'prompt');
  if (prompt === undefined) throw new Error(AUDIO_PROMPT_ERRORS[kind] ?? AUDIO_PROMPT_ERRORS.music);
  args.push('--prompt', prompt);
  if (kind === 'music') {
    flag('--lyrics', untrimmed(settings, 'lyrics'));
    flag('--tempo', text(settings, 'tempo'));
    flag('--key', text(settings, 'key'));
  }
  if (kind !== 'speech') flag('--seconds', text(settings, 'seconds'));
  if (kind === 'sound' && text(settings, 'sound_type') !== 'auto') flag('--sound-type', text(settings, 'sound_type'));

  if (kind === 'speech') {
    const saved = text(settings, 'saved_voice');
    const upload = text(settings, 'voice_file');
    const voice = upload ?? text(settings, 'voice_path');
    if (saved !== undefined) {
      // The record holds the transcript and the consent, so the command names the voice alone.
      args.push('--voice', saved);
    } else if (voice !== undefined) {
      const transcript = text(settings, 'voice_text');
      if (transcript === undefined) throw new Error('Write what the recording says first.');
      if (upload !== undefined) caveats.push('uploaded_voice');
      args.push('--voice', voice, '--voice-text', transcript);
      if (checked(settings, 'voice_consent')) args.push('--voice-consent');
    } else {
      flag('--speaker', text(settings, 'speaker'));
      for (const field of DELIVERY_FIELDS) {
        const value = text(settings, field);
        if (value !== DEFAULT_SPEECH_DELIVERY[field]) flag(`--${field}`, value);
      }
    }
  }

  const runs = numberOrNull(first(settings, 'runs'));
  if (runs !== null && runs !== 1) args.push('--runs', String(runs));
  flag('--seed', text(settings, 'seed'));
  if (options.outputDir) args.push('--output', options.outputDir);
  return { command: args.map(shellQuote).join(' '), caveats };
}

/** The placeholder a copied edit command names for the painted area: the CLI reads the paint from a PNG file the user supplies. */
const EDIT_MASK_PLACEHOLDER = 'mask.png';

/**
 * Build the `ziv image --edit` command for an edit job: the image, the prompt, the model with its LoRAs and quantization, the steps,
 * the seed and batch, and the extension as `--extend side=pixels`.
 *
 * The CLI saves beside the image it edits, so a command for an image on the host names no `--output`; one for an uploaded image
 * (named by its file name, with the `uploaded_image` caveat) saves where the Web UI does. A painted area goes as `--mask mask.png`
 * with the `edit_mask` caveat: the browser's mask is not a file on the host. A whole-picture edit carries neither `--mask` nor `--extend`.
 *
 * @throws {Error} When the image or the prompt is missing.
 */
function editCliCommand(settings: JobSettings, options: CliCommandOptions): CliCommand {
  const args: string[] = ['ziv', 'image'];
  const caveats: CliCaveat[] = [];
  const flag = (name: string, value: string | undefined): void => {
    if (value !== undefined) args.push(name, value);
  };
  const upload = text(settings, 'edit_source_file');
  const source = upload ?? text(settings, 'edit_source_path');
  if (source === undefined) throw new Error('Choose an image to edit first.');
  const prompt = text(settings, 'prompt');
  if (prompt === undefined) throw new Error('Write a prompt first.');

  flag('--model', text(settings, 'model'));
  flag('--quantize', text(settings, 'quantize'));
  args.push('--edit', source, '--prompt', prompt);
  if (upload !== undefined) caveats.push('uploaded_image');
  const runs = numberOrNull(first(settings, 'runs'));
  if (runs !== null && runs !== 1) args.push('--runs', String(runs));
  flag('--steps', text(settings, 'steps'));
  flag('--seed', text(settings, 'seed'));
  flag('--lora', text(settings, 'lora'));
  const side = text(settings, 'edit_extend_side');
  const amount = text(settings, 'edit_extend_amount');
  if (side !== undefined && amount !== undefined) args.push('--extend', `${side}=${amount}`);
  if (checked(settings, 'edit_painted')) {
    args.push('--mask', EDIT_MASK_PLACEHOLDER);
    caveats.push('edit_mask');
  }
  if (upload !== undefined && options.outputDir) args.push('--output', options.outputDir);
  return { command: args.map(shellQuote).join(' '), caveats };
}
