import type { IconName } from '$lib/components/atoms/Icon.svelte';
import { reuseParams, workflowLabel } from '$lib/state/assetActions';
import { audioModelLabel, audioRowOf, formatFact, kindFact, kindIcon, lengthFact, wordBlocks } from '$lib/state/audioAsset';
import { DELIVERY_FIELDS } from '$lib/state/audioDraft';
import { formatTimestamp } from '$lib/state/audioTrack';
import { sizeLabel } from '$lib/state/downloadProgress';
import { hdrLookLabel } from '$lib/state/hdr';
import { keyNameOf } from '$lib/state/musicSettings';
import { deliverySummary } from '$lib/state/speechDelivery';
import type { AssetGeneration, AudioModelOption, AudioSettingsVocabulary, GalleryAsset, SpeechDeliveryValues, UpscaleMethod } from '$lib/types';

/** One label and value of the Generation card, e.g. `Size` and `1024 × 1536`. */
export interface CardRow {
  label: string;
  value: string;
  /** A muted tail after the value, e.g. `2:3 · S`. */
  note?: string;
  /** The text a copy button beside the row copies. */
  copy?: string;
  /** A free text rather than a figure (a take's note): smaller and quieter, and it wraps. */
  quiet?: boolean;
}

/** One LoRA of the card with its weight. */
export interface LoraRow {
  name: string;
  weight: string | null;
}

/** The Generation card, the band at the top of the pane: what was made, by which model, its lead words and its main numbers. */
export interface GenerationCard {
  icon: IconName;
  /** The small line above the headline: the workflow (`Text to image`, `Speech`), or the kind of file (`Image`) when the headline is the workflow itself. */
  kicker: string;
  /** The model's display name; else the workflow (`Upscale`, `HDR copy`); `No settings recorded` for a file without settings. */
  headline: string;
  loras: LoraRow[];
  /** The first text or texts of the file: the prompt, a video's scene and action, a take's text, style or prompt. Empty for a file with none. */
  lead: TextBlock[];
  /** How the prompt was rewritten, `Fast · Cinematic`, shown under the lead; null when it was not enhanced. */
  enhance: string | null;
  /** What the line says of the prompt: `enhanced` (the enhancer rewrote the user's text) or `idea` (the enhancer wrote it from an idea, which is not stored). */
  enhanceKind: EnhanceKind;
  rows: CardRow[];
}

/** How the enhancer made a recorded prompt. */
export type EnhanceKind = 'enhanced' | 'idea';

/** A long recorded text: a heading and the words. */
export interface TextBlock {
  id: string;
  label: string;
  text: string;
}

/** A file the shown one was made from. */
export interface MadeFromRow {
  id: string;
  /** What the file was used as: `Start image · strength 0.65`, `Reference 2`, `Audio track · 1:30–1:34.2`. */
  role: string;
  name: string;
  /** Pixel size of a picture, `1280×704`; null when not known. */
  size: string | null;
  icon: IconName;
  /** The thumbnail of the file when it is in the gallery set; null for a file that is not. */
  thumbnailUrl: string | null;
  /** The gallery id when the file is in the gallery set, so the row can open it. */
  assetId: string | null;
}

/** One label and value of More settings or File. */
export interface DetailRow {
  label: string;
  value: string;
  /** Monospace, for a file name or a folder. */
  mono?: boolean;
}

export interface AssetDetailSections {
  card: GenerationCard;
  /** The file records no settings of this app: the card says so and keeps only the size (and length). */
  noSettings: boolean;
  /** The texts below the card: the user's own words, the negative prompt, a video's parts, a song's lyrics. */
  texts: TextBlock[];
  madeFrom: MadeFromRow[];
  moreSettings: DetailRow[];
  /** `9 settings`, `1 setting`. */
  moreSummary: string;
  file: DetailRow[];
  /** The file size and the creation date, `4.8 MB · Nov 27, 2026`. */
  fileSummary: string;
}

/** What the sections need beyond the asset: how this machine names audio models, the audio vocabulary, and the other files of the viewer. */
export interface DetailContext {
  audioModels?: readonly AudioModelOption[];
  vocabulary?: AudioSettingsVocabulary;
  /** The assets the viewer pages through; a file made from one of them can be opened and shows its thumbnail. */
  assets?: readonly GalleryAsset[];
}

type Recorded = Record<string, unknown>;

/** The paths of recorded values a part of the pane shows, so More settings does not list them again. */
type Shown = Set<string>;

/** Group everything recorded about an asset into the viewer's Details sections; unrecorded values are left out. */
export function assetDetailSections(asset: GalleryAsset, context: DetailContext = {}): AssetDetailSections {
  const recorded: Recorded = asset.recorded ?? {};
  const isAudio = asset.media_type === 'audio';
  const hasSettings = isAudio ? asset.kind != null : Object.keys(recorded).length > 0;
  // Never listed: the schema tag, and the workflow of an upscale's source.
  const shown: Shown = new Set(['schema', 'source.workflow']);
  const base = isAudio ? audioCard(asset, context, shown) : mediaCard(asset, hasSettings, shown);
  const words = hasSettings ? recordedWords(asset, recorded, shown) : NO_WORDS;
  const card: GenerationCard = { ...base, lead: words.lead, enhance: words.enhance, enhanceKind: words.enhanceKind };
  const madeFrom = hasSettings ? madeFromRows(asset, context.assets ?? [], recorded, shown) : [];
  const file = fileRows(asset, recorded, shown);
  const moreSettings = hasSettings ? moreSettingRows(asset, recorded, context, shown) : [];
  return {
    card,
    noSettings: !hasSettings,
    texts: words.below,
    madeFrom,
    moreSettings,
    moreSummary: `${moreSettings.length} ${moreSettings.length === 1 ? 'setting' : 'settings'}`,
    file,
    fileSummary: [asset.file_bytes != null ? sizeLabel(asset.file_bytes) : null, createdDate(asset)].filter((part) => part !== null).join(' · '),
  };
}

// --- The Generation card ---

/** What a card has before the words are added. */
type CardBase = Omit<GenerationCard, 'lead' | 'enhance' | 'enhanceKind'>;

/** The headline of a file without this app's settings. */
const NO_SETTINGS_HEADLINE = 'No settings recorded';

/** The headline of a copy made with an HDR look whose source recorded no workflow. */
const HDR_COPY_HEADLINE = 'HDR copy';

/** Pick the kicker and the headline: with a model, the workflow over the model; without one, the kind of file over the workflow. */
function bandWords(kind: string, workflow: string | null, title: string | null): Pick<CardBase, 'kicker' | 'headline'> {
  if (title !== null) return { kicker: workflow ?? kind, headline: title };
  return { kicker: kind, headline: workflow ?? kind };
}

/** The card of an image or a video: workflow, model, LoRAs, then Size, Length (video) and Seed. */
function mediaCard(asset: GalleryAsset, hasSettings: boolean, shown: Shown): CardBase {
  const isVideo = asset.media_type === 'video';
  const kind = isVideo ? 'Video' : 'Image';
  const icon: IconName = isVideo ? 'film' : 'image';
  const rows = compact([sizeRow(asset, shown), isVideo ? lengthRow(asset, shown) : null, seedRow(asset, shown)]);
  if (!hasSettings) return { icon, kicker: kind, headline: NO_SETTINGS_HEADLINE, loras: [], rows };
  const recorded = asset.recorded ?? {};
  const recordedWorkflow = typeof recorded.workflow === 'string' && recorded.workflow !== '' ? recorded.workflow : null;
  // A copy made with an HDR look from a file without settings records the look and nothing else; the gallery's default workflow would be a wrong word for it.
  const hdrOnly = recordedWorkflow === null && isRecordedBlock(generationOf(recorded).hdr);
  const workflow = hdrOnly ? null : workflowLabel(recordedWorkflow || asset.workflow);
  if (workflow !== null) shown.add('workflow');
  const title = hdrOnly ? null : asset.model_label || null;
  if (title !== null) shown.add('model');
  const loras = asset.lora ? loraRows(asset.lora) : [];
  if (loras.length > 0) shown.add('lora');
  const words = hdrOnly ? { kicker: kind, headline: HDR_COPY_HEADLINE } : bandWords(kind, workflow, title);
  return { icon, ...words, loras, rows };
}

/** The card of an audio take: its kind, model, voice, length, tempo and key, seed and note. A file without this app's settings has none of it. */
function audioCard(asset: GalleryAsset, context: DetailContext, shown: Shown): CardBase {
  const icon = kindIcon(asset);
  if (asset.kind == null) return { icon, kicker: 'Audio', headline: NO_SETTINGS_HEADLINE, loras: [], rows: [] };
  for (const key of ['workflow', 'kind', 'model']) shown.add(key);
  const voice = asset.kind === 'speech' ? voiceValue(asset, context.audioModels) : null;
  if (voice !== null) {
    shown.add('speaker');
    shown.add('voice_path');
  }
  const length = asset.duration != null ? lengthFact(asset) : null;
  if (length !== null) for (const key of ['generation.duration', 'generation.cut']) shown.add(key);
  const music = musicRow(asset, context.vocabulary);
  if (music !== null) for (const key of ['tempo', 'key']) shown.add(key);
  const note = asset.notes?.length ? asset.notes.join(' ') : null;
  if (note !== null) shown.add('generation.notes');
  return {
    icon,
    ...bandWords('Audio', kindFact(asset), audioModelLabel(asset, context.audioModels) || null),
    loras: [],
    rows: compact([
      voice !== null ? { label: 'Voice', value: voice } : null,
      length !== null ? { label: 'Length', value: length } : null,
      music,
      seedRow(asset, shown),
      note !== null ? { label: 'Note', value: note, quiet: true } : null,
    ]),
  };
}

/** The Size row: the file's real pixels, then its ratio and resolution step. */
function sizeRow(asset: GalleryAsset, shown: Shown): CardRow | null {
  if (!asset.width || !asset.height) return null;
  const recorded = asset.recorded ?? {};
  if (recorded.width === asset.width && recorded.height === asset.height) for (const key of ['width', 'height']) shown.add(key);
  const step = asset.size ? asset.size.toUpperCase() : null;
  const note = asset.ratio ? [asset.ratio, step].filter((part) => part !== null).join(' · ') : null;
  if (note !== null) for (const key of ['ratio', 'size']) shown.add(key);
  return { label: 'Size', value: `${asset.width} × ${asset.height}`, ...(note ? { note } : {}) };
}

/** A video's Length row: seconds, frames and frame rate, with the parts the file does not give left out. */
function lengthRow(asset: GalleryAsset, shown: Shown): CardRow | null {
  const frames = asset.frame_count ?? null;
  const fps = asset.fps ?? null;
  const parts = [
    frames !== null && fps !== null && fps > 0 ? formatSeconds(frames / fps) : null,
    frames !== null ? `${frames} frames` : null,
    fps !== null && fps > 0 ? `${Number(fps.toFixed(2))} fps` : null,
  ].filter((part) => part !== null);
  if (frames !== null) shown.add('frame_count');
  return parts.length > 0 ? { label: 'Length', value: parts.join(' · ') } : null;
}

/** The Seed row, with the digits a copy button copies. */
function seedRow(asset: GalleryAsset, shown: Shown): CardRow | null {
  if (asset.seed == null) return null;
  shown.add('seed');
  return { label: 'Seed', value: String(asset.seed), copy: String(asset.seed) };
}

/** List recorded LoRAs (`path:weight` entries joined by commas) one per row as a name and its weight. */
export function loraRows(lora: string): LoraRow[] {
  return lora
    .split(',')
    .map((entry) => entry.trim())
    .filter(Boolean)
    .map((entry) => {
      const separator = entry.lastIndexOf(':');
      const weight = separator > 0 ? entry.slice(separator + 1) : '';
      const hasWeight = weight !== '' && Number.isFinite(Number(weight));
      return { name: fileName(hasWeight ? entry.slice(0, separator) : entry).replace(/\.safetensors$/i, ''), weight: hasWeight ? weight : null };
    });
}

/** The Tempo · Key row of a song, with only the parts the take set (`92 BPM · A minor`); null when it set neither. */
function musicRow(asset: GalleryAsset, vocabulary: AudioSettingsVocabulary | undefined): CardRow | null {
  const tempo = asset.tempo != null ? `${asset.tempo} BPM` : null;
  const key = asset.key ? keyNameOf(vocabulary, asset.key) : null;
  const parts = [tempo, key].filter((part) => part !== null);
  if (parts.length === 0) return null;
  return { label: tempo !== null && key !== null ? 'Tempo · Key' : tempo !== null ? 'Tempo' : 'Key', value: parts.join(' · ') };
}

/** The Voice of a speech take: the name of the saved voice it followed (while that voice exists), else the recording's file name, else the name of the built-in voice it was read in (its id when this machine does not list it); null when none is recorded. */
function voiceValue(asset: GalleryAsset, audioModels: readonly AudioModelOption[] | undefined): string | null {
  if (asset.voice_name) return asset.voice_name;
  const params = reuseParams(asset);
  if (asset.has_reference_voice === true) return typeof params.voice_path === 'string' && params.voice_path !== '' ? fileName(params.voice_path) : 'A recording';
  const speaker = typeof params.speaker === 'string' && params.speaker !== '' ? params.speaker : null;
  if (speaker === null) return null;
  const model = audioRowOf(asset, audioModels);
  return (model?.kind === 'speech' ? model.voices.find((voice) => voice.id === speaker)?.label : undefined) ?? speaker;
}

// --- Texts ---

/** The recorded words of a file, split by where the pane puts them. */
interface Words {
  /** The main texts: the prompt, a video's scene and action, a take's text, style or prompt. */
  lead: TextBlock[];
  /** How the prompt was enhanced. */
  enhance: string | null;
  enhanceKind: EnhanceKind;
  /** The texts after: the user's own scene and prompt, the negative prompt, a video's parts, a song's lyrics. */
  below: TextBlock[];
}

const NO_WORDS: Words = { lead: [], enhance: null, enhanceKind: 'enhanced', below: [] };

/** Split every long recorded text into the lead, how it was enhanced, and the texts below the card, in reading order. */
function recordedWords(asset: GalleryAsset, recorded: Recorded, shown: Shown): Words {
  for (const key of ['prompt', 'scene', 'negative_prompt', 'next_parts', 'next_parts_input', 'next_scenes', 'lyrics']) shown.add(key);
  const isAudio = asset.media_type === 'audio';
  const main: TextBlock[] = [];
  // A video made in parts: its prompt is the first part's text, and the later parts follow it.
  const nextParts = Array.isArray(recorded.next_parts) ? recorded.next_parts : [];
  const inParts = nextParts.length > 0 || (typeof recorded.parts === 'number' && recorded.parts > 1);
  let prompt: string | null;
  let scene: string | null = null;
  if (isAudio) {
    const words = wordBlocks(asset);
    prompt = words.find((block) => block.label !== 'Lyrics')?.text ?? null;
    for (const block of words) if (block.label !== 'Lyrics') main.push(textBlock('prompt', block.label, block.text));
  } else {
    prompt = recordedText(recorded.prompt);
    scene = recordedText(recorded.scene);
    if (scene !== null) main.push(textBlock('scene', 'Scene', scene));
    if (prompt !== null && prompt !== scene) main.push(textBlock('prompt', inParts ? 'Part 1' : scene !== null ? 'Action' : 'Prompt', prompt));
  }
  const own = ownWords(asset, prompt, scene, shown);
  const tail: TextBlock[] = [];
  if (isAudio) {
    for (const block of wordBlocks(asset)) if (block.label === 'Lyrics') tail.push(textBlock('lyrics', 'Lyrics', block.text));
  } else {
    const negative = recordedText(recorded.negative_prompt);
    if (negative !== null) tail.push(textBlock('negative', 'Negative prompt', negative));
    // A scene change shows before the part it starts at, even when that part's own text is blank.
    const nextScenes = Array.isArray(recorded.next_scenes) ? recorded.next_scenes : [];
    let sceneBefore = typeof recorded.scene === 'string' ? recorded.scene : '';
    for (let index = 0; index < Math.max(nextParts.length, nextScenes.length); index += 1) {
      const part = index + 2;
      const sceneHere = nextScenes[index];
      if (typeof sceneHere === 'string') {
        if (sceneHere !== sceneBefore) tail.push(textBlock(`scene-part-${part}`, `Scene from part ${part}`, sceneHere.trim() === '' ? 'None' : sceneHere));
        sceneBefore = sceneHere;
      }
      const text = recordedText(nextParts[index]);
      if (text !== null) tail.push(textBlock(`part-${part}`, `Part ${part}`, text));
    }
  }
  return { lead: main, enhance: own.summary, enhanceKind: own.kind, below: [...own.blocks, ...tail] };
}

/** How the prompt was enhanced, and the user's own scene and prompt, each only when it differs from the recorded text. */
function ownWords(asset: GalleryAsset, prompt: string | null, scene: string | null, shown: Shown): { summary: string | null; kind: EnhanceKind; blocks: TextBlock[] } {
  const enhance = asset.enhance;
  if (!enhance) return { summary: null, kind: 'enhanced', blocks: [] };
  for (const key of ['enhance', 'prompt_input', 'scene_input']) shown.add(key);
  const blocks: TextBlock[] = [];
  const ownScene = recordedText(enhance.scene_input);
  if (ownScene !== null && ownScene !== scene) blocks.push(textBlock('scene-input', 'Your scene', ownScene));
  const ownPrompt = recordedText(enhance.prompt_input);
  if (ownPrompt !== null && ownPrompt !== prompt) blocks.push(textBlock('prompt-input', 'Your prompt', ownPrompt));
  return { summary: enhance.summary, kind: enhance.task === 'idea' ? 'idea' : 'enhanced', blocks };
}

function textBlock(id: string, label: string, text: string): TextBlock {
  return { id, label, text };
}

/** A recorded text, or null when it is not a string or is blank. */
function recordedText(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value : null;
}

// --- Made from ---

/** The files the shown one was made from: start image or first frame, last frame, references, audio track and the source file. */
function madeFromRows(asset: GalleryAsset, assets: readonly GalleryAsset[], recorded: Recorded, shown: Shown): MadeFromRow[] {
  if (asset.media_type === 'audio') return [];
  const isVideo = asset.media_type === 'video';
  const rows: MadeFromRow[] = [];
  const add = (id: string, role: string, path: string, options: { icon?: IconName; size?: string | null; assetId?: string | null } = {}): void => {
    const match = (options.assetId ? assets.find((item) => item.id === options.assetId) : null) ?? assets.find((item) => item.file_path === path) ?? null;
    const picture = match !== null && match.media_type !== 'audio';
    rows.push({
      id,
      role,
      name: fileName(path),
      size: match?.width && match?.height ? `${match.width}×${match.height}` : (options.size ?? null),
      icon: match ? (match.media_type === 'video' ? 'film' : match.media_type === 'audio' ? 'music' : 'image') : (options.icon ?? 'image'),
      thumbnailUrl: picture ? match.thumbnail_url : null,
      // Only a file among the viewer's assets can be opened.
      assetId: match?.id ?? null,
    });
  };
  if (asset.image_path) {
    const strength = !isVideo ? recorded.image_strength : null;
    add('image', isVideo ? 'First frame' : typeof strength === 'number' ? `Start image · strength ${strength}` : 'Start image', asset.image_path);
    shown.add('image_path');
    if (typeof strength === 'number') shown.add('image_strength');
  }
  if (asset.end_image_path) {
    add('end-image', 'Last frame', asset.end_image_path);
    shown.add('end_image_path');
  }
  const references = asset.reference_images ?? [];
  references.forEach((path, index) => add(`reference-${index}`, references.length > 1 ? `Reference ${index + 1}` : 'Reference', path));
  if (references.length > 0) shown.add('reference_images');
  if (asset.audio_track_path) {
    add('audio-track', `Audio track · ${trackRange(asset)}`, asset.audio_track_path, { icon: 'music' });
    for (const key of ['audio_track_path', 'audio_track_start', 'audio_track_end']) shown.add(key);
  }
  if (asset.source_video) {
    // The clip an extension continued; `extend_from` says where in it the new frames start.
    const from = typeof recorded.extend_from === 'number' ? ` · from ${formatTimestamp(recorded.extend_from)}` : '';
    add('source-video', `Source video${from}`, asset.source_video, { icon: 'film' });
    for (const key of ['source_video', 'extend_from']) shown.add(key);
  }
  const source = asset.details?.source;
  if (source) {
    add('source', 'Source file', source.path, { icon: isVideo ? 'film' : 'image', size: source.width && source.height ? `${source.width}×${source.height}` : null, assetId: source.id });
    // A copy names its original in `copied_from`; every other source is the `source` block.
    if (recorded.copied_from) shown.add('copied_from');
    else for (const key of ['source.path', 'source.width', 'source.height']) shown.add(key);
  }
  return rows;
}

/** The range of a track a clip followed: `1:30–1:34.2`, or `from 1:30` when the end was not recorded. */
function trackRange(asset: GalleryAsset): string {
  const start = asset.audio_track_start ?? 0;
  const end = asset.audio_track_end;
  return end != null && end > start ? `${formatTimestamp(start)}–${formatTimestamp(end)}` : `from ${formatTimestamp(start)}`;
}

// --- More settings ---

/** One setting the app knows: its label, the recorded paths it shows, and its wording; null when the value does not fit, so the generic rule lists it. */
interface KnownSetting {
  label: string;
  paths: readonly string[];
  value: (recorded: Recorded, asset: GalleryAsset, context: DetailContext) => string | null;
}

const UPSCALE_METHOD_LABELS: Record<UpscaleMethod, string> = { seedvr2: 'SeedVR2', creative: 'creative', ltx: 'LTX' };

/** The settings that come first, in this order. */
const LEADING_SETTINGS: readonly KnownSetting[] = [
  { label: 'Steps', paths: ['steps'], value: (recorded) => numberText(recorded.steps) },
  { label: 'Guidance', paths: ['guidance'], value: (recorded) => numberText(recorded.guidance) },
  { label: 'Scheduler', paths: ['scheduler'], value: (recorded) => recordedText(recorded.scheduler) },
  { label: 'Quantize', paths: ['generation.quantize'], value: (recorded) => { const level = numberText(generationOf(recorded).quantize); return level === null ? null : `${level}-bit`; } },
];

/** The other settings the app knows, then the keys it does not. */
const KNOWN_SETTINGS: readonly KnownSetting[] = [
  { label: 'Frames added', paths: ['extend_frames'], value: (recorded) => numberText(recorded.extend_frames) },
  { label: 'Upscale', paths: ['generation.upscale'], value: (recorded) => upscaleText(generationOf(recorded).upscale) },
  { label: 'HDR look', paths: ['generation.hdr'], value: (recorded) => { const hdr = generationOf(recorded).hdr; return hdr && typeof hdr === 'object' ? hdrLookLabel((hdr as Recorded).look as string) : null; } },
  { label: 'Sharpen', paths: ['generation.sharpen'], value: (recorded) => numberText(generationOf(recorded).sharpen) },
  { label: 'Contrast', paths: ['generation.contrast'], value: (recorded) => numberText(generationOf(recorded).contrast) },
  { label: 'Saturation', paths: ['generation.saturation'], value: (recorded) => numberText(generationOf(recorded).saturation) },
  { label: 'Transparent background', paths: ['generation.transparent'], value: (recorded) => switchText(generationOf(recorded).transparent) },
  { label: 'Audio', paths: ['generation.audio'], value: (recorded) => switchText(generationOf(recorded).audio) },
  { label: 'Format', paths: ['generation.output_format'], value: (recorded) => { const format = recordedText(generationOf(recorded).output_format); return format === null ? null : format.toUpperCase(); } },
  { label: 'Sound type', paths: ['sound_type'], value: (_recorded, asset, context) => soundTypeText(asset, context.vocabulary) },
  { label: 'Delivery', paths: DELIVERY_FIELDS, value: (_recorded, asset, context) => deliveryText(asset, context.vocabulary) },
];

/** Every other recorded value as label and value: the known settings first, then the rest in recorded order with a label made from the key. */
function moreSettingRows(asset: GalleryAsset, recorded: Recorded, context: DetailContext, shown: Shown): DetailRow[] {
  const rows: DetailRow[] = [];
  for (const setting of [...LEADING_SETTINGS, ...KNOWN_SETTINGS]) {
    const value = setting.value(recorded, asset, context);
    if (value === null) continue;
    rows.push({ label: setting.label, value });
    for (const path of setting.paths) shown.add(path);
  }
  walkBlock(recorded, [], [], shown, rows);
  return rows;
}

/** List the keys of a block that nothing above showed; a nested block reads `Block · Key`. */
function walkBlock(block: Recorded, path: string[], labels: string[], shown: Shown, rows: DetailRow[]): void {
  for (const [key, value] of Object.entries(block)) {
    const keyPath = [...path, key];
    if (shown.has(keyPath.join('.'))) continue;
    walkValue(value, keyPath, [...labels, keyLabel(key)], shown, rows);
  }
}

/** List one recorded value: a plain value is one row, a list of plain values one joined row, a list of blocks numbered rows. */
function walkValue(value: unknown, path: string[], labels: string[], shown: Shown, rows: DetailRow[]): void {
  if (isEmptyValue(value)) return;
  if (Array.isArray(value)) {
    if (value.every(isPlain)) {
      const joined = value.filter((item) => !isEmptyValue(item)).map(plainText).join(', ');
      if (joined !== '') rows.push({ label: labels.join(' · '), value: joined });
      return;
    }
    const base = labels.slice(0, -1);
    const noun = singular(labels[labels.length - 1]);
    value.forEach((item, index) => walkValue(item, path, [...base, `${noun} ${index + 1}`], shown, rows));
    return;
  }
  if (isPlain(value)) {
    rows.push({ label: labels.join(' · '), value: plainText(value) });
    return;
  }
  walkBlock(value as Recorded, path, labels, shown, rows);
}

type Plain = string | number | boolean;

function isPlain(value: unknown): value is Plain {
  return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean';
}

/** Whether a recorded value says nothing: null, blank text, an empty list or block. */
function isEmptyValue(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'string') return value.trim() === '';
  if (Array.isArray(value)) return value.every(isEmptyValue);
  if (typeof value === 'object') return Object.values(value as Recorded).every(isEmptyValue);
  return false;
}

/** A plain value as shown: a number as recorded, `true` and `false` as On and Off. */
function plainText(value: Plain): string {
  return typeof value === 'boolean' ? (value ? 'On' : 'Off') : String(value);
}

/** The label of a recorded key: snake, kebab or camel case turned into sentence case (`first_sigma` is `First sigma`). */
export function keyLabel(key: string): string {
  const words = key.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_\-\s]+/g, ' ').trim().toLowerCase();
  return words === '' ? key : words.charAt(0).toUpperCase() + words.slice(1);
}

/** The singular of the last word of a list's label, to number its items (`Parts` is `Part`). */
function singular(label: string): string {
  return label.length > 3 && label.endsWith('s') && !label.endsWith('ss') ? label.slice(0, -1) : label;
}

function numberText(value: unknown): string | null {
  return typeof value === 'number' && Number.isFinite(value) ? String(value) : null;
}

function switchText(value: unknown): string | null {
  return typeof value === 'boolean' ? plainText(value) : null;
}

function generationOf(recorded: Recorded): Recorded {
  const generation = recorded.generation;
  return isRecordedBlock(generation) ? (generation as Recorded) : {};
}

/** Whether a recorded value is a block (an object, not a list). */
function isRecordedBlock(value: unknown): boolean {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function upscaleText(value: unknown): string | null {
  if (!value || typeof value !== 'object') return null;
  return describeUpscale(value as AssetGeneration['upscale']) || null;
}

/** The Delivery of a speech take read in a built-in voice: the Vibe it matches, else Custom; null when it recorded none of the five values or the vocabulary is not at hand. */
function deliveryText(asset: GalleryAsset, vocabulary: AudioSettingsVocabulary | undefined): string | null {
  if (asset.kind !== 'speech' || vocabulary === undefined || DELIVERY_FIELDS.every((field) => !asset[field])) return null;
  const values: SpeechDeliveryValues = { ...vocabulary.delivery_defaults };
  for (const field of DELIVERY_FIELDS) values[field] = asset[field] || values[field];
  return deliverySummary(values, vocabulary);
}

/** The Sound type of a sound: its label in the vocabulary, else its id; null when the take recorded none. */
function soundTypeText(asset: GalleryAsset, vocabulary: AudioSettingsVocabulary | undefined): string | null {
  if (!asset.sound_type) return null;
  return vocabulary?.sound_types.find((type) => type.id === asset.sound_type)?.label ?? asset.sound_type;
}

/** Describe a recorded upscale, e.g. `2× · SeedVR2 · denoise 0.4 · 3 steps`. */
export function describeUpscale(upscale: AssetGeneration['upscale']): string {
  if (!upscale?.factor) return '';
  const parts = [`${upscale.factor}×`];
  if (upscale.method) parts.push(UPSCALE_METHOD_LABELS[upscale.method]);
  if (upscale.model) parts.push(upscale.quantize ? `${upscale.model} q${upscale.quantize}` : upscale.model);
  if (upscale.softness != null) parts.push(`softness ${upscale.softness}`);
  if (upscale.denoise != null) parts.push(`denoise ${upscale.denoise}`);
  if (upscale.steps != null) parts.push(`${upscale.steps} steps`);
  if (upscale.guidance != null) parts.push(`guidance ${upscale.guidance}`);
  if (upscale.pre_sharpen != null) parts.push(`pre-sharpen ${upscale.pre_sharpen}`);
  return parts.join(' · ');
}

// --- File ---

/** The facts of the file itself: project, name, folder, format (audio), size, creation time and how long it took. */
function fileRows(asset: GalleryAsset, recorded: Recorded, shown: Shown): DetailRow[] {
  const time = generationOf(recorded).time;
  if (typeof time === 'number') shown.add('generation.time');
  const folder = asset.file_path ? asset.file_path.replace(/[\\/][^\\/]*$/, '') : '';
  return compact([
    { label: 'Project', value: asset.project ?? 'No project' },
    { label: 'File name', value: asset.filename, mono: true },
    folder !== '' && folder !== asset.file_path ? { label: 'Folder', value: folder, mono: true } : null,
    asset.media_type === 'audio' ? { label: 'Format', value: formatFact(asset) } : null,
    asset.file_bytes != null ? { label: 'File size', value: sizeLabel(asset.file_bytes) } : null,
    { label: 'Created', value: new Date(asset.created_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' }) },
    typeof time === 'number' ? { label: 'Generation time', value: formatSeconds(time) } : null,
  ]);
}

function createdDate(asset: GalleryAsset): string {
  return new Date(asset.created_at).toLocaleDateString(undefined, { dateStyle: 'medium' });
}

/** Format seconds as `12.3 s` or `2m 05s`. */
export function formatSeconds(seconds: number): string {
  if (seconds < 59.95) return `${seconds.toFixed(1)} s`;
  const total = Math.round(seconds);
  return `${Math.floor(total / 60)}m ${String(total % 60).padStart(2, '0')}s`;
}

/** Return the last path segment of a POSIX or Windows path. */
export function fileName(path: string): string {
  // A folder path may end in a separator; its name is the last non-empty part.
  return path.split(/[\\/]/).filter(Boolean).pop() || path;
}

function compact<T>(items: (T | null)[]): T[] {
  return items.filter((item): item is T => item !== null);
}
