import { isPlainKey, stepChord, type ChordStep, type ShortcutEntry } from '$lib/keyboard';
import type { UpscaleFactor } from '$lib/types';

export type ViewerAction =
  | 'close' | 'prev' | 'next' | 'first' | 'last' | 'details' | 'reuse' | 'reference' | 'edit' | 'adjust' | 'cutout' | 'vectorise'
  | 'download' | 'star' | 'copy' | 'delete' | 'delete-now' | 'help' | 'fullscreen';

type KeyInput = Pick<KeyboardEvent, 'key' | 'shiftKey' | 'metaKey' | 'ctrlKey' | 'altKey'>;

/** The keys a video's player takes once it has been clicked; only a video steps by frames. */
const FRAME_STEP_SHORTCUT: ShortcutEntry = { keys: ['←', '→'], label: 'After a click on a video: step a frame (⇧ for 5), Home / End to the clip\'s start / end, 0 to 9 to jump to that tenth of it' };

/** Adjust opens for an image only. */
const ADJUST_SHORTCUT: ShortcutEntry = { keys: ['A'], label: 'Adjust' };

/** Cut out is for an image only. */
const CUTOUT_SHORTCUT: ShortcutEntry = { keys: ['B'], label: 'Cut out (remove the background)' };

/** Vectorise is for an image only. */
const VECTORISE_SHORTCUT: ShortcutEntry = { keys: ['V'], label: 'Vectorise (make an SVG)' };

/** Shortcuts shown in the viewer's help panel, in display order. */
export const VIEWER_SHORTCUTS: readonly ShortcutEntry[] = [
  { keys: ['←', '→'], label: 'Previous / next file' },
  { keys: ['Home', 'End'], label: 'First / last file' },
  FRAME_STEP_SHORTCUT,
  { keys: ['R'], label: 'Reuse settings' },
  { keys: ['E'], label: 'Use as (image), extend (video), audio track (audio)' },
  { keys: ['M'], label: 'Edit image' },
  ADJUST_SHORTCUT,
  CUTOUT_SHORTCUT,
  VECTORISE_SHORTCUT,
  { keys: ['X → 2'], label: 'Upscale 2×' },
  { keys: ['X → 4'], label: 'Upscale 4×' },
  { keys: ['D'], label: 'Download' },
  { keys: ['S'], label: 'Star or unstar' },
  { keys: ['C'], label: 'Copy the prompt' },
  { keys: ['Del', '⌫'], label: 'Delete' },
  { keys: ['⇧+Del'], label: 'Delete without asking' },
  { keys: ['I'], label: 'Toggle details' },
  { keys: ['F'], label: 'Full screen' },
  { keys: ['?'], label: 'Show shortcuts' },
  { keys: ['Esc'], label: 'Leave full screen, then close' },
];

/** The shortcuts the viewer lists for an asset: a take cannot be upscaled, edited or adjusted, so it has no X chord, M or A, a video has no A, B or V, and only a video steps by frames. */
export function viewerShortcutsFor(media: 'image' | 'video' | 'audio'): readonly ShortcutEntry[] {
  return VIEWER_SHORTCUTS.filter((entry) => {
    if (entry === FRAME_STEP_SHORTCUT) return media === 'video';
    if (entry === ADJUST_SHORTCUT || entry === CUTOUT_SHORTCUT || entry === VECTORISE_SHORTCUT) return media === 'image';
    return media !== 'audio' || (!entry.keys[0].startsWith('X') && entry.keys[0] !== 'M');
  });
}

const KEY_ACTIONS: Record<string, ViewerAction> = {
  Escape: 'close',
  ArrowLeft: 'prev',
  ArrowRight: 'next',
  Home: 'first',
  End: 'last',
  i: 'details',
  f: 'fullscreen',
  r: 'reuse',
  e: 'reference',
  m: 'edit',
  a: 'adjust',
  b: 'cutout',
  v: 'vectorise',
  d: 'download',
  s: 'star',
  c: 'copy',
  // Mac keyboards send Backspace from the key labelled "delete".
  Delete: 'delete',
  Backspace: 'delete',
  '?': 'help',
};

const UPSCALE_KEYS: Readonly<Record<string, UpscaleFactor>> = { '2': 2, '4': 4 };

/** Map a key press to a viewer action, or null when the viewer should ignore it. */
export function viewerActionFor(event: KeyInput): ViewerAction | null {
  if (!isPlainKey(event)) return null;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  const action = KEY_ACTIONS[key] ?? null;
  return action === 'delete' && event.shiftKey ? 'delete-now' : action;
}

/** Advance the `X` → `2`/`4` upscale chord by one key press made at `now`; Shift+X and modified keys never start it. */
export function stepUpscaleChord(waitingSince: number | null, event: KeyInput, now: number): ChordStep<UpscaleFactor> {
  if (!isPlainKey(event) || (waitingSince === null && event.shiftKey)) return { waitingSince: null, value: null, consumed: false };
  return stepChord('x', UPSCALE_KEYS, waitingSince, event.key, now);
}
