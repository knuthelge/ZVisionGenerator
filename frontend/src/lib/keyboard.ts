import type { PageId } from '$lib/types';

type KeyInput = Pick<KeyboardEvent, 'key' | 'metaKey' | 'ctrlKey' | 'altKey'>;

// Inputs that take no typed text, so page shortcuts still apply while they have focus.
const NON_TEXT_INPUTS = new Set(['checkbox', 'radio', 'button', 'submit', 'reset']);

/** Return whether a key event comes from a field the user is typing in. */
export function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target instanceof HTMLInputElement) return !NON_TEXT_INPUTS.has(target.type);
  // A dropdown (lib Select) is a button with role combobox; keys there belong to it, as they did to a native select.
  return target.isContentEditable || ['TEXTAREA', 'SELECT'].includes(target.tagName) || target.getAttribute('role') === 'combobox';
}

/** Return whether a key press comes from nowhere that takes the keyboard: the page's body (a tap on an iPad leaves the focus there), or an element a user cannot Tab to (`tabIndex` below 0). A button, link, switch, checkbox, radio, slider or field is a tab stop and keeps its own Space; an editable element is never nowhere. */
export function isUnfocusedTarget(target: EventTarget | null): boolean {
  if (target === document.body || target === document.documentElement) return true;
  if (!(target instanceof HTMLElement)) return false;
  return target.tabIndex < 0 && !target.isContentEditable;
}

/** Return whether a key press carries no ⌘, Ctrl or Alt modifier; Shift is allowed (it makes `?`). */
export function isPlainKey(event: KeyInput): boolean {
  return !event.metaKey && !event.ctrlKey && !event.altKey;
}

/** Return whether the platform's command modifier (⌘ on macOS, Ctrl elsewhere) is held. */
export function isCommandKey(event: KeyInput): boolean {
  return event.metaKey || event.ctrlKey;
}

/** Return whether a key press comes from inside an open menu, whose keys belong to it: a menu opened from a player sits in `<body>`, outside the player, so the page's shortcuts would otherwise hear them. */
export function inMenu(target: EventTarget | null): boolean {
  return target instanceof Element && target.closest('[role="menu"]') !== null;
}

/** Return whether a modal dialog (asset viewer, Modal) currently owns the keyboard. */
export function hasOpenModal(root: ParentNode = document): boolean {
  return root.querySelector('[aria-modal="true"]') !== null;
}

/** Return whether a page-level single-key shortcut may run for this event: not from a text field or a menu, and not behind a modal. */
export function acceptsPageShortcut(event: KeyboardEvent): boolean {
  return !event.defaultPrevented && isPlainKey(event) && !isTyping(event.target) && !inMenu(event.target) && !hasOpenModal();
}

/** Where `G` then a key goes: a page, or the job log drawer. */
export type GoTarget = PageId | 'job-log';

/** Destinations reached by pressing `G` then the destination's key. */
export const GO_TO_KEYS: Readonly<Record<string, GoTarget>> = {
  w: 'workspace',
  p: 'prompts',
  g: 'gallery',
  m: 'models',
  c: 'config',
  j: 'job-log',
};

/** How long `G` waits for the second key, in milliseconds. */
export const CHORD_TIMEOUT_MS = 1500;

export interface GoChordStep {
  /** When `G` started waiting for its second key, or null when nothing is pending. */
  waitingSince: number | null;
  /** The destination the completed chord opens. */
  target: GoTarget | null;
}

export interface ChordStep<T> {
  /** When the start key began waiting for the second key, or null when nothing is pending. */
  waitingSince: number | null;
  /** The value the completed chord selects. */
  value: T | null;
  /** Whether this key press belongs to the chord (started or completed it), so it must not run another action. */
  consumed: boolean;
}

/** Advance a two-key chord (`startKey` then one of `values`' keys, within CHORD_TIMEOUT_MS) by one key press at `now`. */
export function stepChord<T>(startKey: string, values: Readonly<Record<string, T>>, waitingSince: number | null, key: string, now: number): ChordStep<T> {
  const lower = key.toLowerCase();
  if (waitingSince !== null && now - waitingSince <= CHORD_TIMEOUT_MS) {
    const value = values[lower] ?? null;
    return { waitingSince: null, value, consumed: value !== null };
  }
  const starts = lower === startKey;
  return { waitingSince: starts ? now : null, value: null, consumed: starts };
}

/** Advance the `G` → destination chord by one key press made at `now`. */
export function stepGoChord(waitingSince: number | null, key: string, now: number): GoChordStep {
  const step = stepChord('g', GO_TO_KEYS, waitingSince, key, now);
  return { waitingSince: step.waitingSince, target: step.value };
}

export interface ShortcutEntry {
  /** Alternatives; each is one key or combination, e.g. `['Del', '⌫']` or `['⌘/Ctrl+E']`. */
  keys: readonly string[];
  label: string;
}

export interface ShortcutGroup {
  title: string;
  entries: readonly ShortcutEntry[];
}

/** Every shortcut outside the asset viewer, grouped for the `?` list. */
export const APP_SHORTCUTS: readonly ShortcutGroup[] = [
  {
    title: 'Anywhere',
    entries: [
      { keys: ['?'], label: 'Show keyboard shortcuts' },
      { keys: ['G → W'], label: 'Go to Workspace' },
      { keys: ['G → P'], label: 'Go to Prompts' },
      { keys: ['G → G'], label: 'Go to Gallery' },
      { keys: ['G → M'], label: 'Go to Models' },
      { keys: ['G → C'], label: 'Go to Config' },
      { keys: ['G → J'], label: 'Open the job log' },
    ],
  },
  {
    title: 'Workspace',
    entries: [
      { keys: ['⌘/Ctrl+↵'], label: 'Generate' },
      { keys: ['⌘/Ctrl+⇧+↵'], label: 'Generate with a new seed' },
      { keys: ['⌘/Ctrl+E'], label: 'Enhance the prompt' },
      { keys: ['Alt+1'], label: 'Focus the prompt' },
      { keys: ['Alt+↑'], label: 'Recent prompts (in an empty prompt)' },
      { keys: ['⌘/Ctrl+Z'], label: 'Undo the last section change (in the Lyrics)' },
      { keys: ['⌥/Alt+↵'], label: 'Open the Insert menu at the caret (in the Speech text)' },
      { keys: ['Alt+2'], label: 'Focus the settings' },
      { keys: ['Alt+3'], label: 'Focus the gallery strip' },
      { keys: ['Alt+⇧+1', 'Alt+⇧+2'], label: 'Show or hide the sidebar' },
      { keys: ['Alt+⇧+3'], label: 'Show or hide the gallery strip' },
      { keys: ['Esc'], label: 'Stop the running job (press twice)' },
      { keys: ['P'], label: 'Pause or resume the running job' },
      { keys: ['N'], label: 'Skip to the next image or video' },
      { keys: ['R'], label: 'Repeat the current image or video' },
      { keys: ['Y'], label: 'Approve (during a review)' },
      { keys: ['R'], label: 'Retake (during a review)' },
      { keys: ['N'], label: 'Discard (during a review)' },
      { keys: ['E'], label: 'Approve and edit the next part (during a video review)' },
    ],
  },
  {
    title: 'Prompts',
    entries: [
      { keys: ['⌘/Ctrl+S'], label: 'Save the prompt file' },
      { keys: ['⌘/Ctrl+Z'], label: 'Undo (outside text fields)' },
      { keys: ['↵'], label: 'Edit the focused prompt text or choice' },
      { keys: ['$'], label: 'Insert a snippet (while editing)' },
      { keys: ['⌥/Alt+↵'], label: 'Edit or start a random choice at the caret (while editing)' },
      { keys: ['Esc', '⌘/Ctrl+↵'], label: 'Finish editing' },
    ],
  },
  {
    title: 'Gallery',
    entries: [
      { keys: ['/'], label: 'Search the Gallery (Esc clears it)' },
      { keys: ['←', '↑', '↓', '→'], label: 'Move between files' },
      { keys: ['Alt+3'], label: 'Focus the first file' },
      { keys: ['↵'], label: 'Open the viewer (also in Select mode)' },
      { keys: ['Space', 'X'], label: 'Select or deselect the focused file (starts Select mode)' },
      { keys: ['S'], label: 'Star or unstar the focused file' },
      { keys: ['⇧+Click'], label: 'In Select mode: add every file from the last one clicked' },
      { keys: ['⌘/Ctrl+A'], label: 'Select every file matching the view (starts Select mode)' },
      { keys: ['Del', '⌫'], label: 'Delete the selection or focused file' },
      { keys: ['Esc'], label: 'Leave Select mode and clear the selection' },
    ],
  },
];
