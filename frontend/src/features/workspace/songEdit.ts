/**
 * The record of the last structural edit to the lyrics (a move, an added, copied or removed section, a section named or renamed), which
 * the Lyrics head's Undo button takes back. It holds the whole text from before the edit and the text the edit wrote, so Undo needs nothing else.
 */

export type SongEditKind = 'move' | 'add' | 'duplicate' | 'remove' | 'name' | 'rename';

export interface SongEdit {
  /** What happened; the Undo button words it. */
  kind: SongEditKind;
  /** The section it happened to. */
  name: string;
  /** The lyrics before the edit. */
  before: string;
  /** The lyrics the edit wrote: Undo is offered only while the lyrics are this text. */
  after: string;
  /** The keys of the sections before the edit, which Undo puts back with the text so every section keeps its own fields. */
  keysBefore: string[];
  /** The id of the control the edit was started from, which Undo gives the focus back to. */
  returnTo: string;
}

/** What each kind of edit is called when it is taken back ("Undo moving Chorus"). */
const GERUND: Record<SongEditKind, string> = {
  move: 'moving',
  add: 'adding',
  duplicate: 'duplicating',
  remove: 'removing',
  name: 'naming',
  rename: 'renaming',
};

/** The words for taking *edit* back, after "Undo": "moving Chorus". */
export function undoWhat(edit: Pick<SongEdit, 'kind' | 'name'>): string {
  return `${GERUND[edit.kind]} ${edit.name}`;
}

/** The Undo button's name: what it would take back, or plain "Undo" with nothing pending. */
export const undoLabel = (edit: Pick<SongEdit, 'kind' | 'name'> | null): string => (edit === null ? 'Undo' : `Undo ${undoWhat(edit)}`);

/** What a screen reader hears when *edit* has been taken back. */
export const undidMessage = (edit: Pick<SongEdit, 'kind' | 'name'>): string => `Undid ${undoWhat(edit)}`;

/** What a screen reader hears when section *name* ends up at place *at* (0-based) of *count*: "Chorus moved, 2 of 6". */
export const placedMessage = (name: string, did: 'moved' | 'added' | 'duplicated', at: number, count: number): string => `${name} ${did}, ${at + 1} of ${count}`;

/** What a screen reader hears when a drag ends with section *name* where it was. */
export const notMovedMessage = (name: string): string => `${name} not moved`;

/** What a screen reader hears when section *was* has been named *name*. */
export const renamedMessage = (was: string, name: string): string => `${was} renamed to ${name}`;

/** What a screen reader hears when section *name* has been removed. */
export const removedMessage = (name: string): string => `${name} removed`;

/** What a screen reader hears when the untitled words have become the section *name*. */
export const namedWordsMessage = (name: string): string => `Words named ${name}`;
