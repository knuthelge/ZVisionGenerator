import type { GalleryAsset } from '$lib/types';

/**
 * The Gallery's media filter: all files, one kind of media, or (in All files only) the files that sit in no project. The
 * last one is a filter value, not a project name, because a project folder can be named anything.
 */
export type MediaFilter = 'all' | 'image' | 'video' | 'audio' | 'no_project';

/** Whether a view with this filter shows the asset. */
export function filterAdmits(filter: MediaFilter, asset: Pick<GalleryAsset, 'media_type' | 'project'>): boolean {
  if (filter === 'all') return true;
  if (filter === 'no_project') return asset.project === null;
  return asset.media_type === filter;
}

/**
 * What the search reads of an asset: the recorded prompt and scene, the prompt and scene the user wrote for an enhanced file,
 * a song's lyrics and the file name. The server reads the same fields. The listing's `prompt` is the scene when no prompt was
 * recorded, which the scene covers anyway.
 */
type Searchable = Partial<Pick<GalleryAsset, 'prompt' | 'scene' | 'lyrics' | 'filename' | 'enhance'>>;

/** Fold the case of *text* the way the server does (Python's `casefold`): through upper case, so `ß` and a final sigma fold alike. */
function fold(text: string): string {
  return text.toUpperCase().toLowerCase();
}

/** Whether what the search reads of the asset contains the query, ignoring case; a blank query matches everything. */
export function matchesQuery(asset: Searchable, query: string): boolean {
  const needle = fold(query.trim());
  if (needle === '') return true;
  const texts = [asset.prompt, asset.scene, asset.enhance?.prompt_input, asset.enhance?.scene_input, asset.lyrics, asset.filename];
  return texts.some((text) => text && fold(text).includes(needle));
}

/**
 * Whether a view shows the asset: its media filter admits it, in a starred view it is starred, and with a search it
 * matches the query. An asset with no `starred` reads as unstarred.
 */
export function viewAdmits(
  filter: MediaFilter,
  starred: boolean,
  asset: Pick<GalleryAsset, 'media_type' | 'project' | 'starred'> & Searchable,
  query: string = ''
): boolean {
  return filterAdmits(filter, asset) && (!starred || asset.starred === true) && matchesQuery(asset, query);
}
