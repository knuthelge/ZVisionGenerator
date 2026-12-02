import type { GalleryAsset } from '$lib/types';

/** Whether an asset can have its background removed: an image that is not a cut-out already, whose file the server can find. */
export function canCutOut(asset: Pick<GalleryAsset, 'media_type' | 'file_path' | 'transparent'>): boolean {
  return asset.media_type === 'image' && asset.transparent !== true && !!asset.file_path;
}
