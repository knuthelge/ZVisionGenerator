import type { SentImages } from '$lib/types';

/**
 * Add a job's images to *formData* as Generate takes them: the start image and the last frame as an upload or a path, and the
 * references as one repeated `reference` field, a file or a path per row in prompt order, so the rows keep their numbers.
 */
export function appendImageFields(formData: FormData, images: SentImages): void {
  if (typeof images.image === 'string') formData.set('image_path', images.image);
  else if (images.image !== null) formData.set('image_file', images.image);
  if (typeof images.end === 'string') formData.set('end_image_path', images.end);
  else if (images.end !== null) formData.set('end_image_file', images.end);
  for (const row of images.references) {
    if (row.file) formData.append('reference', row.file);
    else if (row.path) formData.append('reference', row.path);
  }
}

/** Whether *images* holds an image to send. */
export function hasImages(images: SentImages): boolean {
  return images.image !== null || images.end !== null || images.references.some((row) => Boolean(row.file) || Boolean(row.path));
}
