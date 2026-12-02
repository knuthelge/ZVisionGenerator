import { errorText } from '$lib/api/client';
import { planCutout, submitCutout } from '$lib/api/gallery';
import { confirmDownloads } from '$lib/state/confirmDownloads';
import { jobStore } from '$lib/state/job.svelte';
import { addToast } from '$lib/state/toasts.svelte';
import type { GalleryAsset, JobContext } from '$lib/types';

/** The files whose background is being removed: asking about downloads and submitting hold the file, so a second pick of it waits for the first. */
const busy = new Set<string>();

/**
 * Submit a background removal of *asset*: it asks first when the job downloads the matte models, then starts at once or joins
 * the queue behind the running job. Reports the outcome in a toast; resolves to the job, or null when the server refused it,
 * the user declined the download, or the file is already being cut out.
 */
export async function startCutout(asset: GalleryAsset): Promise<JobContext | null> {
  if (busy.has(asset.id)) return null;
  busy.add(asset.id);
  let job: JobContext;
  try {
    if (!(await confirmDownloads(await planCutout(asset.id)))) return null;
    job = await submitCutout(asset.id);
  } catch (error) {
    addToast(`Remove background failed: ${errorText(error, 'Please try again.')}`, 'error');
    return null;
  } finally {
    busy.delete(asset.id);
  }
  jobStore.jobSubmitted(job);
  if (job.queue_position) addToast(`Background removal of ${asset.filename} added to the queue as #${job.queue_position}.`, 'info');
  else addToast(`Removing the background of ${asset.filename}`, 'success');
  return job;
}
