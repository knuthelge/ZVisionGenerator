import { errorText } from '$lib/api/client';
import { submitHdr } from '$lib/api/gallery';
import { jobStore } from '$lib/state/job.svelte';
import { addToast } from '$lib/state/toasts.svelte';
import type { GalleryAsset, HdrLook, JobContext } from '$lib/types';

/** The two looks of an HDR copy, in menu order, with the one-line hint each choice shows under its name. */
export const HDR_LOOKS: ReadonlyArray<{ value: HdrLook; label: string; hint: string }> = [
  { value: 'natural', label: 'Natural', hint: 'Brighter, same colours' },
  { value: 'vivid', label: 'Vivid', hint: 'Brighter, richer colours' },
];

/** The one line the viewer shows on an HDR copy while the screen can't show HDR. */
export const HDR_SCREEN_NOTE = 'This screen can’t show HDR. View it on an HDR screen.';

/** The name of a look (`Natural`, `Vivid`), or null for a value that is none. */
export function hdrLookLabel(look: string | null | undefined): string | null {
  return HDR_LOOKS.find((entry) => entry.value === look)?.label ?? null;
}

/** Whether a file is an HDR copy: the server records the look it was made with. */
export function isHdrCopy(asset: GalleryAsset): boolean {
  return !!asset.details?.generation?.hdr;
}

/** The files an HDR copy is being made of: a second pick of one waits for the first request to be answered. */
const busy = new Set<string>();

/**
 * Submit an HDR copy of *asset* with *look*: it starts at once or joins the queue behind the running job. Reports the
 * outcome in a toast; resolves to the job, or null when the server refused it or the file is already being submitted.
 */
export async function startHdr(asset: GalleryAsset, look: HdrLook): Promise<JobContext | null> {
  if (busy.has(asset.id)) return null;
  busy.add(asset.id);
  let job: JobContext;
  try {
    job = await submitHdr(asset.id, look);
  } catch (error) {
    addToast(`HDR copy failed: ${errorText(error, 'Please try again.')}`, 'error');
    return null;
  } finally {
    busy.delete(asset.id);
  }
  jobStore.jobSubmitted(job);
  if (job.queue_position) addToast(`HDR copy of ${asset.filename} added to the queue as #${job.queue_position}.`, 'info');
  else addToast(`Making an HDR copy of ${asset.filename} (${hdrLookLabel(look)})`, 'success');
  return job;
}
