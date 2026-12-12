import { api } from './client';
import { parseQuery } from '$lib/prefillParams';
import type { WorkspaceContext, JobContext, JobControlAction, JobDownloadPlan, JobList, JobSnapshot, GalleryPage, PrefillParams } from '$lib/types';

export function getWorkspaceContext(params?: Record<string, string>): Promise<WorkspaceContext> {
  const query = params ? '?' + new URLSearchParams(params).toString() : '';
  return api.get<WorkspaceContext>(`/api/workspace${query}`);
}

export function getWorkspaceCoreContext(): Promise<WorkspaceContext> {
  return getWorkspaceContext({ include_history: 'false' });
}

export function submitGenerate(formData: FormData): Promise<JobContext> {
  return api.post<JobContext>('/api/generate', formData);
}

/**
 * The generate form as the download plan reads it: every field as it is, and each uploaded file as an empty part that keeps
 * its field and file name. The plan depends on the model and the fields, never on what a file holds, so a start image or a
 * recording goes up once, with the submit.
 */
export function planForm(formData: FormData): FormData {
  const plan = new FormData();
  for (const [key, value] of formData.entries()) {
    if (typeof value === 'string' || value.name === '') plan.append(key, value);
    else plan.append(key, new File([], value.name, { type: value.type }));
  }
  return plan;
}

/** What `submitGenerate` of the same form would download: the missing models, their sizes and the free space. The files are not sent (see `planForm`). */
export function planGenerate(formData: FormData): Promise<JobDownloadPlan> {
  return api.post<JobDownloadPlan>('/api/generate/plan', planForm(formData));
}

export function getJobSnapshot(jobId: string): Promise<JobSnapshot> {
  return api.get<JobSnapshot>(`/jobs/${jobId}`);
}

/** URL of a job's latest live preview; the version busts the browser cache when a new preview lands. */
export function jobPreviewUrl(jobId: string, version: number): string {
  return `/jobs/${jobId}/preview?v=${version}`;
}

/** URL of the newest finished part of a video made in parts; the version busts the browser cache when a newer part lands. */
export function jobPartUrl(jobId: string, version: number): string {
  return `/jobs/${jobId}/part?v=${version}`;
}

/** URL of the small render of a video that waits for review; the review version, which the server raises on each pause, makes each review load fresh. */
export function jobReviewUrl(jobId: string, version: number): string {
  return `/jobs/${jobId}/review?v=${version}`;
}

export function cancelJob(jobId: string): Promise<void> {
  return api.post(`/api/jobs/${jobId}/cancel`);
}

/** Send the running job a control: `POST /jobs/{id}/controls/{action}`, with a JSON body when there is one (a retake's or approval's edited text and scene). */
export function sendJobControl(jobId: string, action: JobControlAction, body?: Record<string, unknown>): Promise<unknown> {
  return api.post(`/jobs/${encodeURIComponent(jobId)}/controls/${action}`, body);
}

export function listJobs(): Promise<JobList> {
  return api.get<JobList>('/api/jobs');
}

/** Remove every queued job; the active job keeps running. */
export function clearQueue(): Promise<{ cancelled: string[] }> {
  return api.delete<{ cancelled: string[] }>('/api/jobs/queue');
}

export function parseUrlPrefill(): PrefillParams {
  // The hash is the one form the app emits (#/workspace?...), and the one the Workspace clears after applying it.
  return parseQuery(window.location.hash.replace(/^#\/[^?]*\??/, ''));
}

/** Remember that the first-run dialog was skipped, so the Workspace stops offering it. */
export function skipFirstRun(): Promise<{ skipped: boolean }> {
  return api.post<{ skipped: boolean }>('/api/first-run/skip');
}

/** Ask which of the host-local reference paths are no longer files; the answer lists those paths. */
export async function checkReferencePaths(paths: string[]): Promise<string[]> {
  const { missing } = await api.post<{ missing: string[] }>('/api/references/check', { paths });
  return missing;
}
