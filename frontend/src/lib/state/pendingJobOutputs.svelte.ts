// Reactive, so a Workspace that is already mounted notices a request made after it loaded.
let pending = $state<{ ids: string[]; startId: string } | null>(null);

/** Ask the Workspace to open its viewer on a finished job's files, at one of them, once it has loaded. */
export function requestJobOutputs(ids: string[], startId: string): void {
  pending = { ids, startId };
}

/** Whether a request is waiting; reading it inside an effect re-runs the effect when one arrives. */
export function hasPendingJobOutputs(): boolean {
  return pending !== null;
}

/** Take the pending request, if any; it is handed out once. */
export function takeJobOutputs(): { ids: string[]; startId: string } | null {
  const request = pending;
  pending = null;
  return request;
}
