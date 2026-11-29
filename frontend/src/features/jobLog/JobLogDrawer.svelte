<script lang="ts">
  import { untrack } from 'svelte';
  import { Button, Spinner } from '$lib/components/atoms';
  import Alert from '$lib/components/molecules/Alert.svelte';
  import EmptyState from '$lib/components/molecules/EmptyState.svelte';
  import Modal from '$lib/components/molecules/Modal.svelte';
  import Segmented from '$lib/components/molecules/Segmented.svelte';
  import { requestConfirm } from '$lib/components/molecules/confirm.svelte';
  import { ApiError, errorText, isRetryable } from '$lib/api/client';
  import { clearJobLog, deleteJobLogEntry, getJobLog } from '$lib/api/jobLog';
  import { addToast } from '$lib/state/toasts.svelte';
  import type { JobLogEntry, JobLogFile, JobLogFilter } from '$lib/types';
  import JobLogRow from './JobLogRow.svelte';

  interface Props {
    open?: boolean;
    /** Refill the Workspace form from an entry's settings; the owner closes the drawer. */
    onloadsettings?: (entry: JobLogEntry) => void;
    /** Open one of an entry's files in the Workspace viewer; the owner closes the drawer. */
    onviewoutput?: (entry: JobLogEntry, file: JobLogFile) => void;
  }

  let { open = $bindable(false), onloadsettings, onviewoutput }: Props = $props();

  const FILTERS: { value: JobLogFilter; label: string; title?: string }[] = [
    { value: 'all', label: 'All' },
    { value: 'failed', label: 'Failed' },
    { value: 'completed', label: 'Completed' },
    { value: 'with_files', label: 'Has files', title: 'Jobs with at least one file still where it was saved' },
    { value: 'without_files', label: 'No files', title: 'Jobs whose files were all moved or deleted, or that made none' }
  ];
  const EMPTY_TITLES: Record<JobLogFilter, string> = {
    all: 'No finished jobs yet',
    failed: 'No failed jobs',
    completed: 'No completed jobs',
    with_files: 'No jobs with files',
    without_files: 'No jobs without files'
  };

  let filter = $state<JobLogFilter>('all');
  // Null until the first batch of the current filter arrives.
  let entries = $state<JobLogEntry[] | null>(null);
  let totalCount = $state(0);
  let hasMore = $state(false);
  let error = $state<unknown>(null);
  let loading = $state(false);
  let loadingMore = $state(false);
  // The moment the rows' relative times are counted from: when their batch arrived.
  let now = $state(Date.now());
  // Only the newest request may fill the list, so a slow earlier batch cannot overwrite a later one.
  let latestRequest = 0;
  let scrollEl = $state<HTMLElement | null>(null);
  let sentinelEl = $state<HTMLElement | null>(null);
  // Start fetching older entries about two screens before the end comes into view.
  const PREFETCH_MARGIN = '0px 0px 200% 0px';

  /** Load the newest entries, or with *more* the batch that follows the ones shown. */
  async function load(more = false): Promise<void> {
    const request = ++latestRequest;
    const offset = more && entries ? entries.length : 0;
    loading = !more;
    loadingMore = more;
    error = null;
    try {
      const result = await getJobLog(offset, filter);
      if (request !== latestRequest) return;
      if (more && entries) {
        // Jobs that finished meanwhile shift the offset, so a batch can repeat entries already shown.
        const shown = new Set(entries.map((e) => e.job_id));
        entries = [...entries, ...result.entries.filter((e) => !shown.has(e.job_id))];
      } else {
        entries = result.entries;
      }
      totalCount = result.total_count;
      hasMore = offset + result.entries.length < result.total_count;
      now = Date.now();
    } catch (err) {
      if (request !== latestRequest) return;
      if (!more) entries = null;
      error = err;
    } finally {
      if (request === latestRequest) {
        loading = false;
        loadingMore = false;
      }
    }
  }

  // Each opening starts at the newest entries of every outcome.
  $effect(() => {
    if (!open) {
      latestRequest++;
      return;
    }
    untrack(() => {
      filter = 'all';
      entries = null;
      hasMore = false;
      void load();
    });
  });

  // Re-observing after each batch lands re-checks the sentinel, so a short batch that leaves it in view loads the next one.
  $effect(() => {
    void entries?.length;
    if (!scrollEl || !sentinelEl || !hasMore || loading || loadingMore || error || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(
      (observed) => { if (observed[0]?.isIntersecting) void load(true); },
      { root: scrollEl, rootMargin: PREFETCH_MARGIN }
    );
    io.observe(sentinelEl);
    return () => io.disconnect();
  });

  function setFilter(next: JobLogFilter): void {
    filter = next;
    entries = null;
    hasMore = false;
    void load();
  }

  async function deleteEntry(entry: JobLogEntry): Promise<void> {
    try {
      await deleteJobLogEntry(entry.job_id);
    } catch (err) {
      addToast(errorText(err, 'Could not delete the job from the log.'), 'error');
      // Not gone yet: the entry is still listed. Gone already (another tab): fall through and drop it.
      if (!(err instanceof ApiError && err.status === 404)) return;
    }
    if (!entries) return;
    entries = entries.filter((e) => e.job_id !== entry.job_id);
    totalCount = Math.max(0, totalCount - 1);
  }

  async function clearLog(): Promise<void> {
    const count = totalCount;
    const approved = await requestConfirm({
      question: 'Clear the whole job log?',
      info: `All ${count} ${count === 1 ? 'entry is' : 'entries are'} removed, not just the ones shown.`,
      confirmLabel: 'Clear log',
      cancelLabel: 'Keep',
      danger: true
    });
    if (!approved) return;
    try {
      await clearJobLog();
    } catch (err) {
      addToast(errorText(err, 'Could not clear the job log.'), 'error');
      return;
    }
    await load();
    addToast('Job log cleared', 'success');
  }
</script>

<Modal bind:open title="Job log" placement="side" size="md" fill>
  {#snippet footer()}
    <Button
      size="sm"
      variant="danger"
      disabled={filter !== 'all' || !entries || totalCount === 0}
      title={filter === 'all' ? 'Remove every entry from the job log' : 'Switch to All to clear the whole log'}
      onclick={clearLog}
    >Clear log</Button>
  {/snippet}
  <div class="flex shrink-0 items-center border-b border-border-subtle px-4 py-2">
    <Segmented options={FILTERS} value={filter} label="Show jobs" size="sm" testId="job-log-filter" onchange={setFilter} />
  </div>
  <div class="min-h-0 flex-1 overflow-y-auto" data-testid="job-log-list" bind:this={scrollEl}>
    {#if entries && (entries.length > 0 || hasMore)}
      <ul aria-label="Finished jobs" aria-busy={loading || loadingMore}>
        {#each entries as entry (entry.job_id)}
          <JobLogRow {entry} {now} onloadsettings={(picked) => onloadsettings?.(picked)} onviewoutput={(picked, file) => onviewoutput?.(picked, file)} ondelete={deleteEntry} />
        {/each}
      </ul>
    {/if}
    {#if error}
      <div class="flex flex-col items-start gap-2 p-4">
        <Alert tone="error" live>{errorText(error, 'Could not load the job log.')}</Alert>
        {#if isRetryable(error)}<Button size="sm" onclick={() => load(entries !== null)}>Retry</Button>{/if}
      </div>
    {:else if !entries}
      <div class="flex justify-center p-6"><Spinner size="lg" label="Loading the job log" /></div>
    {:else if entries.length === 0 && !hasMore}
      <EmptyState title={EMPTY_TITLES[filter]}>
        {#if filter === 'all'}Jobs that finish, fail or are cancelled are recorded here.{/if}
      </EmptyState>
    {:else if hasMore}
      <div bind:this={sentinelEl} class="flex h-12 items-center justify-center" aria-hidden="true">
        {#if loadingMore}<Spinner />{/if}
      </div>
    {/if}
  </div>
</Modal>
