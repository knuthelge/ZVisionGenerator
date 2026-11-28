<script lang="ts">
  import { tick } from 'svelte';
  import { Icon } from '$lib/components/atoms';
  import { copyText, selectElementText } from '$lib/clipboard';
  import { workflowLabel } from '$lib/state/assetActions';
  import { kindIcon } from '$lib/state/audioAsset';
  import { isAudioWorkflow } from '$lib/state/workspaceTab';
  import { addToast } from '$lib/state/toasts.svelte';
  import { hasJobSettings } from '$lib/state/jobSettings';
  import type { JobLogEntry, JobLogFile } from '$lib/types';
  import { promptFirstLine, timeAgo } from '$lib/format';
  import { hasErrorDetail, jobLogDuration, jobLogTime, jobLogTone, jobLogToneLabel, type JobLogTone } from './jobLogView';

  interface Props {
    entry: JobLogEntry;
    /** The moment the relative time is counted from, in epoch milliseconds. */
    now: number;
    /** Refill the Workspace form from this entry's settings. */
    onloadsettings: (entry: JobLogEntry) => void;
    /** Open one of this entry's files in the Workspace viewer. */
    onviewoutput: (entry: JobLogEntry, file: JobLogFile) => void;
    /** Remove this entry from the log; the row stays disabled until it settles. */
    ondelete: (entry: JobLogEntry) => Promise<void>;
  }

  let { entry, now, onloadsettings, onviewoutput, ondelete }: Props = $props();

  const uid = $props.id();

  const ICONS = { completed: 'check', failed: 'close', partial: 'alert', cancelled: 'stop' } as const;
  const TONE_COLORS: Record<JobLogTone, string> = {
    completed: 'var(--color-success)',
    failed: 'var(--color-error)',
    partial: 'var(--color-warning)',
    cancelled: 'var(--color-text-muted)'
  };

  let expanded = $state(false);
  let deleting = $state(false);
  let errorElement = $state<HTMLElement | null>(null);

  const tone = $derived(jobLogTone(entry));
  const prompt = $derived(promptFirstLine(entry.prompt));
  const duration = $derived(jobLogDuration(entry));
  const finishedAt = $derived(jobLogTime(entry));
  const detailed = $derived(hasErrorDetail(entry));
  const errorText = $derived(entry.error?.trim() ?? '');
  const loadable = $derived(hasJobSettings(entry.settings));

  /** Copy the error; without a clipboard, select it so the keyboard shortcut can. */
  async function copyError(): Promise<void> {
    if (await copyText(errorText)) {
      addToast('Error copied', 'success');
      return;
    }
    expanded = true;
    await tick();
    if (errorElement) selectElementText(errorElement);
    addToast('The error is selected. Press Ctrl+C or \u2318C to copy it.', 'info');
  }

  async function remove(): Promise<void> {
    deleting = true;
    try {
      await ondelete(entry);
    } finally {
      deleting = false;
    }
  }
</script>

<li class="job-log-row" data-testid="job-log-row" data-tone={tone} style:--row-tone={TONE_COLORS[tone]}>
  <div class="row-main">
    <span class="row-icon" title={jobLogToneLabel(tone)}>
      <Icon name={ICONS[tone]} size={14} />
      <span class="sr-only">{jobLogToneLabel(tone)}</span>
    </span>
    <div class="row-body">
      <div class="row-title">
        <span class="row-label ui-area-label">{workflowLabel(entry.workflow)}</span>
        {#if entry.model}<span class="row-model">{entry.model}</span>{/if}
        <span class="row-time">
          {#if duration}<span>{duration}</span>{/if}
          {#if finishedAt !== null}<span title={new Date(finishedAt * 1000).toLocaleString()}>{timeAgo(finishedAt, now)}</span>{/if}
        </span>
      </div>
      <p class="row-prompt" class:row-prompt-empty={!prompt}>{prompt || 'No prompt'}</p>
    </div>
    {#if detailed}
      <button
        type="button"
        class="ui-btn ui-btn-quiet ui-btn-icon ui-btn-sm"
        aria-label={expanded ? 'Hide details' : 'Show details'}
        aria-expanded={expanded}
        aria-controls="{uid}-detail"
        onclick={() => { expanded = !expanded; }}
      >
        <Icon name="chevdown" size={14} class={expanded ? 'rotate-180' : ''} />
      </button>
    {/if}
  </div>
  {#if entry.output_assets.length > 0}
    <ul class="row-files" aria-label="Files this job made">
      {#each entry.output_assets as asset (asset.id)}
        <li class="row-file">
          <button type="button" aria-label="View {asset.filename}" onclick={() => onviewoutput(entry, asset)}>
            {#if asset.media_type === 'audio'}
              <span class="row-file-audio" role="img" aria-label={asset.filename}><Icon name={kindIcon({ kind: isAudioWorkflow(entry.workflow) ? entry.workflow : null })} size={18} /></span>
            {:else}
              <img src={asset.thumbnail_url} alt={asset.filename} loading="lazy">
              {#if asset.media_type === 'video'}
                <span class="row-file-play" aria-hidden="true"><Icon name="play" size={12} /></span>
              {/if}
            {/if}
          </button>
        </li>
      {/each}
    </ul>
  {/if}
  <div class="row-actions" role="group" aria-label="Job actions">
    {#if loadable}
      <button type="button" class="ui-btn ui-btn-sm" title="Copy this job's settings into the form" onclick={() => onloadsettings(entry)}>
        <Icon name="reuse" size={14} />Load settings
      </button>
    {/if}
    {#if errorText}
      <button type="button" class="ui-btn ui-btn-sm" onclick={copyError}>
        <Icon name="copy" size={14} />Copy error
      </button>
    {/if}
    <button type="button" class="ui-btn ui-btn-sm ui-btn-danger" disabled={deleting} title="Remove this job from the log" onclick={remove}>
      <Icon name="trash" size={14} />Delete
    </button>
  </div>
  {#if detailed && expanded}
    <div class="row-detail" id="{uid}-detail" data-testid="job-log-detail">
      {#if errorText}<p class="row-error" bind:this={errorElement}>{errorText}</p>{/if}
      {#if entry.failed_runs > 0}
        <p class="row-runs">{entry.failed_runs} {entry.failed_runs === 1 ? 'run' : 'runs'} failed</p>
      {/if}
    </div>
  {/if}
</li>

<style>
  .job-log-row { padding: 10px 16px; border-bottom: 1px solid var(--color-border-subtle); }
  .row-main { display: flex; align-items: flex-start; gap: 10px; }
  .row-icon { display: grid; flex: none; place-items: center; width: 22px; height: 22px; border-radius: 50%; color: var(--row-tone); background: color-mix(in srgb, var(--row-tone) 14%, transparent); }
  .row-body { min-width: 0; flex: 1; }
  .row-title { display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 8px; min-width: 0; }
  .row-label { flex: none; white-space: nowrap; }
  .row-model { flex: 1 1 8rem; min-width: 0; overflow: hidden; font-size: var(--text-meta); color: var(--color-text-muted); white-space: nowrap; text-overflow: ellipsis; }
  .row-prompt { margin-top: 2px; overflow: hidden; font-size: var(--text-content); color: var(--color-text-primary); white-space: nowrap; text-overflow: ellipsis; }
  .row-prompt-empty { color: var(--color-text-muted); }
  .row-time { display: flex; flex: none; gap: 8px; margin-left: auto; font-size: var(--text-meta); color: var(--color-text-muted); white-space: nowrap; }
  .row-time > span + span::before { content: '\00b7'; margin-right: 8px; }
  .row-files { display: flex; gap: 6px; margin: 6px 0 0 32px; padding: 0; overflow-x: auto; list-style: none; }
  .row-file { position: relative; display: grid; flex: none; place-items: center; width: 40px; height: 40px; overflow: hidden; border-radius: var(--radius-sm); background: var(--color-bg-surface-hover); }
  .row-file button { display: grid; place-items: center; width: 100%; height: 100%; padding: 0; border: 0; background: none; color: inherit; cursor: pointer; }
  .row-file button:focus-visible { outline-offset: -2px; }
  .row-file img { display: block; width: 100%; height: 100%; object-fit: cover; }
  .row-file-audio { color: var(--color-text-muted); }
  .row-file-play { position: absolute; right: 2px; bottom: 2px; display: grid; place-items: center; width: 18px; height: 18px; border-radius: 50%; background: color-mix(in srgb, var(--color-bg-base) 78%, transparent); color: var(--color-text-primary); }
  @media (pointer: coarse) { .row-file { width: 48px; height: 48px; } }
  .row-actions { display: flex; flex-wrap: wrap; gap: 4px; margin: 6px 0 0 32px; }
  .row-detail { margin: 8px 0 0 32px; padding: 8px 10px; max-height: 12rem; overflow-y: auto; border-radius: var(--radius-sm); background: var(--color-bg-base); font-size: var(--text-ui); }
  .row-error { color: var(--color-text-secondary); font-family: var(--font-mono); white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; }
  .row-runs { color: var(--row-tone); }
  .row-error + .row-runs { margin-top: 6px; }
</style>
