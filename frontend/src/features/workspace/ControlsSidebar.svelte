<script lang="ts">
  import { Icon, Spinner } from '$lib/components/atoms';
  import { ActionBar } from '$lib/components/molecules';
  import { draft } from '$lib/state/draft.svelte';
  import { extendGuard } from '$lib/state/extend';
  import { extendInspection } from '$lib/state/extendInspection.svelte';
  import { generateBlock } from '$lib/state/generateBlock.svelte';
  import { heldUploads } from '$lib/state/heldUploads.svelte';
  import type { WorkspaceContext } from '$lib/types';
  import ComposePane from './ComposePane.svelte';
  import type { AudioTrackView } from './audioTrackView';
  import type { AudioView } from './audioView';
  import type { ImagesView } from './imagesView';
  import SettingsPane from './SettingsPane.svelte';

  interface Props {
    context: WorkspaceContext | null;
    /** A submit is in flight. */
    busy: boolean;
    /** A job is running or queued: Generate adds to the queue. */
    jobsActive?: boolean;
    /** Jobs waiting behind the active one, shown as a badge on the collapsed strip. */
    queuedCount?: number;
    /** Why the server refused the last Generate. */
    submitError?: string | null;
    lastSeed?: number | null;
    /** The images view of the open tab, computed once by the Workspace; null before the context answers. */
    images: ImagesView | null;
    /** The audio track view of the open tab, computed once by the Workspace; null before the context answers. */
    audioTrack: AudioTrackView | null;
    /** The Audio tab's view of the open kind, computed once by the Workspace; null before the context answers. */
    audio: AudioView | null;
    /** Copy the CLI command for the current settings. */
    oncopycli?: () => void;
    /** Portrait tablet: Compose and Settings sit side by side under the stage, and the sidebar never collapses. */
    tall?: boolean;
    /** `settings`: Settings alone (a phone's All sheet; the composer owns Compose there). */
    panes?: 'both' | 'settings';
    /** Off: the Settings footer closes with `onsettingsdone` instead of generating. */
    settingsSubmit?: boolean;
    onsettingsdone?: () => void;
  }

  let { context, busy, jobsActive = false, queuedCount = 0, submitError = null, lastSeed = null, images, audioTrack, audio, oncopycli, tall = false, panes = 'both', settingsSubmit = true, onsettingsdone }: Props = $props();
  const generateLabel = $derived(jobsActive ? 'Add to queue' : 'Generate');
  // The panes wait for the held uploads to be read back, as the page does: a lost upload cannot be told from one still coming.
  const authorityReady = $derived(context !== null && draft.authorityReady && heldUploads.restored);
  const collapsed = $derived(draft.state.sidebarCollapsed && !tall);
  // Settings fold where they sit under Compose: side by side (a portrait tablet) or alone (a phone's sheet) there is no height to give.
  const canFoldSettings = $derived(panes === 'both' && !tall);
  const settingsFolded = $derived(canFoldSettings && draft.state.settingsCollapsed);
  const block = $derived(generateBlock(draft.state, context?.loras ?? []));
  // An extension waits for a source it can read; the strip's Generate follows the same rule as the footer's.
  const sourceGuard = $derived(extendGuard(draft.state, draft.extendSource, extendInspection.statusFor(draft.state.extendSourcePath)));
  const imageBlock = $derived(images?.block ?? null);
  const trackBlock = $derived(audioTrack?.block ?? null);
  const audioReason = $derived(audio?.reason ?? null);
  const blockNote = $derived(audioReason ?? sourceGuard.note ?? imageBlock ?? trackBlock);
  const stripTitle = $derived(block.waiting ? `Waiting for ${block.waiting.name}` : block.failures[0] ? `${generateLabel}: ${block.failures[0].name} didn't download` : blockNote ? `${generateLabel}: ${blockNote.charAt(0).toLowerCase()}${blockNote.slice(1).replace(/\.$/, '')}` : `${generateLabel} (⌘↵)`);

  function setCollapsed(value: boolean): void {
    draft.update('sidebarCollapsed', value);
  }
</script>

<!-- Left column: Compose on top, Settings below with Generate pinned at its foot. When collapsed, the panes stay
     in the DOM (hidden) because their fields belong to the generate form; a narrow strip takes their place. -->
<aside id="ws-controls-sidebar" class="workspace-left ui-pane ui-pane-left" class:collapsed class:tall aria-label="Compose and settings">
  <div class="sidebar-panes" class:settings-folded={settingsFolded}>
    {#if authorityReady && context && images && audioTrack && audio}
      {#if panes === 'both'}
        <ComposePane {context} {busy} {images} {audio} {jobsActive} oncollapse={tall ? undefined : () => setCollapsed(true)} />
      {/if}
      <SettingsPane {context} {busy} {jobsActive} {submitError} {lastSeed} {images} {audioTrack} {audio} {oncopycli} submit={settingsSubmit} ondone={onsettingsdone} folded={settingsFolded} onfold={canFoldSettings ? (folded) => draft.update('settingsCollapsed', folded) : undefined} />
    {:else}
      <div class="flex-1 overflow-y-auto p-3">
        <p class="flex items-center gap-2 text-ui text-text-muted" role="status"><Spinner size="sm" />Loading settings…</p>
      </div>
      <ActionBar class="ui-pane-footer z-10 w-full shrink-0 p-3">
        <button id="ws-submit" type="submit" disabled={true} class="ui-btn ui-btn-primary ui-btn-main">
          <Icon name="bolt" size={16} />
          <span>Generate</span>
          <kbd>⌘↵</kbd>
        </button>
      </ActionBar>
    {/if}
  </div>

  {#if collapsed}
    <div class="sidebar-strip" data-testid="sidebar-strip">
      <button
        type="button"
        class="strip-expand"
        aria-label="Expand sidebar"
        title="Expand sidebar"
        aria-controls="ws-controls-sidebar"
        aria-expanded="false"
        onclick={() => setCollapsed(false)}
      >
        <Icon name="uncollapse" size={16} />
      </button>
      <div class="strip-generate-wrap">
        <button
          type="submit"
          class="strip-generate"
          aria-label={generateLabel}
          title={stripTitle}
          disabled={busy || !authorityReady || audioReason !== null || sourceGuard.blocked || imageBlock !== null || trackBlock !== null || block.blocked}
        >
          <Icon name="bolt" size={18} />
        </button>
        {#if queuedCount > 0}
          <span class="strip-badge" data-testid="strip-queue-count" aria-label="{queuedCount} queued">{queuedCount}</span>
        {/if}
      </div>
    </div>
  {/if}
</aside>

<style>
  .workspace-left { display: flex; min-height: 0; flex-direction: column; }
  .sidebar-panes { display: flex; flex: 1; min-height: 0; flex-direction: column; }
  /* Settings folded: Compose fills the column down to the Settings head. */
  .sidebar-panes.settings-folded > :global(.compose-pane) { flex: 1; min-height: 0; max-height: none; }
  .sidebar-strip { display: none; }
  @media (min-width: 640px) {
    .workspace-left.collapsed .sidebar-panes { display: none; }
    .workspace-left.collapsed .sidebar-strip { display: flex; flex: 1; flex-direction: column; align-items: center; justify-content: space-between; padding: 8px 0 12px; }
  }
  .strip-expand { display: grid; place-items: center; width: 36px; height: 36px; border-radius: var(--radius-sm); color: var(--color-text-secondary); }
  @media (hover: hover) { .strip-expand:hover { background: var(--color-bg-surface-hover); color: var(--color-text-primary); } }
  .strip-generate { display: grid; place-items: center; width: 36px; height: 36px; border-radius: var(--radius-sm); background: var(--color-primary-main); color: var(--color-primary-ink); }
  @media (hover: hover) { .strip-generate:hover { background: var(--color-primary-hover); } }
  .strip-generate:disabled { background: var(--color-bg-surface-hover); color: var(--color-text-muted); cursor: not-allowed; }
  .strip-generate-wrap { position: relative; }
  .strip-badge { position: absolute; top: -6px; right: -6px; display: grid; place-items: center; min-width: 18px; height: 18px; padding: 0 5px; border: 2px solid var(--color-bg-base); border-radius: var(--radius-xs); background: var(--color-primary-main); color: var(--color-primary-ink); font-size: var(--text-meta); font-weight: 700; }
  @media (max-width: 639px) {
    .workspace-left { flex: none; }
  }
  /* Portrait tablet: the two panes share the width under the stage, each scrolling on its own. */
  .workspace-left.tall .sidebar-panes { flex-direction: row; }
  .workspace-left.tall .sidebar-panes > :global(.compose-pane) { flex: 1 1 50%; max-height: none; border-bottom: 0; border-right: 1px solid var(--color-border-subtle); }
  .workspace-left.tall .sidebar-panes > :global(.settings-pane) { flex: 1 1 50%; min-width: 0; }
</style>
