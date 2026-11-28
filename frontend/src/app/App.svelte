<script lang="ts">
  import { onMount } from 'svelte';
  import { router } from '$lib/state/router.svelte';
  import { getConfig } from '$lib/api/config';
  import { shouldApplyStartupView } from './startupRouting';
  import { jobStore } from '$lib/state/job.svelte';
  import { documentTitle, failureToastText, isReviewing, isVoiceDesignJob } from '$lib/state/jobView';
  import { mascotHome } from '$lib/state/mascotHome.svelte';
  import type { MascotReaction } from '$lib/state/mascot';
  import { addToast } from '$lib/state/toasts.svelte';
  import { completionToast } from '$lib/state/completionToast';
  import { projectPick } from '$lib/state/projectPick.svelte';
  import { projectsStore } from '$lib/state/projects.svelte';
  import { requestJobSettings } from '$lib/state/pendingJobSettings.svelte';
  import { requestJobOutputs } from '$lib/state/pendingJobOutputs.svelte';
  import { voiceWindow } from '$lib/state/voiceWindow.svelte';
  import { voicesStore } from '$lib/state/voices.svelte';
  import type { JobLogEntry, JobLogFile, PageId, WorkspaceWorkflow } from '$lib/types';
  import Spinner from '$lib/components/atoms/Spinner.svelte';
  import TopNav from '$lib/components/organisms/TopNav.svelte';
  import TopStrip from '$lib/components/organisms/TopStrip.svelte';
  import NavDrawer from '$lib/components/organisms/NavDrawer.svelte';
  import { layout } from '$lib/state/layoutMode.svelte';
  import { compactUi } from '$lib/state/compactUi.svelte';
  import { scrollToTop } from '$lib/scrollToTop';
  import ToastContainer from '$lib/components/molecules/ToastContainer.svelte';
  import ShortcutsDialog from '$lib/components/organisms/ShortcutsDialog.svelte';
  import JobLogDrawer from '$features/jobLog/JobLogDrawer.svelte';
  import WorkspacePage from '$features/workspace/WorkspacePage.svelte';
  import GalleryPage from '$features/gallery/GalleryPage.svelte';
  import PromptsPage from '$features/prompts/PromptsPage.svelte';
  import ConfigPage from '$features/config/ConfigPage.svelte';
  import ModelsPage from '$features/models/ModelsPage.svelte';

  const _validPages: PageId[] = ['workspace', 'prompts', 'gallery', 'config', 'models'];

  let ready = $state(false);
  // The workflows the Workspace's contract lists; the Workspace fills it once its context has loaded.
  let workflows = $state<WorkspaceWorkflow[] | null>(null);
  // Phones: the pages live in a drawer behind the strip's menu button.
  let drawerOpen = $state(false);
  let jobLogOpen = $state(false);
  // The page area: a tap on the phone's title scrolls whatever is scrolled in it back to the top.
  let pageEl = $state<HTMLDivElement | null>(null);

  /** Hand a logged job's settings to the Workspace, which applies them once it has loaded. */
  function loadJobLogSettings(entry: JobLogEntry): void {
    requestJobSettings(entry.settings);
    jobLogOpen = false;
    router.navigate('workspace');
  }

  /** Hand a logged job's files to the Workspace, which opens its viewer on the clicked one once it has loaded. */
  function viewJobLogOutput(entry: JobLogEntry, file: JobLogFile): void {
    requestJobOutputs(entry.output_assets.map((asset) => asset.id), file.id);
    jobLogOpen = false;
    router.navigate('workspace');
  }

  // The project list is read once at load; the picker reads it again whenever it opens.
  onMount(() => { void projectsStore.load(); });

  const baseTitle = document.title;
  $effect(() => {
    document.title = documentTitle(baseTitle, isReviewing(jobStore.current));
  });

  /** React to a job that ended while the Workspace was closed; the Workspace handles its own. */
  function jobEndedElsewhere(reaction: MascotReaction, toast?: () => void): void {
    if (router.page === 'workspace') return;
    mascotHome.react(reaction);
    toast?.();
  }

  /** React to a job that ended. A design job keeps the candidates it made however it ended, so the count on New voice is read again. */
  function jobEnded(reaction: MascotReaction, toast?: () => void): void {
    if (designJobEnded()) void voicesStore.loadDesign();
    jobEndedElsewhere(reaction, toast);
  }

  function designJobEnded(): boolean {
    return jobStore.current !== null && isVoiceDesignJob(jobStore.current);
  }

  /**
   * Announce finished voices on any page. The notice stays until dismissed, and is left out while the window is open on New voice,
   * where the candidates show as they arrive.
   */
  function announceNewVoices(): void {
    if (voiceWindow.onNewVoice) return;
    addToast('Your new voices are ready', 'success', {
      timeout: 0,
      action: { label: 'Pick one', run: () => { voiceWindow.request(); router.navigate('workspace'); } },
    });
  }

  // The job list stays current on every page, so the logo knows when the mascot is out at work.
  onMount(() => {
    const stopJobSync = jobStore.startSync();
    const unsubscribeLifecycle = jobStore.subscribeLifecycle({
      onComplete: (outputs) => {
        if (designJobEnded()) {
          jobEnded('cheerful');
          announceNewVoices();
        } else {
          jobEnded('cheerful', () => completionToast(outputs, projectPick.current));
        }
      },
      onFailed: () => jobEnded('sad', () => addToast(failureToastText(jobStore.current?.message, jobStore.queuedJobs.length > 0), 'error')),
      onCancelled: () => jobEnded('surprised'),
      onLost: () => jobEnded('surprised'),
    });
    return () => {
      stopJobSync();
      unsubscribeLifecycle();
    };
  });

  onMount(async () => {
    // Only apply startup_view when no explicit URL destination was specified
    if (shouldApplyStartupView(window.location.hash)) {
      try {
        const appConfig = await getConfig();
        const startupView = appConfig.ui.startup_view ?? 'workspace';
        if (_validPages.includes(startupView as PageId) && startupView !== 'workspace') {
          router.replace(startupView as PageId);
        }
      } catch {
        // ignore — stay on workspace
      }
    }
    ready = true;
  });
</script>

{#if ready}
  <div class="ui-viewport flex flex-col overflow-hidden bg-bg-base text-text-primary font-sans" data-layout={layout.mode}>
    {#if layout.compact}
      <TopStrip currentPage={router.page} {workflows} onmenu={() => { drawerOpen = true; }} onstatus={() => compactUi.requestJobSheet()} onjoblog={() => { jobLogOpen = true; }} ontitle={() => { if (pageEl) scrollToTop(pageEl); }} />
      <NavDrawer open={drawerOpen} currentPage={router.page} onnavigate={(page) => router.navigate(page)} onclose={() => { drawerOpen = false; }} />
    {:else}
      <TopNav currentPage={router.page} {workflows} onjoblog={() => { jobLogOpen = true; }} />
    {/if}
    <div bind:this={pageEl} class="flex-1 flex flex-col min-h-0 overflow-hidden">
      {#if router.page === 'workspace'}
        <WorkspacePage bind:workflows />
      {:else if router.page === 'prompts'}
        <PromptsPage />
      {:else if router.page === 'gallery'}
        <GalleryPage />
      {:else if router.page === 'config'}
        <ConfigPage />
      {:else if router.page === 'models'}
        <ModelsPage />
      {/if}
    </div>
    <ToastContainer />
    <ShortcutsDialog currentPage={router.page} onnavigate={(page) => router.navigate(page)} onopenjoblog={() => { jobLogOpen = true; }} />
    <JobLogDrawer bind:open={jobLogOpen} onloadsettings={loadJobLogSettings} onviewoutput={viewJobLogOutput} />
  </div>
{:else}
  <div class="flex min-h-screen items-center justify-center bg-bg-base text-primary-main">
    <Spinner size="lg" label="Loading" />
  </div>
{/if}
