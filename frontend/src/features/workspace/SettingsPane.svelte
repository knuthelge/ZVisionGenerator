<script lang="ts">
  import { defaultsFor, draft, extendStepFor, maxStepsFor, offeredSizes, snapSteps, stepOptionsFor, videoTimingFor } from '$lib/state/draft.svelte';
  import { SPEC, stepsSpec } from './settingsSpec';
  import { rangeFill } from '$lib/format';
  import { Icon, InspectorNumber, Toggle } from '$lib/components/atoms';
  import { ActionBar, InspectorRow, InspectorSection, LicenceMark, Select } from '$lib/components/molecules';
  import { extendGuard } from '$lib/state/extend';
  import { extendCutView } from '$lib/state/extendCut';
  import { memoryCheck } from '$lib/state/memoryCheck.svelte';
  import { clipTime as clipTimeText } from '$lib/state/clipTime';
  import { chainPlanFor } from '$lib/state/videoParts';
  import { shownPartsNote } from '$lib/state/nextParts';
  import { extendInspection } from '$lib/state/extendInspection.svelte';
  import { generateBlock } from '$lib/state/generateBlock.svelte';
  import { textWriting } from '$lib/state/textWriting.svelte';
  import { chipDownload, failureText, waitText } from '$lib/state/loraDownloads';
  import { downloadStore } from '$lib/state/downloads.svelte';
  import type { NumberSpec, ScrubOptions } from '$lib/actions/scrub';
  import type { WorkspaceContext } from '$lib/types';
  import { workspaceCapabilities } from './capabilities';
  import { changedRowCount, rowChanged, rowDefaults, type RowId } from './settingRows';
  import { randomSeed } from './seed';
  import AudioTrackSection from './AudioTrackSection.svelte';
  import type { AudioView } from './audioView';
  import type { AudioTrackView } from './audioTrackView';
  import VoiceSection from './VoiceSection.svelte';
  import MusicSection from './MusicSection.svelte';
  import SoundSection from './SoundSection.svelte';
  import DeliverySection from './DeliverySection.svelte';
  import ImagesSection from './ImagesSection.svelte';
  import ImageToEditSection from './edit/ImageToEditSection.svelte';
  import { layout } from '$lib/state/layoutMode.svelte';
  import type { ImagesView } from './imagesView';
  import SourceVideoSection from './SourceVideoSection.svelte';
  import WaitingLabel from './WaitingLabel.svelte';
  import { durationSpec, extendFramesFromSeconds, framesToSeconds, longestPartView, roundSeconds, secondsToFrames, type LongestPartView } from '$lib/state/videoDuration';

  interface Props {
    context: WorkspaceContext;
    /** A submit is in flight. */
    busy: boolean;
    /** A job is running or queued: Generate adds to the queue. */
    jobsActive?: boolean;
    /** Why the server refused the last Generate, shown above the button. */
    submitError?: string | null;
    /** Seed of the most recent output, reused when the seed gets locked. */
    lastSeed: number | null;
    /** The images view of the open tab, computed once by the Workspace: Generate waits while an image the run uses is gone. */
    images: ImagesView;
    /** The audio track view of the open tab, computed once by the Workspace: Generate waits while an uploaded track is gone. */
    audioTrack: AudioTrackView;
    /** The Audio tab's view of the open kind, computed once by the Workspace: Generate waits while it has a reason. */
    audio: AudioView;
    /** Copy the CLI command for the current settings; the button is hidden without it. */
    oncopycli?: () => void;
    /** Off: the footer closes the pane (`ondone`) instead of generating, where another button owns Generate. */
    submit?: boolean;
    ondone?: () => void;
    /** Settings are folded to their head: the rows are hidden and the footer stays. */
    folded?: boolean;
    /** Fold or unfold Settings; no button is shown when absent. */
    onfold?: (folded: boolean) => void;
  }

  let { context, busy, jobsActive = false, submitError = null, lastSeed, images, audioTrack, audio, oncopycli, submit = true, ondone, folded = false, onfold }: Props = $props();

  const s = $derived(draft.state);
  const caps = $derived(workspaceCapabilities(context, s));
  const workflow = $derived(s.workflow);
  const model = $derived(s.model);
  const defaults = $derived(defaultsFor(context, s, draft.extendSource));

  // --- Dimensions -----------------------------------------------------------
  const dimensionMode = $derived(s.dimensionMode);
  const ratios = $derived(caps.isImageMode ? context.image_ratios : context.video_ratios);
  const sizesFor = (ratio: string): string[] => offeredSizes(context, workflow, model, ratio);
  const sizeOptions = $derived(sizesFor(s.ratio));
  const presetDims = $derived<[number, number]>(
    (caps.isImageMode ? context.image_size_dimensions : (context.video_size_dimensions ?? {}))[s.ratio]?.[s.size] ?? [s.width, s.height]
  );
  const shownWidth = $derived(dimensionMode === 'custom' ? s.width : presetDims[0]);
  const shownHeight = $derived(dimensionMode === 'custom' ? s.height : presetDims[1]);
  // --- Duration -------------------------------------------------------------
  // The clip length is edited in seconds but submitted as frames, snapped to a count the model accepts.
  const timing = $derived(videoTimingFor(context, model));
  const secondsSpec = $derived(durationSpec(timing.fps, timing.frameRule));
  const shownSeconds = $derived(roundSeconds(framesToSeconds(s.frameCount, timing.fps)));

  function setSeconds(seconds: number | null): void {
    if (seconds !== null) draft.update('frameCount', secondsToFrames(seconds, timing.fps, timing.frameRule));
  }

  // --- Steps: a model that offers only some counts (4 or 8) steps between them ---
  const stepOptions = $derived(caps.isImageMode ? null : stepOptionsFor(context, model));
  const maxSteps = $derived(caps.isImageMode ? null : maxStepsFor(context, s.workflow, model));
  const stepsRange = $derived(stepsSpec(stepOptions, maxSteps));

  function setSteps(steps: number): void {
    draft.update('steps', stepOptions ? snapSteps(steps, stepOptions) : maxSteps !== null ? Math.min(steps, maxSteps) : steps);
  }

  // --- Extend: the length of the new frames (the source itself is chosen in SourceVideoSection) ---
  const info = $derived(draft.extendSource);
  const sourceStatus = $derived(extendInspection.statusFor(s.extendSourcePath));
  const sourceGuard = $derived(extendGuard(s, info, sourceStatus));
  const sourceFps = $derived(info?.fps ?? null);
  const silentSource = $derived(s.workflow === 'extend' && info?.has_audio === false);
  const extendStep = $derived(extendStepFor(context, model));
  const extendSecondsSpec = $derived(sourceFps ? durationSpec(sourceFps, { alignment: extendStep }) : { step: 0.1, min: 0.1 });
  const shownExtendSeconds = $derived(sourceFps && s.extendFrames !== null ? roundSeconds(s.extendFrames / sourceFps) : null);
  // The finished clip is the frames the continued clip keeps plus the new ones.
  const extendLength = $derived(info && s.extendFrames !== null ? (extendCutView(info, s.extendFrom, s.extendFrames)?.total ?? null) : null);
  // The estimated time of the clip or the extension, from the memory answer for the job as set up (MiniMax H3 only).
  // The previous model's estimate is not shown while the new answer is on its way.
  // Auto chain: how the job as set will run (the memory answer judges the job as set; the switch never changes it). While the answer is
  // still the previous model's or kind's, the value is dimmed as the tag is. A job made in parts shows no time note.
  const chainDim = $derived(memoryCheck.pending);
  const chain = $derived(chainPlanFor(memoryCheck.answer, s, caps));
  // The one muted line above Generate about the boxes it sends; the footer that holds Generate shows it.
  const partsNote = $derived(submit ? shownPartsNote(caps, s, chain) : null);
  // A job made in parts has no time estimate.
  const jobTime = $derived(chain.chaining ? null : clipTimeText(memoryCheck.pending ? null : memoryCheck.answer));

  function setExtendSeconds(seconds: number | null): void {
    if (seconds !== null && sourceFps) draft.update('extendFrames', extendFramesFromSeconds(seconds, sourceFps, extendStep));
  }

  // Longest part: the typed seconds are kept as typed (two decimals); the field shows the cap they stand for, in whole Extend steps.
  // It counts new frames at the model's frame rate for a New clip and at the source's for an Extend, with the Extend by field's bounds.
  const newLongest = $derived(longestPartView(s.longestPart, timing.fps, extendStep));
  const extendLongest = $derived(longestPartView(s.longestPart, sourceFps, extendStep));
  const newLongestSpec = $derived(durationSpec(timing.fps, { alignment: extendStep }));
  function setLongestPart(seconds: number | null): void {
    draft.update('longestPart', seconds === null ? null : roundSeconds(seconds));
  }

  const dimensionSpec = $derived<NumberSpec>({ step: caps.dimensionStep, min: caps.dimensionMin, max: caps.dimensionMax ?? undefined });

  function pickRatio(ratio: string): void {
    const valid = sizesFor(ratio);
    draft.patch({ ratio, dimensionMode: 'ratio', ...(valid.includes(s.size) ? {} : { size: valid[0] ?? '' }) });
  }

  function pickSize(size: string): void {
    draft.patch({ size, dimensionMode: 'ratio' });
  }

  // Typing a dimension switches to custom W×H, starting from the preset's other side.
  function setDimension(key: 'width' | 'height', value: number | null): void {
    if (value === null) return;
    draft.patch({ width: shownWidth, height: shownHeight, [key]: value, dimensionMode: 'custom' });
  }

  // --- Changes from defaults ------------------------------------------------
  const isChanged = (id: RowId): boolean => rowChanged(id, s, defaults);
  const resetRow = (id: RowId): void => draft.patch(rowDefaults(id, defaults));
  // The voice's recording is held outside the draft, with the speaker's tick: clearing them goes through the store.
  function resetVoice(): void {
    draft.setVoice(null);
    resetRow('voice');
  }
  const changedRows = $derived(changedRowCount(caps, s, defaults));

  // --- Section summaries ----------------------------------------------------
  const sizeSummary = $derived(`${shownWidth} × ${shownHeight}${dimensionMode === 'custom' ? ' · custom' : ''}`);
  const samplingSummary = $derived(
    [
      caps.showRuns ? `${s.runs}×` : null,
      caps.showSteps ? `${s.steps} steps` : null,
      chain.chaining ? `${chain.parts} parts` : null,
      caps.showGuidance ? `cfg ${s.guidance}` : null,
      caps.showSeed ? (s.seed !== null ? `seed ${s.seed}` : 'random seed') : null,
    ].filter(Boolean).join(' · ')
  );
  const postprocessOn = $derived(
    [s.postprocessSharpenEnabled, s.postprocessContrastEnabled, s.postprocessSaturationEnabled, s.postprocessTransparent].filter(Boolean).length
  );
  const showPostprocess = $derived(caps.showPostprocessSharpen || caps.showPostprocessContrast || caps.showPostprocessSaturation || caps.showPostprocessTransparent);
  const upscaleReviewOn = $derived(caps.showUpscaleReview && s.upscaleEnabled && s.upscaleReview);
  const upscaleSummary = $derived(
    s.upscaleEnabled ? [`${s.upscaleFactor}×`, upscaleReviewOn ? 'Review' : null].filter(Boolean).join(' · ') : 'Off'
  );
  const showVideo = $derived(caps.showAudio || caps.showLowMemory || caps.showVideoUpscale);
  const videoUpscaleReviewOn = $derived(caps.showVideoUpscaleReview && s.videoUpscaleEnabled && s.videoUpscaleReview);
  const videoSummary = $derived(
    [
      s.audio && !silentSource && !caps.audioTrackInEffect ? 'Audio' : null,
      caps.showLowMemory && s.lowMemory ? 'Low memory' : null,
      caps.showVideoUpscale && s.videoUpscaleEnabled ? `${s.videoUpscaleFactor}× upscale` : null,
      videoUpscaleReviewOn ? 'Review' : null,
    ]
      .filter(Boolean).join(' · ') || 'Off'
  );

  // --- Seed -----------------------------------------------------------------
  // A locked seed repeats every run; unlocked (empty) picks a new random seed each run.
  function toggleSeedLock(): void {
    draft.update('seed', s.seed !== null ? null : (lastSeed ?? randomSeed()));
  }

  // --- Footer ---------------------------------------------------------------
  const promptFileMode = $derived(caps.promptFileMode);
  const promptChoiceMissing = $derived(promptFileMode && s.promptFileOptionIds.length === 0);
  // A LoRA chip whose file is downloading (or failed) holds Generate back.
  const block = $derived(generateBlock(s, context.loras));
  const waitFull = $derived(block.waiting ? waitText(block.waiting, false).full : null);
  const imageBlock = $derived(images.block);
  const trackBlock = $derived(audioTrack.block);
  const submitDisabled = $derived(busy || audio.reason !== null || textWriting.reason !== null || (promptFileMode && (!s.promptFilePath || s.promptFileOptionIds.length === 0)) || sourceGuard.blocked || imageBlock !== null || trackBlock !== null || block.blocked);
  // One reason at a time, linked to Generate: the source comes first, then the images, the audio track, then the prompt file.
  // On the Audio tab the one reason is its own, in the order the boxes are read. A run that is writing the text Generate sends comes before any other reason.
  const generateReason = $derived(audio.active ? audio.reason : (textWriting.reason ?? sourceGuard.note ?? imageBlock ?? trackBlock ?? (promptChoiceMissing ? context.prompt_file.help.option_required : null)));

  function resetAll(): void {
    draft.resetSelections(context);
    // A Reset that cleared the Extend source clears what was learned about it too, so choosing the same source again is inspected anew.
    if (draft.state.extendSourcePath === null) extendInspection.reset();
  }

  function scrubber(value: number | null, spec: NumberSpec, onchange: (value: number) => void, disabled = false): ScrubOptions {
    return { ...spec, value, onchange, disabled: disabled || busy };
  }
</script>

{#snippet chainRow(id: string, rowId: RowId, longest: LongestPartView | null, longestSpec: NumberSpec, nudgeFrom: number | null, disabled: boolean)}
  {#if caps.showAutoChain}
    <InspectorRow label="Auto chain" forId={id} changed={isChanged(rowId)} onreset={() => resetRow(rowId)}>
      <Toggle {id} ariaLabel="Auto chain" ariaDescribedby={chain.hint ? `${id}-hint` : undefined} title="When a video is too large to make in one go, or longer than Longest part, make it in parts, each continuing the last." checked={s.autoChain} onchange={(e) => draft.update('autoChain', (e.currentTarget as HTMLInputElement).checked)} />
      {#if chain.value}<span class="frame-count chain-value" class:accent={chain.chaining} class:dim={chainDim} aria-busy={chainDim || undefined} data-testid="chain-value">{chain.value}</span>{/if}
    </InspectorRow>
    {#if s.autoChain}
      <InspectorRow label="Longest part (s)" forId="{id}-part" scrubber={scrubber(longest?.seconds ?? nudgeFrom, longestSpec, setLongestPart, disabled)} onreset={() => resetRow(rowId)}>
        <InspectorNumber id="{id}-part" value={longest?.seconds ?? null} {...longestSpec} nullable commitOnly free placeholder="Auto" nudgeFrom={nudgeFrom ?? undefined} {disabled} onchange={setLongestPart} />
        <span class="frame-count" data-testid="{id}-part-frames">{longest ? `${longest.frames} frames` : ''}</span>
      </InspectorRow>
    {/if}
  {/if}
{/snippet}

{#snippet chainHint(id: string)}
  {#if caps.showAutoChain && chain.hint}<p id="{id}-hint" class="row-hint" data-testid="chain-hint">{chain.hint}</p>{/if}
{/snippet}

{#snippet timeNoteLine(text: string, testid: string)}
  <p class="row-hint" data-testid={testid}>{text}</p>
{/snippet}

<section class="settings-pane" class:folded aria-labelledby="ws-settings-title">
  <div class="settings-head">
    <div class="settings-title">
      {#if onfold}
        <button type="button" class="fold-toggle" aria-label={folded ? 'Show settings' : 'Hide settings'} title={folded ? 'Show settings' : 'Hide settings'} aria-controls="ws-settings-body" aria-expanded={!folded} onclick={() => onfold(!folded)}>
          <Icon name="chevright" size={14} />
        </button>
      {/if}
      <h2 id="ws-settings-title" class="ui-area-label">Settings</h2>
    </div>
    <div class="settings-head-end">
      <span class="settings-hint" hidden={folded} title="Drag a label left or right to change its value; arrow keys nudge (Shift ×10)">Drag labels to scrub</span>
      {#if oncopycli}
        <button
          id="ws-copy-cli"
          type="button"
          class="ui-btn ui-btn-sm ui-btn-icon"
          title="Copy these settings as a ziv CLI command"
          aria-label="Copy CLI command"
          onclick={oncopycli}
        ><Icon name="terminal" size={14} /></button>
      {/if}
    </div>
  </div>

  <!-- Folded, the rows stay in the page: their fields belong to the generate form. -->
  <div id="ws-settings-body" class="settings-scroll" hidden={folded}>
    <!-- On a phone the same content is the card above the settings chips (ImageToEditCard). -->
    {#if caps.isEdit && !layout.compact}
      <ImageToEditSection {busy} />
    {/if}

    {#if caps.showSourceVideo}
      <SourceVideoSection {context} {busy} guard={sourceGuard} />
    {/if}

    <!-- The Extend kind has no Images section: its track follows the source, as the phone's chips do. In Video it follows Images. -->
    {#if audioTrack.tab === 'extend'}
      <AudioTrackSection track={audioTrack} />
    {/if}

    {#if caps.showDimensions}
      <InspectorSection id="size" title="Size" summary={sizeSummary}>
        <InspectorRow label="Ratio" changed={isChanged('size')} onreset={() => resetRow('size')}>
          <div class="ui-segmented ui-segmented-sm ui-segmented-mono mini-seg" role="group" aria-label="Aspect ratio">
            {#each ratios as ratio (ratio)}
              <button type="button" aria-pressed={dimensionMode === 'ratio' && s.ratio === ratio} onclick={() => pickRatio(ratio)}>{ratio}</button>
            {/each}
          </div>
        </InspectorRow>
        <InspectorRow label="Resolution" changed={isChanged('size')} onreset={() => resetRow('size')}>
          <div class="ui-segmented ui-segmented-sm ui-segmented-mono mini-seg" role="group" aria-label="Resolution">
            {#each sizeOptions as size (size)}
              <button type="button" aria-pressed={dimensionMode === 'ratio' && s.size === size} aria-label="Resolution {size}" onclick={() => pickSize(size)}>{size.toUpperCase()}</button>
            {/each}
          </div>
        </InspectorRow>
        <InspectorRow label="W × H" forId="ws-width" changed={isChanged('size')} onreset={() => resetRow('size')}>
          <InspectorNumber id="ws-width" name={dimensionMode === 'custom' ? 'width' : undefined} ariaLabel="Width" value={shownWidth} {...dimensionSpec} stepper={false} onchange={(v) => setDimension('width', v)} />
          <span class="dim-times" aria-hidden="true">×</span>
          <InspectorNumber id="ws-height" name={dimensionMode === 'custom' ? 'height' : undefined} ariaLabel="Height" value={shownHeight} {...dimensionSpec} stepper={false} onchange={(v) => setDimension('height', v)} />
        </InspectorRow>
        {#if dimensionMode === 'ratio'}
          <input type="hidden" name="ratio" value={s.ratio}>
          <input type="hidden" name="size" value={s.size}>
        {/if}
      </InspectorSection>
    {/if}

    {#if caps.showVoice}
      <VoiceSection voice={audio.voice} model={audio.model} changed={isChanged('voice')} onreset={resetVoice} />
    {/if}

    {#if caps.offersDelivery && context.audio_settings}
      <DeliverySection vocabulary={context.audio_settings} recording={!caps.showDelivery} changed={isChanged('delivery')} onreset={() => resetRow('delivery')} />
    {/if}

    {#if caps.audioKind === 'music' && context.audio_settings && (caps.showTempo || caps.showKey || caps.showLength)}
      <MusicSection vocabulary={context.audio_settings} model={audio.model} shown={audio.shown} {busy} changed={isChanged} onreset={resetRow} />
    {/if}

    {#if caps.audioKind === 'sound' && context.audio_settings && (caps.showSoundType || caps.showLength)}
      <SoundSection vocabulary={context.audio_settings} model={audio.model} shown={audio.shown} {busy} changed={isChanged} onreset={resetRow} />
    {/if}

    <InspectorSection id="sampling" title="Sampling" summary={samplingSummary}>
      {#if caps.showRuns}
        <InspectorRow label="Batch size" forId="ws-runs" scrubber={scrubber(s.runs, SPEC.runs, (v) => draft.update('runs', v))} changed={isChanged('runs')} onreset={() => resetRow('runs')}>
          <InspectorNumber id="ws-runs" name="runs" value={s.runs} {...SPEC.runs} onchange={(v) => v !== null && draft.update('runs', v)} />
        </InspectorRow>
      {/if}
      {#if caps.showFrameCount}
        <InspectorRow label="Duration (s)" forId="ws-duration" scrubber={scrubber(shownSeconds, secondsSpec, setSeconds)} changed={isChanged('duration')} onreset={() => resetRow('duration')}>
          <InspectorNumber id="ws-duration" value={shownSeconds} {...secondsSpec} commitOnly onchange={setSeconds} />
          <span class="frame-count">{s.frameCount} frames</span>
          <input type="hidden" name="frames" value={s.frameCount}>
        </InspectorRow>
        <div aria-live="polite">
          {#if jobTime}{@render timeNoteLine(jobTime, 'clip-time-note')}{/if}
        </div>
        {@render chainRow('ws-chain', 'chain', newLongest, newLongestSpec, shownSeconds, false)}
        <div aria-live="polite">
          {@render chainHint('ws-chain')}
        </div>
      {/if}
      {#if caps.showExtendLength}
        <InspectorRow
          label="Extend by (s)"
          forId="ws-extend-seconds"
          scrubber={scrubber(shownExtendSeconds, extendSecondsSpec, setExtendSeconds, sourceFps === null)}
          changed={isChanged('extendLength')}
          onreset={() => resetRow('extendLength')}
        >
          <InspectorNumber id="ws-extend-seconds" value={shownExtendSeconds} {...extendSecondsSpec} disabled={sourceFps === null} title={sourceFps === null ? 'Choose a video to extend first.' : undefined} commitOnly onchange={setExtendSeconds} />
          <span class="frame-count" data-testid="extend-frames">{sourceFps !== null && s.extendFrames !== null ? `+${s.extendFrames} frames` : '—'}</span>
          {#if s.extendFrames !== null}<input type="hidden" name="extend_frames" value={s.extendFrames}>{/if}
        </InspectorRow>
        <InspectorRow label="Total">
          <span class="extend-total" data-testid="extend-total">{extendLength ? `${extendLength.seconds.toFixed(2)} s · ${extendLength.frames} frames` : '—'}</span>
        </InspectorRow>
        <div aria-live="polite">
          {#if jobTime}{@render timeNoteLine(jobTime, 'extend-time-note')}{/if}
        </div>
        {@render chainRow('ws-extend-chain', 'extendChain', extendLongest, extendSecondsSpec, shownExtendSeconds, sourceFps === null)}
        <div aria-live="polite">
          {@render chainHint('ws-extend-chain')}
        </div>
      {/if}
      {#if caps.showSteps}
        <InspectorRow label="Steps" forId="ws-steps" scrubber={scrubber(s.steps, stepsRange, setSteps)} changed={isChanged('steps')} onreset={() => resetRow('steps')}>
          <InspectorNumber id="ws-steps" name="steps" value={s.steps} {...stepsRange} onchange={(v) => v !== null && setSteps(v)} />
          <input class="mini-range ui-range" type="range" tabindex="-1" aria-hidden="true" {...stepsRange} value={s.steps} style:--fill={rangeFill(s.steps, stepsRange)} oninput={(e) => setSteps(Number(e.currentTarget.value))}>
        </InspectorRow>
      {/if}
      {#if caps.showGuidance}
        <InspectorRow label="Guidance" forId="ws-guidance" scrubber={scrubber(s.guidance, SPEC.guidance, (v) => draft.update('guidance', v))} changed={isChanged('guidance')} onreset={() => resetRow('guidance')}>
          <InspectorNumber id="ws-guidance" name="guidance" value={s.guidance} {...SPEC.guidance} onchange={(v) => v !== null && draft.update('guidance', v)} />
          <input class="mini-range ui-range" type="range" tabindex="-1" aria-hidden="true" {...SPEC.guidance} value={s.guidance} style:--fill={rangeFill(s.guidance, SPEC.guidance)} oninput={(e) => draft.update('guidance', Number(e.currentTarget.value))}>
        </InspectorRow>
      {/if}
      {#if caps.showSeed}
        <InspectorRow label="Seed" forId="ws-seed" changed={isChanged('seed')} onreset={() => resetRow('seed')}>
          <InspectorNumber id="ws-seed" name="seed" value={s.seed} {...SPEC.seed} nullable placeholder="Random each run" stepper={false} onchange={(v) => draft.update('seed', v)} />
          <button
            type="button"
            class="ui-btn ui-btn-row"
            aria-pressed={s.seed !== null}
            aria-label={s.seed !== null ? 'Unlock seed (random each run)' : 'Lock seed (reuse it every run)'}
            title={s.seed !== null ? 'Seed locked: click for a random seed each run' : 'Random each run: click to lock'}
            onclick={toggleSeedLock}
          ><Icon name={s.seed !== null ? 'lock' : 'unlock'} size={14} /></button>
          <button type="button" class="ui-btn ui-btn-row" aria-label="Pick a new random seed" title="New random seed" onclick={() => draft.update('seed', randomSeed())}>
            <Icon name="dice" size={14} />
          </button>
        </InspectorRow>
      {/if}
      {#if caps.showScheduler}
        <InspectorRow label="Scheduler" forId="ws-scheduler" changed={isChanged('scheduler')} onreset={() => resetRow('scheduler')}>
          <Select
            id="ws-scheduler"
            name="scheduler"
            variant="bare"
            class="flex-1"
            triggerClass="inspector-select"
            label="Scheduler"
            value={s.scheduler ?? ''}
            options={[{ value: '', label: 'Auto (model default)' }, ...context.scheduler_options.map((option) => ({ value: option, label: option }))]}
            onchange={(v) => draft.update('scheduler', v || null)}
          />
        </InspectorRow>
      {/if}
      {#if caps.supportsFirstSigma}
        <InspectorRow label="First sigma" forId="ws-first-sigma" scrubber={scrubber(s.firstSigma, SPEC.firstSigma, (v) => draft.update('firstSigma', v))} changed={isChanged('firstSigma')} onreset={() => resetRow('firstSigma')}>
          <InspectorNumber id="ws-first-sigma" value={s.firstSigma} {...SPEC.firstSigma} nullable placeholder="1.004" onchange={(v) => draft.update('firstSigma', v)} />
          {#if s.firstSigma !== null}
            <input type="hidden" name="first_sigma" value={String(s.firstSigma)}>
          {/if}
        </InspectorRow>
        <p class="row-hint">Best-effort: a smaller first-step sigma may reduce the grey "blocked by safety filter" frame. Not guaranteed.</p>
      {/if}
    </InspectorSection>

    <ImagesSection {context} {images} {busy} />

    {#if audioTrack.tab !== 'extend'}
      <AudioTrackSection track={audioTrack} />
    {/if}

    {#if showPostprocess}
      <InspectorSection id="postprocess" title="Post-processing" summary={postprocessOn ? `${postprocessOn} on` : 'Off'} active={postprocessOn > 0}>
        {#if caps.showPostprocessSharpen}
          <InspectorRow
            label="Sharpen"
            forId="ws-pp-sharpen-amount"
            scrubber={scrubber(s.postprocessSharpenAmount, SPEC.sharpen, (v) => draft.update('postprocessSharpenAmount', v), !s.postprocessSharpenEnabled)}
            changed={isChanged('sharpen')}
            onreset={() => resetRow('sharpen')}
          >
            <Toggle id="ws-pp-sharpen" ariaLabel="Sharpen" checked={s.postprocessSharpenEnabled} disabled={busy} onchange={(e) => draft.update('postprocessSharpenEnabled', (e.currentTarget as HTMLInputElement).checked)} />
            <InspectorNumber id="ws-pp-sharpen-amount" ariaLabel="Sharpen amount" value={s.postprocessSharpenAmount} {...SPEC.sharpen} nullable placeholder="auto" disabled={!s.postprocessSharpenEnabled} onchange={(v) => draft.update('postprocessSharpenAmount', v)} />
          </InspectorRow>
          <input type="hidden" name="sharpen_enabled" value={s.postprocessSharpenEnabled ? 'true' : 'false'}>
          {#if s.postprocessSharpenEnabled && s.postprocessSharpenAmount !== null}
            <input type="hidden" name="sharpen_amount" value={String(s.postprocessSharpenAmount)}>
          {/if}
        {/if}
        {#if caps.showPostprocessContrast}
          <InspectorRow
            label="Contrast"
            forId="ws-pp-contrast-amount"
            scrubber={scrubber(s.postprocessContrastAmount, SPEC.contrast, (v) => draft.update('postprocessContrastAmount', v), !s.postprocessContrastEnabled)}
            changed={isChanged('contrast')}
            onreset={() => resetRow('contrast')}
          >
            <Toggle id="ws-pp-contrast" ariaLabel="Contrast" checked={s.postprocessContrastEnabled} disabled={busy} onchange={(e) => draft.update('postprocessContrastEnabled', (e.currentTarget as HTMLInputElement).checked)} />
            <InspectorNumber id="ws-pp-contrast-amount" ariaLabel="Contrast amount" value={s.postprocessContrastAmount} {...SPEC.contrast} disabled={!s.postprocessContrastEnabled} onchange={(v) => v !== null && draft.update('postprocessContrastAmount', v)} />
          </InspectorRow>
          <input type="hidden" name="contrast_enabled" value={s.postprocessContrastEnabled ? 'true' : 'false'}>
          {#if s.postprocessContrastEnabled}
            <input type="hidden" name="contrast_amount" value={String(s.postprocessContrastAmount)}>
          {/if}
        {/if}
        {#if caps.showPostprocessSaturation}
          <InspectorRow
            label="Saturation"
            forId="ws-pp-saturation-amount"
            scrubber={scrubber(s.postprocessSaturationAmount, SPEC.saturation, (v) => draft.update('postprocessSaturationAmount', v), !s.postprocessSaturationEnabled)}
            changed={isChanged('saturation')}
            onreset={() => resetRow('saturation')}
          >
            <Toggle id="ws-pp-saturation" ariaLabel="Saturation" checked={s.postprocessSaturationEnabled} disabled={busy} onchange={(e) => draft.update('postprocessSaturationEnabled', (e.currentTarget as HTMLInputElement).checked)} />
            <InspectorNumber id="ws-pp-saturation-amount" ariaLabel="Saturation amount" value={s.postprocessSaturationAmount} {...SPEC.saturation} disabled={!s.postprocessSaturationEnabled} onchange={(v) => v !== null && draft.update('postprocessSaturationAmount', v)} />
          </InspectorRow>
          <input type="hidden" name="saturation_enabled" value={s.postprocessSaturationEnabled ? 'true' : 'false'}>
          {#if s.postprocessSaturationEnabled}
            <input type="hidden" name="saturation_amount" value={String(s.postprocessSaturationAmount)}>
          {/if}
        {/if}
        {#if caps.showPostprocessTransparent}
          <!-- The row says "Transparent" because the label column is narrow; the switch keeps the full name. -->
          <InspectorRow label="Transparent" forId="ws-pp-transparent" changed={isChanged('transparent')} onreset={() => resetRow('transparent')}>
            <Toggle id="ws-pp-transparent" ariaLabel="Transparent background" checked={s.postprocessTransparent} disabled={busy} onchange={(e) => draft.update('postprocessTransparent', (e.currentTarget as HTMLInputElement).checked)} />
            <LicenceMark licences={context.matte_licences ?? []} label="Non-commercial" testId="transparent-terms" class="terms-badge" />
          </InspectorRow>
          <input type="hidden" name="transparent" value={s.postprocessTransparent ? 'true' : 'false'}>
        {/if}
      </InspectorSection>
    {/if}

    {#if caps.showImageUpscale}
      <InspectorSection id="upscale" title="Upscale" summary={upscaleSummary} active={s.upscaleEnabled}>
        <InspectorRow label="Upscale" changed={isChanged('upscale')} onreset={() => resetRow('upscale')}>
          <Toggle id="ws-upscale-enabled" ariaLabel="Enable upscale" checked={s.upscaleEnabled} disabled={busy} onchange={(e) => draft.update('upscaleEnabled', (e.currentTarget as HTMLInputElement).checked)} />
          <div class="ui-segmented ui-segmented-sm ui-segmented-mono mini-seg factor" role="group" aria-label="Upscale factor">
            {#each [2, 4] as factor (factor)}
              <button type="button" aria-pressed={s.upscaleFactor === factor} disabled={!s.upscaleEnabled} onclick={() => draft.update('upscaleFactor', factor)}>{factor}×</button>
            {/each}
          </div>
          {#if s.upscaleEnabled}
            <input type="hidden" name="upscale" value={String(s.upscaleFactor)}>
          {/if}
        </InspectorRow>
        {#if s.upscaleEnabled}
          {#if caps.showUpscaleReview}
            <InspectorRow sub label="Review" changed={isChanged('upscaleReview')} onreset={() => resetRow('upscaleReview')}>
              <Toggle
                id="ws-upscale-review"
                ariaLabel="Review before upscaling"
                title="Pauses after the small render. Approve to upscale it or Discard to skip it."
                checked={s.upscaleReview}
                disabled={busy}
                onchange={(e) => draft.update('upscaleReview', (e.currentTarget as HTMLInputElement).checked)}
              />
              {#if s.upscaleReview}
                <input type="hidden" name="review" value="true">
              {/if}
            </InspectorRow>
          {/if}
          {#if caps.showUpscaleDenoise}
            <InspectorRow sub label="Denoise" forId="ws-upscale-denoise" scrubber={scrubber(s.upscaleDenoise, SPEC.upscaleDenoise, (v) => draft.update('upscaleDenoise', v))} changed={isChanged('upscaleDenoise')} onreset={() => resetRow('upscaleDenoise')}>
              <InspectorNumber id="ws-upscale-denoise" name="upscale_denoise" value={s.upscaleDenoise} {...SPEC.upscaleDenoise} nullable placeholder="auto" onchange={(v) => draft.update('upscaleDenoise', v)} />
            </InspectorRow>
          {/if}
          {#if caps.showUpscaleSteps}
            <InspectorRow sub label="Steps" forId="ws-upscale-steps" scrubber={scrubber(s.upscaleSteps, SPEC.upscaleSteps, (v) => draft.update('upscaleSteps', v))} changed={isChanged('upscaleSteps')} onreset={() => resetRow('upscaleSteps')}>
              <InspectorNumber id="ws-upscale-steps" name="upscale_steps" value={s.upscaleSteps} {...SPEC.upscaleSteps} nullable placeholder="auto" onchange={(v) => draft.update('upscaleSteps', v)} />
            </InspectorRow>
          {/if}
          {#if caps.showUpscaleGuidance}
            <InspectorRow sub label="Guidance" forId="ws-upscale-guidance" scrubber={scrubber(s.upscaleGuidance, SPEC.upscaleGuidance, (v) => draft.update('upscaleGuidance', v))} changed={isChanged('upscaleGuidance')} onreset={() => resetRow('upscaleGuidance')}>
              <InspectorNumber id="ws-upscale-guidance" name="upscale_guidance" value={s.upscaleGuidance} {...SPEC.upscaleGuidance} nullable placeholder="auto" onchange={(v) => draft.update('upscaleGuidance', v)} />
            </InspectorRow>
          {/if}
          {#if caps.showUpscaleSharpen}
            <InspectorRow sub label="Sharpen" changed={isChanged('upscaleSharpen')} onreset={() => resetRow('upscaleSharpen')}>
              <Toggle id="ws-upscale-sharpen" ariaLabel="Upscale sharpen" checked={s.upscaleSharpen} disabled={busy} onchange={(e) => draft.update('upscaleSharpen', (e.currentTarget as HTMLInputElement).checked)} />
              <input type="hidden" name="upscale_sharpen" value={s.upscaleSharpen ? 'true' : 'false'}>
            </InspectorRow>
          {/if}
        {/if}
      </InspectorSection>
    {/if}

    {#if showVideo}
      <InspectorSection id="video" title="Video" summary={videoSummary} active={videoSummary !== 'Off'}>
        {#if caps.showAudio}
          <InspectorRow label="Audio" changed={isChanged('audio')} onreset={() => resetRow('audio')}>
            <!-- A silent source gives a silent clip; the preference is kept and audio=false is what gets submitted. -->
            <Toggle
              id="ws-audio"
              name="audio"
              ariaLabel={silentSource ? 'Audio (the source has no audio)' : 'Audio'}
              title={silentSource ? 'Source has no audio' : undefined}
              checked={s.audio && !silentSource}
              disabled={silentSource}
              onchange={(e) => draft.update('audio', (e.currentTarget as HTMLInputElement).checked)}
            />
            {#if silentSource}<span class="frame-count">Source has no audio</span>{/if}
            <input type="hidden" name="audio" value="false">
          </InspectorRow>
        {/if}
        {#if caps.showLowMemory}
          <InspectorRow label="Low memory" changed={isChanged('lowMemory')} onreset={() => resetRow('lowMemory')}>
            <Toggle id="ws-low-memory" name="low_memory" ariaLabel="Low memory mode" checked={s.lowMemory} onchange={(e) => draft.update('lowMemory', (e.currentTarget as HTMLInputElement).checked)} />
            <input type="hidden" name="low_memory" value="false">
          </InspectorRow>
        {/if}
        {#if caps.showVideoUpscale}
          <InspectorRow label="Upscale" changed={isChanged('videoUpscale')} onreset={() => resetRow('videoUpscale')}>
            <Toggle id="ws-video-upscale" ariaLabel="Video upscale" checked={s.videoUpscaleEnabled} disabled={busy} onchange={(e) => draft.update('videoUpscaleEnabled', (e.currentTarget as HTMLInputElement).checked)} />
            {#if s.videoUpscaleEnabled}
              {#if caps.showVideoUpscaleFactor}
                <Select
                  id="ws-video-upscale-factor"
                  variant="bare"
                  class="factor"
                  triggerClass="inspector-select"
                  ariaLabel="Video upscale factor"
                  value={String(s.videoUpscaleFactor)}
                  options={[{ value: '2', label: '2×' }]}
                  onchange={(v) => draft.update('videoUpscaleFactor', Number(v))}
                />
              {/if}
              <input type="hidden" name="upscale" value={String(s.videoUpscaleFactor)}>
              <input type="hidden" name="video_upscale_factor" value={String(s.videoUpscaleFactor)}>
            {/if}
          </InspectorRow>
          {#if s.videoUpscaleEnabled && caps.showVideoUpscaleReview}
            <InspectorRow sub label="Review" changed={isChanged('videoUpscaleReview')} onreset={() => resetRow('videoUpscaleReview')}>
              <Toggle
                id="ws-video-upscale-review"
                ariaLabel="Review before upscaling"
                title="Pauses after the small render. Approve to upscale it or Discard to skip it. Sound may change slightly after upscaling."
                checked={s.videoUpscaleReview}
                disabled={busy}
                onchange={(e) => draft.update('videoUpscaleReview', (e.currentTarget as HTMLInputElement).checked)}
              />
              {#if s.videoUpscaleReview}
                <input type="hidden" name="review" value="true">
              {/if}
            </InspectorRow>
          {/if}
        {/if}
      </InspectorSection>
    {/if}
  </div>

  <div class="ui-pane-footer settings-footer">
    <div aria-live="polite">
      {#if partsNote}<p id="ws-parts-note" class="ui-help parts-note" data-testid="parts-note">{partsNote}</p>{/if}
    </div>
    {#if jobsActive}
      <p id="ws-busy-note" class="ui-alert ui-alert-info footer-note">
        A job is running. New runs join the queue.
      </p>
    {/if}
    {#if generateReason}
      <p id="ws-generate-reason" class="ui-alert ui-alert-warning footer-note">{generateReason}</p>
    {/if}
    {#if block.failures.length > 0}
      {@const failedItem = chipDownload(block.failures[0].name, context.loras, downloadStore.items, downloadStore.unlisted)}
      <p class="ui-alert ui-alert-error footer-note" role="alert" data-testid="lora-failure">
        <Icon name="alert" size={14} /><span class="min-w-0 flex-1 break-words">{failureText(block.failures[0])}{block.failures.length > 1 ? ` (${block.failures.length - 1} more)` : ''}</span>
        {#if failedItem.state === 'failed'}<button type="button" class="ui-btn ui-btn-sm" onclick={() => void downloadStore.retryLora(failedItem.item)}>Retry</button>{/if}
      </p>
    {/if}
    {#if submitError}
      <p class="ui-alert ui-alert-error footer-note" role="alert" data-testid="generate-error">
        <Icon name="alert" size={14} /><span class="min-w-0 break-words">{submitError}</span>
      </p>
    {/if}
    <ActionBar>
      <button
        id="ws-reset"
        type="button"
        disabled={busy}
        onclick={resetAll}
        title={audio.active ? 'Put back the Audio tab\'s tempo, key, type, length, voice, batch and seed (keeps the kind, the models and the text)' : 'Reset settings and images to model defaults (keeps model, LoRAs, quantization and prompt)'}
        aria-label="Reset settings"
        class="ui-btn"
      >
        <Icon name="reset" size={14} />Reset
        {#if changedRows > 0}<span class="reset-count" data-testid="changed-count">{changedRows}</span>{/if}
      </button>
      {#if submit}
        <button
          id="ws-submit"
          type="submit"
          disabled={submitDisabled}
          aria-describedby={[generateReason ? 'ws-generate-reason' : null, partsNote ? 'ws-parts-note' : null].filter(Boolean).join(' ') || undefined}
          aria-label={waitFull ?? undefined}
          title={waitFull ?? undefined}
          class="ui-btn ui-btn-primary ui-btn-main"
          class:ui-btn-wait={block.waiting !== null}
          style:--p={block.waiting ? `${block.waiting.percent ?? 0}%` : undefined}
        >
          {#if block.waiting}
            <WaitingLabel waiting={block.waiting} />
          {:else}
            <Icon name="bolt" size={16} />
            <span>{busy ? 'Submitting…' : jobsActive ? 'Add to queue' : 'Generate'}</span>
            <kbd>⌘↵</kbd>
          {/if}
        </button>
      {:else}
        <button type="button" class="ui-btn ui-btn-main" onclick={ondone}>Done</button>
      {/if}
    </ActionBar>
  </div>
</section>

<style>
  .settings-pane { display: flex; flex: 1; min-height: 0; flex-direction: column; }
  .settings-head { display: flex; flex: none; align-items: center; justify-content: space-between; gap: 8px; padding: 10px 12px 8px; border-bottom: 1px solid var(--color-border-subtle); }
  .settings-head-end { display: flex; align-items: center; gap: 6px; }
  .settings-title { display: flex; align-items: center; gap: 6px; }
  .fold-toggle { display: grid; place-items: center; width: 24px; height: 24px; margin-left: -4px; border-radius: 4px; color: var(--color-text-muted); }
  @media (hover: hover) { .fold-toggle:hover { background: var(--color-bg-surface-hover); color: var(--color-text-primary); } }
  .fold-toggle[aria-expanded='true'] :global(svg) { transform: rotate(90deg); }
  /* Folded: the head and the footer only, and Compose takes the height. */
  .settings-pane.folded { flex: none; }
  .settings-hint { font-size: var(--text-meta); color: var(--color-text-muted); }
  /* Touch: no scrubbing to hint at. */
  @media (pointer: coarse) {
    .settings-hint { display: none; }
    .mini-range { width: 72px; }
  }
  .settings-scroll { flex: 1; min-height: 0; overflow-y: auto; }

  /* The Non-commercial badge sits after the switch: 8px from it, and a 32px tap target in a touch row. */
  .settings-pane :global(.terms-badge) { margin-left: 4px; }
  @media (pointer: coarse) { .settings-pane :global(.terms-badge) { padding-block: 7px; } }

  /* Presets fill the value column; each option takes an equal share. */
  .mini-seg { display: flex; flex: 1; }
  .mini-seg.factor { flex: none; width: 90px; }
  .mini-seg > button { flex: 1; min-width: 0; padding: 0 2px; }
  .mini-range { flex: none; width: 90px; }
  .frame-count { flex: none; font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); white-space: nowrap; }
  .dim-times { font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); }

  .settings-pane :global(.inspector-select) { height: 24px; padding: 0 6px; border: 1px solid transparent; border-radius: 4px; background: transparent; font-size: var(--text-ui); color: var(--color-text-primary); }
  .settings-pane :global(.ui-select.factor) { flex: none; width: 70px; }
  @media (hover: hover) { .settings-pane :global(.inspector-select:hover) { background: var(--color-bg-surface-hover); } }
  .settings-pane :global(.inspector-select:focus-visible), .settings-pane :global(.inspector-select[aria-expanded='true']) { outline: 2px solid var(--color-primary-main); outline-offset: 2px; background: var(--color-bg-surface); }
  /* Touch: selects fill like the steppers beside them. After the base rule, so it wins. */
  @media (pointer: coarse) {
    .settings-pane :global(.inspector-select) { height: 32px; padding: 0 8px; background: var(--color-bg-surface-hover); font-size: 14px; }
  }
  .chain-value { margin-left: 4px; }
  .chain-value.accent { color: var(--color-primary-main); }
  .dim { opacity: 0.5; }
  .extend-total { font-family: var(--font-mono); font-size: var(--text-ui); color: var(--color-text-secondary); }

  .settings-footer { flex: none; padding: 10px 12px; }
  .footer-note { margin-bottom: 8px; }
  .parts-note { margin: 0 0 8px; padding: 0 2px; }
  .reset-count { font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-primary-main); }
</style>
