<script lang="ts">
  import { Icon, InspectorNumber, Spinner, Toggle } from '$lib/components/atoms';
  import { LicenceMark, ModelStatusBadges, PathBrowser, PathInput, Segmented, Select } from '$lib/components/molecules';
  import { fileName } from '$lib/components/molecules/assetDetails';
  import { defaultsFor, draft, extendStepFor, maxStepsFor, offeredSizes, snapSteps, stepOptionsFor, videoTimingFor } from '$lib/state/draft.svelte';
  import { downloadStatusText } from '$lib/state/downloadProgress';
  import { downloadStore } from '$lib/state/downloads.svelte';
  import { galleryStore } from '$lib/state/gallery.svelte';
  import { memoryCheck } from '$lib/state/memoryCheck.svelte';
  import { clipTime as clipTimeText } from '$lib/state/clipTime';
  import { chainPlanFor } from '$lib/state/videoParts';
  import { lowMemoryLevelKey, quantLevelKey } from '$lib/state/memoryEstimate';
  import { addLoraChip, removeLoraChip } from '$lib/state/loraActions';
  import { chipDownload } from '$lib/state/loraDownloads';
  import { familyLabel, formatLoraString, groupLorasForModel, loraLabel, modelLoraFamily, parseLoraString, recentLoraNames } from '$lib/state/loras';
  import { extendGuard, extendSourceFacts, extendSourceUsable } from '$lib/state/extend';
  import { extendCutView, extendCuttable } from '$lib/state/extendCut';
  import { extendInspection } from '$lib/state/extendInspection.svelte';
  import { durationSpec, extendFramesFromSeconds, framesToSeconds, longestPartView, roundSeconds, secondsToFrames } from '$lib/state/videoDuration';
  import type { ModelOption, WorkspaceContext } from '$lib/types';
  import { workspaceCapabilities } from './capabilities';
  import { chipKeys, settingChanged } from './settingRows';
  import { randomSeed } from './seed';
  import { SPEC, stepsSpec } from './settingsSpec';
  import { rangeFill } from '$lib/format';
  import ExtendCutBar from './ExtendCutBar.svelte';
  import ExtendSourceThumb from './ExtendSourceThumb.svelte';
  import SourceVideoFeedback from './SourceVideoFeedback.svelte';
  import { pushEscapeLayer } from '$lib/actions/escapeStack';
  import { sheetDrag } from '$lib/actions/sheetDrag';
  import { fly } from 'svelte/transition';
  import AudioTrackPopover from './AudioTrackPopover.svelte';
  import type { AudioTrackView } from './audioTrackView';
  import { AUDIO_KIND_INFO, IMAGE_KIND_INFO, VIDEO_KIND_INFO, type KindChoice } from './kindInfo';
  import type { AudioView } from './audioView';
  import type { AudioWorkflow, ImageKind, VideoKind } from '$lib/types';
  import VoicePopover from './VoicePopover.svelte';
  import DeliveryControls from './DeliveryControls.svelte';
  import FilledMark from './FilledMark.svelte';
  import { markedFields } from '$lib/state/audioFill';
  import { availableKinds, clampSeconds, musicSecondsShown, secondsRange, settleMusicSeconds } from '$lib/state/audioDraft';
  import { autoSecondsText, autoSoundSeconds, soundTypeLabel } from '$lib/state/soundSettings';
  import { keyOptions } from '$lib/state/musicSettings';
  import { IMAGE_KINDS, videoKinds } from '$lib/state/workspaceTab';
  import ImagesPopover from './ImagesPopover.svelte';
  import type { ImagesView } from './imagesView';
  import type { ChipKey } from './settingsChips';

  interface Props {
    key: ChipKey;
    context: WorkspaceContext;
    busy: boolean;
    /** The images view of the open tab, computed once by the Workspace. */
    images: ImagesView;
    /** The audio track view of the open tab, computed once by the Workspace. */
    audioTrack: AudioTrackView;
    /** The Audio tab's view of the open kind, computed once by the Workspace. */
    audio: AudioView;
    /** The models the workflow can use, with their status. */
    models: ModelOption[];
    /** Quantization choices for the model, or null when it has none. */
    quantizeOptions: number[] | null;
    lastSeed: number | null;
    /** Pick a model: the page re-hydrates the defaults for it. */
    onModelChange: (model: string) => void;
    onclose: () => void;
    /** Open Discover LoRAs (the popover closes first). */
    ondiscover?: () => void;
  }

  let { key, context, busy, images, audioTrack, audio, models, quantizeOptions, lastSeed, onModelChange, onclose, ondiscover }: Props = $props();

  /** The body scrolled under the top strip, which then gets its frosted backing. */
  let scrolled = $state(false);
  const s = $derived(draft.state);
  /** The music fields Describe it wrote that are still as written. */
  const marked = $derived(markedFields(s, 'music'));
  const caps = $derived(workspaceCapabilities(context, s));
  const defaults = $derived(defaultsFor(context, s, draft.extendSource));
  const TITLES: Record<ChipKey, string> = {
    seconds: 'Clip length', extendSeconds: 'Extend by', steps: 'Steps', guidance: 'Guidance', seed: 'Seed', runs: 'Batch size',
    source: 'Source video', images: 'Images', track: 'Audio track', size: 'Size', audio: 'Video', loras: 'LoRAs', upscale: 'Upscale', transparent: 'Transparent background', model: 'Model',
    kind: 'Kind', voice: 'Voice', delivery: 'Delivery', length: 'Length', tempo: 'Tempo', key: 'Key', soundType: 'Type',
    // The Preset chip opens the preset menu, never a popover; the entry only completes the record.
    preset: 'Preset',
  };
  /** The settings a popover's Reset puts back: those of its chip's rows in `SETTING_ROWS`; none for the ones that have no default (model, LoRAs, files). */
  const resetKeys = $derived(chipKeys(key, caps, s));
  const canReset = $derived(resetKeys.some((k) => settingChanged(k, s, defaults)));

  function reset(): void {
    // The voice's recording is held outside the draft, with the speaker's tick: clearing them goes through the store.
    if (key === 'voice') draft.setVoice(null);
    draft.patch(Object.fromEntries(resetKeys.map((k) => [k, defaults[k]])));
  }

  // Escape closes, as it does every other overlay, unless a dialog opened over the popover is the innermost one.
  $effect(() => pushEscapeLayer(() => onclose()));

  // --- Size ---
  const ratios = $derived(caps.isImageMode ? context.image_ratios : context.video_ratios);
  const sizeOptions = $derived(offeredSizes(context, s.workflow, s.model, s.ratio));
  const presetDims = $derived<[number, number]>(
    (caps.isImageMode ? context.image_size_dimensions : (context.video_size_dimensions ?? {}))[s.ratio]?.[s.size] ?? [s.width, s.height]
  );
  const shownWidth = $derived(s.dimensionMode === 'custom' ? s.width : presetDims[0]);
  const shownHeight = $derived(s.dimensionMode === 'custom' ? s.height : presetDims[1]);
  const dimensionSpec = $derived({ step: caps.dimensionStep, min: caps.dimensionMin, max: caps.dimensionMax ?? undefined });
  const SIZE_NAMES: Record<string, string> = { s: 'Small', m: 'Medium', l: 'Large', xl: 'Extra large' };

  function pickRatio(ratio: string): void {
    const valid = offeredSizes(context, s.workflow, s.model, ratio);
    draft.patch({ ratio, dimensionMode: 'ratio', ...(valid.includes(s.size) ? {} : { size: valid[0] ?? '' }) });
  }

  function setDimension(dim: 'width' | 'height', value: number | null): void {
    if (value === null) return;
    draft.patch({ width: shownWidth, height: shownHeight, [dim]: value, dimensionMode: 'custom' });
  }

  // --- Length ---
  const timing = $derived(videoTimingFor(context, s.model));
  const secondsSpec = $derived(durationSpec(timing.fps, timing.frameRule));
  const shownSeconds = $derived(roundSeconds(framesToSeconds(s.frameCount, timing.fps)));
  function setSeconds(seconds: number | null): void {
    if (seconds !== null) draft.update('frameCount', secondsToFrames(seconds, timing.fps, timing.frameRule));
  }

  // --- Length of a sound, or of a song on a model that sets it ---
  const lengthRange = $derived(secondsRange(audio.model));
  const lengthValue = $derived(caps.audioKind === 'music' ? (musicSecondsShown(s.musicSeconds, audio.model) ?? 0) : s.audioSeconds);
  const kindChoice = $derived<KindChoice>(
    caps.isAudio
      ? { kinds: availableKinds(context), info: AUDIO_KIND_INFO, value: s.workflow, pick: (kind) => draft.setAudioKind(kind as AudioWorkflow, context) }
      : caps.isImageMode
        ? { kinds: IMAGE_KINDS, info: IMAGE_KIND_INFO, value: caps.isEdit ? 'edit' : 'new', pick: (kind) => draft.setKind('image', kind as ImageKind, context) }
        : { kinds: videoKinds(context.workflow_contract.values), info: VIDEO_KIND_INFO, value: s.workflow === 'extend' ? 'extend' : 'new', pick: (kind) => draft.setKind('video', kind as VideoKind, context) },
  );

  // A sound's length is blank on Auto: the field shows what the type will use, and typing or sliding locks a number.
  const autoLength = $derived(caps.audioKind === 'sound' && context.audio_settings ? autoSoundSeconds(s.soundType, context.audio_settings) : null);
  const lockedLength = $derived(s.audioSeconds > 0 ? s.audioSeconds : null);

  function setLength(seconds: number | null): void {
    if (caps.audioKind === 'music') {
      if (seconds !== null) draft.update('musicSeconds', settleMusicSeconds(seconds, audio.model));
    } else draft.update('audioSeconds', seconds === null ? 0 : clampSeconds(seconds, audio.model));
  }

  // --- Tempo and Key of a song ---
  const vocabulary = $derived(context.audio_settings);
  const tempoSpec = $derived(vocabulary ? { step: 1, min: vocabulary.tempo.min, max: vocabulary.tempo.max } : null);
  const keySelect = $derived(keyOptions(vocabulary));

  // --- Steps: a model that offers only some counts (4 or 8) steps between them ---
  const stepOptions = $derived(caps.isImageMode ? null : stepOptionsFor(context, s.model));
  const maxSteps = $derived(caps.isImageMode ? null : maxStepsFor(context, s.workflow, s.model));
  const stepsRange = $derived(stepsSpec(stepOptions, maxSteps));

  function setSteps(steps: number): void {
    draft.update('steps', stepOptions ? snapSteps(steps, stepOptions) : maxSteps !== null ? Math.min(steps, maxSteps) : steps);
  }

  // --- Extend ---
  const info = $derived(draft.extendSource);
  const sourceFps = $derived(info?.fps ?? null);
  const extendStep = $derived(extendStepFor(context, s.model));
  const extendSecondsSpec = $derived(sourceFps ? durationSpec(sourceFps, { alignment: extendStep }) : { step: 0.1, min: 0.1 });
  const shownExtendSeconds = $derived(sourceFps && s.extendFrames !== null ? roundSeconds(s.extendFrames / sourceFps) : null);
  // The finished clip is the frames the continued clip keeps plus the new ones.
  const extendLength = $derived(info && s.extendFrames !== null ? (extendCutView(info, s.extendFrom, s.extendFrames)?.total ?? null) : null);
  const sourceGuard = $derived(extendGuard(s, info, extendInspection.statusFor(s.extendSourcePath)));

  function setExtendSeconds(seconds: number | null): void {
    if (seconds !== null && sourceFps) draft.update('extendFrames', extendFramesFromSeconds(seconds, sourceFps, extendStep));
  }

  // Auto chain's plan for the job as set. A job made in parts shows no time line under the length.
  const chain = $derived(chainPlanFor(memoryCheck.answer, s, caps));
  // The estimated time of the clip or the extension, from the memory answer for the job as set up (MiniMax H3 only).
  // The previous model's estimate is not shown while the new answer is on its way.
  const jobTime = $derived(chain.chaining ? null : clipTimeText(memoryCheck.pending ? null : memoryCheck.answer));

  // Longest part: the typed seconds are kept as typed (two decimals); the field shows the cap they stand for, in whole Extend steps,
  // at the model's frame rate for a New clip and the source's for an Extend, with the Extend by field's bounds.
  const longest = $derived(longestPartView(s.longestPart, s.workflow === 'extend' ? sourceFps : timing.fps, extendStep));
  const longestSpec = $derived(s.workflow === 'extend' ? extendSecondsSpec : durationSpec(timing.fps, { alignment: extendStep }));
  const longestNudgeFrom = $derived((s.workflow === 'extend' ? shownExtendSeconds : shownSeconds) ?? undefined);
  function setLongestPart(seconds: number | null): void {
    draft.update('longestPart', seconds === null ? null : roundSeconds(seconds));
  }

  // --- Seed ---
  const latestSeed = $derived(galleryStore.allRecent[0]?.seed ?? null);

  // --- LoRAs ---
  const loraOptions = $derived(context.loras);
  const loraChips = $derived(parseLoraString(s.loraString, loraOptions));
  const addable = $derived(loraOptions.filter((lora) => !loraChips.some((chip) => chip.name === lora.name)));
  // The LoRAs that fit the model lead; the rest fold under "Other models", open from the start only when nothing else is offered.
  const loraModel = $derived(modelLoraFamily(context, s.model));
  const loraGroups = $derived(groupLorasForModel(addable, loraModel, recentLoraNames(galleryStore.allRecent, loraModel?.family ?? null, loraOptions)));
  let otherToggled = $state<boolean | null>(null);
  const otherOpen = $derived(otherToggled ?? loraGroups.main.length === 0);
  $effect(() => {
    void key;
    otherToggled = null;
  });

  function addLora(name: string): void {
    addLoraChip(loraChips, name, 1.0);
  }

  function setLoraWeight(name: string, weight: number | null): void {
    if (weight === null) return;
    draft.update('loraString', formatLoraString(loraChips.map((chip) => (chip.name === name ? { name, weight } : chip))));
  }

  // --- Images ---
  // The popover holds the section's groups; when the model can use no image (or the kind is Extend) it has nothing to show.
  const imagesVisible = $derived(images.visible);
  $effect(() => {
    if (key === 'images' && !imagesVisible) onclose();
  });
  // --- Audio track ---
  // The popover holds the section's rows; on a model that follows no track (or in Image) it has nothing to show.
  $effect(() => {
    if (key === 'track' && !audioTrack.visible) onclose();
  });
  // --- Voice ---
  // The popover holds the section's rows; on a model that cannot follow a recording it has nothing to show.
  $effect(() => {
    if (key === 'voice' && !caps.showVoice) onclose();
  });
  // --- Delivery ---
  // A voice that follows a recording reads as recorded: the popover has nothing to show.
  $effect(() => {
    if (key === 'delivery' && !caps.showDelivery) onclose();
  });
  const title = $derived(TITLES[key]);

  // --- Source video ---
  // The popover only picks the video; the path field that submits it lives in the All sheet, so nothing here has a name.
  const sourcePath = $derived(s.extendSourcePath);
  const sourceName = $derived(info?.filename ?? (sourcePath ? fileName(sourcePath) : null));
  const sourceFacts = $derived(info ? extendSourceFacts(info) : []);
  const latestVideo = $derived(galleryStore.assets.find((asset) => asset.media_type === 'video' && asset.file_path) ?? null);
  let browsingSource = $state(false);
  // The frames the clip keeps while the handle is being dragged: the thumb shows that frame's tile of the contact sheet.
  let dragKeep = $state<number | null>(null);

  let sourceText = $state(draft.state.extendSourcePath ?? '');

  function chooseSource(path: string | null): void {
    sourceText = path ?? '';
    draft.setExtendSourcePath(path);
    void extendInspection.inspect(context, { replaceText: true });
  }

  function commitSourceText(): void {
    const path = sourceText.trim() || null;
    if (path !== sourcePath) chooseSource(path);
  }

  // Enter takes the typed path at once; it must not submit the form, whose Generate waits for the check.
  function onSourceKeydown(event: KeyboardEvent): void {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    commitSourceText();
  }

  const selectedModel = $derived(models.find((model) => model.id === s.model) ?? null);
  const matteSummary = $derived(context.matte_licences?.[0]?.summary ?? '');

  /**
   * Publish the room above the popover's anchor as `--pop-room`: the height between the top of the phone's workspace (under
   * the top bar) and the top of the controls it rises from. It follows the controls as the composer opens and closes. Only
   * `.image-pop` reads it.
   */
  function popoverRoom(node: HTMLElement): { destroy: () => void } {
    const anchor = node.parentElement;
    const area = node.closest<HTMLElement>('.compact-workspace');
    if (!anchor || !area) return { destroy() {} };
    const publish = (): void => {
      node.style.setProperty('--pop-room', `${Math.max(0, Math.floor(anchor.getBoundingClientRect().top - area.getBoundingClientRect().top))}px`);
    };
    publish();
    const observer = new ResizeObserver(publish);
    observer.observe(anchor);
    observer.observe(area);
    return { destroy: () => observer.disconnect() };
  }
</script>

{#snippet chainSwitch()}
  {#if caps.showAutoChain}
    <label class="pop-row">Auto chain{#if chain.value}<span class="pop-plan" class:accent={chain.chaining} class:pop-dim={memoryCheck.pending} aria-busy={memoryCheck.pending || undefined}>{chain.value}</span>{/if}<Toggle ariaLabel="Auto chain" title="When a video is too large to make in one go, or longer than Longest part, make it in parts, each continuing the last." ariaDescribedby={chain.hint ? 'pop-chain-hint' : undefined} checked={s.autoChain} onchange={(e) => draft.update('autoChain', (e.currentTarget as HTMLInputElement).checked)} /></label>
    {#if s.autoChain}
      <div class="pop-row"><label for="pop-chain-part">Longest part (s)</label>
        <span class="pop-part"><InspectorNumber id="pop-chain-part" ariaLabel="Longest part in seconds, empty for Auto" value={longest?.seconds ?? null} {...longestSpec} nullable commitOnly free placeholder="Auto" nudgeFrom={longestNudgeFrom} stepper size="lg" disabled={s.workflow === 'extend' && sourceFps === null} onchange={setLongestPart} /></span>
      </div>
    {/if}
    <div class="pop-live" aria-live="polite">{#if chain.hint}<p id="pop-chain-hint" class="ui-help">{chain.hint}</p>{/if}</div>
  {/if}
{/snippet}

<div class="setting-popover ui-sheet" class:image-pop={key === 'images' || key === 'track' || key === 'voice' || key === 'delivery'} use:sheetDrag={{ onclose }} use:popoverRoom in:fly={{ y: 24, duration: 180 }} role="dialog" aria-label={title} data-testid="setting-popover" data-key={key} data-scrolled={scrolled || undefined}>
  <div class="ui-sheet-top" data-sheet-handle role="presentation">
    <div class="ui-sheet-grab" aria-hidden="true"></div>
    <div class="ui-sheet-head">
      <h3 class="ui-area-label">{title}</h3>
      <span class="ui-sheet-end">
        {#if resetKeys.length}
          <button type="button" class="ui-btn" disabled={!canReset} onclick={reset}><Icon name="reset" size={12} />Reset</button>
        {/if}
        <button type="button" class="ui-btn ui-btn-icon ui-sheet-close" aria-label="Close" onclick={onclose}><Icon name="close" size={16} /></button>
      </span>
    </div>
  </div>
  <div class="pop-body" onscroll={(event) => { scrolled = event.currentTarget.scrollTop > 0; }}>
    {#if key === 'steps'}
      <InspectorNumber ariaLabel="Steps" value={s.steps} {...stepsRange} stepper size="lg" onchange={(v) => v !== null && setSteps(v)} />
      <input class="ui-range pop-range" type="range" aria-label="Steps" {...stepsRange} value={s.steps} style:--fill={rangeFill(s.steps, stepsRange)} oninput={(e) => setSteps(Number(e.currentTarget.value))}>
    {:else if key === 'guidance'}
      <InspectorNumber ariaLabel="Guidance" value={s.guidance} {...SPEC.guidance} stepper size="lg" onchange={(v) => v !== null && draft.update('guidance', v)} />
      <input class="ui-range pop-range" type="range" aria-label="Guidance" {...SPEC.guidance} value={s.guidance} style:--fill={rangeFill(s.guidance, SPEC.guidance)} oninput={(e) => draft.update('guidance', Number(e.currentTarget.value))}>
    {:else if key === 'runs'}
      <InspectorNumber ariaLabel="Batch size" value={s.runs} {...SPEC.runs} stepper size="lg" onchange={(v) => v !== null && draft.update('runs', v)} />
      <input class="ui-range pop-range" type="range" aria-label="Batch size" min={1} max={16} step={1} value={Math.min(s.runs, 16)} style:--fill={rangeFill(Math.min(s.runs, 16), { min: 1, max: 16 })} oninput={(e) => draft.update('runs', Number(e.currentTarget.value))}>
      <p class="ui-help">{caps.isAudio ? 'Takes' : caps.isImageMode ? 'Images' : 'Clips'} per run, each with its own seed.</p>
    {:else if key === 'seconds'}
      <InspectorNumber ariaLabel="Clip length in seconds" value={shownSeconds} {...secondsSpec} stepper size="lg" commitOnly onchange={setSeconds} />
      {#if secondsSpec.max !== undefined}
        <input class="ui-range pop-range" type="range" aria-label="Clip length" min={secondsSpec.min} max={secondsSpec.max} step={secondsSpec.step} value={shownSeconds} style:--fill={rangeFill(shownSeconds, { min: secondsSpec.min ?? 0, max: secondsSpec.max })} oninput={(e) => setSeconds(Number(e.currentTarget.value))}>
      {/if}
      <p class="ui-help">{s.frameCount} frames at {timing.fps} fps.</p>
      {#if jobTime}<p class="ui-help">{jobTime}</p>{/if}
      {@render chainSwitch()}
    {:else if key === 'length' && lengthRange && autoLength !== null && vocabulary}
      <InspectorNumber ariaLabel="Length in seconds, empty for Auto" value={lockedLength} step={1} min={lengthRange.min} max={lengthRange.max} nullable nudgeFrom={autoLength} placeholder="auto · {autoSecondsText(s.soundType, vocabulary)}" stepper size="lg" commitOnly onchange={setLength} />
      <input class="ui-range pop-range" type="range" aria-label="Length" min={lengthRange.min} max={lengthRange.max} step={1} value={lockedLength ?? autoLength} style:--fill={rangeFill(lockedLength ?? autoLength, lengthRange)} oninput={(e) => setLength(Number(e.currentTarget.value))}>
      <p class="ui-help">From {lengthRange.min} to {lengthRange.max} seconds. Empty is Auto: {autoSecondsText(s.soundType, vocabulary)} for {soundTypeLabel(s.soundType, vocabulary)}.</p>
    {:else if key === 'length' && lengthRange}
      <InspectorNumber ariaLabel="Length in seconds" value={lengthValue} step={1} min={lengthRange.min} max={lengthRange.max} stepper size="lg" commitOnly onchange={setLength} />
      <input class="ui-range pop-range" type="range" aria-label="Length" min={lengthRange.min} max={lengthRange.max} step={1} value={lengthValue} style:--fill={rangeFill(lengthValue, lengthRange)} oninput={(e) => setLength(Number(e.currentTarget.value))}>
      <p class="ui-help">From {lengthRange.min} to {lengthRange.max} seconds.</p>
    {:else if key === 'tempo' && tempoSpec}
      <InspectorNumber ariaLabel="Tempo in BPM" value={s.audioTempo} {...tempoSpec} nullable placeholder="Auto" stepper size="lg" commitOnly onchange={(v) => draft.update('audioTempo', v)} />
      <input class="ui-range pop-range" type="range" aria-label="Tempo" min={tempoSpec.min} max={tempoSpec.max} step={1} value={s.audioTempo ?? tempoSpec.min} style:--fill={rangeFill(s.audioTempo ?? tempoSpec.min, tempoSpec)} oninput={(e) => draft.update('audioTempo', Number(e.currentTarget.value))}>
      {#if marked.includes('tempo')}<p class="pop-filled"><FilledMark label="From your idea" /></p>{/if}
      <p class="ui-help">From {tempoSpec.min} to {tempoSpec.max} BPM. Empty is Auto, where the model picks.</p>
    {:else if key === 'key' && vocabulary}
      <Select class="pop-select" triggerClass="pop-select-trigger" label="Key" testId="pop-key-select" value={s.audioKey ?? ''} options={keySelect} groupColumns onchange={(item) => draft.update('audioKey', item === '' ? null : item)} />
      {#if marked.includes('key')}<p class="pop-filled"><FilledMark label="From your idea" /></p>{/if}
      <p class="ui-help">Auto lets the model pick the key.</p>
    {:else if key === 'soundType' && vocabulary}
      <Segmented label="Type" class="pop-seg" testId="pop-sound-type" options={vocabulary.sound_types.map((type) => ({ value: type.id, label: type.label }))} value={s.soundType} onchange={(type) => draft.update('soundType', type)} />
      <p class="ui-help">Auto length follows the type: about {autoSoundSeconds('one-shot', vocabulary)} s for a one-shot, {autoSoundSeconds('effect', vocabulary)} s for an effect, {autoSoundSeconds('ambience', vocabulary)} s for ambience.</p>
    {:else if key === 'kind'}
      <div class="pop-list" role="radiogroup" aria-label="Kind">
        {#each kindChoice.kinds as kind (kind)}
          <button type="button" class="pop-item pop-kind" role="radio" aria-checked={kind === kindChoice.value} onclick={() => { if (kind !== kindChoice.value) kindChoice.pick(kind); onclose(); }}>
            <Icon name={kindChoice.info[kind].icon} size={16} />
            <span class="pop-item-text">{kindChoice.info[kind].label}</span>
            <small>{kindChoice.info[kind].description}</small>
          </button>
        {/each}
      </div>
    {:else if key === 'voice'}
      <VoicePopover voice={audio.voice} model={audio.model} />
    {:else if key === 'delivery' && vocabulary}
      <DeliveryControls {vocabulary} recording={false} popover={true} />
    {:else if key === 'extendSeconds'}
      <InspectorNumber ariaLabel="Extend by, in seconds" value={shownExtendSeconds} {...extendSecondsSpec} stepper size="lg" commitOnly disabled={sourceFps === null} onchange={setExtendSeconds} />
      <p class="ui-help">{sourceFps === null ? 'Choose a video to extend first.' : extendLength ? `Total ${extendLength.seconds.toFixed(2)} s · ${extendLength.frames} frames${s.extendFrames !== null ? ` · +${s.extendFrames} new` : ''}` : ''}</p>
      {#if jobTime}<p class="ui-help">{jobTime}</p>{/if}
      {@render chainSwitch()}
    {:else if key === 'seed'}
      <InspectorNumber ariaLabel="Seed" value={s.seed} {...SPEC.seed} nullable placeholder="Random each run" stepper={false} size="lg" onchange={(v) => draft.update('seed', v)} />
      <div class="pop-list">
        <button type="button" class="pop-item" aria-pressed={s.seed !== null} onclick={() => draft.update('seed', s.seed !== null ? null : (lastSeed ?? randomSeed()))}>
          <Icon name={s.seed !== null ? 'lock' : 'unlock'} size={16} />{s.seed !== null ? 'Locked: reused every run' : 'Random each run'}
        </button>
        <button type="button" class="pop-item" onclick={() => draft.update('seed', randomSeed())}><Icon name="dice" size={16} />New random seed</button>
        {#if latestSeed !== null}
          <button type="button" class="pop-item" onclick={() => draft.update('seed', latestSeed)}><Icon name="film" size={16} />Use the latest output's seed<small>{latestSeed}</small></button>
        {/if}
      </div>
    {:else if key === 'size'}
      <Segmented label="Aspect ratio" mono class="pop-seg" options={ratios.map((ratio) => ({ value: ratio, label: ratio }))} value={s.dimensionMode === 'ratio' ? s.ratio : ''} onchange={pickRatio} />
      <Segmented label="Resolution" class="pop-seg" options={sizeOptions.map((size) => ({ value: size, label: SIZE_NAMES[size] ?? size.toUpperCase() }))} value={s.dimensionMode === 'ratio' ? s.size : ''} onchange={(size) => draft.patch({ size, dimensionMode: 'ratio' })} />
      <div class="pop-dims">
        <InspectorNumber ariaLabel="Width" value={shownWidth} {...dimensionSpec} stepper={false} size="lg" onchange={(v) => setDimension('width', v)} />
        <span class="dim-times" aria-hidden="true">×</span>
        <InspectorNumber ariaLabel="Height" value={shownHeight} {...dimensionSpec} stepper={false} size="lg" onchange={(v) => setDimension('height', v)} />
      </div>
    {:else if key === 'model'}
      <div class="pop-list" role="radiogroup" aria-label="Model">
        {#each models as model (model.id)}
          <!-- The mark is the radio's sibling: a button cannot sit inside a button. -->
          <div class="pop-model" class:has-mark={Boolean(model.licences?.length)}>
            <button type="button" class="pop-item" role="radio" aria-checked={model.id === s.model} onclick={() => { if (model.id !== s.model) onModelChange(model.id); }}>
              <Icon name="cube" size={16} />
              <span class="pop-item-text">{model.label}</span>
              <ModelStatusBadges downloaded={model.downloaded} downloadStatus={downloadStatusText(downloadStore.activeModel(model))} memory={model.memory} level={quantizeOptions ? quantLevelKey(s.quantize) : caps.showLowMemory ? lowMemoryLevelKey(s.lowMemory) : null} tooltipPlacement="top" />
            </button>
            {#if model.licences?.length}<LicenceMark licences={model.licences} testId="model-licence-{model.id}" />{/if}
          </div>
        {/each}
      </div>
      {#if selectedModel && selectedModel.downloaded === false && !downloadStore.activeModel(selectedModel)}
        <p class="ui-help" data-testid="model-not-downloaded">{selectedModel.label} is not downloaded. Generate asks before downloading it; the Models page shows its size.</p>
      {/if}
      {#if quantizeOptions}
        <div class="pop-row"><span>Quantization</span>
          <Segmented label="Quantization" options={[{ value: '', label: 'None' }, ...quantizeOptions.map((q) => ({ value: String(q), label: `q${q}` }))]} value={s.quantize === null ? '' : String(s.quantize)} onchange={(value) => draft.update('quantize', value ? Number(value) : null)} />
        </div>
      {/if}
    {:else if key === 'loras'}
      {#each loraChips as chip (chip.name)}
        {@const file = chipDownload(chip.name, loraOptions, downloadStore.items, downloadStore.unlisted)}
        <div class="pop-lora">
          <span class="pop-item-text" title={chip.name}>{loraLabel(chip.name)}</span>
          <InspectorNumber ariaLabel="{loraLabel(chip.name)} weight" value={chip.weight} {...SPEC.loraWeight} stepper size="lg" onchange={(v) => setLoraWeight(chip.name, v)} />
          <button type="button" class="ui-btn ui-btn-icon" aria-label="Remove {loraLabel(chip.name)}" onclick={() => removeLoraChip(loraChips, chip.name)}><Icon name="close" size={16} /></button>
        </div>
        {#if file.state === 'downloading'}
          <p class="ui-help" role="status"><Icon name="download" size={12} /> Downloading{file.percent === null ? '' : ` ${file.percent} %`}. Generate waits for it.</p>
        {:else if file.state === 'failed'}
          <p class="ui-alert ui-alert-error" role="alert"><Icon name="alert" size={14} /><span class="min-w-0 flex-1 break-words">{file.reason}</span><button type="button" class="ui-btn ui-btn-sm" onclick={() => void downloadStore.retryLora(file.item)}>Retry</button></p>
        {/if}
      {/each}
      {#if loraChips.length === 0}<p class="ui-help">No LoRA in use.</p>{/if}
      {#if addable.length}
        <div class="pop-list">
          {#each loraGroups.main as lora (lora.name)}
            <button type="button" class="pop-item" onclick={() => addLora(lora.name)}><Icon name="plus" size={16} />{lora.name}</button>
          {/each}
          {#if loraGroups.other.length > 0}
            <button type="button" class="pop-item pop-fold" aria-expanded={otherOpen} data-action="other-models" onclick={() => { otherToggled = !otherOpen; }}>
              <span class="pop-item-text">Other models ({loraGroups.other.length})</span>
              <Icon name={otherOpen ? 'chevdown' : 'chevright'} size={14} />
            </button>
            {#if otherOpen}
              {#each loraGroups.other as lora (lora.name)}
                <button type="button" class="pop-item" onclick={() => addLora(lora.name)}>
                  <Icon name="plus" size={16} /><span class="pop-item-text">{lora.name}</span>{#if lora.family}<small>{familyLabel(lora.family, lora.size_variant)}</small>{/if}
                </button>
              {/each}
            {/if}
          {/if}
        </div>
      {:else if loraOptions.length === 0}
        <p class="ui-help">No LoRA files in the LoRA folder.</p>
      {/if}
      {#if ondiscover}
        <button type="button" class="pop-item" data-action="discover-loras" onclick={ondiscover}><Icon name="search" size={16} />Discover LoRAs…</button>
      {/if}
    {:else if key === 'upscale'}
      <label class="pop-row">Upscale after the render<Toggle ariaLabel="Enable upscale" checked={s.upscaleEnabled} disabled={busy} onchange={(e) => draft.update('upscaleEnabled', (e.currentTarget as HTMLInputElement).checked)} /></label>
      <Segmented label="Upscale factor" mono class="pop-seg" disabled={!s.upscaleEnabled} options={[{ value: '2', label: '2×' }, { value: '4', label: '4×' }]} value={String(s.upscaleFactor)} onchange={(value) => draft.update('upscaleFactor', Number(value))} />
      {#if caps.showUpscaleReview}
        <label class="pop-row">Review the small render first<Toggle ariaLabel="Review before upscaling" checked={s.upscaleReview} disabled={busy || !s.upscaleEnabled} onchange={(e) => draft.update('upscaleReview', (e.currentTarget as HTMLInputElement).checked)} /></label>
      {/if}
      <p class="ui-help">Denoise, steps, guidance and sharpen for the upscale are under All.</p>
    {:else if key === 'transparent'}
      <label class="pop-row">Transparent background<Toggle ariaLabel="Transparent background" checked={s.postprocessTransparent} disabled={busy} onchange={(e) => draft.update('postprocessTransparent', (e.currentTarget as HTMLInputElement).checked)} /></label>
      <p class="pop-terms" data-testid="transparent-reason"><LicenceMark licences={context.matte_licences ?? []} label="Non-commercial" testId="transparent-terms" /><span>{matteSummary}.</span></p>
    {:else if key === 'audio'}
      {#if caps.showAudio}
        <label class="pop-row">Audio<Toggle ariaLabel="Audio" checked={s.audio} onchange={(e) => draft.update('audio', (e.currentTarget as HTMLInputElement).checked)} /></label>
      {/if}
      {#if caps.showLowMemory}
        <label class="pop-row">Low memory<Toggle ariaLabel="Low memory mode" checked={s.lowMemory} onchange={(e) => draft.update('lowMemory', (e.currentTarget as HTMLInputElement).checked)} /></label>
      {/if}
      {#if caps.showVideoUpscale}
        <label class="pop-row">Upscale {s.videoUpscaleFactor}× after the clip<Toggle ariaLabel="Video upscale" checked={s.videoUpscaleEnabled} disabled={busy} onchange={(e) => draft.update('videoUpscaleEnabled', (e.currentTarget as HTMLInputElement).checked)} /></label>
        {#if caps.showVideoUpscaleReview && s.videoUpscaleEnabled}
          <label class="pop-row">Review the small render first<Toggle ariaLabel="Review before upscaling" checked={s.videoUpscaleReview} disabled={busy} onchange={(e) => draft.update('videoUpscaleReview', (e.currentTarget as HTMLInputElement).checked)} /></label>
        {/if}
      {/if}
    {:else if key === 'images'}
      <ImagesPopover {context} {images} />
    {:else if key === 'track'}
      <AudioTrackPopover track={audioTrack} />
    {:else if key === 'source'}
      <div class="pop-ref">
        <span class="pop-thumb" data-testid="slot-thumb">{#if sourcePath}<ExtendSourceThumb path={sourcePath} {info} extendFrom={s.extendFrom} {dragKeep} iconSize={20} />{:else}<Icon name="film" size={20} />{/if}</span>
        <span class="pop-item-text" class:muted={!sourceName} title={sourcePath ?? ''}>{sourceName ?? 'No source video yet'}</span>
        {#if sourcePath !== null && sourceGuard.kind === 'checking'}<Spinner size="sm" />{/if}
        {#if sourcePath !== null}<button type="button" class="ui-btn ui-btn-icon" aria-label="Clear source video" disabled={busy} onclick={() => chooseSource(null)}><Icon name="close" size={16} /></button>{/if}
      </div>
      {#if sourceFacts.length > 0}
        <p class="pop-facts">{#each sourceFacts as fact, index (fact.key)}{#if index > 0}{' · '}{/if}<span title={fact.title}>{fact.text}</span>{/each}</p>
      {/if}
      {#if sourcePath !== null && info !== null && extendSourceUsable(info) && extendCuttable(info)}
        <ExtendCutBar {info} path={sourcePath} extendFrom={s.extendFrom} {busy} onchange={(point) => draft.setExtendFrom(point)} bind:dragKeep />
      {/if}
      <SourceVideoFeedback />
      <div class="pop-list">
        <button type="button" class="pop-item" disabled={busy} onclick={() => { browsingSource = true; }}><Icon name="folder" size={16} />Browse the server<small>output folder</small></button>
        {#if latestVideo && latestVideo.file_path !== sourcePath}
          <button type="button" class="pop-item" disabled={busy} onclick={() => chooseSource(latestVideo.file_path ?? null)}><Icon name="film" size={16} /><span class="pop-item-text">Use the latest video</span><small>{latestVideo.filename}</small></button>
        {/if}
      </div>
      <PathInput id="ws-pop-source-path" purpose="source_video" class="ui-field pop-path" placeholder="/path/to/clip.mp4" value={sourcePath ?? ''} oninput={(text) => { sourceText = text; }} onchange={commitSourceText} onkeydown={onSourceKeydown} onpick={(path) => chooseSource(path)} />
      <PathBrowser bind:open={browsingSource} purpose="source_video" initialPath={sourcePath} onchoose={(path) => chooseSource(path)} />
    {/if}
  </div>
</div>

<style>
  .setting-popover { display: flex; flex-direction: column; }
  .pop-body { display: flex; flex-direction: column; gap: 12px; border-radius: var(--radius-lg) var(--radius-lg) 0 0; padding: var(--sheet-strip) max(12px, env(safe-area-inset-right, 0px)) 12px max(12px, env(safe-area-inset-left, 0px)); max-height: 60dvh; overflow-y: auto; }
  /* An image popover is the tallest one, and a phone's open composer leaves little room above the strip: it takes the room
     the page measured (`--pop-room`) and its body scrolls, so the title, Reset and Close stay under the top bar. */
  .setting-popover.image-pop { max-height: var(--pop-room, none); }
  .image-pop .pop-body { flex: 1 1 auto; min-height: 0; max-height: none; }
  .pop-filled { margin: 0; }
  .pop-range { width: 100%; height: 36px; }
  .pop-range::-webkit-slider-thumb { width: 24px; height: 24px; margin-top: -10px; }
  .pop-range::-moz-range-thumb { width: 24px; height: 24px; }
  .pop-body :global(.pop-select) { display: flex; width: 100%; }
  .pop-body :global(.pop-select-trigger) { height: 44px; font-size: 15px; }
  .pop-body :global(.pop-seg) { display: flex; width: 100%; }
  .pop-body :global(.pop-seg > button) { flex: 1; height: 36px; font-size: 14px; }
  .pop-dims { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 8px; }
  .dim-times { font-family: var(--font-mono); color: var(--color-text-muted); }
  .pop-list { display: flex; flex-direction: column; gap: 2px; }
  .pop-model { display: flex; align-items: center; }
  .pop-model > .pop-item { flex: 1; min-width: 0; }
  /* The line under a kind is words, not a number: it keeps its whole width. */
  .pop-model.has-mark :global(.licence-mark-wrap) { width: 44px; justify-content: center; }
  .pop-item { display: flex; align-items: center; gap: 12px; min-height: 48px; padding: 0 12px; border-radius: var(--radius-sm); font-size: 15px; white-space: nowrap; text-align: left; color: var(--color-text-primary); }
  .pop-item:active { background: var(--color-bg-surface-hover); }
  .pop-item[aria-pressed='true'], .pop-item[aria-checked='true'] { background: color-mix(in srgb, var(--color-primary-main) 12%, transparent); color: var(--color-primary-main); }
  .pop-item small { flex: none; max-width: 42%; margin-left: auto; overflow: hidden; text-overflow: ellipsis; font-family: var(--font-mono); font-size: var(--text-ui); color: var(--color-text-muted); }
  /* The line under a kind is words, not a number: it keeps its whole width. */
  .pop-item.pop-kind small { max-width: none; font-family: inherit; }
  .pop-item-text { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .pop-item-text.muted { color: var(--color-text-muted); }
  .pop-part { display: flex; flex: none; width: 224px; }
  .pop-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; min-height: 44px; font-size: 15px; }
  .pop-lora { display: flex; align-items: center; gap: 10px; min-height: 48px; font-size: 15px; }
  .pop-lora :global(.inspector-number-wrap) { flex: none; width: 170px; }
  .pop-ref { display: flex; align-items: center; gap: 12px; min-height: 56px; font-size: 15px; }
  .pop-thumb { display: grid; flex: none; place-items: center; width: 56px; height: 56px; overflow: hidden; border-radius: var(--radius-sm); background: var(--color-bg-surface-hover); color: var(--color-text-muted); }
  .pop-terms { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; font-size: 13px; line-height: 1.45; color: var(--color-text-muted); }
  .pop-facts { font-family: var(--font-mono); font-size: var(--text-meta); color: var(--color-text-muted); }
  .pop-item:disabled { opacity: 0.5; }
  .pop-dim { opacity: 0.5; }
  /* The live region is always there; empty, it takes no gap of its own. */
  .pop-live:empty { margin-top: -12px; }
  .pop-plan { margin-left: auto; font-family: var(--font-mono); font-size: var(--text-ui); color: var(--color-text-muted); }
  .pop-plan.accent { color: var(--color-primary-main); }
  .pop-fold { color: var(--color-text-muted); }
  .pop-body :global(.pop-path) { height: 40px; font-family: var(--font-mono); font-size: 13px; }
</style>
