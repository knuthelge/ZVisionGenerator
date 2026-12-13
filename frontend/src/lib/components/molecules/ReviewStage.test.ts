import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ActiveJobState } from '$lib/types';

const layoutMock = vi.hoisted(() => ({ compact: false, short: false, narrow: false, tall: false, coarse: false, mode: 'wide' }));

vi.mock('$lib/state/layoutMode.svelte', () => ({ layout: layoutMock }));

import { reviewSceneScope } from '$lib/state/jobView';
import { claimPlayback } from '$lib/state/nowPlaying';

import ReviewStage from './ReviewStage.svelte';
import { mountComponent } from '../../../test-utils/mount';
import { reactiveProps } from '../../../test-utils/reactiveProps.svelte';

describe('ReviewStage', () => {
  let target: HTMLElement;
  let component: ReturnType<typeof mountComponent> | null = null;
  let onapprove: ReturnType<typeof vi.fn>;
  let onretake: ReturnType<typeof vi.fn>;
  let ondiscard: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    layoutMock.coarse = false;
    layoutMock.compact = false;
    onapprove = vi.fn();
    onretake = vi.fn();
    ondiscard = vi.fn();
  });

  afterEach(() => vi.restoreAllMocks());

  function makeJob(overrides: Partial<ActiveJobState> = {}): ActiveJobState {
    return {
      job_id: 'job-review', workflow: 'txt2img', prompt: 'P', model: 'zit', runs: 8, created_at: '', status: 'paused', paused: true,
      phase: 'generate', currentStep: 8, totalSteps: 8, elapsed: 0, remaining: 0, stageName: 'review', stageIndex: 1, batchLabel: '',
      batchIndex: 2, message: '', outputs: [], previewUrl: '/jobs/job-review/preview?v=4', review: { iteration: 3 },
      supported_controls: ['approve', 'retake', 'discard', 'quit'], settings: { upscale: '2' }, ...overrides,
    };
  }

  function render(job: ActiveJobState = makeJob(), extra: Record<string, unknown> = {}): void {
    component = mountComponent(ReviewStage, { job, onapprove, onretake, ondiscard, ...extra });
    target = component.target;
  }

  const videoJob = (overrides: Partial<ActiveJobState> = {}) => makeJob({
    workflow: 'txt2vid', previewUrl: null, review: { iteration: 2, version: 1 }, settings: { upscale: '2', audio: ['on', 'false'] }, ...overrides,
  });

  const button = (decision: string) => target.querySelector<HTMLButtonElement>(`button[data-decision="${decision}"]`);
  const image = () => target.querySelector<HTMLImageElement>('img');
  function press(key: string, from: EventTarget = document): KeyboardEvent {
    const event = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
    from.dispatchEvent(event);
    flushSync();
    return event;
  }

  it('shows the small render at the preview version the pause bumped', () => {
    render();
    expect(image()?.getAttribute('src')).toBe('/jobs/job-review/preview?v=4');
  });

  it('says what the render upscales to once its size is known', () => {
    render();
    Object.defineProperty(image()!, 'naturalWidth', { configurable: true, value: 832 });
    Object.defineProperty(image()!, 'naturalHeight', { configurable: true, value: 1216 });
    image()!.dispatchEvent(new Event('load'));
    flushSync();
    expect(target.querySelector('.review-line')?.textContent).toContain('832×1216 → 1664×2432');
  });

  it('keeps the decision buttons usable without a preview', () => {
    render(makeJob({ previewUrl: null }));
    expect(image()).toBeNull();
    button('approve')!.click();
    expect(onapprove).toHaveBeenCalledWith('job-review');
  });

  it('offers only the decisions the job supports', () => {
    render(makeJob({ supported_controls: ['quit'] }));
    expect(button('approve')).toBeNull();
    expect(button('retake')).toBeNull();
    expect(button('discard')).toBeNull();
  });

  it('puts Retake between Approve and Discard, and sends it with the button and with R', () => {
    render();
    const order = [...target.querySelectorAll<HTMLElement>('[data-decision]')].map((element) => element.dataset.decision);
    expect(order).toEqual(['approve', 'retake', 'discard']);
    button('retake')!.click();
    flushSync();
    expect(onretake).toHaveBeenCalledWith('job-review');
    expect(button('approve')!.disabled).toBe(true);
    expect(button('retake')!.disabled).toBe(true);
    press('r');
    expect(onretake).toHaveBeenCalledTimes(1);
    expect(onapprove).not.toHaveBeenCalled();
    expect(ondiscard).not.toHaveBeenCalled();
  });

  it.each(['r', 'R'])('retakes with %s', (key) => {
    render();
    expect(press(key).defaultPrevented).toBe(true);
    expect(onretake).toHaveBeenCalledWith('job-review');
  });

  it('does not retake with R when the job does not support it', () => {
    render(makeJob({ supported_controls: ['approve', 'discard', 'quit'] }));
    expect(press('r').defaultPrevented).toBe(false);
    expect(onretake).not.toHaveBeenCalled();
  });

  it('approves and discards with the buttons, and only once', () => {
    render();
    button('approve')!.click();
    flushSync();
    expect(onapprove).toHaveBeenCalledWith('job-review');
    expect(button('approve')!.disabled).toBe(true);
    expect(button('discard')!.disabled).toBe(true);
    button('discard')!.click();
    press('n');
    expect(ondiscard).not.toHaveBeenCalled();
    expect(onapprove).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['y', 'approve'],
    ['Y', 'approve'],
    ['n', 'discard'],
  ] as const)('decides with %s', (key, action) => {
    render();
    expect(press(key).defaultPrevented).toBe(true);
    expect(action === 'approve' ? onapprove : ondiscard).toHaveBeenCalledWith('job-review');
    expect(action === 'approve' ? ondiscard : onapprove).not.toHaveBeenCalled();
  });

  it('ignores other keys, held keys and keys typed into a field', () => {
    render();
    expect(press('p').defaultPrevented).toBe(false);
    expect(press('x').defaultPrevented).toBe(false);
    const field = document.createElement('textarea');
    document.body.appendChild(field);
    press('y', field);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'n', ctrlKey: true, bubbles: true, cancelable: true }));
    expect(onapprove).not.toHaveBeenCalled();
    expect(ondiscard).not.toHaveBeenCalled();
  });

  it('is a labelled, non-modal dialog, so page shortcuts keep working', () => {
    render();
    const dialog = target.querySelector('[role="dialog"]')!;
    expect(dialog.getAttribute('aria-label')).toBe('Review');
    expect(dialog.getAttribute('aria-modal')).not.toBe('true');
  });

  it('moves focus to Approve when the review appears and nothing has focus', () => {
    (document.activeElement as HTMLElement | null)?.blur();
    render();
    expect(document.activeElement).toBe(button('approve'));
  });

  it('leaves focus on a field being typed in, an open dialog or a menu item, so Enter cannot approve a render nobody has seen', async () => {
    const field = document.createElement('textarea');
    document.body.appendChild(field);
    field.focus();
    render();
    expect(document.activeElement).toBe(field);
    await component!.unmount();
    field.remove();

    document.body.insertAdjacentHTML('beforeend', '<div role="dialog" aria-modal="true"><button id="viewer-close">Close</button></div>');
    document.getElementById('viewer-close')!.focus();
    render();
    expect(document.activeElement).toBe(document.getElementById('viewer-close'));
    await component!.unmount();
    document.getElementById('viewer-close')!.closest('[role="dialog"]')!.remove();

    document.body.insertAdjacentHTML('beforeend', '<div role="menu"><button role="menuitem" id="menu-item">Reuse</button></div>');
    document.getElementById('menu-item')!.focus();
    render();
    expect(document.activeElement).toBe(document.getElementById('menu-item'));
  });

  it('waits while the connection is down', () => {
    render(makeJob({ connection: 'reconnecting' }));
    expect(button('approve')!.disabled).toBe(true);
    press('y');
    expect(onapprove).not.toHaveBeenCalled();
  });

  it('shows why the server refused a decision and lets the user try again', async () => {
    onapprove.mockRejectedValueOnce(new Error('A decision was already made.'));
    render();
    button('approve')!.click();
    await Promise.resolve();
    await Promise.resolve();
    flushSync();
    expect(target.textContent).toContain('A decision was already made.');
    expect(button('approve')!.disabled).toBe(false);
  });

  it.each([
    ['an image', () => makeJob(), () => makeJob({ previewUrl: '/jobs/job-review/preview?v=9', review: { iteration: 4 } })],
    ['an image without a preview', () => makeJob({ previewUrl: null }), () => makeJob({ previewUrl: null, review: { iteration: 4 } })],
    ['a video', () => videoJob(), () => videoJob({ review: { iteration: 3, version: 2 } })],
    ['a video in its next part', () => videoJob(), () => videoJob({ review: { iteration: 2, version: 2 } })],
    ['an image repeated after a discard', () => makeJob(), () => makeJob({ review: { iteration: 3, attempt: 2 } })],
    ['a video repeated after a discard', () => videoJob(), () => videoJob({ review: { iteration: 2, attempt: 2, version: 2 } })],
    ['a video part retaken', () => videoJob(), () => videoJob({ review: { iteration: 1, attempt: 1, version: 2 } })],
  ])('allows a decision for the next review of the same job, for %s', (_name, first, next) => {
    const props = reactiveProps({ job: first(), onapprove, onretake, ondiscard });
    component = mountComponent(ReviewStage, props);
    target = component.target;
    button('approve')!.click();
    flushSync();
    expect(button('approve')!.disabled).toBe(true);
    props.job = next();
    flushSync();
    expect(button('approve')!.disabled).toBe(false);
  });

  describe('for a video', () => {
    const video = () => target.querySelector<HTMLVideoElement>('video');
    const promptLine = () => target.querySelector<HTMLButtonElement>('button.review-prompt');
    const status = () => target.querySelector('[role="status"]');
    const editor = () => target.querySelector<HTMLElement>('.review-editor');
    const editorBox = () => editor()?.querySelector<HTMLTextAreaElement>('textarea') ?? null;
    const editorTitle = () => editor()?.querySelector<HTMLElement>('.review-editor-title') ?? null;
    const editorSubmit = () => editor()?.querySelector<HTMLButtonElement>('.review-editor-submit') ?? null;
    const editorCancel = () => editor()?.querySelector<HTMLButtonElement>('.review-editor-cancel') ?? null;
    const chevron = () => target.querySelector<HTMLButtonElement>('.review-approve-more');
    const menuItem = () => document.querySelector<HTMLElement>('[role="menuitem"][data-action="approve-edit-next"]');
    const frame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    const reviewing = (overrides: Partial<ActiveJobState> = {}) => videoJob({
      review: { iteration: 2, version: 1, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Discard video' },
      settings: { audio: ['on', 'false'] }, ...overrides,
    });
    const withNext = (next: string | null = 'She opens it.', overrides: Partial<ActiveJobState> = {}) => reviewing({
      review: { iteration: 2, version: 1, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Keep only parts 1–2', ...(next === null ? {} : { next_prompt: next }) },
      videoPart: { part: 2, parts: 3, finished: 1 }, ...overrides,
    });
    const settle = async () => { await Promise.resolve(); await Promise.resolve(); flushSync(); };
    const type = (box: HTMLTextAreaElement, text: string) => { box.value = text; box.dispatchEvent(new Event('input', { bubbles: true })); flushSync(); };

    const SCENE = 'A red fox in a snowy pine forest at dusk.';
    const sceneReview = (scene: string | undefined, part = { part: 13, parts: 16, finished: 12 }, next: string | null = 'She opens it.') => reviewing({
      review: {
        iteration: 2, version: 1, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Keep only parts 1–13',
        ...(next === null ? {} : { next_prompt: next }), ...(scene === undefined ? {} : { scene }),
      },
      videoPart: part,
    });
    const sceneLine = () => editor()?.querySelector<HTMLButtonElement>('.review-scene button[aria-controls]') ?? null;
    const sceneBox = () => editor()?.querySelector<HTMLTextAreaElement>('.review-scene textarea') ?? null;
    const undo = () => [...(editor()?.querySelectorAll<HTMLButtonElement>('.review-scene button') ?? [])].find((el) => el.textContent?.trim() === 'Undo changes') ?? null;
    // The editor puts focus in its box a frame after it opens; the user's click on the scene comes after that.
    const openRetake = async () => { promptLine()!.click(); await settle(); await frame(); };
    const openNext = async () => { press('e'); await settle(); await frame(); };
    const openScene = async () => { sceneLine()!.click(); await settle(); await frame(); };

    it('loads the clip from the review route, paused, with the native controls and no Play button', () => {
      render(reviewing());
      expect(video()?.getAttribute('src')).toBe('/jobs/job-review/review?v=1');
      expect(video()?.autoplay).toBe(false);
      expect(video()?.paused).toBe(true);
      expect(video()?.controls).toBe(true);
      expect(video()?.getAttribute('aria-label')).toBe('The clip to review');
      expect(target.querySelector('button[data-playback]')).toBeNull();
      expect(image()).toBeNull();
    });

    it.each([
      ['Audio on', { audio: ['on', 'false'] }, false],
      ['Audio off', { audio: 'false' }, true],
    ])('mutes the clip only without sound, with %s, and keeps its controls', (_name, settings, muted) => {
      render(reviewing({ settings }));
      expect(video()?.muted).toBe(muted);
      expect(video()?.controls).toBe(true);
    });

    it('opens one second before the new footage, and never before the start', async () => {
      render(reviewing());
      video()!.dispatchEvent(new Event('loadedmetadata'));
      expect(video()!.currentTime).toBe(2.5);
      await component!.unmount();
      render(reviewing({ review: { iteration: 1, version: 1, prompt: 'x', start: 0.4, discard_label: 'Discard video' } }));
      video()!.dispatchEvent(new Event('loadedmetadata'));
      expect(video()!.currentTime).toBe(0);
    });

    it('opens at the join again when the browser ignored the first position, until a seek has happened', () => {
      render(reviewing());
      const player = video()!;
      // iOS Safari drops a position set before the clip has data: the first assignment does nothing.
      let position = 0;
      let ignore = true;
      Object.defineProperty(player, 'currentTime', {
        configurable: true,
        get: () => position,
        set: (value: number) => {
          if (ignore) {
            ignore = false;
            return;
          }
          position = value;
        }
      });
      player.dispatchEvent(new Event('loadedmetadata'));
      expect(position).toBe(0);
      player.dispatchEvent(new Event('canplay'));
      expect(position).toBe(2.5);

      // After a seek, the viewer's own position is left alone.
      player.dispatchEvent(new Event('seeked'));
      position = 1;
      player.dispatchEvent(new Event('canplay'));
      player.dispatchEvent(new Event('play'));
      expect(position).toBe(1);

      // A new load of the clip opens at the join again.
      player.dispatchEvent(new Event('loadstart'));
      player.dispatchEvent(new Event('loadedmetadata'));
      expect(position).toBe(2.5);
    });

    it('stops a part playing in the preview when the clip plays', () => {
      const other = document.createElement('video');
      const pause = vi.spyOn(other, 'pause').mockImplementation(() => {});
      claimPlayback(other);
      render(reviewing());
      video()!.dispatchEvent(new Event('play'));
      expect(pause).toHaveBeenCalled();
    });

    it('says where a part of a video of a batch is', () => {
      render(reviewing({ runs: 4, promptCount: 1, videoPart: { part: 2, parts: 3, finished: 1 } }));
      expect(status()?.textContent).toBe('Video 2 of 4 · Part 2 of 3');
    });

    it('names the part in the dialog label', async () => {
      render(reviewing({ videoPart: { part: 2, parts: 3, finished: 1 } }));
      expect(target.querySelector('[role="dialog"]')?.getAttribute('aria-label')).toBe('Review, part 2 of 3');
      await component!.unmount();
      render(reviewing());
      expect(target.querySelector('[role="dialog"]')?.getAttribute('aria-label')).toBe('Review');
    });

    it('has three buttons with their keys, the third named by the server', () => {
      render(reviewing({ review: { iteration: 2, version: 1, prompt: 'p', start: 0, discard_label: 'Keep only parts 1–12' } }));
      const buttons = [...target.querySelectorAll<HTMLButtonElement>('[data-decision]')];
      expect(buttons.map((element) => [element.dataset.decision, element.getAttribute('aria-keyshortcuts')])).toEqual([
        ['approve', 'Y'],
        ['retake', 'R'],
        ['discard', 'N'],
      ]);
      expect(button('discard')!.textContent?.trim()).toBe('Keep only parts 1–12');
    });

    it('retakes with the button and with R without a body, and nothing opens', async () => {
      render(reviewing());
      button('retake')!.click();
      expect(onretake.mock.calls).toEqual([['job-review']]);
      expect(editor()).toBeNull();
      await component!.unmount();
      onretake.mockClear();
      render(reviewing());
      press('r');
      expect(onretake.mock.calls).toEqual([['job-review']]);
    });

    it('leaves the prompt line out when the job offers no Retake, and a decision out when not offered', () => {
      render(reviewing({ supported_controls: ['approve', 'discard', 'quit'] }));
      expect(promptLine()).toBeNull();
      expect(button('retake')).toBeNull();
      expect(button('approve')).not.toBeNull();
    });

    describe('the inline editor', () => {
      it('opens on the prompt line under the clip, with the clip’s own text and no body for a plain Retake', async () => {
        render(reviewing());
        expect(promptLine()!.hasAttribute('aria-haspopup')).toBe(false);
        expect(promptLine()!.getAttribute('aria-expanded')).toBe('false');
        expect(promptLine()!.getAttribute('aria-controls')).toBe('review-editor');
        promptLine()!.click();
        await settle();
        expect(editor()!.id).toBe('review-editor');
        expect(editor()!.getAttribute('aria-labelledby')).toBe(editorTitle()!.id);
        expect(editorBox()!.value).toBe('She walks to the door.');
        expect(editorSubmit()!.dataset.action).toBe('retake');
        editorSubmit()!.click();
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review']]);
      });

      it('leaves the clip playable: not modal, the clip keeps its controls, and the decision buttons give way', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        expect(document.querySelector('[aria-modal="true"]')).toBeNull();
        expect(target.querySelector('[role="dialog"]')!.getAttribute('aria-modal')).not.toBe('true');
        expect(video()?.controls).toBe(true);
        expect(promptLine()).toBeNull();
        expect(button('approve')).toBeNull();
        expect(button('retake')).toBeNull();
        expect(button('discard')).toBeNull();
      });

      it('sends the edited prompt, and only the prompt, with Retake in the editor, and stays busy until the review goes', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        type(editorBox()!, 'She stops and turns.');
        editorSubmit()!.click();
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review', { prompt: 'She stops and turns.' }]]);
        // The editor stays, read-only, so the decision buttons do not flash back before the next review.
        expect(editor()).not.toBeNull();
        expect(editor()!.getAttribute('aria-busy')).toBe('true');
        expect(editorBox()!.readOnly).toBe(true);
        expect(editorSubmit()!.disabled).toBe(true);
        expect(editorCancel()!.disabled).toBe(true);
        expect(button('retake')).toBeNull();
      });

      it('retakes with Ctrl+Enter in the editor, and once', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        type(editorBox()!, 'Edited');
        const event = new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true });
        editorBox()!.dispatchEvent(event);
        await settle();
        expect(event.defaultPrevented).toBe(true);
        expect(onretake.mock.calls).toEqual([['job-review', { prompt: 'Edited' }]]);
        editorBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', metaKey: true, bubbles: true, cancelable: true }));
        await settle();
        expect(onretake).toHaveBeenCalledTimes(1);
      });

      it.each(['y', 'e'])('decides and opens nothing with %s from the page', async (key) => {
        render(withNext());
        promptLine()!.click();
        await settle();
        press(key, document.body);
        expect(onapprove).not.toHaveBeenCalled();
        expect(onretake).not.toHaveBeenCalled();
        expect(ondiscard).not.toHaveBeenCalled();
        expect(editorSubmit()!.dataset.action).toBe('retake');
      });

      it('types Space in the box instead of playing the clip', async () => {
        const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
        try {
          render(reviewing());
          promptLine()!.click();
          await settle();
          expect(press(' ', editorBox()!).defaultPrevented).toBe(false);
          expect(play).not.toHaveBeenCalled();
        } finally {
          play.mockRestore();
        }
      });

      it('lets the box and Cancel work, but not the submit, while the connection is down', async () => {
        const props = reactiveProps({ job: reviewing(), onapprove, onretake, ondiscard });
        component = mountComponent(ReviewStage, props);
        target = component.target;
        promptLine()!.click();
        await settle();
        props.job = reviewing({ connection: 'reconnecting' });
        await settle();
        expect(editor()).not.toBeNull();
        expect(editorSubmit()!.disabled).toBe(true);
        expect(editorBox()!.readOnly).toBe(false);
        expect(editorCancel()!.disabled).toBe(false);
        editorBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true }));
        expect(onretake).not.toHaveBeenCalled();
      });

      it('puts the keyboard away when the clip is tapped while the box has it, and keeps the text', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        await frame();
        type(editorBox()!, 'Draft');
        expect(document.activeElement).toBe(editorBox());
        target.querySelector('.review-media')!.dispatchEvent(new Event('pointerdown', { bubbles: true }));
        expect(document.activeElement).not.toBe(editorBox());
        expect(editorBox()!.value).toBe('Draft');
        expect(editor()).not.toBeNull();
      });
    });

    describe('Approve and edit the next part', () => {
      it('shows the split only when the review has a next part, even an empty one', async () => {
        render(withNext('She opens it.'));
        expect(chevron()).not.toBeNull();
        expect(chevron()!.getAttribute('aria-label')).toBe('More ways to approve');
        expect(chevron()!.getAttribute('aria-haspopup')).toBe('menu');
        expect(chevron()!.getAttribute('aria-expanded')).toBe('false');
        expect(button('approve')!.getAttribute('aria-keyshortcuts')).toBe('Y');
        await component!.unmount();
        render(withNext(''));
        expect(chevron()).not.toBeNull();
        await component!.unmount();
        render(withNext(null));
        expect(chevron()).toBeNull();
        expect(button('approve')).not.toBeNull();
      });

      it('approves with the main half without a body, and waits as a whole', () => {
        render(withNext());
        button('approve')!.click();
        flushSync();
        expect(onapprove.mock.calls).toEqual([['job-review']]);
        expect(chevron()!.disabled).toBe(true);
      });

      it('opens the editor from the chevron’s menu, prefilled with the next part’s text', async () => {
        render(withNext('She opens it.'));
        chevron()!.click();
        await settle();
        expect(menuItem()).not.toBeNull();
        expect(chevron()!.getAttribute('aria-expanded')).toBe('true');
        menuItem()!.click();
        await settle();
        expect(editor()).not.toBeNull();
        expect(editorBox()!.value).toBe('She opens it.');
        expect(editorBox()!.getAttribute('aria-label')).toBe('Action of part 3');
        expect(editorSubmit()!.dataset.action).toBe('approve-next');
        expect(chevron()).toBeNull();
        expect(onapprove).not.toHaveBeenCalled();
      });

      it('opens the editor with E, empty when the next part has no text yet, and not again while it is open', async () => {
        render(withNext(''));
        const event = press('e');
        expect(event.defaultPrevented).toBe(true);
        await settle();
        expect(editorTitle()!.textContent).toBe('Part 3 of 3');
        expect(editorBox()!.value).toBe('');
        expect(press('E', document.body).defaultPrevented).toBe(false);
      });

      it('ignores E without a next part, and while busy or offline', async () => {
        render(withNext(null));
        expect(press('e').defaultPrevented).toBe(false);
        expect(editor()).toBeNull();
        await component!.unmount();

        render(withNext());
        button('approve')!.click();
        flushSync();
        press('e');
        expect(editor()).toBeNull();
        await component!.unmount();

        render(withNext('x', { connection: 'reconnecting' }));
        press('e');
        expect(editor()).toBeNull();
      });

      it.each([
        ['edited', 'She waits.'],
        ['blank, so the part carries on from the clip', ''],
      ])('sends the %s text of the next part with the approve, and only that', async (_name, text) => {
        render(withNext());
        press('e');
        await settle();
        type(editorBox()!, text);
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review', { next_prompt: text }]]);
        expect(onretake).not.toHaveBeenCalled();
        expect(editor()!.getAttribute('aria-busy')).toBe('true');
      });

      it('approves plainly when the text is left as it was, with Ctrl+Enter too', async () => {
        render(withNext());
        press('e');
        await settle();
        editorBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true }));
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review']]);
      });

      it('keeps Retake’s editor on the clip’s own prompt on a review with a next part', async () => {
        render(withNext());
        promptLine()!.click();
        await settle();
        expect(editorTitle()!.textContent).toBe('Retake');
        expect(editorBox()!.value).toBe('She walks to the door.');
        editorCancel()!.click();
        await settle();
        expect(document.activeElement).toBe(promptLine());
      });
    });

    describe('closing and focusing the editor, however it was opened', () => {
      const openMenu = async () => { chevron()!.click(); await settle(); menuItem()!.click(); await settle(); await frame(); };
      const openers = {
        'the prompt line': { open: openRetake, back: promptLine, text: 'She walks to the door.' },
        E: { open: openNext, back: chevron, text: 'She opens it.' },
        'the chevron menu': { open: openMenu, back: chevron, text: 'She opens it.' },
      };
      type Opener = keyof typeof openers;
      const names = Object.keys(openers) as Opener[];
      const escape = () => new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });

      it.each(names)('sends nothing on Cancel, puts focus back where %s started, and drops the action and scene edits', async (name) => {
        render(sceneReview(SCENE));
        await openers[name].open();
        type(editorBox()!, 'Edited');
        await openScene();
        type(sceneBox()!, 'A beach.');
        editorCancel()!.click();
        await settle();
        expect(editor()).toBeNull();
        expect(document.activeElement).toBe(openers[name].back());
        expect(onapprove).not.toHaveBeenCalled();
        expect(onretake).not.toHaveBeenCalled();
        await openers[name].open();
        expect(editorBox()!.value).toBe(openers[name].text);
        expect(sceneLine()!.textContent).toContain(SCENE);
      });

      it.each(names.flatMap((name) => [[name, 'action'], [name, 'scene']] as const))('closes %s with Esc from the %s box without reaching the page, so Stop is not armed', async (name, from) => {
        render(sceneReview(SCENE));
        await openers[name].open();
        if (from === 'scene') await openScene();
        const event = escape();
        (from === 'scene' ? sceneBox()! : editorBox()!).dispatchEvent(event);
        await settle();
        expect(event.defaultPrevented).toBe(true);
        expect(editor()).toBeNull();
        expect(document.activeElement).toBe(openers[name].back());
        expect(onapprove).not.toHaveBeenCalled();
        expect(onretake).not.toHaveBeenCalled();
        // With the editor gone, Esc is the page's again.
        const second = escape();
        document.dispatchEvent(second);
        expect(second.defaultPrevented).toBe(false);
      });

      it.each([
        ['the prompt line', false, 'box'],
        ['the prompt line', true, 'heading'],
        ['E', true, 'box'],
        ['the chevron menu', true, 'heading'],
      ] as const)('starts from %s (touch screen: %s) in the %s', async (name, coarse, where) => {
        layoutMock.coarse = coarse;
        render(sceneReview(SCENE));
        await openers[name].open();
        if (where === 'box') {
          expect(document.activeElement).toBe(editorBox());
          expect(editorBox()!.selectionStart).toBe(openers[name].text.length);
        } else {
          expect(document.activeElement).toBe(editorTitle());
          expect(editorTitle()!.getAttribute('tabindex')).toBe('-1');
        }
      });

      it('closes, scene included, when the review changes under it, and opens on the new part’s text and scene', async () => {
        const props = reactiveProps({ job: sceneReview(SCENE), onapprove, onretake, ondiscard });
        component = mountComponent(ReviewStage, props);
        target = component.target;
        await openNext();
        await openScene();
        type(sceneBox()!, 'A beach.');
        const next = sceneReview('A beach.', { part: 14, parts: 16, finished: 13 }, 'Then she leaves.');
        next.review = { ...next.review!, version: 2, discard_label: 'Keep only parts 1–14' };
        props.job = next;
        await settle();
        expect(editor()).toBeNull();
        expect(button('discard')!.textContent?.trim()).toBe('Keep only parts 1–14');
        await openNext();
        expect(editorTitle()!.textContent).toBe('Part 15 of 16');
        expect(editorBox()!.value).toBe('Then she leaves.');
        expect(sceneLine()!.textContent).toContain('A beach.');
      });
    });

    describe('the scene in the editor', () => {
      it('shows the scene as a closed line that names it, described by the parts each editor reaches', async () => {
        const part = { part: 13, parts: 16, finished: 12 };
        const described = () => document.getElementById(sceneLine()!.getAttribute('aria-describedby')!)!.textContent;
        render(sceneReview(SCENE, part));
        await openNext();
        const line = sceneLine()!;
        expect(line.getAttribute('aria-expanded')).toBe('false');
        expect(line.textContent).toContain(SCENE);
        expect(line.getAttribute('aria-controls')).toBe(`${editor()!.id}-scene-box`);
        expect(sceneBox()).toBeNull();
        expect(undo()).toBeNull();
        expect(described()).toBe(reviewSceneScope('next', part));
        editorCancel()!.click();
        await settle();
        await openRetake();
        expect(described()).toBe(reviewSceneScope('retake', part));
        await component!.unmount();
        render(reviewing({ review: { iteration: 2, version: 1, prompt: 'A castle.', scene: SCENE } }));
        await openRetake();
        expect(sceneLine()!.hasAttribute('aria-describedby')).toBe(false);
        await openScene();
        expect(sceneBox()!.hasAttribute('aria-describedby')).toBe(false);
      });

      it('has no scene line for a review without a scene', async () => {
        render(sceneReview(undefined));
        await openRetake();
        expect(editor()).not.toBeNull();
        expect(sceneLine()).toBeNull();
        expect(sceneBox()).toBeNull();
      });

      it('opens the scene box with the caret at the end, and stays open', async () => {
        render(sceneReview(SCENE));
        await openNext();
        await openScene();
        expect(sceneLine()).toBeNull();
        expect(sceneBox()!.value).toBe(SCENE);
        expect(document.activeElement).toBe(sceneBox());
        expect(sceneBox()!.selectionStart).toBe(SCENE.length);
        expect(editorBox()!.value).toBe('She opens it.');
        type(sceneBox()!, SCENE);
        expect(sceneBox()).not.toBeNull();
      });

      it.each([
        ['approve', 'A beach at noon.'],
        ['retake', ''],
      ])('sends only the scene with the %s when only the scene changed, blank as an empty text', async (decision, scene) => {
        render(sceneReview(SCENE));
        await (decision === 'approve' ? openNext() : openRetake());
        await openScene();
        type(sceneBox()!, scene);
        editorSubmit()!.click();
        await settle();
        expect((decision === 'approve' ? onapprove : onretake).mock.calls).toEqual([['job-review', { scene }]]);
      });

      it('sends the action and the scene together, under the keys of each decision', async () => {
        render(sceneReview(SCENE));
        await openNext();
        type(editorBox()!, 'She waits.');
        await openScene();
        type(sceneBox()!, 'A beach.');
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review', { next_prompt: 'She waits.', scene: 'A beach.' }]]);
        await component!.unmount();

        render(sceneReview(SCENE));
        await openRetake();
        type(editorBox()!, 'She stops.');
        await openScene();
        type(sceneBox()!, 'A beach.');
        editorSubmit()!.click();
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review', { prompt: 'She stops.', scene: 'A beach.' }]]);
      });

      it('sends no body when the scene is opened and left as it was, or typed back', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        await openScene();
        editorSubmit()!.click();
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review']]);
        await component!.unmount();

        render(sceneReview(SCENE));
        await openNext();
        await openScene();
        type(sceneBox()!, 'Other.');
        type(sceneBox()!, SCENE);
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review']]);
      });

      it('offers Undo changes only while the scene differs, restores it and puts the caret back in the scene box', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        await openScene();
        expect(undo()).toBeNull();
        type(sceneBox()!, `${SCENE} More.`);
        expect(undo()).not.toBeNull();
        type(editorBox()!, 'She stops.');
        undo()!.click();
        await settle();
        expect(sceneBox()!.value).toBe(SCENE);
        expect(editorBox()!.value).toBe('She stops.');
        expect(undo()).toBeNull();
        expect(document.activeElement).toBe(sceneBox());
        expect(sceneBox()!.selectionStart).toBe(SCENE.length);
        expect(sceneLine()).toBeNull();
      });

      it('locks the boxes while sending, and keeps both texts, the open scene and the server’s reason when it refuses', async () => {
        let refuse!: (error: Error) => void;
        onretake.mockImplementationOnce(() => new Promise((_, reject) => { refuse = reject; }));
        render(sceneReview(SCENE));
        await openRetake();
        type(editorBox()!, 'She stops.');
        await openScene();
        type(sceneBox()!, 'A beach.');
        editorSubmit()!.click();
        await settle();
        expect(sceneBox()!.readOnly).toBe(true);
        expect(editorBox()!.readOnly).toBe(true);
        expect(undo()).toBeNull();
        refuse(new Error('Not now.'));
        await settle();
        expect(editor()!.querySelector('[role="alert"]')?.textContent).toContain('Not now.');
        expect(target.querySelectorAll('[role="alert"]')).toHaveLength(1);
        expect(sceneBox()!.value).toBe('A beach.');
        expect(sceneBox()!.readOnly).toBe(false);
        expect(editorBox()!.value).toBe('She stops.');
        expect(editorBox()!.readOnly).toBe(false);
        expect(editorSubmit()!.disabled).toBe(false);
        expect(undo()).not.toBeNull();
      });

    });

    it('disables the prompt line while the connection is down', () => {
      render(reviewing({ connection: 'reconnecting' }));
      expect(promptLine()!.disabled).toBe(true);
    });

    it('focuses the review itself, not Approve, so Enter and Space cannot approve an unwatched clip', () => {
      vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
      (document.activeElement as HTMLElement | null)?.blur();
      render(reviewing());
      expect(document.activeElement).toBe(target.querySelector('.review-stage'));
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
      press(' ', document.body);
      expect(onapprove).not.toHaveBeenCalled();
    });

    it('plays and pauses the clip with Space when no control has focus, and leaves Space to a focused button', () => {
      const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
      const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
      try {
        render(reviewing());
        expect(press(' ', document.body).defaultPrevented).toBe(true);
        expect(play).toHaveBeenCalledTimes(1);
        Object.defineProperty(video()!, 'paused', { configurable: true, value: false });
        press(' ', document.body);
        expect(pause).toHaveBeenCalled();
        play.mockClear();
        expect(press(' ', button('approve')!).defaultPrevented).toBe(false);
        expect(play).not.toHaveBeenCalled();
      } finally {
        play.mockRestore();
        pause.mockRestore();
      }
    });

    it('leaves Space alone behind a dialog', () => {
      const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
      try {
        render(reviewing());
        document.body.insertAdjacentHTML('beforeend', '<div role="dialog" aria-modal="true"></div>');
        press(' ', document.body);
        expect(play).not.toHaveBeenCalled();
      } finally {
        play.mockRestore();
      }
    });

    it('stops the player and drops its source when the review closes, so the browser stops buffering', () => {
      const pause = vi.spyOn(HTMLMediaElement.prototype, 'pause');
      const load = vi.spyOn(HTMLMediaElement.prototype, 'load');
      render(reviewing());
      const player = video()!;
      expect(player.getAttribute('src')).toBe('/jobs/job-review/review?v=1');
      flushSync(() => void component!.unmount());
      expect(pause).toHaveBeenCalled();
      expect(player.hasAttribute('src')).toBe(false);
      expect(load).toHaveBeenCalled();
    });

    it('says the clip can’t be shown, and keeps the buttons usable', () => {
      render(reviewing());
      video()!.dispatchEvent(new Event('error'));
      flushSync();
      expect(video()).toBeNull();
      button('discard')!.click();
      expect(ondiscard).toHaveBeenCalledWith('job-review');
    });
  });
});
