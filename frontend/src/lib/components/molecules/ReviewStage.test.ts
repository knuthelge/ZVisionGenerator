import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ActiveJobState } from '$lib/types';

const layoutMock = vi.hoisted(() => ({ compact: false, short: false, narrow: false, tall: false, coarse: false, mode: 'wide' }));

vi.mock('$lib/state/layoutMode.svelte', () => ({ layout: layoutMock }));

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
      ['no Audio setting', {}, true],
      ['an audio track', { audio_track_path: '/tracks/song.mp3' }, false],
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

    it.each([
      ['one clip', {}, 'Ready for review', true],
      ['a part of a video made in parts', { videoPart: { part: 2, parts: 3, finished: 1 } }, 'Part 2 of 3', false],
      ['a video of a batch', { runs: 4 }, 'Video 2 of 4', false],
      ['a part of a video of a batch', { runs: 4, videoPart: { part: 2, parts: 3, finished: 1 } }, 'Video 2 of 4 · Part 2 of 3', false],
    ])('says where %s is, or only that it is ready', (_name, overrides, text, hidden) => {
      render(reviewing({ runs: 1, promptCount: 1, ...overrides }));
      expect(status()?.textContent).toBe(text);
      expect(status()?.classList.contains('sr-only')).toBe(hidden);
    });

    it('names the part in the dialog label', async () => {
      render(reviewing({ videoPart: { part: 2, parts: 3, finished: 1 } }));
      expect(target.querySelector('[role="dialog"]')?.getAttribute('aria-label')).toBe('Review, part 2 of 3');
      await component!.unmount();
      render(reviewing());
      expect(target.querySelector('[role="dialog"]')?.getAttribute('aria-label')).toBe('Review');
    });

    it('has three text-only buttons, the third named by the server, with their keys', () => {
      render(reviewing({ review: { iteration: 2, version: 1, prompt: 'p', start: 0, discard_label: 'Keep only parts 1–12' } }));
      const buttons = [...target.querySelectorAll<HTMLButtonElement>('[data-decision]')];
      expect(buttons.map((element) => [element.dataset.decision, element.textContent?.trim(), element.title, element.getAttribute('aria-keyshortcuts')])).toEqual([
        ['approve', 'Approve', 'Approve (Y)', 'Y'],
        ['retake', 'Retake', 'Retake (R)', 'R'],
        ['discard', 'Keep only parts 1–12', 'Keep only parts 1–12 (N)', 'N'],
      ]);
      for (const element of buttons) {
        expect(element.querySelector('svg, kbd')).toBeNull();
        expect(element.hasAttribute('aria-label')).toBe(false);
      }
    });

    it('decides with the buttons and with Y and N', () => {
      render(reviewing());
      press('y');
      expect(onapprove).toHaveBeenCalledWith('job-review');
      expect(button('discard')!.disabled).toBe(true);
      expect(target.querySelector('.ui-action-bar')?.getAttribute('aria-busy')).toBe('true');
      expect(promptLine()!.disabled).toBe(true);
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

    it('shows the prompt with the word Edit, and a placeholder when the prompt is blank', async () => {
      render(reviewing());
      expect(promptLine()!.querySelector('.review-prompt-text')?.textContent).toBe('She walks to the door.');
      expect(promptLine()!.textContent).toContain('Edit');
      await component!.unmount();
      render(reviewing({ review: { iteration: 2, version: 1, prompt: '  ', start: 0, discard_label: 'Discard video' } }));
      expect(promptLine()!.querySelector('.review-prompt-text')?.textContent).toBe('What happens');
    });

    it('points the prompt line at the editor it opens, without calling it a dialog', async () => {
      render(reviewing());
      expect(promptLine()!.hasAttribute('aria-haspopup')).toBe(false);
      expect(promptLine()!.getAttribute('aria-expanded')).toBe('false');
      expect(promptLine()!.getAttribute('aria-controls')).toBe('review-editor');
      promptLine()!.click();
      await settle();
      expect(editor()!.id).toBe('review-editor');
    });

    describe('the inline editor', () => {
      it('opens on the prompt line under the clip, with the clip’s own text and no body for a plain Retake', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        expect(editor()).not.toBeNull();
        expect(editorTitle()!.textContent).toBe('Retake');
        expect(editor()!.getAttribute('aria-labelledby')).toBe(editorTitle()!.id);
        expect(editorBox()!.value).toBe('She walks to the door.');
        expect(editorBox()!.getAttribute('aria-label')).toBe('Action');
        expect(editorSubmit()!.dataset.action).toBe('retake');
        expect(editorSubmit()!.textContent?.trim()).toBe('Retake');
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

      it('sends nothing on Cancel, puts focus back on the prompt line, and the edit is gone the next time it opens', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        type(editorBox()!, 'Edited');
        editorCancel()!.click();
        await settle();
        expect(editor()).toBeNull();
        expect(onretake).not.toHaveBeenCalled();
        expect(document.activeElement).toBe(promptLine());
        promptLine()!.click();
        await settle();
        expect(editorBox()!.value).toBe('She walks to the door.');
      });

      it('closes with Esc without reaching the page, so Stop is not armed', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        const event = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
        editorBox()!.dispatchEvent(event);
        await settle();
        expect(event.defaultPrevented).toBe(true);
        expect(editor()).toBeNull();
        expect(document.activeElement).toBe(promptLine());
        expect(onretake).not.toHaveBeenCalled();
        // With the editor gone, Esc is the page's again.
        const second = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
        document.dispatchEvent(second);
        expect(second.defaultPrevented).toBe(false);
      });

      it.each(['y', 'r', 'n', 'e', 'Y'])('decides and opens nothing with %s, from the box, its buttons, the heading or the page', async (key) => {
        render(withNext());
        promptLine()!.click();
        await settle();
        for (const from of [editorBox()!, editorSubmit()!, editorCancel()!, editorTitle()!, document.body]) press(key, from);
        expect(onapprove).not.toHaveBeenCalled();
        expect(onretake).not.toHaveBeenCalled();
        expect(ondiscard).not.toHaveBeenCalled();
        expect(editorTitle()!.textContent).toBe('Retake');
      });

      it('plays and pauses the clip with Space when nothing has focus, and types Space in the box', async () => {
        const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
        try {
          render(reviewing());
          promptLine()!.click();
          await settle();
          expect(press(' ', editorBox()!).defaultPrevented).toBe(false);
          expect(play).not.toHaveBeenCalled();
          expect(press(' ', editorTitle()!).defaultPrevented).toBe(true);
          expect(play).toHaveBeenCalledTimes(1);
        } finally {
          play.mockRestore();
        }
      });

      it('keeps the editor open with the text and the reason when the server refuses the retake, and does not repeat it on the screen', async () => {
        onretake.mockRejectedValueOnce(new Error('The prompt can’t be blank.'));
        render(reviewing());
        promptLine()!.click();
        await settle();
        type(editorBox()!, ' ');
        editorSubmit()!.click();
        await settle();
        expect(editor()).not.toBeNull();
        expect(editorBox()!.value).toBe(' ');
        expect(editor()!.querySelector('[role="alert"]')?.textContent).toContain('The decision didn’t go through. The prompt can’t be blank.');
        expect(editorSubmit()!.disabled).toBe(false);
        expect(editorBox()!.readOnly).toBe(false);
        expect(target.querySelectorAll('[role="alert"]')).toHaveLength(1);
      });

      it('forgets a refusal when the editor is cancelled', async () => {
        onretake.mockRejectedValueOnce(new Error('Not now.'));
        render(reviewing());
        promptLine()!.click();
        await settle();
        editorSubmit()!.click();
        await settle();
        expect(editor()!.textContent).toContain('Not now.');
        editorCancel()!.click();
        await settle();
        expect(target.querySelector('[role="alert"]')).toBeNull();
        promptLine()!.click();
        await settle();
        expect(editor()!.querySelector('[role="alert"]')).toBeNull();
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

      it('closes when the review changes under it', async () => {
        const props = reactiveProps({ job: reviewing(), onapprove, onretake, ondiscard });
        component = mountComponent(ReviewStage, props);
        target = component.target;
        promptLine()!.click();
        await settle();
        expect(editor()).not.toBeNull();
        props.job = reviewing({ review: { iteration: 2, version: 2, prompt: 'Next part.', start: 5, discard_label: 'Keep only part 1' } });
        await settle();
        expect(editor()).toBeNull();
        expect(button('discard')!.textContent?.trim()).toBe('Keep only part 1');
      });

      it('starts in the box with the caret at the end on a mouse screen, and on the heading on a touch screen', async () => {
        render(reviewing());
        promptLine()!.click();
        await settle();
        await frame();
        expect(document.activeElement).toBe(editorBox());
        expect(editorBox()!.selectionStart).toBe('She walks to the door.'.length);
        await component!.unmount();

        layoutMock.coarse = true;
        render(reviewing());
        promptLine()!.click();
        await settle();
        await frame();
        expect(document.activeElement).toBe(editorTitle());
        expect(editorTitle()!.getAttribute('tabindex')).toBe('-1');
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

      it('leaves Approve plain for an image’s review', () => {
        render(makeJob({ review: { iteration: 1, next_prompt: 'x' } }));
        expect(chevron()).toBeNull();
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
        expect(menuItem()?.textContent).toContain('Approve and edit next part…');
        expect(chevron()!.getAttribute('aria-expanded')).toBe('true');
        menuItem()!.click();
        await settle();
        expect(editor()).not.toBeNull();
        expect(editorTitle()!.textContent).toBe('Part 3 of 3');
        expect(editorBox()!.value).toBe('She opens it.');
        expect(editorBox()!.getAttribute('aria-label')).toBe('Action of part 3');
        expect(editorBox()!.getAttribute('placeholder')).toBe('Leave empty to carry on from this clip');
        expect(editorSubmit()!.dataset.action).toBe('approve-next');
        expect(editorSubmit()!.textContent?.trim()).toBe('Approve and continue');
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

      it('opens once for a held E', async () => {
        render(withNext());
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'e', repeat: true, bubbles: true, cancelable: true }));
        flushSync();
        expect(editor()).toBeNull();
      });

      it('ignores E without a next part, in a field or a menu, with a modifier, and while busy or offline', async () => {
        render(withNext(null));
        expect(press('e').defaultPrevented).toBe(false);
        expect(editor()).toBeNull();
        await component!.unmount();

        render(withNext());
        const field = document.createElement('textarea');
        document.body.appendChild(field);
        press('e', field);
        document.body.insertAdjacentHTML('beforeend', '<div role="menu"><button role="menuitem" id="other-menu-item">x</button></div>');
        press('e', document.getElementById('other-menu-item')!);
        document.dispatchEvent(new KeyboardEvent('keydown', { key: 'e', ctrlKey: true, bubbles: true, cancelable: true }));
        flushSync();
        expect(editor()).toBeNull();
        button('approve')!.click();
        flushSync();
        press('e');
        expect(editor()).toBeNull();
        await component!.unmount();

        render(withNext('x', { connection: 'reconnecting' }));
        press('e');
        expect(editor()).toBeNull();
      });

      it('sends the edited text of the next part with the approve, and only that', async () => {
        render(withNext());
        press('e');
        await settle();
        type(editorBox()!, 'She waits.');
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review', { next_prompt: 'She waits.' }]]);
        expect(onretake).not.toHaveBeenCalled();
        expect(editor()!.getAttribute('aria-busy')).toBe('true');
      });

      it('sends a blank next part as an empty text, so the part carries on from the clip', async () => {
        render(withNext());
        press('e');
        await settle();
        type(editorBox()!, '');
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review', { next_prompt: '' }]]);
      });

      it('approves plainly when the text is left as it was, with Ctrl+Enter too', async () => {
        render(withNext());
        press('e');
        await settle();
        editorBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true }));
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review']]);
      });

      it('keeps the editor open with the text and the reason when the approve is refused', async () => {
        onapprove.mockRejectedValueOnce(new Error('A decision was already made.'));
        render(withNext());
        press('e');
        await settle();
        type(editorBox()!, 'She waits.');
        editorSubmit()!.click();
        await settle();
        expect(editorBox()!.value).toBe('She waits.');
        expect(editor()!.querySelector('[role="alert"]')?.textContent).toContain('A decision was already made.');
        expect(editorSubmit()!.disabled).toBe(false);
      });

      it('puts focus on the chevron after Cancel and after Esc, however the editor was opened', async () => {
        render(withNext());
        press('e');
        await settle();
        editorCancel()!.click();
        await settle();
        expect(editor()).toBeNull();
        expect(document.activeElement).toBe(chevron());
        expect(onapprove).not.toHaveBeenCalled();

        chevron()!.click();
        await settle();
        menuItem()!.click();
        await settle();
        editorBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
        await settle();
        expect(editor()).toBeNull();
        expect(document.activeElement).toBe(chevron());
      });

      it('starts in the box for E on a touch screen, and on the heading for the menu', async () => {
        layoutMock.coarse = true;
        render(withNext());
        press('e');
        await settle();
        await frame();
        expect(document.activeElement).toBe(editorBox());
        editorCancel()!.click();
        await settle();
        chevron()!.click();
        await settle();
        menuItem()!.click();
        await settle();
        await frame();
        expect(document.activeElement).toBe(editorTitle());
      });

      it('closes when the next part arrives, and opens on the new part’s text', async () => {
        const props = reactiveProps({ job: withNext('She opens it.'), onapprove, onretake, ondiscard });
        component = mountComponent(ReviewStage, props);
        target = component.target;
        press('e');
        await settle();
        expect(editor()).not.toBeNull();
        props.job = withNext('Then she leaves.', { review: { iteration: 2, version: 2, prompt: 'She opens it.', start: 5, discard_label: 'Keep only parts 1–3', next_prompt: 'Then she leaves.' }, videoPart: { part: 3, parts: 4, finished: 2 } });
        await settle();
        expect(editor()).toBeNull();
        press('e');
        await settle();
        expect(editorTitle()!.textContent).toBe('Part 4 of 4');
        expect(editorBox()!.value).toBe('Then she leaves.');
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

    describe('the scene in the editor', () => {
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

      it('shows the scene as a closed line that names it, says Edit, and is described by the parts it reaches', async () => {
        render(sceneReview(SCENE));
        await openNext();
        const line = sceneLine()!;
        expect(line.getAttribute('aria-expanded')).toBe('false');
        expect(line.textContent).toContain(SCENE);
        expect(line.textContent).toContain('Edit');
        expect(line.getAttribute('aria-controls')).toBe(`${editor()!.id}-scene-box`);
        expect(document.getElementById(line.getAttribute('aria-describedby')!)!.textContent).toBe('Parts 14–16');
        expect(sceneBox()).toBeNull();
        expect(undo()).toBeNull();
      });

      it('shows None and Add for a blank scene', async () => {
        render(sceneReview(''));
        await openRetake();
        expect(sceneLine()!.textContent).toContain('None');
        expect(sceneLine()!.textContent).toContain('Add');
      });

      it('has no scene line for a review without a scene', async () => {
        render(sceneReview(undefined));
        await openRetake();
        expect(editor()).not.toBeNull();
        expect(sceneLine()).toBeNull();
        expect(sceneBox()).toBeNull();
      });

      it('names the parts a retake reaches, and none for a single clip', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        expect(document.getElementById(sceneLine()!.getAttribute('aria-describedby')!)!.textContent).toBe('Parts 13–16');
        await component!.unmount();
        render(reviewing({ review: { iteration: 2, version: 1, prompt: 'A castle.', scene: SCENE } }));
        await openRetake();
        expect(sceneLine()!.hasAttribute('aria-describedby')).toBe(false);
        await openScene();
        expect(sceneBox()!.hasAttribute('aria-describedby')).toBe(false);
      });

      it('opens on Edit with the caret at the end of the scene box, and stays open', async () => {
        render(sceneReview(SCENE));
        await openNext();
        await openScene();
        expect(sceneLine()).toBeNull();
        expect(sceneBox()!.value).toBe(SCENE);
        expect(document.activeElement).toBe(sceneBox());
        expect(sceneBox()!.selectionStart).toBe(SCENE.length);
        expect(sceneBox()!.getAttribute('placeholder')).toBe('Who and where, look, style, camera');
        const label = editor()!.querySelector<HTMLLabelElement>(`label[for="${sceneBox()!.id}"]`);
        expect(label?.textContent).toBe('Scene');
        expect(document.getElementById(sceneBox()!.getAttribute('aria-describedby')!)!.textContent).toBe('· Parts 14–16');
        expect(editorBox()!.value).toBe('She opens it.');
        type(sceneBox()!, SCENE);
        expect(sceneBox()).not.toBeNull();
      });

      it('sends only the scene with the approve when only the scene changed', async () => {
        render(sceneReview(SCENE));
        await openNext();
        await openScene();
        type(sceneBox()!, 'A beach at noon.');
        editorSubmit()!.click();
        await settle();
        expect(onapprove.mock.calls).toEqual([['job-review', { scene: 'A beach at noon.' }]]);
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

      it('sends a blank scene as an empty text', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        await openScene();
        type(sceneBox()!, '');
        editorSubmit()!.click();
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review', { scene: '' }]]);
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

      it('submits with Ctrl+Enter from the scene box', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        await openScene();
        type(sceneBox()!, 'A beach.');
        sceneBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true }));
        await settle();
        expect(onretake.mock.calls).toEqual([['job-review', { scene: 'A beach.' }]]);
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

      it('drops the action and the scene edit on Cancel and on Esc', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        await openScene();
        type(sceneBox()!, 'A beach.');
        editorCancel()!.click();
        await settle();
        expect(editor()).toBeNull();
        expect(onretake).not.toHaveBeenCalled();
        await openRetake();
        expect(sceneLine()!.textContent).toContain(SCENE);
        await openScene();
        type(sceneBox()!, 'A beach.');
        sceneBox()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
        await settle();
        expect(editor()).toBeNull();
        expect(onretake).not.toHaveBeenCalled();
      });

      it('keeps both texts and the open scene when the server refuses, and locks the scene while sending', async () => {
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
        expect(undo()).toBeNull();
        refuse(new Error('Not now.'));
        await settle();
        expect(editor()!.querySelector('[role="alert"]')?.textContent).toContain('Not now.');
        expect(sceneBox()!.value).toBe('A beach.');
        expect(sceneBox()!.readOnly).toBe(false);
        expect(editorBox()!.value).toBe('She stops.');
        expect(undo()).not.toBeNull();
      });

      it('disables the closed line while a decision is on its way', async () => {
        onretake.mockReturnValueOnce(new Promise(() => {}));
        render(sceneReview(SCENE));
        await openRetake();
        editorSubmit()!.click();
        await settle();
        expect(sceneLine()!.disabled).toBe(true);
      });

      it('closes the editor, scene included, when the review changes under it', async () => {
        const props = reactiveProps({ job: sceneReview(SCENE), onapprove, onretake, ondiscard });
        component = mountComponent(ReviewStage, props);
        target = component.target;
        await openNext();
        await openScene();
        type(sceneBox()!, 'A beach.');
        props.job = sceneReview('A beach.', { part: 14, parts: 16, finished: 13 });
        props.job.review!.version = 2;
        await settle();
        expect(editor()).toBeNull();
        await openNext();
        expect(sceneLine()!.textContent).toContain('A beach.');
      });

      it('leaves Y, R, N and E inert while the scene is open', async () => {
        render(sceneReview(SCENE));
        await openNext();
        await openScene();
        for (const key of ['y', 'r', 'n', 'e']) press(key, sceneBox()!);
        expect(onapprove).not.toHaveBeenCalled();
        expect(onretake).not.toHaveBeenCalled();
        expect(ondiscard).not.toHaveBeenCalled();
        expect(sceneBox()!.value).toBe(SCENE);
      });

      it('names the action box of a retake Action', async () => {
        render(sceneReview(SCENE));
        await openRetake();
        expect(editorBox()!.getAttribute('aria-label')).toBe('Action');
      });
    });

    it('disables the prompt line and the buttons while the connection is down', () => {
      render(reviewing({ connection: 'reconnecting' }));
      expect(promptLine()!.disabled).toBe(true);
      expect(button('retake')!.disabled).toBe(true);
      press('r');
      expect(onretake).not.toHaveBeenCalled();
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
      expect(target.querySelector('.ui-help')?.textContent).toBe('This clip can’t be shown.');
      button('discard')!.click();
      expect(ondiscard).toHaveBeenCalledWith('job-review');
    });
  });
});
