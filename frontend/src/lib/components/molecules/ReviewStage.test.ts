import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ActiveJobState } from '$lib/types';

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
    const editor = () => document.querySelector<HTMLElement>('[role="dialog"][aria-label="Retake"]');
    const editorBox = () => editor()?.querySelector<HTMLTextAreaElement>('textarea') ?? null;
    const editorRetake = () => editor()?.querySelector<HTMLButtonElement>('[data-action="retake"]') ?? null;
    const reviewing = (overrides: Partial<ActiveJobState> = {}) => videoJob({
      review: { iteration: 2, version: 1, prompt: 'She walks to the door.', start: 3.5, discard_label: 'Discard video' },
      settings: { audio: ['on', 'false'] }, ...overrides,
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
      expect(promptLine()!.getAttribute('aria-haspopup')).toBe('dialog');
      await component!.unmount();
      render(reviewing({ review: { iteration: 2, version: 1, prompt: '  ', start: 0, discard_label: 'Discard video' } }));
      expect(promptLine()!.querySelector('.review-prompt-text')?.textContent).toBe('What happens');
    });

    it('opens the editor on the prompt line with the clip’s own text, and a plain Retake there sends no body', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      expect(editor()).not.toBeNull();
      expect(editorBox()!.value).toBe('She walks to the door.');
      expect(editorBox()!.getAttribute('aria-label')).toBe('Prompt');
      editorRetake()!.click();
      await settle();
      expect(onretake.mock.calls).toEqual([['job-review']]);
    });

    it('sends the edited prompt, and only the prompt, with Retake in the editor', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      type(editorBox()!, 'She stops and turns.');
      editorRetake()!.click();
      await settle();
      expect(onretake.mock.calls).toEqual([['job-review', { prompt: 'She stops and turns.' }]]);
      expect(editor()).toBeNull();
      expect(button('retake')!.disabled).toBe(true);
    });

    it('retakes with Ctrl+Enter in the editor', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      type(editorBox()!, 'Edited');
      const event = new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true, cancelable: true });
      editorBox()!.dispatchEvent(event);
      await settle();
      expect(event.defaultPrevented).toBe(true);
      expect(onretake.mock.calls).toEqual([['job-review', { prompt: 'Edited' }]]);
    });

    it('sends nothing on Cancel, and the edit is gone the next time it opens', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      type(editorBox()!, 'Edited');
      editor()!.querySelector<HTMLButtonElement>('.ui-btn:not(.ui-btn-primary):not(.modal-close)')!.click();
      await settle();
      expect(editor()).toBeNull();
      expect(onretake).not.toHaveBeenCalled();
      expect(document.activeElement).toBe(promptLine());
      promptLine()!.click();
      await settle();
      expect(editorBox()!.value).toBe('She walks to the door.');
    });

    it('closes the editor with Esc and the Close button', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      await settle();
      expect(editor()).toBeNull();
      promptLine()!.click();
      await settle();
      editor()!.querySelector<HTMLButtonElement>('.modal-close')!.click();
      await settle();
      expect(editor()).toBeNull();
      expect(onretake).not.toHaveBeenCalled();
    });

    it('decides nothing when y, r or n is typed in the editor, or pressed while it is open', async () => {
      render(reviewing());
      promptLine()!.click();
      await settle();
      for (const key of ['y', 'r', 'n', 'Y']) press(key, editorBox()!);
      for (const key of ['y', 'r', 'n']) press(key);
      expect(onapprove).not.toHaveBeenCalled();
      expect(onretake).not.toHaveBeenCalled();
      expect(ondiscard).not.toHaveBeenCalled();
    });

    it('keeps the editor open with the text and the reason when the server refuses the retake', async () => {
      onretake.mockRejectedValueOnce(new Error('The prompt can’t be blank.'));
      render(reviewing());
      promptLine()!.click();
      await settle();
      type(editorBox()!, ' ');
      editorRetake()!.click();
      await settle();
      expect(editor()).not.toBeNull();
      expect(editorBox()!.value).toBe(' ');
      expect(editor()!.querySelector('[role="alert"]')?.textContent).toContain('The decision didn’t go through. The prompt can’t be blank.');
      expect(editorRetake()!.disabled).toBe(false);
      // The review screen under it does not repeat the refusal.
      expect(target.querySelector('[role="alert"]')).toBeNull();
    });

    it('shows a refusal of a button above the prompt line, and enables the buttons again', async () => {
      onapprove.mockRejectedValueOnce(new Error('A decision was already made.'));
      render(reviewing());
      button('approve')!.click();
      await settle();
      expect(target.querySelector('[role="alert"]')?.textContent).toContain('The decision didn’t go through. A decision was already made.');
      expect(button('approve')!.disabled).toBe(false);
      expect(promptLine()!.disabled).toBe(false);
    });

    it('closes the editor when the review changes under it', async () => {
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

    it('leaves Space alone behind a dialog', async () => {
      const play = vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue();
      try {
        render(reviewing());
        promptLine()!.click();
        await settle();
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
