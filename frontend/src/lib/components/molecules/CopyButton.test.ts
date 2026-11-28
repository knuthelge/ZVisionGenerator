import { flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { toasts } from '$lib/state/toasts.svelte';

import { mountComponent, settle } from '../../../test-utils/mount';
import CopyButton from './CopyButton.svelte';

describe('CopyButton', () => {
  const writeText = vi.fn();
  const button = () => document.querySelector<HTMLButtonElement>('button')!;
  const status = () => document.querySelector('[role="status"]')!.textContent;

  beforeEach(() => {
    toasts.splice(0, toasts.length);
    writeText.mockReset().mockResolvedValue(undefined);
    vi.stubGlobal('isSecureContext', true);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true });
  });

  it('copies the exact text and shows a check with "Copied" for a moment, then goes back', async () => {
    vi.useFakeTimers();
    mountComponent(CopyButton, { text: '  exact\ntext ', label: 'Copy prompt', subject: 'prompt' });
    expect(button().getAttribute('aria-label')).toBe('Copy prompt');
    expect(button().textContent).not.toContain('Copied');

    button().click();
    await settle(0);

    expect(writeText).toHaveBeenCalledWith('  exact\ntext ');
    expect(button().textContent).toContain('Copied');
    expect(status()).toBe('Copied');

    await settle(1500);
    expect(button().textContent).not.toContain('Copied');
    expect(status()).toBe('');
  });

  it('keeps the check for a full moment after the latest press when pressed twice', async () => {
    vi.useFakeTimers();
    mountComponent(CopyButton, { text: 'a', label: 'Copy a', subject: 'a' });

    button().click();
    await settle(1000);
    button().click();
    await settle(1000);
    expect(button().textContent).toContain('Copied');

    await settle(600);
    expect(button().textContent).not.toContain('Copied');
  });

  it('selects the text and says to copy it by hand when the clipboard is not available', async () => {
    vi.stubGlobal('isSecureContext', false);
    const holder = document.createElement('p');
    holder.textContent = 'the words';
    document.body.appendChild(holder);
    mountComponent(CopyButton, { text: 'the words', label: 'Copy prompt', subject: 'prompt', target: () => holder });

    button().click();
    await settle();

    expect(window.getSelection()?.toString()).toBe('the words');
    expect(toasts.map((toast) => toast.type)).toEqual(['info']);
    expect(button().textContent).not.toContain('Copied');
    flushSync();
  });
});
