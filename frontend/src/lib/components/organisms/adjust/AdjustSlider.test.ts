import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';

import { mountComponent } from '../../../../test-utils/mount';
import AdjustSlider from './AdjustSlider.svelte';

const NOOP = (): void => {};

function mountSlider(props: Record<string, unknown>) {
  mountComponent(AdjustSlider, { label: 'Detail', value: 5, oninput: NOOP, onreset: NOOP, ...props });
  return document.querySelector('input[type="range"]') as HTMLInputElement;
}

function type(input: HTMLInputElement, value: string): void {
  input.value = value;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  flushSync();
}

describe('AdjustSlider, one-sided', () => {
  const range = { min: 0, max: 10 };

  it("fills the track by the value's place in the range", () => {
    const input = mountSlider({ range });
    expect(input.style.getPropertyValue('--fill')).toBe('50%');
    expect(input.min).toBe('0');
    expect(input.max).toBe('10');
  });

  it('names the value plainly, with no sign', () => {
    const input = mountSlider({ range, value: 7 });
    expect(input.getAttribute('aria-valuetext')).toBe('7');
    expect(document.body.textContent).toContain('7');
    expect(document.querySelector(`label[for="${input.id}"]`)?.textContent).toBe('Detail');
  });

  it('reports the value on input but calls onchange only on change', () => {
    const oninput = vi.fn();
    const onchange = vi.fn();
    const input = mountSlider({ range, oninput, onchange });

    type(input, '8');
    expect(oninput).toHaveBeenCalledWith(8);
    expect(onchange).not.toHaveBeenCalled();

    input.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledOnce();
    expect(onchange).toHaveBeenCalledWith(8);
  });

  it('disables the input and reads "Off"', () => {
    const input = mountSlider({ label: 'Colours', value: 2, range: { min: 2, max: 64 }, disabled: true });
    expect(input.disabled).toBe(true);
    expect(input.getAttribute('aria-valuetext')).toBe('Off');
    expect(document.body.textContent).toContain('Off');
  });

  it('calls onreset for a double-click, and the caller picks the value', () => {
    const onreset = vi.fn();
    const input = mountSlider({ range, onreset });
    input.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
    expect(onreset).toHaveBeenCalledOnce();
  });
});

describe('AdjustSlider, bipolar', () => {
  it('still runs from -100 to 100 with a signed value', () => {
    const input = mountSlider({ label: 'Exposure', value: 25 });
    expect(input.min).toBe('-100');
    expect(input.max).toBe('100');
    expect(input.getAttribute('aria-valuetext')).toBe('+25');
  });
});
