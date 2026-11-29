import { prefersReducedMotion } from '$lib/reducedMotion';

/** How long a section takes to slide into its new place. */
const SLIDE_MS = 180;

/** The timer that takes an element's slide transition off again, so a slide that starts mid-way is not cut short by the last one's. */
const timers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();

/** Where each of *els* is drawn now, a slide in progress included. */
export function drawnTops(els: readonly HTMLElement[]): number[] {
  return els.map((el) => el.getBoundingClientRect().top);
}

/** Where each of *els* is drawn now, by its `data-slide-key`. */
export function topsByKey(els: readonly HTMLElement[]): Map<string, number> {
  const tops = drawnTops(els);
  return new Map(els.map((el, at) => [el.dataset.slideKey!, tops[at]]));
}

/** Take every slide off *els* at once. */
export function clearSlides(els: readonly HTMLElement[]): void {
  for (const el of els) {
    clearTimeout(timers.get(el));
    el.style.transition = '';
    el.style.transform = '';
  }
}

/**
 * Slide each of *els* from the height it was drawn at (*was*, from `drawnTops` before the layout changed) to where the layout has put
 * it, over 180ms. With *animate* off, or when the user wants less movement, they just take their places. A transform lives only for
 * the length of the slide.
 */
export function slideFrom(els: readonly HTMLElement[], was: readonly (number | undefined)[], animate: boolean): void {
  clearSlides(els);
  if (!animate || prefersReducedMotion()) return;
  const moving: HTMLElement[] = [];
  els.forEach((el, at) => {
    const before = was[at];
    if (before === undefined) return;
    const shift = before - el.getBoundingClientRect().top;
    if (Math.abs(shift) <= 0.5) return;
    el.style.transform = `translateY(${shift}px)`;
    moving.push(el);
  });
  if (moving.length === 0) return;
  // Settle the starting transform before the transition is switched on.
  void moving[0].offsetHeight;
  for (const el of moving) {
    el.style.transition = `transform ${SLIDE_MS}ms var(--ease-standard)`;
    el.style.transform = '';
    timers.set(el, setTimeout(() => { el.style.transition = ''; }, SLIDE_MS + 20));
  }
}

/** Slide *els* from where *was* drew their key; an element with no key in it (the one just opened) does not slide. */
export function slideByKey(els: readonly HTMLElement[], was: ReadonlyMap<string, number>, animate: boolean): void {
  slideFrom(els, els.map((el) => was.get(el.dataset.slideKey!)), animate);
}
