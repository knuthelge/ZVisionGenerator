/** How long after a drop the click that the release of a finger sends can still arrive. */
const CLICK_WINDOW_MS = 300;

/**
 * Swallow the one click that follows a drop: a finger lifted over a row is followed by a `click` on whatever is under it, which
 * would open the row. The guard is gone at that click, at the next press, or after a short while, so it never eats a click the user
 * means. Only a click that comes from a pointer is swallowed: a click that a key or an assistive technology sends has no click count
 * (`detail` is 0), and goes through. Returns a function that takes the guard off at once.
 */
export function swallowNextClick(): () => void {
  const swallow = (event: Event): void => {
    if ((event as UIEvent).detail === 0) return;
    event.preventDefault();
    event.stopPropagation();
    release();
  };
  const timer = setTimeout(() => release(), CLICK_WINDOW_MS);
  function release(): void {
    clearTimeout(timer);
    window.removeEventListener('click', swallow, true);
    window.removeEventListener('pointerdown', release, true);
  }
  window.addEventListener('click', swallow, true);
  window.addEventListener('pointerdown', release, true);
  return release;
}
