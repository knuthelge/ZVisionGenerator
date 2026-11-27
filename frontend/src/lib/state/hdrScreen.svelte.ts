/** Media query that matches a screen able to show HDR. */
export const HDR_SCREEN_QUERY = '(dynamic-range: high)';

let _high = $state(false);

if (typeof matchMedia === 'function') {
  const list = matchMedia(HDR_SCREEN_QUERY);
  _high = list.matches;
  list.addEventListener('change', (event) => { _high = event.matches; });
}

/** Whether the screen the window is on can show HDR; follows the window to another screen. False where `matchMedia` is missing. */
export const hdrScreen = {
  get high(): boolean { return _high; },
};
