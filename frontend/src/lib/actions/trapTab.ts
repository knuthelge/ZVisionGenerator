const FOCUSABLE = 'button:not([disabled]), input:not([disabled]), [href], [tabindex]:not([tabindex="-1"])';

/**
 * Keep Tab inside a layer, wrapping at both ends.
 *
 * Tab on the last control moves to the first and Shift+Tab on the first moves to the last; so does either key on the
 * layer itself. Controls inside an `inert` or `hidden` subtree are skipped. A key press another handler has already
 * handled is left alone.
 */
export function trapTab(node: HTMLElement): { destroy: () => void } {
  function onKeydown(event: KeyboardEvent): void {
    if (event.key !== 'Tab' || event.defaultPrevented) return;
    const focusable = [...node.querySelectorAll<HTMLElement>(FOCUSABLE)].filter((el) => !el.closest('[inert], [hidden]'));
    if (focusable.length === 0) {
      event.preventDefault();
      return;
    }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    const at = document.activeElement;
    if (event.shiftKey && (at === first || at === node)) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && (at === last || at === node)) {
      event.preventDefault();
      first.focus();
    }
  }

  node.addEventListener('keydown', onKeydown);
  return { destroy: () => node.removeEventListener('keydown', onKeydown) };
}
