/** The nearest ancestor of *node* that scrolls on its own, or null when only the page does. */
export function scrollPane(node: HTMLElement): HTMLElement | null {
  for (let el = node.parentElement; el !== null; el = el.parentElement) {
    if (/auto|scroll|overlay/.test(getComputedStyle(el).overflowY)) return el;
  }
  return null;
}
