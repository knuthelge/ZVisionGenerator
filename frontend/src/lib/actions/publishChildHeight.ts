interface PublishChildHeightOptions {
  /** Picks the descendant to measure. */
  selector: string;
  /** The custom property that carries its height, set on the node itself. */
  name: string;
}

/**
 * Publish the height of a descendant as a CSS custom property on the node, for the node's other children to stay clear of it.
 *
 * The Lyrics box's head sticks to the top of the scrolling pane, and its sections scroll into view below it by reading how tall it is.
 * That height differs between a mouse and a finger and with the font, so it is measured, not written down. The property is removed
 * when the node goes away.
 */
export function publishChildHeight(node: HTMLElement, { selector, name }: PublishChildHeightOptions): { destroy: () => void } {
  const child = node.querySelector(selector);
  if (child === null) return { destroy() {} };
  const publish = (): void => {
    node.style.setProperty(name, `${Math.ceil(child.getBoundingClientRect().height)}px`);
  };
  publish();
  const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(publish);
  observer?.observe(child);
  return {
    destroy() {
      observer?.disconnect();
      node.style.removeProperty(name);
    },
  };
}
