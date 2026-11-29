/** How long a dropped item shows its ring. This must match the `drag-landed` animation of `[data-landed]` in `frontend/src/app/global.css`. */
export const LANDED_MS = 900;
/** What the clone's root gives up, so the wrapper alone draws the lifted surface and a slide in progress on the origin does not ride along. */
const NEUTRAL_ROOT: readonly (readonly [string, string])[] = [
  ['margin', '0'],
  ['background', 'none'],
  ['box-shadow', 'none'],
  ['animation', 'none'],
  ['transform', 'none'],
  ['transition', 'none'],
];
/** What a line of a wheel or a page of it is worth in pixels, for a wheel that does not report pixels. */
const LINE_PX = 16;

/** The item in the hand, as the page sees it. */
export interface Lift {
  /** Draw the copy with its left at *left* and its top at *top* (viewport pixels). */
  place: (left: number, top: number) => void;
  /** The drag is over and the copy goes at once. */
  destroy: () => void;
}

/** What the copy of an item is made for. */
export interface LiftOptions {
  /** A container name for the copy, so a clone in `<body>` keeps the container queries of the list it came from. */
  container?: string;
}

/** Clone *origin* for the hand: no ids, nothing to press or focus, nothing that marks it as the page's own, and its words as they are now. */
function cloneOf(origin: HTMLElement): HTMLElement {
  const clone = origin.cloneNode(true) as HTMLElement;
  // A clone of a textarea carries its first text, not what has been typed since. This is read while the clone still mirrors *origin*.
  const words = origin.querySelectorAll('textarea');
  clone.querySelectorAll('textarea').forEach((field, at) => { field.value = words[at].value; });
  clone.querySelectorAll('[data-drag-omit]').forEach((part) => part.remove());
  for (const el of [clone, ...clone.querySelectorAll('*')]) {
    el.removeAttribute('id');
    el.removeAttribute('data-testid');
    if (el.getAttribute('role') === 'alert') el.removeAttribute('role');
  }
  for (const { name } of [...clone.attributes]) {
    if (name.startsWith('data-') || name.startsWith('aria-')) clone.removeAttribute(name);
  }
  for (const [name, value] of NEUTRAL_ROOT) clone.style.setProperty(name, value);
  return clone;
}

/** The wrapper of the copy: where *origin* is, at its size. It draws the lifted surface around the clone. */
function copyOf(origin: HTMLElement, options: LiftOptions): HTMLElement {
  const rect = origin.getBoundingClientRect();
  const ghost = document.createElement('div');
  ghost.className = 'drag-ghost';
  ghost.setAttribute('data-testid', 'drag-ghost');
  ghost.setAttribute('aria-hidden', 'true');
  ghost.setAttribute('inert', '');
  if (options.container !== undefined) {
    ghost.style.setProperty('container-name', options.container);
    ghost.style.setProperty('container-type', 'inline-size');
  }
  Object.assign(ghost.style, { left: `${rect.left}px`, top: `${rect.top}px`, width: `${rect.width}px`, height: `${rect.height}px` });
  ghost.append(cloneOf(origin));
  return ghost;
}

/**
 * Take item *origin* into the hand: a copy of it, at its full size, follows the pointer over everything, and a transparent shield
 * under it keeps the closed hand wherever the pointer is. The wheel and a trackpad still scroll *pane* through the shield.
 * The page's root is marked `data-drag-active` for the length of the drag.
 */
export function liftItem(origin: HTMLElement, pane: HTMLElement | null, options: LiftOptions = {}): Lift {
  const ghost = copyOf(origin, options);
  const shield = document.createElement('div');
  shield.className = 'drag-shield';
  shield.setAttribute('data-testid', 'drag-shield');
  shield.addEventListener('wheel', (event) => {
    if (pane === null) return;
    event.preventDefault();
    pane.scrollTop += event.deltaY * (event.deltaMode === 1 ? LINE_PX : event.deltaMode === 2 ? pane.clientHeight : 1);
  }, { passive: false });
  document.body.append(shield, ghost);
  document.documentElement.setAttribute('data-drag-active', 'true');

  return {
    place(left, top) {
      ghost.style.left = `${left}px`;
      ghost.style.top = `${top}px`;
    },
    destroy() {
      shield.remove();
      ghost.remove();
      document.documentElement.removeAttribute('data-drag-active');
    },
  };
}
