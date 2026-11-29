export interface PointerOptions {
  /** The pointer's position; both default to 0. */
  x?: number;
  y?: number;
  /** The button that changed (0 is the main one). */
  button?: number;
  /** The buttons held: 1 on a press and a move, 0 on a release or cancel unless given. */
  buttons?: number;
  pointerId?: number;
}

/**
 * Dispatch a pointer event on *target* (an element or `window`).
 *
 * jsdom has no PointerEvent, so a MouseEvent carries the pointer fields. `buttons` follows a real pointer: held (1) on
 * a press and a move, none (0) on a release or cancel; pass it to send a move whose button is no longer held.
 */
export function firePointer(target: EventTarget, type: string, pointerType: string, options: PointerOptions = {}): MouseEvent {
  const { x = 0, y = 0, button = 0, pointerId = 1 } = options;
  const buttons = options.buttons ?? (type === 'pointerdown' || type === 'pointermove' ? 1 : 0);
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, clientX: x, clientY: y, button, buttons });
  Object.defineProperty(event, 'pointerType', { value: pointerType });
  Object.defineProperty(event, 'pointerId', { value: pointerId });
  target.dispatchEvent(event);
  return event;
}
