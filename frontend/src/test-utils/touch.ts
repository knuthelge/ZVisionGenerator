/**
 * Dispatch a touch event with one finger at (x, y) on *node*, *at* ms into the touch: a release speed reads from these.
 *
 * jsdom has no TouchEvent, so a plain Event carries the touch lists. A `touchend` or `touchcancel` leaves no finger on the screen.
 */
export function fireTouch(node: Element, type: string, x: number, y: number, at = 0): void {
  const point = { clientX: x, clientY: y, target: node } as unknown as Touch;
  const event = new Event(type, { bubbles: true, cancelable: true }) as TouchEvent;
  Object.defineProperty(event, 'touches', { value: type === 'touchend' || type === 'touchcancel' ? [] : [point] });
  Object.defineProperty(event, 'changedTouches', { value: [point] });
  Object.defineProperty(event, 'timeStamp', { value: at });
  node.dispatchEvent(event);
}
