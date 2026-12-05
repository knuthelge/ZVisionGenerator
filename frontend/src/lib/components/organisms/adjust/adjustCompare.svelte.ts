import { HOLD_MS } from '$lib/actions/hold';
import { isTyping } from '$lib/keyboard';

/** What holds Compare on: a toggle stays until the next tap or edit, a hold lasts while its source is pressed. */
export type CompareHold = 'button' | 'picture' | 'key';

/** Keys whose release ends a keyboard hold, so a modifier let go before the letter cannot leave the original showing. */
export const RELEASE_KEYS: ReadonlySet<string> = new Set(['Shift', 'Control', 'Alt', 'AltGraph', 'Meta']);

/** The state of Compare: whether the original shows, from a toggle or a hold. */
export interface CompareState {
  /** Whether the original is on the picture, by a toggle or a hold. */
  readonly showing: boolean;
  /** Whether a tap left Compare on. */
  readonly toggled: boolean;
  /** What holds it, or null. */
  readonly held: CompareHold | null;
  /** Flip the toggle (a tap, or Enter or Space on the button). */
  toggle(): void;
  /** Turn the toggle off: any edit does. */
  clearToggle(): void;
  /** Start a hold from a source. A hold already running keeps its source. */
  hold(source: CompareHold): void;
  /** End the hold, but only when `source` is the one holding. */
  release(source: CompareHold): void;
  /** End any hold (window blur, the page hidden). */
  releaseAll(): void;
}

/** Create the state of Compare, with its reactive fields for a component to read. */
export function createCompare(): CompareState {
  let toggled = $state(false);
  let held = $state<CompareHold | null>(null);
  return {
    get showing(): boolean {
      return toggled || held !== null;
    },
    get toggled(): boolean {
      return toggled;
    },
    get held(): CompareHold | null {
      return held;
    },
    toggle(): void {
      toggled = !toggled;
    },
    clearToggle(): void {
      toggled = false;
    },
    hold(source): void {
      held ??= source;
    },
    release(source): void {
      if (held === source) held = null;
    },
    releaseAll(): void {
      held = null;
    },
  };
}

/** The handlers that drive a Compare from a button, the picture and the M key. */
export interface CompareGestures {
  /** The Compare button: a tap toggles, a long press holds. Bind to `onpointerdown`. */
  pointerdown(event: PointerEvent): void;
  /** Bind to `onpointerup`. */
  pointerup(): void;
  /** The pointer left or was taken over: no tap, and a hold ends. Bind to `onpointercancel` and `onpointerleave`. */
  pointeraway(): void;
  /** Bind to `onclick`: a click with no pointer before it is Enter or Space, and toggles. */
  click(): void;
  /** Hold the original while the pointer stays down on the picture. Bind to the picture's hold. */
  holdPicture(): void;
  /** Hold the original while M is down. Bind to the window's `keydown`. */
  keydown(event: KeyboardEvent): void;
  /** End the M hold. Bind to the window's `keyup`. */
  keyup(event: KeyboardEvent): void;
  /** Stop any timer or listener still running. Call when the editor goes away. */
  destroy(): void;
}

/**
 * Create the press, hold and key handlers of a Compare.
 *
 * @param compare The Compare they drive.
 * @param ontoggle Called after a tap or Enter or Space has flipped the toggle, so the caller can announce it.
 */
export function createCompareGestures(compare: CompareState, ontoggle: () => void): CompareGestures {
  let press: { timer: ReturnType<typeof setTimeout>; holding: boolean } | null = null;
  /** A pointer touched the button since its last click, so the click that follows is the pointer's and not a key's. */
  let pointerTouched = false;
  let stopPictureHold: (() => void) | null = null;
  let heldCode: string | null = null;

  function toggleCompare(): void {
    compare.toggle();
    ontoggle();
  }

  return {
    pointerdown(event): void {
      if (event.pointerType === 'mouse' && event.button !== 0) return;
      pointerTouched = true;
      if (press) clearTimeout(press.timer);
      const next = { timer: setTimeout(() => { next.holding = true; compare.hold('button'); }, HOLD_MS), holding: false };
      press = next;
    },
    pointerup(): void {
      if (!press) return;
      clearTimeout(press.timer);
      const { holding } = press;
      press = null;
      if (holding) compare.release('button');
      else toggleCompare();
    },
    pointeraway(): void {
      if (!press) return;
      clearTimeout(press.timer);
      if (press.holding) compare.release('button');
      press = null;
      pointerTouched = false;
    },
    click(): void {
      if (pointerTouched) {
        pointerTouched = false;
        return;
      }
      // Enter or Space: a key press clicks without any pointer.
      toggleCompare();
    },
    holdPicture(): void {
      compare.hold('picture');
      stopPictureHold?.();
      const stop = (): void => {
        compare.release('picture');
        window.removeEventListener('pointerup', stop);
        window.removeEventListener('pointercancel', stop);
        stopPictureHold = null;
      };
      window.addEventListener('pointerup', stop);
      window.addEventListener('pointercancel', stop);
      stopPictureHold = stop;
    },
    keydown(event): void {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key !== 'm' && event.key !== 'M') return;
      const target = event.target;
      // A range is no place for typing: M still compares there. Any other field keeps its own M.
      if (isTyping(target) && !(target instanceof HTMLInputElement && target.type === 'range')) return;
      if (target instanceof Element && target.closest('[role="alertdialog"]')) return;
      heldCode = event.code;
      compare.hold('key');
    },
    keyup(event): void {
      if (compare.held !== 'key') return;
      if (event.code === heldCode || RELEASE_KEYS.has(event.key)) {
        heldCode = null;
        compare.release('key');
      }
    },
    destroy(): void {
      if (press) clearTimeout(press.timer);
      stopPictureHold?.();
    },
  };
}
