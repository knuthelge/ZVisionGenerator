import { describe, expect, it } from 'vitest';

import { ListDrag, dragStep, itemTops, type DragFrame, type DragStart } from './listDrag.svelte';

// Four sections laid out 10px apart from height 100: 100-200, 210-270, 280-420, 430-510. The second is in the hand, pressed 10px into it.
const START: DragStart = { from: 1, heights: [100, 60, 140, 80], gap: 10, firstTop: 100, originTop: 210, press: 220, originLeft: 20, pressX: 50 };
const frame = (y: number, extra: Partial<DragFrame> = {}): DragFrame => ({ x: 50, y, scroll: 0, paneBottom: 1000, visibleTop: 0, ...extra });
/** Follow the pointer through *ys* one move at a time, the way the box does, and return the landing after each. */
const sweep = (start: DragStart, ys: readonly number[], landing: number = start.from, extra: Partial<DragFrame> = {}): number[] =>
  ys.map((y) => (landing = dragStep(start, frame(y, extra), landing).landing));

describe('itemTops', () => {
  it('lays the other sections out as the list draws them with the slot at each place', () => {
    // The slot where the section was: nothing moves.
    expect(itemTops(START, 1)).toEqual([100, 280, 430]);
    // The slot first: every other section is a slot (60) and a gap lower.
    expect(itemTops(START, 0)).toEqual([170, 280, 430]);
    // The slot last: every other section stays where the layout without the section puts it.
    expect(itemTops(START, 3)).toEqual([100, 210, 360]);
  });

  it('makes room for the whole section, so the list is as tall with the slot as it was without it', () => {
    const tall = { ...START, from: 2 };
    expect(itemTops(tall, 0)).toEqual([250, 360, 430]);
    expect(itemTops(tall, 2)).toEqual([100, 210, 430]);
    // The foot of the list is the same with the slot first as with the slot last (where the slot itself is the last).
    const footWithSlotFirst = itemTops(tall, 0)[2] + 80;
    const footWithSlotLast = itemTops(tall, 3)[2] + 80 + tall.gap + tall.heights[tall.from];
    expect(footWithSlotFirst).toBe(footWithSlotLast);
  });
});

describe('dragStep: where the slot goes', () => {
  it('stays where the section was while the pointer stays where it was pressed', () => {
    expect(dragStep(START, frame(220), 1).landing).toBe(1);
  });

  it('moves up when the head of the copy passes the middle of the section above, and down when its foot passes the middle of the one below', () => {
    // Head probe is the copy's top plus 15, foot probe its bottom minus 15; the middles are 150 above and 350 below.
    expect(sweep(START, [146, 145])).toEqual([1, 1]);
    expect(sweep(START, [144])).toEqual([0]);
    expect(sweep(START, [315])).toEqual([1]);
    expect(sweep(START, [316])).toEqual([2]);
  });

  it('goes first above the first section and last below the last, wherever the pointer is', () => {
    expect(sweep(START, [-5000])).toEqual([0]);
    expect(sweep(START, [5000])).toEqual([3]);
    // Past the pane's own edges too: the pointer is not held to the list.
    expect(sweep(START, [-5000], 1, { visibleTop: 40 })).toEqual([0]);
  });

  it('reaches every place exactly once on the way down, and back up in the same order', () => {
    const down = Array.from({ length: 80 }, (_, step) => 100 + step * 6);
    const seen = sweep(START, down);
    expect(seen.at(0)).toBe(0);
    expect(seen.at(-1)).toBe(3);
    expect([...new Set(seen)]).toEqual([0, 1, 2, 3]);
    // The landing never goes back while the pointer only goes on.
    expect(seen).toEqual([...seen].sort((a, b) => a - b));
    const up = sweep(START, [...down].reverse(), 3);
    expect([...new Set(up)]).toEqual([3, 2, 1, 0]);
    expect(up).toEqual([...up].sort((a, b) => b - a));
  });

  it('does not flicker on a boundary: jitter around it, and going back over it, keep the place the slot is in', () => {
    // Over the boundary the slot moves once ...
    expect(sweep(START, [315, 316])).toEqual([1, 2]);
    // ... and stays through jitter of a pixel either way, and through going back as far as the next middle's own boundary.
    const jitter = sweep(START, [316, 315, 316, 317, 315, 316, 314, 316], 2);
    expect(new Set(jitter)).toEqual(new Set([2]));
    expect(sweep(START, [300, 280], 2)).toEqual([2, 2]);
    expect(sweep(START, [274], 2)).toEqual([1]);
  });

  it('puts first and last by height alone for sections of every height', () => {
    const uneven: DragStart = { from: 0, heights: [30, 400, 20, 150, 60], gap: 12, firstTop: 50, originTop: 50, press: 60, originLeft: 20, pressX: 50 };
    expect(sweep(uneven, [2000])).toEqual([4]);
    const last: DragStart = { ...uneven, from: 4, originTop: 50 + 30 + 400 + 20 + 150 + 4 * 12, press: 700 };
    expect(sweep(last, [-2000])).toEqual([0]);
  });

  it('holds for one section: there is nothing to land beside', () => {
    const only: DragStart = { from: 0, heights: [80], gap: 10, firstTop: 20, originTop: 20, press: 30, originLeft: 20, pressX: 50 };
    expect(sweep(only, [-500, 30, 5000])).toEqual([0, 0, 0]);
  });
});

describe('dragStep: scrolling under the pointer', () => {
  it('counts the scroll since the start as pointer travel: the same height shows the layout that much further on', () => {
    expect(dragStep(START, frame(216), 1).landing).toBe(1);
    expect(dragStep(START, frame(216, { scroll: 99 }), 1).landing).toBe(1);
    expect(dragStep(START, frame(216, { scroll: 100 }), 1).landing).toBe(2);
    expect(dragStep(START, frame(216, { scroll: -100 }), 1).landing).toBe(0);
  });

  it('does not flicker while the pane scrolls: a little less scroll keeps the slot where the scroll just put it', () => {
    expect(dragStep(START, frame(216, { scroll: 99 }), 1).landing).toBe(1);
    expect(dragStep(START, frame(216, { scroll: 100 }), 1).landing).toBe(2);
    expect(dragStep(START, frame(216, { scroll: 99 }), 2).landing).toBe(2);
    expect(dragStep(START, frame(216, { scroll: 60 }), 2).landing).toBe(2);
  });

  it('measures a probe against the visible list only: below a stuck head and above the pane bottom', () => {
    // The pointer above the stuck head counts as at its bottom edge.
    expect(dragStep(START, frame(-500, { visibleTop: 120 }), 1).landing).toBe(0);
    // A pane that ends at 300 never lets a probe go past it, so with the list at its start the slot cannot pass the middle at 350 ...
    expect(dragStep(START, frame(5000, { paneBottom: 300 }), 1).landing).toBe(1);
    // ... until the pane has scrolled 100.
    expect(dragStep(START, frame(5000, { paneBottom: 300, scroll: 100 }), 1).landing).toBe(2);
  });
});

describe('dragStep: the copy', () => {
  it('is drawn where the pointer puts it, the pressed point staying under the pointer', () => {
    expect(dragStep(START, frame(220), 1)).toMatchObject({ copyTop: 210, copyLeft: 20 });
    expect(dragStep(START, frame(400), 1).copyTop).toBe(390);
  });

  it('follows the pointer sideways, so the pressed point stays under it both ways', () => {
    expect(dragStep(START, frame(220, { x: 150 }), 1).copyLeft).toBe(120);
    expect(dragStep(START, frame(220, { x: -30 }), 1).copyLeft).toBe(-60);
    expect(dragStep(START, frame(300, { x: 90 }), 1)).toMatchObject({ copyTop: 290, copyLeft: 60 });
  });

  it('keeps a pressed point deep in a tall section under the pointer, with no part of the copy cut', () => {
    const tall: DragStart = { ...START, from: 2, originTop: 280, press: 400 };
    // 120px into a 140px section: the copy's top is 120 above the pointer.
    expect(dragStep(tall, frame(500), 2).copyTop).toBe(500 - 120);
  });

  it('is not held inside the pane: it goes wherever the pointer goes', () => {
    expect(dragStep(START, frame(-50), 1).copyTop).toBe(-60);
    expect(dragStep(START, frame(2000), 1).copyTop).toBe(1990);
    expect(dragStep(START, frame(30, { paneBottom: 40 }), 1).copyTop).toBe(20);
  });

  it('is not drawn above a finger: the copy and the slot are the same size and the copy meets the pointer where it was pressed', () => {
    expect(dragStep(START, frame(220), 1).copyTop).toBe(START.originTop);
  });
});

describe('dragStep: the landing probes, with nothing lifted', () => {
  it('put the head and the foot of the copy at its own edges, a few pixels in', () => {
    // A 140 tall section pressed 20 in, so the copy's top is 20 above the pointer and the probes sit 16 in from each edge: the head at
    // the pointer minus 4, the foot at the pointer plus 104. The middle of the section above (60 tall at 210) is 240, of the one below
    // (80 tall at 430) is 470.
    const tall: DragStart = { ...START, from: 2, originTop: 280, press: 300 };
    expect(dragStep(tall, frame(244), 2).landing).toBe(2);
    expect(dragStep(tall, frame(243), 2).landing).toBe(1);
    expect(dragStep(tall, frame(367), 2).landing).toBe(3);
    expect(dragStep(tall, frame(366), 2).landing).toBe(2);
  });

  it('are the same wherever the pointer is sideways', () => {
    expect(dragStep(START, frame(316, { x: -400 }), 1).landing).toBe(2);
    expect(dragStep(START, frame(316, { x: 900 }), 1).landing).toBe(2);
    expect(dragStep(START, frame(315, { x: 900 }), 1).landing).toBe(1);
  });
});

describe('ListDrag', () => {
  it('holds nothing until a section is picked up', () => {
    const drag = new ListDrag();
    expect(drag.from).toBeNull();
    expect(drag.landing).toBeNull();
    expect(drag.follow(frame(500))).toBe(false);
    expect(drag.end()).toBeNull();
  });

  it('opens its slot where the section was, with the copy over it', () => {
    const drag = new ListDrag();
    drag.begin(START);
    expect(drag.from).toBe(1);
    expect(drag.landing).toBe(1);
    expect(drag.size).toBe(60);
    expect(drag.copyTop).toBe(210);
  });

  it('says whether the slot moved, and hands over where the section goes once', () => {
    const drag = new ListDrag();
    drag.begin(START);
    expect(drag.follow(frame(230))).toBe(false);
    expect(drag.follow(frame(400))).toBe(true);
    expect(drag.landing).toBe(2);
    expect(drag.follow(frame(402))).toBe(false);
    expect(drag.end()).toBe(2);
    expect(drag.from).toBeNull();
    expect(drag.landing).toBeNull();
    expect(drag.end()).toBeNull();
  });

  it('forgets everything when cancelled', () => {
    const drag = new ListDrag();
    drag.begin(START);
    drag.follow(frame(400));
    drag.cancel();
    expect(drag.from).toBeNull();
    expect(drag.landing).toBeNull();
    expect(drag.size).toBe(0);
    expect(drag.follow(frame(400))).toBe(false);
  });

  it('ends on its own place when the pointer never left it', () => {
    const drag = new ListDrag();
    drag.begin(START);
    drag.follow(frame(225));
    expect(drag.end()).toBe(1);
  });
});
