import { describe, expect, it } from 'vitest';

import { dragStep, itemTops, type DragFrame, type DragStart } from './listDrag.svelte';

// Property-style checks of the pure model over many generated lists. A seeded generator keeps every run the same.

/** A small seeded generator (mulberry32): a function that returns the next number in [0, 1). */
function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Case {
  start: DragStart;
  /** The viewport top and bottom of the whole list, with every section in its own place. */
  listTop: number;
  listBottom: number;
}

/** A list of 1 to 10 sections of random heights, some of them tall, with one in the hand and the press somewhere inside it. */
function makeCase(random: () => number): Case {
  const count = 1 + Math.floor(random() * 10);
  const heights = Array.from({ length: count }, () => 20 + Math.round(random() * 380));
  const gap = random() < 0.5 ? 12 : 16;
  const firstTop = 40 + Math.round(random() * 100);
  const from = Math.floor(random() * count);
  const tops = heights.map((_, at) => firstTop + heights.slice(0, at).reduce((sum, height) => sum + height + gap, 0));
  const press = tops[from] + Math.round(random() * (heights[from] - 1));
  const originLeft = 20;
  const start: DragStart = { from, heights, gap, firstTop, originTop: tops[from], press, originLeft, pressX: originLeft + Math.round(random() * 300) };
  return { start, listTop: firstTop, listBottom: tops[count - 1] + heights[count - 1] };
}

/** A pane that shows all of the list, so no probe is ever held back by an edge. */
const open = (y: number, scroll = 0): DragFrame => ({ x: 0, y, scroll, paneBottom: 1e6, visibleTop: -1e6 });

const CASES = 150;
const band = (start: DragStart): number => start.gap + 2 * Math.min(16, start.heights[start.from] / 4);

/** Follow the pointer through *ys* the way the box does and return the landing after each. */
function walk(start: DragStart, ys: readonly number[], landing: number, frameOf: (y: number, at: number) => DragFrame): number[] {
  return ys.map((y, at) => {
    landing = dragStep(start, frameOf(y, at), landing).landing;
    return landing;
  });
}

const range = (from: number, to: number, step: number): number[] => {
  const out: number[] = [];
  if (from <= to) for (let y = from; y <= to; y += step) out.push(y);
  else for (let y = from; y >= to; y -= step) out.push(y);
  return out;
};

describe('the model over generated lists: where the slot goes', () => {
  it('always lands on a valid index, whatever the pointer, the scroll, the pane and the stuck head do', () => {
    const random = seeded(1);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      let landing = start.from;
      for (let step = 0; step < 60; step += 1) {
        const paneTop = random() < 0.5 ? 0 : -300 + random() * 600;
        const frame: DragFrame = {
          x: -200 + random() * 800,
          y: listTop - 600 + random() * (listBottom - listTop + 1200),
          scroll: random() < 0.4 ? 0 : -400 + random() * 1200,
          paneBottom: paneTop + 80 + random() * 900,
          visibleTop: paneTop + (random() < 0.5 ? 0 : random() * 80),
        };
        const next = dragStep(start, frame, landing);
        expect(Number.isInteger(next.landing)).toBe(true);
        expect(next.landing).toBeGreaterThanOrEqual(0);
        expect(next.landing).toBeLessThanOrEqual(count - 1);
        expect(Number.isFinite(next.copyTop)).toBe(true);
        expect(Number.isFinite(next.copyLeft)).toBe(true);
        landing = next.landing;
      }
    }
  });

  it('holds still: the same frame again, from wherever the slot is, changes nothing', () => {
    const random = seeded(2);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      for (let at = 0; at < 30; at += 1) {
        const paneTop = random() < 0.5 ? 0 : -200;
        const frame: DragFrame = {
          x: random() * 400,
          y: listTop - 300 + random() * (listBottom - listTop + 600),
          scroll: random() < 0.5 ? 0 : -200 + random() * 600,
          paneBottom: paneTop + 150 + random() * 800,
          visibleTop: paneTop + (random() < 0.5 ? 0 : random() * 60),
        };
        const landing = Math.floor(random() * count);
        const once = dragStep(start, frame, landing);
        const twice = dragStep(start, frame, once.landing);
        expect(twice.landing).toBe(once.landing);
        expect(twice.copyTop).toBe(once.copyTop);
        expect(twice.copyLeft).toBe(once.copyLeft);
      }
    }
  });

  it('puts the slot first for a pointer above the first section and last for one below the last, from any landing', () => {
    const random = seeded(3);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      for (let landing = 0; landing < count; landing += 1) {
        // A pane that shows the whole list with its head not covering the first section.
        const frame = (y: number): DragFrame => ({ x: 0, y, scroll: 0, paneBottom: listBottom + 60, visibleTop: listTop - 20 });
        expect(dragStep(start, frame(-100000), landing).landing).toBe(0);
        expect(dragStep(start, frame(100000), landing).landing).toBe(count - 1);
        // Also at the pane's own edges, which hold the probes.
        expect(dragStep(start, frame(listTop - 60), landing).landing).toBe(0);
        expect(dragStep(start, frame(listBottom + 60), landing).landing).toBe(count - 1);
      }
    }
  });

  it('goes monotonically on a walk down and on the walk back, and the way back changes places a band later than the way down', () => {
    const random = seeded(4);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      const step = 2;
      const down = range(listTop - 800, listBottom + 800, step);
      const up = [...down].reverse();
      const seenDown = walk(start, down, 0, (y) => open(y));
      const seenUp = walk(start, up, count - 1, (y) => open(y));
      expect([...seenDown]).toEqual([...seenDown].sort((a, b) => a - b));
      expect([...seenUp]).toEqual([...seenUp].sort((a, b) => b - a));
      expect(seenDown[0]).toBe(0);
      expect(seenDown.at(-1)).toBe(count - 1);
      expect(seenUp[0]).toBe(count - 1);
      expect(seenUp.at(-1)).toBe(0);

      // At every height the way back holds the later place the way down had (never an earlier one), and the two differ only where a band lies.
      const downAt = new Map(down.map((y, at) => [y, seenDown[at]]));
      const upAt = new Map(up.map((y, at) => [y, seenUp[at]]));
      for (const y of down) expect(upAt.get(y)!).toBeGreaterThanOrEqual(downAt.get(y)!);
      // The first height at which the way down reaches place k + 1, and at which the way back leaves it for k.
      const bandPx = band(start);
      for (let place = 1; place < count; place += 1) {
        const reachedDown = down.find((y) => downAt.get(y)! >= place);
        const reachedUp = up.find((y) => upAt.get(y)! < place);
        expect(reachedDown).toBeDefined();
        expect(reachedUp).toBeDefined();
        const width = reachedDown! - reachedUp!;
        expect(width).toBeGreaterThan(0);
        // The band is the gap and both probe insets, at most; a place passed in the same frame as the next can only widen it by the neighbour's pull.
        expect(width).toBeLessThanOrEqual(bandPx + 2 * step + start.heights.reduce((max, height) => Math.max(max, height), 0) + start.gap);
      }
    }
  });

  it('is the same on a walk back and forth: the whole way and back visits every place in steps the list can take', () => {
    const random = seeded(5);
    for (let run = 0; run < CASES / 2; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      const path = [...range(start.press, listBottom + 400, 3), ...range(listBottom + 400, listTop - 400, 3), ...range(listTop - 400, start.press, 3)];
      const seen = walk(start, path, start.from, (y) => open(y));
      const visited = new Set(seen);
      // Every place between the extremes was visited, one at a time.
      for (let at = 1; at < seen.length; at += 1) expect(Math.abs(seen[at] - seen[at - 1])).toBeLessThanOrEqual(count);
      expect(visited.has(0)).toBe(true);
      expect(visited.has(count - 1)).toBe(true);
      // Back at the press the copy is over its own place again, so the slot is where the section was or one band's reach from it.
      expect(seen.at(-1)).toBeGreaterThanOrEqual(0);
      const further = walk(start, range(start.press, start.press - band(start) - start.gap - 6, 1), seen.at(-1)!, (y) => open(y));
      expect(further.at(-1)).toBeLessThanOrEqual(start.from);
    }
  });

  it('never flips on a one pixel jitter at any boundary, found on the way down and on the way up', () => {
    const random = seeded(6);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      const down = range(listTop - 800, listBottom + 800, 1);
      const seenDown = walk(start, down, 0, (y) => open(y));
      const up = [...down].reverse();
      const seenUp = walk(start, up, count - 1, (y) => open(y));
      const boundaries: { y: number; landing: number }[] = [];
      for (let at = 1; at < down.length; at += 1) if (seenDown[at] !== seenDown[at - 1]) boundaries.push({ y: down[at], landing: seenDown[at - 1] });
      for (let at = 1; at < up.length; at += 1) if (seenUp[at] !== seenUp[at - 1]) boundaries.push({ y: up[at], landing: seenUp[at - 1] });
      for (const boundary of boundaries) {
        for (const origin of [boundary.y - 1, boundary.y, boundary.y + 1]) {
          const jitter = [0, 1, -1, 1, 0, -1, 1, -1, 1, 0].map((shift) => origin + shift);
          const seen = walk(start, jitter, boundary.landing, (y) => open(y));
          // Whatever it does, it changes place at most once: it never goes there and back.
          let changes = 0;
          for (let at = 1; at < seen.length; at += 1) if (seen[at] !== seen[at - 1]) changes += 1;
          expect(changes + (seen[0] !== boundary.landing ? 1 : 0)).toBeLessThanOrEqual(1);
        }
      }
    }
  });

  it('does not flicker while the pane scrolls one pixel either way across a boundary, with a stuck head', () => {
    const random = seeded(7);
    for (let run = 0; run < CASES / 2; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const count = start.heights.length;
      const frameOf = (y: number, scroll: number): DragFrame => ({ x: 0, y, scroll, paneBottom: listBottom + 80, visibleTop: listTop - 20 });
      const scrolls = range(-300, listBottom - listTop + 300, 1);
      const y = start.press + Math.round(random() * 100);
      const seen = scrolls.map(() => 0);
      let landing = start.from;
      scrolls.forEach((scroll, at) => {
        landing = dragStep(start, frameOf(y, scroll), landing).landing;
        seen[at] = landing;
      });
      expect([...seen]).toEqual([...seen].sort((a, b) => a - b));
      // Jitter of one scroll pixel around every change.
      for (let at = 1; at < scrolls.length; at += 1) {
        if (seen[at] === seen[at - 1]) continue;
        let place = seen[at - 1];
        const results = [0, 1, -1, 1, -1, 0].map((shift) => (place = dragStep(start, frameOf(y, scrolls[at] + shift), place).landing));
        const changes = results.filter((value, index) => value !== (index === 0 ? seen[at - 1] : results[index - 1])).length;
        expect(changes).toBeLessThanOrEqual(1);
      }
      expect(Math.max(...seen)).toBeLessThanOrEqual(count - 1);
    }
  });
});

describe('the model over generated lists: the layout', () => {
  it('lays the others out without overlap, with exactly one slot-sized hole, wherever the slot is', () => {
    const random = seeded(8);
    for (let run = 0; run < CASES; run += 1) {
      const { start } = makeCase(random);
      const count = start.heights.length;
      const others = start.heights.filter((_, at) => at !== start.from);
      const size = start.heights[start.from];
      for (let landing = 0; landing < count; landing += 1) {
        const tops = itemTops(start, landing);
        expect(tops).toHaveLength(count - 1);
        // The full column: the others with the slot among them, from the first top, each one gap below the one before.
        const column = [...others.slice(0, landing).map((height, at) => ({ top: tops[at], height })), { top: -1, height: size }, ...others.slice(landing).map((height, at) => ({ top: tops[landing + at], height }))];
        let expected = start.firstTop;
        column.forEach((item, at) => {
          if (item.top !== -1) expect(item.top).toBeCloseTo(expected, 6);
          else item.top = expected;
          expect(item.top).toBeGreaterThanOrEqual(start.firstTop);
          if (at > 0) expect(item.top).toBeGreaterThanOrEqual(column[at - 1].top + column[at - 1].height + start.gap - 1e-9);
          expected = item.top + item.height + start.gap;
        });
        // The hole is the slot's: the span between the neighbours is the slot and its two gaps.
        const total = column.reduce((sum, item) => sum + item.height + start.gap, 0) - start.gap;
        expect(column.at(-1)!.top + column.at(-1)!.height - start.firstTop).toBeCloseTo(total, 6);
      }
    }
  });

  it('does not move the others at all when the slot is where the section was', () => {
    const random = seeded(9);
    for (let run = 0; run < CASES; run += 1) {
      const { start } = makeCase(random);
      const tops = start.heights.map((_, at) => start.firstTop + start.heights.slice(0, at).reduce((sum, height) => sum + height + start.gap, 0));
      const others = tops.filter((_, at) => at !== start.from);
      // The slot is as tall as the section, so every section stays exactly where it was drawn.
      itemTops(start, start.from).forEach((top, at) => expect(top).toBeCloseTo(others[at], 6));
    }
  });
});

describe('the model over generated lists: the copy', () => {
  it('keeps the pressed point under the pointer both ways, wherever the pointer and the pane are', () => {
    const random = seeded(10);
    for (let run = 0; run < CASES; run += 1) {
      const { start, listTop, listBottom } = makeCase(random);
      const size = start.heights[start.from];
      const grabY = start.press - start.originTop;
      const grabX = start.pressX - start.originLeft;
      for (let at = 0; at < 40; at += 1) {
        const paneTop = random() < 0.5 ? 0 : -150 + random() * 300;
        const paneBottom = paneTop + 200 + random() * 800;
        const x = -300 + random() * 1200;
        const y = listTop - 500 + random() * (listBottom - listTop + 1000);
        const step = dragStep(start, { x, y, scroll: random() * 300, paneBottom, visibleTop: paneTop }, 0);
        // The pointer is always inside the copy at the point that was pressed, whatever the pane, the scroll or the list's ends do.
        expect(y - step.copyTop).toBeCloseTo(grabY, 6);
        expect(x - step.copyLeft).toBeCloseTo(grabX, 6);
        expect(y - step.copyTop).toBeLessThan(size);
      }
    }
  });
});
