import { describe, expect, it } from 'vitest';

import { addToLine, hasQuote, partRows, partsShown, sentPartLines, setLine, splitQuoted } from './partLines';

const CAPS = { showScene: true, showPromptInline: true, promptFileMode: false };

describe('partsShown', () => {
  it('shows for a video\'s typed Scene and Action while the job is made in parts', () => {
    expect(partsShown(CAPS, { chaining: true })).toBe(true);
  });

  it('hides for one clip, a prompt file, no Scene box (an image) or no typed prompt', () => {
    expect(partsShown(CAPS, { chaining: false })).toBe(false);
    expect(partsShown({ ...CAPS, promptFileMode: true }, { chaining: true })).toBe(false);
    expect(partsShown({ ...CAPS, showScene: false }, { chaining: true })).toBe(false);
    expect(partsShown({ ...CAPS, showPromptInline: false }, { chaining: true })).toBe(false);
    expect(partsShown({ ...CAPS, ideaMode: true }, { chaining: true })).toBe(false);
  });
});

describe('hasQuote', () => {
  it('sees straight and curly quotes', () => {
    expect(hasQuote('She says "Hi".')).toBe(true);
    expect(hasQuote('She says “Hi”.')).toBe(true);
    expect(hasQuote('It\'s raining.')).toBe(false);
  });
});

describe('splitQuoted', () => {
  // The goldens of `TestStripQuotedLines` in tests/prompts/test_prompt_compose.py: what stays is `rest`.
  it.each([
    ['She looks at the camera and says "I told you…". Then she sighs.', 'Then she sighs.'],
    ['He shouts “Run!” and sprints off. The camera follows.', 'The camera follows.'],
    ['"Hello." She waves.', 'She waves.'],
    ["It's raining. Nobody speaks.", "It's raining. Nobody speaks."],
    ['"Hi."', ''],
    ['', ''],
    ['Dr. Smith says "Hi". Next.', 'Next.'],
    ['Mr. and Mrs. Jones wave. Prof. Lee says "Hello". Ms. Ray nods.', 'Mr. and Mrs. Jones wave. Ms. Ray nods.'],
    ['St. Paul sings "La". She bows, e.g. low. Jr. waves vs. Sr. now.', 'She bows, e.g. low. Jr. waves vs. Sr. now.'],
    ['He says "Hi" to Dr. Who, i.e. the doctor. Then he leaves.', 'Then he leaves.'],
    ['Dr. Smith waves. Next.', 'Dr. Smith waves. Next.'],
    ['She waves. She says "Bye"', 'She waves.'],
    ['She asks "Wait... what? Why!" quietly. Then she leaves.', 'Then she leaves.'],
    ['"Wait!" he says. The door shuts.', 'The door shuts.'],
    ['A "x" b. C “y” d. E.', 'E.'],
    ['  One.\n\nTwo   words.  ', '  One.\n\nTwo   words.  '],
    ['Who is there? She says "Me". Nobody moves!', 'Who is there? Nobody moves!'],
    ['She waves. She says "Bye. Then she leaves.', 'She waves.'],
    ['She says "Hello." and leaves. He nods.', 'He nods.'],
    ['She says "Hi. Bye" and waves. He nods.', 'He nods.'],
    ['He says "Hello..." She nods. Last.', 'She nods. Last.'],
    ['He says “Hello… ” then waves. End.', 'End.'],
    ['She says "Hello.". Next.', 'Next.'],
    ['She says "Wow!"\nHe nods.', 'He nods.'],
    ['"Yes." "No." Then silence.', 'Then silence.'],
    ['One. "Two" and "three. Four. Five.', 'One.'],
  ])('keeps %j as %j', (text, rest) => {
    expect(splitQuoted(text).rest).toBe(rest);
  });

  it('hands the quoted sentences over, in order, joined by single spaces', () => {
    expect(splitQuoted('A woman stands. She says "I told you so." Then she sighs. "Goodbye."')).toEqual({
      rest: 'A woman stands. Then she sighs.',
      quoted: 'She says "I told you so." "Goodbye."',
    });
  });

  it('leaves text without a quote untouched and hands over nothing', () => {
    expect(splitQuoted('Plain text.')).toEqual({ rest: 'Plain text.', quoted: '' });
  });
});

describe('setLine and addToLine', () => {
  it('sets one box on a copy, padding with blanks', () => {
    const lines = ['a'];

    expect(setLine(lines, 2, 'c')).toEqual(['a', '', 'c']);
    expect(setLine(lines, 0, 'z')).toEqual(['z']);
    expect(lines).toEqual(['a']);
  });

  it('adds text after what a box holds with one space, or alone to a blank box', () => {
    expect(addToLine(['She waves.  '], 0, '"Hi."')).toEqual(['She waves. "Hi."']);
    expect(addToLine([], 0, '"Hi."')).toEqual(['"Hi."']);
    expect(addToLine(['', 'b'], 0, '"Hi."')).toEqual(['"Hi."', 'b']);
  });
});

describe('sentPartLines', () => {
  it('trims each line, drops the blanks at the end and keeps a blank between two lines', () => {
    expect(sentPartLines([' one ', '', 'three  ', '  ', ''])).toEqual(['one', '', 'three']);
    expect(sentPartLines(['', ' '])).toEqual([]);
    expect(sentPartLines([])).toEqual([]);
  });
});

describe('partRows', () => {
  it('lays the spans out from the parts\' seconds: a new video from 0, an extension from where it continues', () => {
    // 121 and 120 frames at 24 fps.
    const seconds = [5.04, 5];

    expect(partRows([], seconds, 0).map((row) => [row.label, row.span])).toEqual([['Part 1', '0–5 s'], ['Part 2', '5–10 s']]);
    expect(partRows([], [4.5, 5], 3.5).map((row) => row.span)).toEqual(['3.5–8 s', '8–13 s']);
  });

  it('gives each row its box text, blank when the list is short', () => {
    expect(partRows(['one'], [5, 5, 5], 0).map((row) => row.text)).toEqual(['one', '', '']);
  });

  it('says nothing is carried while every filled box has a part', () => {
    expect(partRows(['a', 'b'], [5, 5], 0).map((row) => row.carried)).toEqual([null, null]);
  });

  it('names the boxes beyond the last part on the last row only', () => {
    const rows = partRows(['a', 'b', '', 'c', '  '], [5, 5], 0);

    expect(rows[0].carried).toBeNull();
    expect(rows[1].carried).not.toBeNull();
  });

  it('names one or several carried boxes with their part numbers', () => {
    const one = partRows(['', '', '', 'x'], [5, 5, 5], 0)[2].carried;
    const several = partRows(['', '', '', 'x', 'y'], [5, 5, 5], 0)[2].carried;

    expect(one).toContain('4');
    expect(several).toContain('4');
    expect(several).toContain('5');
    expect(several).not.toBe(one);
  });
});
