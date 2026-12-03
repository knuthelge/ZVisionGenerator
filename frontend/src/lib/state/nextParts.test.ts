import { describe, expect, it } from 'vitest';

import { draft } from './draft.svelte';
import type { DraftState } from '$lib/types';
import { actionPlaceholder, actionSpan, appendText, boxReading, hasQuote, nextPartsSent, partRows, partsNote, partsShown, sentNextParts, sentTexts, setLine, shownPartsNote, splitQuoted, type SentTexts } from './nextParts';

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

describe('setLine and appendText', () => {
  it('sets one box on a copy, padding with blanks', () => {
    const lines = ['a'];

    expect(setLine(lines, 2, 'c')).toEqual(['a', '', 'c']);
    expect(setLine(lines, 0, 'z')).toEqual(['z']);
    expect(lines).toEqual(['a']);
  });

  it('adds text after what a box holds with one space, or alone to a blank box', () => {
    expect(appendText('She waves.  ', '"Hi."')).toBe('She waves. "Hi."');
    expect(appendText('', '"Hi."')).toBe('"Hi."');
  });
});

describe('sentNextParts', () => {
  it('trims each box, drops the blanks at the end and keeps a blank between two boxes', () => {
    expect(sentNextParts([' one ', '', 'three  ', '  ', ''])).toEqual(['one', '', 'three']);
    expect(sentNextParts(['', ' '])).toEqual([]);
    expect(sentNextParts([])).toEqual([]);
  });
});

describe('nextPartsSent', () => {
  const caps = { ...CAPS, showAutoChain: true };

  it('is a typed video pair with Auto chain shown and on, whatever the memory answer says', () => {
    expect(nextPartsSent(caps, { autoChain: true })).toBe(true);
  });

  it('is not an idea, a prompt file, an image, or a model that cannot chain, or Auto chain off', () => {
    expect(nextPartsSent(caps, { autoChain: false })).toBe(false);
    expect(nextPartsSent({ ...caps, showAutoChain: false }, { autoChain: true })).toBe(false);
    expect(nextPartsSent({ ...caps, ideaMode: true }, { autoChain: true })).toBe(false);
    expect(nextPartsSent({ ...caps, promptFileMode: true }, { autoChain: true })).toBe(false);
    expect(nextPartsSent({ ...caps, showScene: false }, { autoChain: true })).toBe(false);
  });
});

describe('sentTexts', () => {
  const state = (overrides: Partial<DraftState> = {}): DraftState => ({ ...draft.state, workflow: 'txt2vid', promptSource: 'inline', jsonPromptEnabled: false, enhanceAuto: false, scene: 'mine', prompt: 'my action', nextParts: [' two ', ''], enhancedScene: '', enhancedPrompt: '', ...overrides });

  it('reads your texts, the later boxes trimmed with the blanks at the end dropped', () => {
    expect(sentTexts(state())).toEqual({ scene: 'mine', action: 'my action', nextParts: ['two'] });
  });

  it('reads the Enhanced Scene and Part 1 where Generate sends them', () => {
    expect(sentTexts(state({ enhancedScene: 'their scene', enhancedPrompt: 'their action' }))).toEqual({ scene: 'their scene', action: 'their action', nextParts: ['two'] });
  });
});

describe('sentTexts with Enhanced boxes', () => {
  const state = (overrides: Partial<DraftState> = {}): DraftState => ({ ...draft.state, workflow: 'txt2vid', promptSource: 'inline', jsonPromptEnabled: false, enhanceAuto: false, autoChain: true, scene: 'mine', prompt: 'my action', nextParts: [' two ', 'three', ''], enhancedNextParts: ['Their two', '', ''], ...overrides });

  it('reads each later box on its own: the Enhanced text where it has text, yours where it is blank', () => {
    expect(sentTexts(state())).toEqual({ scene: 'mine', action: 'my action', nextParts: ['Their two', 'three'] });
  });

  it('reads a box the enhancer left empty and you left empty as empty, and drops the blanks at the end', () => {
    expect(sentTexts(state({ nextParts: ['', '', ''], enhancedNextParts: ['', 'Their three', ''] }))).toEqual({ scene: 'mine', action: 'my action', nextParts: ['', 'Their three'] });
  });

  it('reads yours alone when the Enhanced boxes are not sent (Enhance each image on, a JSON caption)', () => {
    expect(sentTexts(state({ enhanceAuto: true })).nextParts).toEqual(['two', 'three']);
    expect(sentTexts(state({ autoChain: false })).nextParts).toEqual(['two', 'three']);
  });

  it('words the note from them: an Enhanced box with your box empty means no note', () => {
    const sent = sentTexts(state({ nextParts: [], enhancedNextParts: ['Their two'] }));
    expect(partsNote(sent, 3)).toBeNull();
  });
});

describe('boxReading and actionPlaceholder', () => {
  it('reads the Scene alone, a lone Part 1, and parts, as the server does', () => {
    expect(boxReading('', [])).toBe('scene');
    expect(boxReading(' ', ['', '  '])).toBe('scene');
    expect(boxReading('He walks.', [])).toBe('story');
    expect(boxReading('He walks.', ['', ''])).toBe('story');
    expect(boxReading('', ['', 'He sits.'])).toBe('parts');
    expect(boxReading('He walks.', ['He sits.'])).toBe('parts');
  });

  it('words Part 1 differently once a later box is filled', () => {
    expect(actionPlaceholder('scene')).toBe(actionPlaceholder('story'));
    expect(actionPlaceholder('parts')).not.toBe(actionPlaceholder('story'));
  });
});

describe('partsNote', () => {
  const sent = (overrides: Partial<SentTexts> = {}): SentTexts => ({ scene: 'A street.', action: 'He walks.', nextParts: [], ...overrides });

  it('names the parts that get only the Scene while Part 1 stands alone', () => {
    expect(partsNote(sent(), 4)).toContain('2–4');
    expect(partsNote(sent(), 2)).toContain('Part 2 ');
    expect(partsNote(sent(), 2)).not.toBe(partsNote(sent(), 4));
  });

  it('says every part gets only the Scene when only the Scene has text', () => {
    const note = partsNote(sent({ action: ' ' }), 3);

    expect(note).not.toBeNull();
    expect(note).not.toBe(partsNote(sent(), 3));
  });

  it('drops the Scene-only lines while Enhance each clip writes the parts, and keeps the missing-Scene line', () => {
    expect(partsNote(sent(), 4, true)).toBeNull();
    expect(partsNote(sent({ action: ' ' }), 3, true)).toBeNull();
    expect(partsNote(sent({ scene: '', nextParts: ['He sits.'] }), 3, true)).toBe(partsNote(sent({ scene: '', nextParts: ['He sits.'] }), 3));
  });

  it('says nothing while a later box is filled, or while nothing is typed', () => {
    expect(partsNote(sent({ nextParts: ['', 'He sits.'] }), 4)).toBeNull();
    expect(partsNote(sent({ scene: '', action: '', nextParts: [] }), 4)).toBeNull();
  });

  it('warns about a missing Scene when some part has text, behind the parts line', () => {
    const missing = partsNote(sent({ scene: '', nextParts: ['He sits.'] }), 3);

    expect(missing).not.toBeNull();
    expect(partsNote(sent({ scene: ' ', action: '', nextParts: ['', 'He sits.'] }), 3)).toBe(missing);
    // A lone Part 1 with no Scene shows the parts line, not this one.
    expect(partsNote(sent({ scene: '' }), 3)).toBe(partsNote(sent(), 3));
  });

  it('reads the texts Generate sends: an Enhanced Scene or Part 1 counts as typed', () => {
    const state = { ...draft.state, workflow: 'txt2vid', promptSource: 'inline', jsonPromptEnabled: false, enhanceAuto: false, scene: '', prompt: '', nextParts: [], enhancedScene: 'A street.', enhancedPrompt: '' } as DraftState;

    expect(partsNote(sentTexts(state), 3)).toBe(partsNote(sent({ action: '' }), 3));
  });
});

describe('shownPartsNote', () => {
  const state = { ...draft.state, workflow: 'txt2vid', promptSource: 'inline', jsonPromptEnabled: false, enhanceAuto: false, scene: 'A street.', prompt: 'He walks.', nextParts: [] } as DraftState;

  it('is the note while the list of parts shows, and none for one clip', () => {
    expect(shownPartsNote(CAPS, state, { chaining: true, parts: 3 })).toBe(partsNote(sentTexts(state), 3));
    expect(shownPartsNote(CAPS, state, { chaining: true, parts: 3 })).not.toBeNull();
    expect(shownPartsNote(CAPS, state, { chaining: false, parts: null })).toBeNull();
  });

  it('is none for the Scene-only lines while Enhance each clip is on', () => {
    expect(shownPartsNote(CAPS, { ...state, enhanceAuto: true }, { chaining: true, parts: 3 })).toBeNull();
  });
});

describe('actionSpan', () => {
  it('is the first part\'s span: from 0 for a new video, from where an extension continues', () => {
    expect(actionSpan([5.04, 5], 0)).toBe('0–5 s');
    expect(actionSpan([4.5, 5], 3.5)).toBe('3.5–8 s');
    expect(actionSpan([], 0)).toBe('');
  });
});

describe('partRows', () => {
  it('starts at Part 2 and lays the spans out from the parts\' seconds, after Part 1', () => {
    // 121 and 120 frames at 24 fps.
    const seconds = [5.04, 5, 4.5];

    expect(partRows([], seconds, 0).map((row) => [row.label, row.span])).toEqual([['Part 2', '5–10 s'], ['Part 3', '10–14.5 s']]);
    expect(partRows([], [4.5, 5], 3.5).map((row) => [row.index, row.span])).toEqual([[2, '8–13 s']]);
  });

  it('gives each row its box text, blank when the list is short', () => {
    expect(partRows(['one'], [5, 5, 5], 0).map((row) => row.text)).toEqual(['one', '']);
  });

  it('says nothing is carried while every filled box has a part', () => {
    expect(partRows(['a', 'b'], [5, 5, 5], 0).map((row) => row.carried)).toEqual([null, null]);
  });

  it('names the boxes beyond the last part on the last row only', () => {
    const rows = partRows(['a', 'b', '', 'c', '  '], [5, 5, 5], 0);

    expect(rows[0].carried).toBeNull();
    expect(rows[1].carried).not.toBeNull();
  });

  it('names one or several carried boxes with their part numbers', () => {
    const one = partRows(['', '', 'x'], [5, 5, 5], 0)[1].carried;
    const several = partRows(['', '', 'x', 'y'], [5, 5, 5], 0)[1].carried;

    expect(one).toContain('4');
    expect(several).toContain('4');
    expect(several).toContain('5');
    expect(several).not.toBe(one);
  });
});
