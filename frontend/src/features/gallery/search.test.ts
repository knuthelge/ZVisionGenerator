import { describe, expect, it } from 'vitest';

import { fileCount, quotedQuery } from './search';

describe('fileCount', () => {
  it('says file for one and files for any other number', () => {
    expect([fileCount(0), fileCount(1), fileCount(12), fileCount(1240)]).toEqual(['0 files', '1 file', '12 files', (1240).toLocaleString() + ' files']);
  });
});

describe('quotedQuery', () => {
  it('puts the search in typographic quotes, without its surrounding spaces', () => {
    expect(quotedQuery('  lighthouse ')).toBe('“lighthouse”');
  });

  it('keeps a search of 24 characters whole and cuts a longer one with an ellipsis inside the quotes', () => {
    expect(quotedQuery('a'.repeat(24))).toBe(`“${'a'.repeat(24)}”`);
    expect(quotedQuery('a'.repeat(25))).toBe(`“${'a'.repeat(24)}…”`);
  });
});
