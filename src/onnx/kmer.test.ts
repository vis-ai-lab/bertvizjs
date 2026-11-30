import { describe, expect, it } from 'vitest';
import { MAX_KMERS, normalizeDna, toKmers, toKmerText } from './kmer';

describe('normalizeDna', () => {
  it('uppercases and drops whitespace, line breaks and FASTA headers', () => {
    expect(normalizeDna('>chr1 sample\nacgt tgca\r\nTCGA\n')).toBe('ACGTTGCATCGA');
  });

  it('rejects several FASTA records instead of joining them', () => {
    expect(normalizeDna('>only\nACGT\nTTGC\n')).toBe('ACGTTTGC');
    expect(() => normalizeDna('>rec1\nACGTAC\n>rec2\nGGTTAA')).toThrow(
      /^Found 2 FASTA records\. Paste one sequence at a time/,
    );
    // Sequence before the first header is a record of its own.
    expect(() => normalizeDna('ACGTAC\n>rec2\nGGTTAA')).toThrow(/^Found 2 FASTA records/);
    expect(() => normalizeDna('>a\nAC\n\n>b\nGT\n>c\nTT')).toThrow(/^Found 3 FASTA records/);
  });

  it('accepts N for unknown bases and rejects anything else', () => {
    expect(normalizeDna('ACGNNT')).toBe('ACGNNT');
    expect(() => normalizeDna('ACGU XYZ')).toThrow(/found U, X, Y, Z/);
  });
});

describe('toKmers', () => {
  it('splits into overlapping k-mers with stride 1', () => {
    expect(toKmers('ACGTTGCA', 6)).toEqual(['ACGTTG', 'CGTTGC', 'GTTGCA']);
    expect(toKmers('ACG', 3)).toEqual(['ACG']);
  });

  it('needs at least k bases and at most 510 k-mers', () => {
    expect(() => toKmers('ACGTA', 6)).toThrow('Enter at least 6 bases');
    expect(toKmers('A'.repeat(MAX_KMERS + 5), 6)).toHaveLength(MAX_KMERS);
    expect(() => toKmers('A'.repeat(MAX_KMERS + 6), 6)).toThrow(/at most 510 \(515 bases\)/);
  });
});

describe('toKmerText', () => {
  it('produces DNABERT’s space-separated input', () => {
    // Same split as the DNABERT export's sample (scripts/export_onnx.py).
    expect(toKmerText('acgttgcatcgatcg', 6)).toBe(
      'ACGTTG CGTTGC GTTGCA TTGCAT TGCATC GCATCG CATCGA ATCGAT TCGATC CGATCG',
    );
  });
});
