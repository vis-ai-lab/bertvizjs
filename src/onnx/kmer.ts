/**
 * DNABERT k-mer preprocessing. DNABERT reads DNA as overlapping k-mers (stride 1)
 * separated by spaces, e.g. 6-mers of "ACGTTGCA" are "ACGTTG CGTTGC GTTGCA".
 * The tokenizer then maps each k-mer to one vocabulary entry and adds [CLS]/[SEP].
 * Mirrors to_kmers() in scripts/export_onnx.py.
 */

/** Bases in DNABERT's vocabulary. k-mers containing N (unknown base) become [UNK]. */
const DNA_BASES = /^[ACGTN]*$/;

/** BERT's 512 positions minus [CLS] and [SEP]. */
export const MAX_KMERS = 510;

const isHeader = (line: string) => line.trimStart().startsWith('>');

/**
 * Number of FASTA records in `lines`: one per `>` header, plus one for any
 * sequence lines before the first header.
 */
function countRecords(lines: string[]): number {
  const firstHeader = lines.findIndex(isHeader);
  if (firstHeader === -1) return 1;
  const leadingSequence = lines.slice(0, firstHeader).some((line) => line.trim() !== '');
  return lines.filter(isHeader).length + (leadingSequence ? 1 : 0);
}

/**
 * Uppercases a pasted sequence and drops whitespace, line breaks and one FASTA
 * header line (`>name`). Throws for several FASTA records (joining them would
 * create k-mers spanning two unrelated sequences) or for anything other than
 * A, C, G, T or N.
 */
export function normalizeDna(raw: string): string {
  const lines = raw.split(/\r?\n/);
  const records = countRecords(lines);
  if (records > 1) {
    throw new Error(
      `Found ${records} FASTA records. Paste one sequence at a time: joining them would ` +
        'create k-mers that span two unrelated sequences.',
    );
  }
  const sequence = lines
    .filter((line) => !isHeader(line))
    .join('')
    .replace(/\s+/g, '')
    .toUpperCase();
  if (!DNA_BASES.test(sequence)) {
    const invalid = [...new Set(sequence.replace(/[ACGTN]/g, ''))].slice(0, 5).join(', ');
    throw new Error(`Not a DNA sequence: only A, C, G, T and N are allowed (found ${invalid}).`);
  }
  return sequence;
}

/** Overlapping k-mers of an already normalised sequence. */
export function toKmers(sequence: string, k: number): string[] {
  if (sequence.length < k) {
    throw new Error(`Enter at least ${k} bases: this model reads ${k}-mers.`);
  }
  const count = sequence.length - k + 1;
  if (count > MAX_KMERS) {
    throw new Error(
      `Sequence too long: ${sequence.length} bases make ${count} ${k}-mers, but the model ` +
        `takes at most ${MAX_KMERS} (${MAX_KMERS + k - 1} bases).`,
    );
  }
  return Array.from({ length: count }, (_, i) => sequence.slice(i, i + k));
}

/** Raw DNA (pasted, any case, FASTA allowed) → DNABERT's space-separated k-mer text. */
export function toKmerText(raw: string, k: number): string {
  return toKmers(normalizeDna(raw), k).join(' ');
}
