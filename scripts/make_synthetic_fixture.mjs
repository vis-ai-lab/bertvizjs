// Generates src/fixtures/sample-attention.json: a small, deterministic,
// *synthetic* ModelOutput for developing and testing visualizations offline.
//
// Attention is computed as softmax(Q·Kᵀ / √d) from engineered Q/K vectors, so
// Neuron View data is internally consistent. Heads show recognisable patterns
// (self, previous/next token, [CLS]/[SEP] sink, diffuse).
//
// For real model output use: python scripts/export_onnx.py --fixture
//
// Usage: node scripts/make_synthetic_fixture.mjs

import { writeFileSync } from 'node:fs';

const tokens = ['[CLS]', 'the', 'cat', 'sat', 'on', 'the', 'mat', '[SEP]'];
const n = tokens.length;
const d = 16;
const scale = 5 * Math.sqrt(d);

let seed = 42;
const rand = () => ((seed = (seed * 1664525 + 1013904223) % 2 ** 32) / 2 ** 32) * 2 - 1;
const unit = () => {
  const v = Array.from({ length: d }, rand);
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm);
};
const mul = (v, s) => v.map((x) => x * s);
const add = (a, b) => a.map((x, i) => x + b[i]);

const basis = tokens.map(unit);
const sink = unit();
const clampIdx = (i) => Math.min(n - 1, Math.max(0, i));

/** Each pattern returns { q, k } as [token][dim]. */
const patterns = {
  self: () => ({ q: basis.map((e) => mul(e, scale)), k: basis }),
  previous: () => ({ q: basis.map((_, i) => mul(basis[clampIdx(i - 1)], scale)), k: basis }),
  next: () => ({ q: basis.map((_, i) => mul(basis[clampIdx(i + 1)], scale)), k: basis }),
  sinkTo: (idx) => () => ({
    q: basis.map(() => add(mul(sink, scale), mul(unit(), 0.5))),
    k: basis.map((_, j) => (j === idx ? sink : mul(unit(), 0.2))),
  }),
  diffuse: () => ({ q: basis.map(() => mul(unit(), 2)), k: basis.map(() => unit()) }),
};

const layout = [
  [patterns.self, patterns.previous, patterns.sinkTo(0), patterns.diffuse],
  [patterns.next, patterns.sinkTo(n - 1), patterns.previous, patterns.diffuse],
];

const round = (x) => Math.round(x * 1e4) / 1e4;

function softmaxRows(q, k) {
  return q.map((qi) => {
    const scores = k.map((kj) => qi.reduce((s, x, t) => s + x * kj[t], 0) / Math.sqrt(d));
    const max = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - max));
    const total = exps.reduce((a, b) => a + b, 0);
    const row = exps.map((e) => round(e / total));
    // Fix rounding drift so each row sums to exactly 1.
    const drift = round(1 - row.reduce((a, b) => a + b, 0));
    row[row.indexOf(Math.max(...row))] = round(row[row.indexOf(Math.max(...row))] + drift);
    return row;
  });
}

const queries = [];
const keys = [];
const attention = layout.map((heads, l) => {
  queries[l] = [];
  keys[l] = [];
  return heads.map((make, h) => {
    const { q, k } = make();
    queries[l][h] = q.map((v) => v.map(round));
    keys[l][h] = k.map((v) => v.map(round));
    return softmaxRows(q, k);
  });
});

const output = {
  modelId: 'synthetic-sample',
  attention: { tokens, attention },
  neuron: { queries, keys },
};

const path = new URL('../src/fixtures/sample-attention.json', import.meta.url);
writeFileSync(path, JSON.stringify(output) + '\n');
console.log(`Wrote ${path.pathname}`);
