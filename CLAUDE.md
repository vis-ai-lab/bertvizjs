# CLAUDE.md

BertVizJS: BertViz-style attention visualizations (Model / Head / Neuron view) running fully in the
browser with React + TypeScript + Vite, onnxruntime-web and @huggingface/tokenizers.

Read CONTRIBUTING.md for layout, data shapes and conventions.

## Commands

- `npm run dev`, `npm run build`, `npm run test`, `npm run lint`, `npm run typecheck`,
  `npm run format`
- Verify changes with: `npm run lint && npm run format:check && npm run typecheck && npm test`

## Key facts

- Stock Hub ONNX models do not expose attentions. Models come from `scripts/export_onnx.py`.
  Output names (`attentions`, `queries`, `keys`) and stacked shape `[layers, batch, heads, seq, …]`
  are a contract with `src/onnx/session.ts` and `src/onnx/tensors.ts`.
- With no `onnxUrl` configured, the app uses `src/fixtures/sample-attention.json` (synthetic). Use
  it for visualization work and tests; never fetch models in tests.
- jsdom has no `Worker`. Test `InferenceClient` with an injected fake worker (see
  `src/onnx/client.test.ts`).
- Tailwind v4 via `@tailwindcss/vite`. There is no `tailwind.config.*`, and theme tokens live in
  `src/index.css`.
- ESLint 10 flat config + Prettier. `erasableSyntaxOnly` is on, so no enums or constructor
  parameter properties.
- Vite `base` comes from `BASE_PATH` (set by the deploy workflow). Use `import.meta.env.BASE_URL`
  for runtime asset URLs, never hard-coded `/` paths.
