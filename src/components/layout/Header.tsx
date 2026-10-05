export function Header() {
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-4 sm:px-6">
        <h1 className="text-lg font-semibold tracking-tight sm:text-xl">
          BertVizJS{' '}
          <span className="font-normal text-slate-500">- Interactive Attention Visualization</span>
        </h1>
        <a
          href="https://github.com/vis-ai-lab/bertvizjs"
          className="text-sm text-slate-500 hover:text-slate-900"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </a>
      </div>
    </header>
  );
}
