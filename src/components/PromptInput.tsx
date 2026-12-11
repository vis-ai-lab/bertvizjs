import { useId, type FormEvent } from 'react';

interface PromptInputProps {
  /** Field label, e.g. "Input text" or "DNA sequence". */
  label?: string;
  placeholder?: string;
  /** Monospace input, for DNA. */
  monospace?: boolean;
  /** One line under the field, e.g. how a DNA sequence is split into k-mers. */
  hint?: string;
  value: string;
  onChange: (value: string) => void;
  /** Optional second sentence, making a BERT sentence pair. */
  valueB?: string;
  onChangeB?: (value: string) => void;
  onSubmit: () => void;
  busy?: boolean;
  /** Button text while `busy`, e.g. "Finding model…" or "Running…". */
  busyLabel?: string;
}

export function PromptInput({
  label = 'Input text',
  placeholder = 'The cat sat on the mat.',
  monospace = false,
  hint,
  value,
  onChange,
  valueB,
  onChangeB,
  onSubmit,
  busy = false,
  busyLabel = 'Running…',
}: PromptInputProps) {
  const id = useId();
  const idB = useId();

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (value.trim() && !busy) onSubmit();
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-2">
      <label htmlFor={id} className="block text-sm font-medium text-slate-700">
        {label}
      </label>
      <div className="flex flex-col gap-2 sm:flex-row">
        <textarea
          id={id}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          rows={2}
          placeholder={placeholder}
          spellCheck={!monospace}
          className={`min-h-[2.75rem] flex-1 resize-y ${monospace ? 'font-mono tracking-wide break-all' : ''} rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none`}
        />
        <button
          type="submit"
          disabled={busy || !value.trim()}
          className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? busyLabel : 'Visualize'}
        </button>
      </div>
      {hint && <p className="text-xs text-slate-500">{hint}</p>}
      {onChangeB && (
        <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:gap-2">
          <label htmlFor={idB} className="shrink-0 text-xs font-medium text-slate-600">
            Sentence B <span className="font-normal text-slate-400">(optional)</span>
          </label>
          <input
            id={idB}
            type="text"
            value={valueB ?? ''}
            onChange={(e) => onChangeB(e.target.value)}
            placeholder="The cat lay on the rug."
            className="flex-1 rounded-md border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
          />
        </div>
      )}
    </form>
  );
}
