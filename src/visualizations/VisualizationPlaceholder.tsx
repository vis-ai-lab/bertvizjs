import type { ReactNode } from 'react';

interface VisualizationPlaceholderProps {
  title: string;
  description: string;
  children?: ReactNode;
}

/** Shared frame for views that are not fully implemented yet. */
export function VisualizationPlaceholder({
  title,
  description,
  children,
}: VisualizationPlaceholderProps) {
  return (
    <div className="space-y-4 rounded-lg border-2 border-dashed border-slate-300 p-6">
      <div>
        <h2 className="text-base font-semibold">{title}</h2>
        <p className="mt-1 text-sm text-slate-500">{description}</p>
      </div>
      {children}
    </div>
  );
}
