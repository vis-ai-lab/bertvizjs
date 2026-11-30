import { memo, type KeyboardEvent } from 'react';
import type { AttentionMatrix } from '../../types';
import type { SegmentMask } from '../shared/attention';
import { AttentionLines } from './AttentionLines';
import type { HeadRef, LineLayout, TokenFocus } from './types';

interface HeadThumbnailProps {
  layer: number;
  head: number;
  matrix: AttentionMatrix;
  layout: LineLayout;
  color: string;
  threshold: number;
  focus: TokenFocus | null;
  mask: SegmentMask | null;
  selected: boolean;
  /** Roving tabindex: only one thumbnail in the grid is tabbable. */
  tabbable: boolean;
  onSelect: (layer: number, head: number) => void;
  onHover: (ref: HeadRef | null) => void;
  onKeyDown: (e: KeyboardEvent, layer: number, head: number) => void;
}

/** One cell of the Model View grid: a clickable line drawing of a head's attention. */
export const HeadThumbnail = memo(function HeadThumbnail({
  layer,
  head,
  matrix,
  layout,
  color,
  threshold,
  focus,
  mask,
  selected,
  tabbable,
  onSelect,
  onHover,
  onKeyDown,
}: HeadThumbnailProps) {
  const label = `Layer ${layer} head ${head}`;
  return (
    <button
      type="button"
      aria-pressed={selected}
      aria-label={label}
      tabIndex={tabbable ? 0 : -1}
      onClick={() => onSelect(layer, head)}
      onKeyDown={(e) => onKeyDown(e, layer, head)}
      onMouseEnter={() => onHover({ layer, head })}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover({ layer, head })}
      onBlur={() => onHover(null)}
      className={`block rounded-sm border bg-white transition-shadow hover:ring-2 hover:ring-slate-400 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none ${
        selected ? 'border-indigo-600 ring-2 ring-indigo-600' : 'border-slate-200'
      }`}
    >
      <svg width={layout.width} height={layout.height} aria-hidden="true">
        <AttentionLines
          matrix={matrix}
          layout={layout}
          color={color}
          threshold={threshold}
          focus={focus}
          mask={mask}
          strokeWidth={1}
        />
      </svg>
    </button>
  );
});
