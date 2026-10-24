import { memo, useMemo } from 'react';
import type { AttentionMatrix } from '../../types';
import { buildLinePaths } from './modelViewUtils';
import type { LineLayout, TokenFocus } from './types';

interface AttentionLinesProps {
  matrix: AttentionMatrix;
  layout: LineLayout;
  color: string;
  threshold: number;
  focus: TokenFocus | null;
  strokeWidth: number;
}

/**
 * Query→key attention lines for one head, as SVG paths grouped by opacity.
 * Rendered inside a parent `<svg>` sized to `layout`.
 */
export const AttentionLines = memo(function AttentionLines({
  matrix,
  layout,
  color,
  threshold,
  focus,
  strokeWidth,
}: AttentionLinesProps) {
  const paths = useMemo(
    () => buildLinePaths(matrix, layout, { threshold, focus }),
    [matrix, layout, threshold, focus],
  );

  return (
    <g stroke={color} strokeWidth={strokeWidth} strokeLinecap="round" fill="none">
      {paths.map((p) => (
        <path key={p.opacity} d={p.d} strokeOpacity={p.opacity} />
      ))}
    </g>
  );
});
