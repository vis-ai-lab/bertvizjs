import { useState } from 'react';
import type { HeadRef } from '../../types';
import { isSameHead } from './attention';

/**
 * Head chosen in a single-head view (Head View, Neuron View). It follows the
 * parent's `selectedHead` (e.g. the Model View selection) and keeps the last one
 * once the parent clears it. Returns the head to show and a setter for local picks.
 */
export function useSyncedHead(
  selectedHead: HeadRef | null | undefined,
  initialHead: HeadRef | undefined,
): [HeadRef, (head: HeadRef) => void] {
  const [ownHead, setOwnHead] = useState<HeadRef>(
    () => selectedHead ?? initialHead ?? { layer: 0, head: 0 },
  );
  const [lastSynced, setLastSynced] = useState(selectedHead);
  if (selectedHead !== lastSynced) {
    setLastSynced(selectedHead);
    if (selectedHead && !isSameHead(selectedHead, ownHead)) setOwnHead(selectedHead);
  }
  return [selectedHead ?? ownHead, setOwnHead];
}
