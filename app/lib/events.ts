/** Cross-page refresh signal for anything persisted in IndexedDB. */
export const DATA_CHANGED_EVENT = 'yolo:data-changed';

export function notifyDataChanged(): void {
  if (typeof window !== 'undefined') window.dispatchEvent(new Event(DATA_CHANGED_EVENT));
}
