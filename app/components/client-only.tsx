import { type ReactNode, useEffect, useState } from 'react';

/**
 * Renders `fallback` during SSR and the first hydration render, then swaps in
 * the browser-only page. Query strings and IndexedDB are only read after mount,
 * so a prerendered document never disagrees with the client.
 */
export function ClientOnly({ children, fallback = null }: { children: ReactNode; fallback?: ReactNode }) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  return mounted ? children : fallback;
}
