import { StrictMode, startTransition } from 'react';
import { createRoot, hydrateRoot } from 'react-dom/client';
import { HydratedRouter } from 'react-router/dom';
import { ROUTE_ATTRIBUTE, shouldHydratePrerender } from '@/lib/hydration';

const app = (
  <StrictMode>
    <HydratedRouter />
  </StrictMode>
);

startTransition(() => {
  const prerenderedRoute = document.documentElement.getAttribute(ROUTE_ATTRIBUTE);
  if (shouldHydratePrerender(prerenderedRoute, window.location.pathname, import.meta.env.BASE_URL)) {
    hydrateRoot(document, app);
    return;
  }
  // The host served the prerendered `/404` document for an unknown URL. That
  // dead shell cannot hydrate into the live route, so drop it and mount the
  // router from scratch instead of stacking a second shell beneath it.
  document.documentElement.removeAttribute(ROUTE_ATTRIBUTE);
  createRoot(document).render(app);
});
