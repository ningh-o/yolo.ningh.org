/**
 * The static host serves the prerendered `404.html` for every unknown URL, so
 * the dead 404 document (and its layout shell) is what the browser parses.
 * Hydrating that document at, say, `/learn/nope` would append a second live
 * shell below the dead one (React #418). The root layout stamps the route it
 * was rendered for on `<html data-route>`; the client bootstrap hydrates only
 * when that stamp matches the URL it was actually served at.
 */

export const ROUTE_ATTRIBUTE = 'data-route';

function normalizePathname(pathname: string): string {
  const trimmed = pathname.replace(/\/+$/, '');
  return trimmed.length === 0 ? '/' : trimmed;
}

/**
 * React Router paths are relative to `BASE_URL` while `window.location`
 * carries the deployed prefix. Strip the basename (if any) so both sides are
 * comparable; a subpath deployment must still hydrate.
 */
function stripBase(pathname: string, baseUrl: string): string {
  let base = baseUrl || '/';
  if (!base.startsWith('/')) base = `/${base}`;
  if (!base.endsWith('/')) base = `${base}/`;
  if (base === '/') return pathname;
  const withoutTrailing = base.slice(0, -1);
  if (pathname === withoutTrailing) return '/';
  if (pathname.startsWith(base)) return pathname.slice(withoutTrailing.length);
  return pathname;
}

/** `prerenderedRoute` is the `<html data-route>` value, or null when absent. */
export function shouldHydratePrerender(
  prerenderedRoute: string | null | undefined,
  pathname: string,
  baseUrl = '/',
): boolean {
  // No stamp (a dev server, or a document from an older build): hydrate as usual.
  if (!prerenderedRoute) return true;
  return normalizePathname(stripBase(prerenderedRoute, baseUrl)) === normalizePathname(stripBase(pathname, baseUrl));
}
