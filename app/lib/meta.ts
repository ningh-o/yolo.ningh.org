import { SITE } from '@/lib/site';

/**
 * Route-level title and description. The root route only carries defaults, so
 * every prerendered page gets its own title instead of the site-wide one.
 */
export function pageMeta(title: string, description: string) {
  const fullTitle = title === SITE.name ? title : `${title} · ${SITE.name}`;
  return [
    { title: fullTitle },
    { name: 'description', content: description },
    { property: 'og:title', content: fullTitle },
    { property: 'og:description', content: description },
  ];
}

export const NO_INDEX = { name: 'robots', content: 'noindex' } as const;
