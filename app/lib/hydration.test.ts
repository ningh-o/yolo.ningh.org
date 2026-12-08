import { describe, expect, it } from 'vitest';
import { shouldHydratePrerender } from './hydration';

describe('shouldHydratePrerender', () => {
  it('hydrates when the document was rendered for the served path', () => {
    expect(shouldHydratePrerender('/about', '/about')).toBe(true);
    expect(shouldHydratePrerender('/404', '/404')).toBe(true);
    expect(shouldHydratePrerender('/', '/')).toBe(true);
  });

  it('treats a trailing slash as the same route', () => {
    expect(shouldHydratePrerender('/about', '/about/')).toBe(true);
    expect(shouldHydratePrerender('/about/', '/about')).toBe(true);
    expect(shouldHydratePrerender('/', '/')).toBe(true);
  });

  it('client-renders when the 404 document is served for another URL', () => {
    expect(shouldHydratePrerender('/404', '/learn/nope')).toBe(false);
    expect(shouldHydratePrerender('/404', '/a/b/c')).toBe(false);
    expect(shouldHydratePrerender('/about', '/zoo')).toBe(false);
  });

  it('strips the deployment base before comparing', () => {
    expect(shouldHydratePrerender('/about/', '/yolo/about', '/yolo/')).toBe(true);
    expect(shouldHydratePrerender('/about', '/yolo/about/', '/yolo/')).toBe(true);
    expect(shouldHydratePrerender('/', '/yolo/', '/yolo/')).toBe(true);
    expect(shouldHydratePrerender('/', '/yolo', '/yolo/')).toBe(true);
    expect(shouldHydratePrerender('/about', '/yolo/about', '/yolo')).toBe(true);
    expect(shouldHydratePrerender('/about', '/yolo/about', '/')).toBe(false);
    expect(shouldHydratePrerender('/404', '/yolo/learn/nope', '/yolo/')).toBe(false);
    expect(shouldHydratePrerender('/about', '/yolo/zoo', '/yolo/')).toBe(false);
  });

  it('hydrates a document without a stamp', () => {
    expect(shouldHydratePrerender(null, '/anything')).toBe(true);
    expect(shouldHydratePrerender(undefined, '/')).toBe(true);
  });
});
