import { readFileSync } from 'node:fs';
import type { Config } from '@react-router/dev/config';

const curriculum = JSON.parse(readFileSync(new URL('./content/curriculum.json', import.meta.url), 'utf8')) as {
  lessons: { slug: string }[];
};
const courses = JSON.parse(readFileSync(new URL('./content/courses.json', import.meta.url), 'utf8')) as {
  courses: { id: string }[];
};

const STATIC_PATHS = ['/', '/playground', '/zoo', '/learn', '/timeline', '/compare', '/glossary', '/about', '/404'];

/**
 * Every route in this app is prerendered; lessons and courses are enumerated
 * from the content files so every one has real HTML.
 */
export default {
  ssr: true,
  prerender: [
    ...STATIC_PATHS,
    ...courses.courses.map((course) => `/learn/course/${course.id}`),
    ...curriculum.lessons.map((lesson) => `/learn/${lesson.slug}`),
  ],
  routeDiscovery: { mode: 'initial' },
} satisfies Config;
