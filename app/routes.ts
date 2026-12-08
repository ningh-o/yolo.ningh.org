import { index, layout, type RouteConfig, route } from '@react-router/dev/routes';

export default [
  layout('routes/shell.tsx', [
    index('routes/_index.tsx'),
    route('playground', 'routes/playground.tsx'),
    route('zoo', 'routes/zoo.tsx'),
    route('learn', 'routes/learn.tsx'),
    route('learn/course/:courseId', 'routes/course.tsx'),
    route('learn/:slug', 'routes/lesson.tsx'),
    route('timeline', 'routes/timeline.tsx'),
    route('compare', 'routes/compare.tsx'),
    route('glossary', 'routes/glossary.tsx'),
    route('about', 'routes/about.tsx'),
    route('404', 'routes/not-found.tsx'),
    route('*', 'routes/not-found.tsx', { id: 'catch-all' }),
  ]),
] satisfies RouteConfig;
