import type { MetaFunction } from 'react-router';
import { NO_INDEX, pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () => [
  ...pageMeta('Not found', 'The requested page is not part of YOLO Lab.'),
  NO_INDEX,
];

export { default } from '@/features/about/NotFoundPage';
