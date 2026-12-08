import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta('Evolution', 'The YOLO family lineage from v1 to YOLO26, with eras, metrics and sources.');

export { default } from '@/features/learn/TimelinePage';
