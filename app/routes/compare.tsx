import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta('Compare', 'Compare YOLO families side by side: architecture, losses, metrics and trade-offs.');

export { default } from '@/features/learn/ComparePage';
