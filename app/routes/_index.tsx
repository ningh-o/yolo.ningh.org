import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';
import { SITE } from '@/lib/site';

export const meta: MetaFunction = () =>
  pageMeta(
    SITE.name,
    'What YOLO is, how the family evolved and how to run official checkpoints in your browser — learn, explore and infer locally, no server, no uploads.',
  );

export { default } from '@/features/home/HomePage';
