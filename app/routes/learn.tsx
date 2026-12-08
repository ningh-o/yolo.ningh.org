import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta(
    'Curriculum',
    '32 bilingual lessons on YOLO foundations, lineage, datasets, training and browser deployment.',
  );

export { default } from '@/features/learn/LearnPage';
