import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta(
    'Model zoo',
    'Compare 20 YOLO presets. Nano and small graphs ship as LiteRT; a larger checkpoint is compiled from its official .pt in the browser.',
  );

export { default } from '@/features/zoo/ZooPage';
