import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta('About & license', 'License, privacy, local storage controls and the limits of this build.');

export { default } from '@/features/about/AboutPage';
