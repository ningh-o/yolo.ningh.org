import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () => pageMeta('Glossary', 'A bilingual glossary of YOLO and computer-vision terms.');

export { default } from '@/features/learn/GlossaryPage';
