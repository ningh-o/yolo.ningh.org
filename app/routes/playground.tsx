import type { MetaFunction } from 'react-router';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = () =>
  pageMeta(
    'Playground',
    'Run YOLOv5u, YOLOv8, YOLO11 and YOLO26 checkpoints on a webcam, video or image, entirely in the browser.',
  );

export { default } from '@/features/playground/PlaygroundPage';
