import type { Language } from '@/lib/i18n';
import type { LitertTask } from '@/lib/inference/litert-assets';
import type { DatasetTask } from '@/lib/types';

type DisplayTask = DatasetTask | LitertTask;

const TASK_LABELS: Record<DisplayTask, { en: string; zh: string }> = {
  detect: { en: 'Detection', zh: '检测' },
  pose: { en: 'Pose', zh: '姿态' },
  obb: { en: 'OBB', zh: 'OBB 旋转框' },
  segment: { en: 'Instance segmentation', zh: '实例分割' },
  seg: { en: 'Instance segmentation', zh: '实例分割' },
  classify: { en: 'Classification', zh: '分类' },
  cls: { en: 'Classification', zh: '分类' },
  semantic: { en: 'Semantic segmentation', zh: '语义分割' },
  sem: { en: 'Semantic segmentation', zh: '语义分割' },
  depth: { en: 'Depth', zh: '深度' },
};

/** One learner-facing vocabulary for dataset tasks and inference graph tasks. */
export function taskLabel(task: DisplayTask, language: Language): string {
  const label = TASK_LABELS[task];
  return language === 'zh' ? label.zh : label.en;
}
