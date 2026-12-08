import { Play } from 'lucide-react';
import { Link } from 'react-router';
import { Panel } from '@/components/ui';
import { pick, useLanguage } from '@/lib/i18n';
import { isTaskHead, type LitertAsset, type LitertManifest } from '@/lib/inference/litert-assets';
import { taskLabel } from '@/lib/task-labels';

type ManifestState = 'loading' | 'ready' | 'unavailable';

const TASK_ORDER: LitertAsset['task'][] = ['pose', 'seg', 'obb', 'cls', 'sem', 'depth'];

/** The task-head graphs in the build, in a stable task order for the zoo strip. */
export function taskHeadAssets(inventory: LitertManifest | null): LitertAsset[] {
  const heads = (inventory?.models ?? []).filter((model) => isTaskHead(model.task));
  return [...heads].sort((a, b) => TASK_ORDER.indexOf(a.task) - TASK_ORDER.indexOf(b.task) || a.id.localeCompare(b.id));
}

/**
 * The zoo's task-head strip. The catalogue below lists detection presets only;
 * this panel makes the bundled pose/seg/obb/cls/sem/depth graphs visible and
 * links each one to the playground with its model already selected.
 */
export function TaskHeads({ inventory, state }: { inventory: LitertManifest | null; state: ManifestState }) {
  const { language } = useLanguage();
  const heads = taskHeadAssets(inventory);
  const groups = TASK_ORDER.map((task) => ({
    task,
    models: heads.filter((model) => model.task === task),
  })).filter((group) => group.models.length > 0);

  return (
    <Panel
      title={pick(language, 'Task heads', '任务头')}
      subtitle={pick(
        language,
        'Each bundled task head is a runnable nano demo. The detection families are catalogued below.',
        '每个内置任务头都提供一个可运行的 nano 演示；检测家族列在下方目录中。',
      )}
      className="mb-5"
    >
      {state === 'loading' ? (
        <p role="status" className="text-[11.5px] leading-relaxed text-[var(--color-dim)]">
          {pick(language, 'Checking which task heads this build bundles…', '正在检查本次构建内置的任务头…')}
        </p>
      ) : state === 'unavailable' ? (
        <p className="text-[11.5px] leading-relaxed text-[var(--color-dim)]">
          {pick(
            language,
            'The task-head inventory could not be read. Open the playground and choose a task to see the bundled heads.',
            '无法读取任务头清单。请打开推理台并选择任务，查看内置的任务头。',
          )}
        </p>
      ) : groups.length === 0 ? (
        <p className="text-[11.5px] leading-relaxed text-[var(--color-dim)]">
          {pick(language, 'No task head is bundled in this build.', '本次构建没有内置任务头。')}
        </p>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          {groups.map((group) => (
            <section key={group.task} aria-labelledby={`task-head-${group.task}`}>
              <h3 id={`task-head-${group.task}`} className="eyebrow eyebrow-signal">
                {taskLabel(group.task, language)}
              </h3>
              <ul className="mt-2 flex flex-wrap gap-1.5">
                {group.models.map((model) => (
                  <li key={model.id}>
                    <Link
                      className="chip hover:border-[rgba(200,255,77,0.35)] hover:text-[var(--color-signal)]"
                      to={`/playground?model=${encodeURIComponent(model.id)}`}
                    >
                      <Play size={9} /> {model.id}
                      <span className="text-[var(--color-dim)]">{model.inputSize}px</span>
                    </Link>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      )}
    </Panel>
  );
}
