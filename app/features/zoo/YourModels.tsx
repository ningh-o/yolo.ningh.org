import { FileUp, Play, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { Callout, IndeterminateBar, Panel } from '@/components/ui';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { deleteCompiledModel, listCompiledModels } from '@/lib/engine/store';
import { notifyDataChanged } from '@/lib/events';
import { formatBytes, formatRelative } from '@/lib/format';
import { localizeError, pick, useLanguage } from '@/lib/i18n';
import { taskLabel } from '@/lib/task-labels';
import { CompileStatus } from './CompileStatus';
import { LARGE_CHECKPOINT_TEXT, needsLargeCheckpointWarning, useCompileModel } from './use-compile-model';

/**
 * The zoo's own-model lane: drop an official-architecture `.pt` and it converts
 * to LiteRT automatically — no separate room, no manual export step. Compiled
 * artifacts stay in IndexedDB and are listed here with delete + run actions.
 */
export function YourModels() {
  const { language } = useLanguage();
  const { state: compileState, compilePt, reset: resetCompile } = useCompileModel();
  const [models, setModels] = useState<CompiledModelMeta[]>([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [largeFile, setLargeFile] = useState<File | null>(null);
  const uploadRef = useRef<HTMLInputElement | null>(null);

  const refresh = useCallback(() => {
    setLoading(true);
    void listCompiledModels()
      .then((next) => {
        setModels(next);
        setListError(null);
      })
      .catch((error: unknown) => setListError(error instanceof Error ? error.message : String(error)))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const compileFile = useCallback(
    (file: File) => {
      void compilePt(file).then((result) => {
        if (!result) return;
        notifyDataChanged();
        refresh();
      });
    },
    [compilePt, refresh],
  );

  const onFile = useCallback(
    (file: File | undefined) => {
      if (!file) return;
      // A checkpoint this large can exhaust the tab while its weights are
      // materialized; ask before starting, the way a phone user needs.
      if (needsLargeCheckpointWarning(file.size)) setLargeFile(file);
      else compileFile(file);
    },
    [compileFile],
  );

  const remove = useCallback(
    (id: string) => {
      void deleteCompiledModel(id)
        .then(() => {
          notifyDataChanged();
          // The "compiled to LiteRT" line belongs to the artifact just removed.
          resetCompile();
          refresh();
        })
        .catch((error: unknown) => setListError(error instanceof Error ? error.message : String(error)));
    },
    [refresh, resetCompile],
  );

  return (
    <div id="your-models" className="scroll-mt-4">
      <Panel
        title={pick(language, 'Your models', '你的模型')}
        subtitle={pick(
          language,
          'Add an official v5u/v8/v11/v26 .pt here — it converts to LiteRT automatically and stays in this browser.',
          '在此添加官方 v5u/v8/v11/v26 的 .pt —— 它会自动转换为 LiteRT 并保存在此浏览器中。',
        )}
        className="mb-5"
        actions={
          <>
            <input
              ref={uploadRef}
              type="file"
              accept=".pt"
              className="hidden"
              onChange={(event) => {
                onFile(event.target.files?.[0]);
                event.target.value = '';
              }}
            />
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={compileState.status === 'compiling'}
              onClick={() => uploadRef.current?.click()}
            >
              <FileUp size={13} /> {pick(language, 'Add a .pt model', '添加 .pt 模型')}
            </button>
          </>
        }
      >
        <CompileStatus state={compileState} />
        {largeFile && (
          <Callout tone="warn" title={pick(language, 'LARGE CHECKPOINT', '大型检查点')} className="mt-2">
            <p>{pick(language, LARGE_CHECKPOINT_TEXT.en, LARGE_CHECKPOINT_TEXT.zh)}</p>
            <div className="mt-2 flex flex-wrap gap-2">
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  const file = largeFile;
                  setLargeFile(null);
                  compileFile(file);
                }}
              >
                {pick(language, 'Compile anyway', '仍然编译')}
              </button>
              <button type="button" className="btn btn-sm btn-ghost" onClick={() => setLargeFile(null)}>
                {pick(language, 'Cancel', '取消')}
              </button>
            </div>
          </Callout>
        )}
        {listError && (
          <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-rose)]" role="alert">
            {localizeError(new Error(listError), language)}
          </p>
        )}
        {loading && models.length === 0 && compileState.status !== 'compiling' ? (
          <div role="status" className="flex items-center gap-2 text-[11px] leading-relaxed text-[var(--color-dim)]">
            <IndeterminateBar className="w-24" />
            <span>{pick(language, 'Reading models stored in this browser…', '正在读取保存在本浏览器中的模型…')}</span>
          </div>
        ) : models.length === 0 && compileState.status !== 'compiling' && !listError ? (
          <p className="text-[11px] leading-relaxed text-[var(--color-dim)]">
            {pick(
              language,
              'No models added yet. Models you add appear here and in the playground picker, with labels, task and input size saved alongside.',
              '还没有添加模型。添加的模型会出现在这里和推理台的模型选择中，标签、任务与输入尺寸会一并保存。',
            )}
          </p>
        ) : models.length > 0 ? (
          <ul className="mt-1 divide-y divide-[var(--color-line-soft)]">
            {models.map((model) => (
              <li key={model.id} className="flex items-center gap-3 py-2">
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[12px] text-[var(--color-text)]">{model.name}</div>
                  <div className="mono mt-0.5 truncate text-[9.5px] text-[var(--color-dim)]">
                    {taskLabel(model.task, language)} · {formatBytes(model.bytes)} · {model.labels.length}{' '}
                    {pick(language, 'classes', '个类别')} · {formatRelative(model.createdAt, language)}
                  </div>
                </div>
                <Link
                  className="btn btn-sm btn-ghost"
                  to={`/playground?model=${encodeURIComponent(`local:${model.id}`)}`}
                >
                  <Play size={11} /> {pick(language, 'Run', '运行')}
                </Link>
                {confirming === model.id ? (
                  <span className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      className="btn btn-sm border-[var(--color-rose)] px-2 py-0.5 text-[10px] text-[var(--color-rose)]"
                      onClick={() => {
                        setConfirming(null);
                        remove(model.id);
                      }}
                    >
                      {pick(language, 'Delete', '删除')}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-ghost px-2 py-0.5 text-[10px]"
                      onClick={() => setConfirming(null)}
                    >
                      {pick(language, 'Keep', '保留')}
                    </button>
                  </span>
                ) : (
                  <button
                    type="button"
                    className="shrink-0 rounded p-1 text-[var(--color-dim)] transition-colors hover:text-[var(--color-rose)]"
                    aria-label={pick(language, `Delete ${model.name}`, `删除 ${model.name}`)}
                    onClick={() => setConfirming(model.id)}
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </li>
            ))}
          </ul>
        ) : null}
      </Panel>
    </div>
  );
}
