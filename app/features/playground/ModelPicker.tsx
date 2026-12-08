import { FileUp, Upload } from 'lucide-react';
import { type ChangeEvent, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router';
import { Callout, IndeterminateBar, Panel, Progress, Tabs } from '@/components/ui';
import { CompileStatus } from '@/features/zoo/CompileStatus';
import {
  type CompileState,
  LARGE_CHECKPOINT_TEXT,
  needsLargeCheckpointWarning,
} from '@/features/zoo/use-compile-model';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { cn, formatBytes, formatNumber } from '@/lib/format';
import { localizeError, pick, useLanguage } from '@/lib/i18n';
import { type LitertManifest, type LitertTask, litertAsset, litertIds } from '@/lib/inference/litert-assets';
import type { LoadPhase } from '@/lib/inference/protocol';
import { findPreset, PRESET_FAMILIES, presetsForFamily } from '@/lib/model-catalog';
import { taskLabel } from '@/lib/task-labels';
import type { RuntimePresetModel } from '@/lib/types';
import type { ModelSelection } from './detector';
import { loadErrorAdvice } from './lib';

type Family = RuntimePresetModel['family'];

const PRESET_NOTES_ZH: Record<string, string> = {
  'Anchor-free YOLOv5u head. The original anchor-based v5n cannot be loaded by modern Ultralytics runtimes.':
    '无锚框 YOLOv5u 检测头。现代 Ultralytics 运行时无法加载原始基于锚框的 v5n。',
  'This build exports the raw [1, 84, 8400] one-to-many head decoded like YOLOv8, so NMS runs in your browser. mAP is the with-NMS validation; the official end-to-end (no-NMS) mode scores 0.6–0.8 lower.':
    '本站导出原始 [1, 84, 8400] 一对多检测头，解码方式与 YOLOv8 相同，NMS 在浏览器中执行。表中 mAP 为该检测头带 NMS 的验证结果；官方端到端（无 NMS）模式低 0.6–0.8。',
};

export interface ModelPickerProps {
  selection: ModelSelection;
  onSelect: (selection: ModelSelection) => void;
  /** The build's LiteRT inventory; null until the manifest loads. */
  litert: LitertManifest | null;
  /** Models this browser compiled from a `.pt` checkpoint. */
  compiledModels: CompiledModelMeta[];
  compileState: CompileState;
  onCompilePt: (file: File) => void;
  loading: boolean;
  phase: LoadPhase;
  progress: number;
  error: string | null;
  /** Re-run the current selection after a failed load. */
  onRetry: () => void;
  /** The load failed because the resident model died; retrying means reloading. */
  deadEngine: boolean;
  /** Task chip active on the stage; the list follows it. */
  task: LitertTask;
  /** Render the inline failure block; false while the stage already overlays it. */
  showError?: boolean;
}

/**
 * The one load-failure block shared by the picker and the stage overlay. It
 * always carries the zoo link for a model that is missing from this build and
 * the reload wording when the resident engine died.
 */
export function LoadFailureNotice({
  error,
  onRetry,
  deadEngine = false,
  className,
}: {
  error: string;
  onRetry: () => void;
  deadEngine?: boolean;
  className?: string;
}) {
  const { language } = useLanguage();
  const advice = loadErrorAdvice(error);
  return (
    <Callout tone="warn" title={pick(language, 'MODEL FAILED TO LOAD', '模型加载失败')} className={className}>
      <p>{localizeError(new Error(error), language)}</p>
      {advice === 'zoo' && (
        <p className="mt-2">
          <Link to="/zoo" className="link">
            {pick(language, 'Open the model zoo', '打开模型库')}
          </Link>{' '}
          {pick(language, 'to import or compile this model again.', '导入或重新编译这个模型。')}
        </p>
      )}
      <button type="button" className="btn btn-sm mt-2" onClick={onRetry}>
        {deadEngine ? pick(language, 'Reload model', '重新加载模型') : pick(language, 'Retry', '重试')}
      </button>
    </Callout>
  );
}

function StatusChip({ selected }: { selected: boolean }) {
  const { language } = useLanguage();
  if (!selected) return null;
  return <span className="chip chip-signal">{pick(language, 'selected', '已选择')}</span>;
}

/**
 * The family a selection belongs to, so the tab can follow it. `findPreset`
 * only knows detect presets — task heads (`yolo11n-pose`) resolve by prefix, and
 * a model compiled in this browser lives behind the Local .pt tab.
 */
function familyOfSelection(selection: ModelSelection): Family | 'yours' | undefined {
  if (selection.kind === 'local') return 'yours';
  const preset = findPreset(selection.id);
  if (preset) return preset.family;
  return PRESET_FAMILIES.find((entry) => selection.id.startsWith(entry.id))?.id;
}

export function ModelPicker({
  selection,
  onSelect,
  litert,
  compiledModels,
  compileState,
  onCompilePt,
  loading,
  phase,
  progress,
  error,
  onRetry,
  deadEngine,
  task,
  showError = true,
}: ModelPickerProps) {
  const { language } = useLanguage();
  const ptInputRef = useRef<HTMLInputElement>(null);
  const [largeFile, setLargeFile] = useState<File | null>(null);
  const loadingLabel = pick(
    language,
    {
      runtime: 'Loading LiteRT',
      model: 'Downloading model',
      compile: 'Compiling model',
    }[phase],
    {
      runtime: '加载 LiteRT',
      model: '下载模型',
      compile: '编译模型',
    }[phase],
  );
  const activePreset = selection.kind === 'preset' ? findPreset(selection.id) : undefined;
  const [family, setFamily] = useState<Family | 'yours'>(familyOfSelection(selection) ?? 'yolo11');
  const available = litertIds(litert);
  // The stage's task chip filters this panel: with a task active, only the
  // families that actually ship a model for the task stay as tabs (task heads
  // come with YOLO11 and YOLO26 only). The inventory must be known first, so a
  // loading manifest never empties the picker.
  const taskActive = task !== 'detect' && litert !== null;
  const familyTabs = taskActive
    ? PRESET_FAMILIES.filter((entry) =>
        (litert?.models ?? []).some((model) => model.task === task && model.id.startsWith(entry.id)),
      )
    : PRESET_FAMILIES;
  const familyTaskHeads = taskActive
    ? (litert?.models ?? []).filter((model) => model.task === task && model.id.startsWith(family))
    : [];

  // Follow the selection when it moves to another family (URL or task head).
  // Re-anchor on every selection change, not just family changes: a manual
  // tab click can leave the tab desynced from a selection in the same family.
  const activeFamily = familyOfSelection(selection);
  // biome-ignore lint/correctness/useExhaustiveDependencies: re-anchor the tab on every selection change, even within one family
  useEffect(() => {
    if (activeFamily) setFamily(activeFamily);
  }, [activeFamily, selection]);

  const presets = family === 'yours' ? [] : presetsForFamily(family as Family);
  const selectedMissing = selection.kind === 'preset' && litert !== null && !available.has(selection.id);
  const compiling = compileState.status === 'compiling';

  function handlePt(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    // A large checkpoint is asked about before the importer allocates its
    // weights; the tab can die mid-convert on a phone.
    if (needsLargeCheckpointWarning(file.size)) setLargeFile(file);
    else onCompilePt(file);
  }

  return (
    <Panel>
      {loading && (
        <div className="mb-3">
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="mono text-[9px] tracking-[0.1em] text-[var(--color-signal)]">
              {loadingLabel.toUpperCase()}
            </span>
            <span className="mono text-[9px] text-[var(--color-dim)]">
              {progress > 0 ? `${Math.round(progress * 100)}%` : '…'}
            </span>
          </div>
          {progress > 0 ? <Progress value={progress} /> : <IndeterminateBar />}
        </div>
      )}
      {showError && error && (
        <LoadFailureNotice error={error} onRetry={onRetry} deadEngine={deadEngine} className="mb-3" />
      )}
      <Tabs
        className="min-w-0"
        panelId="model-picker"
        tabs={[
          ...familyTabs.map((entry) => ({ id: entry.id, label: entry.label })),
          { id: 'yours', label: pick(language, 'Local .pt', '本地 .pt') },
        ]}
        active={family}
        onChange={(id) => setFamily(id as Family | 'yours')}
      />

      <div role="tabpanel" id="model-picker-panel" aria-labelledby={`model-picker-tab-${family}`}>
        {family === 'yours' ? (
          <div className="mt-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h3 className="eyebrow">{pick(language, 'Local models', '本地模型')}</h3>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => ptInputRef.current?.click()}
                disabled={compiling}
              >
                <FileUp size={11} /> {pick(language, 'Add .pt', '添加 .pt')}
              </button>
              <input ref={ptInputRef} type="file" accept=".pt,.pth,.ckpt" className="hidden" onChange={handlePt} />
            </div>
            {compiledModels.length === 0 ? (
              <p className="flex items-start gap-2 text-[11px] leading-relaxed text-[var(--color-dim)]">
                <Upload size={12} className="mt-0.5 shrink-0" />
                <span>
                  {pick(
                    language,
                    'No models compiled yet. Add an official-architecture .pt here or in the',
                    '还没有编译模型。可在此或在',
                  )}{' '}
                  <Link to="/zoo" className="link">
                    {pick(language, 'model zoo', '模型库')}
                  </Link>
                  {pick(language, ' — conversion starts by itself.', '添加官方架构的 .pt —— 转换会自动开始。')}
                </span>
              </p>
            ) : (
              <ul className="space-y-1">
                {compiledModels.map((model) => {
                  const selected = selection.kind === 'local' && selection.id === model.id;
                  // The compiled graph's id is generated (`pt-<template>-<time>`);
                  // the official file name is what can shadow a bundled graph.
                  const bundled = litert ? litertAsset(litert, model.name) : null;
                  const shadowsBundled = bundled !== null && bundled.inputSize !== model.inputSize;
                  return (
                    <li key={model.id}>
                      <button
                        type="button"
                        aria-pressed={selected}
                        onClick={() => onSelect({ kind: 'local', id: model.id })}
                        className={cn(
                          'flex w-full items-center justify-between gap-2 rounded px-1 py-1 text-left transition-colors',
                          selected
                            ? 'bg-[rgba(200,255,77,0.06)] text-[var(--color-text)]'
                            : 'text-[var(--color-muted)] hover:bg-white/[0.03]',
                        )}
                      >
                        <span className="min-w-0">
                          <span className="block truncate text-[12px]">{model.name}</span>
                          <span className="mono block text-[9.5px] text-[var(--color-dim)]">
                            <span className="text-[var(--color-signal)]">
                              {pick(language, 'compiled in this browser', '本机编译')}
                            </span>{' '}
                            · {formatBytes(model.bytes)} · {taskLabel(model.task, language)} ·{' '}
                            {pick(language, `${model.labels.length} labels`, `${model.labels.length} 个标签`)} ·{' '}
                            {model.inputSize}px
                          </span>
                          {shadowsBundled && (
                            <span className="mono mt-0.5 block text-[9px] leading-relaxed text-[var(--color-amber)]">
                              {pick(
                                language,
                                `Same name as the bundled graph (${bundled.inputSize}px input); this copy runs at ${model.inputSize}px.`,
                                `与内置计算图同名（输入 ${bundled.inputSize}px），此副本使用 ${model.inputSize}px。`,
                              )}
                            </span>
                          )}
                        </span>
                        <StatusChip selected={selected} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
            <CompileStatus state={compileState} />
            {largeFile && (
              <Callout tone="warn" title={pick(language, 'LARGE CHECKPOINT', '大型检查点')} className="mt-3">
                <p>{pick(language, LARGE_CHECKPOINT_TEXT.en, LARGE_CHECKPOINT_TEXT.zh)}</p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      const file = largeFile;
                      setLargeFile(null);
                      onCompilePt(file);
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
            <p className="mt-3 border-t border-[var(--color-line-soft)] pt-3 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
              {pick(
                language,
                'Official checkpoints that match a bundled architecture compile here — detection for v5u / v8 / YOLO11 / YOLO26, plus the task-head architectures listed in the zoo. Medium checkpoints are allowed; larger ones may need more memory.',
                '与内置模板匹配的官方检查点可以在这里编译——v5u / v8 / YOLO11 / YOLO26 的检测模型，以及模型库中列出的各任务头。允许编译 medium 检查点；更大的模型可能需要更多内存。',
              )}
            </p>
          </div>
        ) : taskActive ? (
          <div className="mt-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <h3 className="eyebrow">{taskLabel(task, language)}</h3>
              <span className="mono text-[9px] text-[var(--color-dim)]">
                {litert === null
                  ? '…'
                  : pick(language, `${familyTaskHeads.length} models`, `${familyTaskHeads.length} 个模型`)}
              </span>
            </div>
            {familyTaskHeads.length === 0 ? (
              <p className="text-[11px] leading-relaxed text-[var(--color-dim)]">
                {pick(
                  language,
                  `No ${taskLabel(task, language)} model in this family — task heads ship with YOLO11 and YOLO26.`,
                  `这个家族没有${taskLabel(task, language)}模型 —— 任务头随 YOLO11 与 YOLO26 提供。`,
                )}
              </p>
            ) : (
              <ul className="space-y-1">
                {familyTaskHeads.map((model) => {
                  const selected = selection.kind === 'preset' && selection.id === model.id;
                  return (
                    <li key={model.id}>
                      <button
                        type="button"
                        aria-pressed={selected}
                        onClick={() => onSelect({ kind: 'preset', id: model.id })}
                        className={cn(
                          'flex w-full items-center justify-between gap-2 rounded px-1 py-1 text-left transition-colors',
                          selected
                            ? 'bg-[rgba(200,255,77,0.06)] text-[var(--color-text)]'
                            : 'text-[var(--color-muted)] hover:bg-white/[0.03]',
                        )}
                      >
                        <span className="min-w-0">
                          <span className="block truncate text-[12px]">{model.id}</span>
                          <span className="mono block text-[9.5px] text-[var(--color-dim)]">
                            {formatBytes(model.bytes)} · {model.inputSize}px
                          </span>
                        </span>
                        <StatusChip selected={selected} />
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        ) : (
          <>
            <div className="mt-3 grid grid-cols-[20px_minmax(0,1fr)_42px_34px_52px] gap-x-2 border-b border-[var(--color-line-soft)] pb-1 text-[9px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
              <span className="mono">{pick(language, 'size', '规格')}</span>
              <span className="mono">{pick(language, 'model', '模型')}</span>
              <span className="mono text-right">{pick(language, 'params', '参数量')}</span>
              <span className="mono text-right">{pick(language, 'mAP', 'mAP')}</span>
              <span className="mono text-right">{pick(language, 'file', '文件')}</span>
            </div>
            <div className="divide-y divide-[var(--color-line-soft)]">
              {presets.map((model) => {
                const selected = selection.kind === 'preset' && selection.id === model.id;
                const asset = litert === null ? null : litertAsset(litert, model.id);
                // A graph the build did not fetch is not a runnable preset; send
                // it to the zoo's .pt import lane instead of failing on click.
                const selectable = (model.size === 'n' || model.size === 's') && (litert === null || asset !== null);
                const row = (
                  <>
                    <span className={cn('mono text-[10px] uppercase', selected && 'text-[var(--color-signal)]')}>
                      {model.size}
                    </span>
                    <span className="truncate text-[12px]">{model.label}</span>
                    <span className="mono text-right text-[10px]">{formatNumber(model.paramsM, 2)}M</span>
                    <span className="mono text-right text-[10px]">{formatNumber(model.map5095, 1)}</span>
                    <span
                      className={cn(
                        'mono text-right text-[8.5px] leading-tight',
                        asset === null && litert !== null ? 'text-[var(--color-amber)]' : 'text-[var(--color-dim)]',
                      )}
                    >
                      <span className="block">
                        {litert === null
                          ? '…'
                          : asset
                            ? formatBytes(asset.bytes)
                            : pick(language, 'import .pt', '导入 .pt')}
                      </span>
                      <span className="block text-[8px] text-[var(--color-dim)]">{model.inputSize}px</span>
                    </span>
                  </>
                );
                const gridClass =
                  'grid w-full grid-cols-[20px_minmax(0,1fr)_42px_34px_52px] items-center gap-x-2 px-0 py-1.5 text-left transition-colors';
                // An m/l/x row is a shortcut to the zoo's import lane, not a
                // dead disabled row: "导入 .pt" promises an action.
                return selectable ? (
                  <button
                    key={model.id}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onSelect({ kind: 'preset', id: model.id })}
                    className={cn(
                      gridClass,
                      selected
                        ? 'text-[var(--color-text)]'
                        : 'text-[var(--color-muted)] hover:text-[var(--color-text)]',
                    )}
                  >
                    {row}
                  </button>
                ) : (
                  <Link
                    key={model.id}
                    to="/zoo#your-models"
                    title={pick(
                      language,
                      'Not built in. Import the official .pt in the model zoo.',
                      '尚未内置。请在模型库导入官方 .pt。',
                    )}
                    className={cn(gridClass, 'text-[var(--color-muted)] opacity-60 hover:text-[var(--color-text)]')}
                  >
                    {row}
                  </Link>
                );
              })}
            </div>

            <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
              {pick(
                language,
                'Only graphs present in this build run directly. Anything else compiles from an official .pt in the ',
                '仅当构建中包含对应计算图时才能直接运行；其余模型可在',
              )}
              <Link to="/zoo" className="link">
                {pick(language, 'model zoo', '模型库')}
              </Link>
              {pick(language, ' with the file picker.', '用文件选择器从官方 .pt 编译。')}
            </p>

            {activePreset?.note && (
              <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-dim)]">
                {pick(language, activePreset.note, PRESET_NOTES_ZH[activePreset.note] ?? activePreset.note)}
              </p>
            )}

            {selectedMissing && (
              <Callout tone="warn" title={pick(language, 'MODEL RESOURCE MISSING', '模型资源缺失')} className="mt-3">
                <span className="mono">{selection.kind === 'preset' ? selection.id : ''}.tflite</span>{' '}
                {pick(language, 'is missing from this build. Import the official .pt in the', '不在当前构建中。请在')}{' '}
                <Link to="/zoo" className="link">
                  {pick(language, 'model zoo', '模型库')}
                </Link>
                {pick(language, '.', '导入官方 .pt。')}
              </Callout>
            )}
          </>
        )}
      </div>
    </Panel>
  );
}
