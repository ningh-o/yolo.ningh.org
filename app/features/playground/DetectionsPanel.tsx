import { Check, Copy, Download } from 'lucide-react';
import { memo, useEffect, useState } from 'react';
import { Panel } from '@/components/ui';
import { copyText, downloadJson } from '@/lib/download';
import { pick, useLanguage } from '@/lib/i18n';
import { CITYSCAPES_COLORS, classColor } from '@/lib/inference/coco';
import type { LitertTask } from '@/lib/inference/litert-assets';
import { taskLabel } from '@/lib/task-labels';
import type { Detection, TaskExtras } from '@/lib/types';
import { detectionsFilename, detectionsJson, sortByConfidence } from './lib';

const MAX_ROWS = 50;

export interface DetectionsPanelProps {
  detections: Detection[];
  maxDet: number;
  /** Frame-level task-head result (classification, semantic, depth). */
  extras?: TaskExtras;
  /** Display names by class index; Chinese COCO names in Chinese mode. */
  labels?: readonly string[];
  /** The engine's task, so a semantic or depth panel can show before the first result. */
  task?: LitertTask | null;
  /** Distinguishes an idle stage from a completed run with zero detections. */
  hasSource: boolean;
  hasResult: boolean;
  /** The class filter hides every class, so inference is intentionally skipped. */
  allHidden?: boolean;
  /** Source-frame size, carried into the JSON export. */
  width?: number;
  height?: number;
}

/** The classification head's top-K list, rendered instead of the box list. */
function ClassificationRows({ top }: { top: Extract<TaskExtras, { kind: 'cls' }>['top'] }) {
  const { language } = useLanguage();
  if (top.length === 0) {
    return (
      <p className="py-4 text-center text-[11px] text-[var(--color-dim)]">
        {pick(language, 'Run a frame to classify it.', '推理一帧后即可看到分类结果。')}
      </p>
    );
  }
  return (
    <ul className="space-y-1.5">
      {top.map((entry, index) => {
        const color = classColor(index);
        return (
          <li key={entry.cls}>
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="flex min-w-0 items-center gap-1.5">
                <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: color }} />
                <span className="truncate text-[var(--color-text)]">{entry.label.replace(/_/g, ' ')}</span>
              </span>
              <span className="mono text-[10px] text-[var(--color-muted)]">{(entry.score * 100).toFixed(1)}%</span>
            </div>
            <div className="mt-1 h-[3px] overflow-hidden rounded-full bg-white/[0.05]">
              <div
                className="h-full rounded-full"
                style={{ width: `${Math.max(2, entry.score * 100)}%`, background: color }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

/** The semantic head's per-class legend, one swatch per manifest label. */
function SemanticLegend({ labels }: { labels: readonly string[] }) {
  const { language } = useLanguage();
  if (labels.length === 0) {
    return (
      <p className="py-4 text-center text-[11px] text-[var(--color-dim)]">
        {pick(language, 'Load a model to list its classes.', '加载模型后即可列出其类别。')}
      </p>
    );
  }
  return (
    <ul className="grid grid-cols-2 gap-x-3 gap-y-1.5">
      {labels.map((label, index) => (
        <li key={label} className="flex min-w-0 items-center gap-1.5 text-[11px] text-[var(--color-muted)]">
          <span
            className="h-1.5 w-1.5 shrink-0 rounded-full"
            style={{ background: CITYSCAPES_COLORS[index % CITYSCAPES_COLORS.length] }}
          />
          <span className="truncate">{label}</span>
        </li>
      ))}
    </ul>
  );
}

/** The depth head's colour ramp and the quantised range actually returned. */
function DepthLegend({ extras }: { extras?: Extract<TaskExtras, { kind: 'depth' }> }) {
  const { language } = useLanguage();
  let min = 0;
  let max = 255;
  if (extras) {
    min = 255;
    max = 0;
    for (const value of extras.map.data) {
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  return (
    <div>
      <div
        className="h-2 w-full rounded-full"
        style={{ background: 'linear-gradient(90deg, #1d4ed8, #22d3ee, #fde047, #ef4444)' }}
      />
      <div className="mono mt-1 flex justify-between text-[9px] text-[var(--color-dim)]">
        <span>{pick(language, 'far', '远')}</span>
        <span>{pick(language, 'near', '近')}</span>
      </div>
      <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-muted)]">
        {pick(
          language,
          `Relative depth, quantised 0–255. This frame spans ${min}–${max}.`,
          `相对深度，量化为 0–255。这一帧范围为 ${min}–${max}。`,
        )}
      </p>
    </div>
  );
}

export const DetectionsPanel = memo(function DetectionsPanel({
  detections,
  maxDet,
  extras,
  labels = [],
  task = null,
  hasSource,
  hasResult,
  allHidden = false,
  width = 0,
  height = 0,
}: DetectionsPanelProps) {
  const { language } = useLanguage();
  const [copied, setCopied] = useState<'idle' | 'ok' | 'fail'>('idle');
  useEffect(() => {
    if (copied === 'idle') return;
    const timer = window.setTimeout(() => setCopied('idle'), 2200);
    return () => window.clearTimeout(timer);
  }, [copied]);

  if (extras?.kind === 'cls') {
    return (
      <Panel
        title={pick(language, 'Classification', '分类结果')}
        subtitle={pick(language, 'Top-5 ImageNet classes for this frame', '这一帧的 ImageNet 前 5 类别')}
        bodyClassName="p-3"
      >
        <ClassificationRows top={extras.top} />
      </Panel>
    );
  }

  if (task === 'sem' || extras?.kind === 'sem') {
    return (
      <Panel
        title={taskLabel('sem', language)}
        subtitle={
          hasResult
            ? pick(language, `${labels.length} classes in this frame`, `这一帧共 ${labels.length} 个类别`)
            : pick(language, 'Waiting for inference', '正在等待推理结果')
        }
        bodyClassName="p-3"
      >
        <SemanticLegend labels={labels} />
      </Panel>
    );
  }

  if (task === 'depth' || extras?.kind === 'depth') {
    return (
      <Panel
        title={taskLabel('depth', language)}
        subtitle={
          hasResult
            ? pick(language, 'Relative depth for this frame', '这一帧的相对深度')
            : pick(language, 'Waiting for inference', '正在等待推理结果')
        }
        bodyClassName="p-3"
      >
        {hasResult ? (
          <DepthLegend extras={extras?.kind === 'depth' ? extras : undefined} />
        ) : (
          <p className="py-4 text-center text-[11px] text-[var(--color-dim)]">
            {pick(language, 'The depth map will appear here.', '深度图会显示在这里。')}
          </p>
        )}
      </Panel>
    );
  }

  const ordered = sortByConfidence(detections);
  const rows = ordered.slice(0, MAX_ROWS);
  const exportDetections = () => detectionsJson(ordered, width, height);
  const subtitle = allHidden
    ? pick(language, 'All classes hidden', '已隐藏全部类别')
    : detections.length === 0
      ? !hasSource
        ? pick(language, 'Choose a source to begin', '选择素材后开始推理')
        : !hasResult
          ? pick(language, 'Waiting for inference', '正在等待推理结果')
          : pick(language, 'No objects detected in this run', '本次未检测到目标')
      : `${pick(language, `${detections.length} shown`, `显示 ${detections.length} 个`)}${
          detections.length >= maxDet ? pick(language, ' · limit reached', ' · 已达上限') : ''
        }`;
  return (
    <Panel
      title={pick(language, 'Detections', '检测结果')}
      subtitle={subtitle}
      actions={
        rows.length > 0 ? (
          <>
            <button
              type="button"
              className="btn btn-sm px-2 py-0.5 text-[10px]"
              onClick={() => {
                void copyText(JSON.stringify(exportDetections(), null, 2)).then((ok) => setCopied(ok ? 'ok' : 'fail'));
              }}
            >
              {copied === 'ok' ? <Check size={11} /> : <Copy size={11} />}
              {copied === 'ok'
                ? pick(language, 'Copied', '已复制')
                : copied === 'fail'
                  ? pick(language, 'Copy failed', '复制失败')
                  : pick(language, 'Copy JSON', '复制 JSON')}
            </button>
            <button
              type="button"
              className="btn btn-sm px-2 py-0.5 text-[10px]"
              onClick={() => downloadJson(exportDetections(), detectionsFilename(Date.now()))}
            >
              <Download size={11} /> {pick(language, 'Download JSON', '下载 JSON')}
            </button>
          </>
        ) : undefined
      }
      bodyClassName="p-3"
    >
      {rows.length === 0 ? (
        <p className="py-4 text-center text-[11px] text-[var(--color-dim)]">
          {pick(
            language,
            allHidden
              ? 'Show at least one class to run inference.'
              : !hasSource
                ? 'Choose a sample, upload an image or video, or start the camera.'
                : !hasResult
                  ? 'The first result will appear here.'
                  : 'Try another source or lower the confidence threshold.',
            allHidden
              ? '至少显示一个类别后再运行推理。'
              : !hasSource
                ? '请选择示例、上传图片或视频，或启动摄像头。'
                : !hasResult
                  ? '第一条推理结果会显示在这里。'
                  : '请尝试其他素材，或降低置信度阈值。',
          )}
        </p>
      ) : (
        <ul className="scroll-thin max-h-[300px] space-y-1.5 overflow-y-auto pr-1">
          {rows.map((det) => {
            const color = classColor(det.cls);
            const displayLabel = labels[det.cls] ?? det.label;
            return (
              <li
                key={
                  det.trackId !== undefined
                    ? `${det.cls}-track-${det.trackId}`
                    : `${det.cls}:${det.x1.toFixed(1)}:${det.y1.toFixed(1)}:${det.x2.toFixed(1)}`
                }
              >
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="flex min-w-0 items-center gap-1.5">
                    <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: color }} />
                    <span className="truncate text-[var(--color-text)]">{displayLabel}</span>
                    {det.trackId !== undefined && (
                      <span className="mono text-[9px] text-[var(--color-cyan)]">#{det.trackId}</span>
                    )}
                  </span>
                  <span className="mono text-[10px] text-[var(--color-muted)]">{(det.conf * 100).toFixed(0)}%</span>
                </div>
                <div className="mt-1 h-[3px] overflow-hidden rounded-full bg-white/[0.05]">
                  <div
                    className="h-full rounded-full"
                    style={{ width: `${Math.max(2, det.conf * 100)}%`, background: color }}
                  />
                </div>
              </li>
            );
          })}
          {ordered.length > MAX_ROWS && (
            <li className="mono pt-1 text-[9px] text-[var(--color-dim)]">
              {pick(
                language,
                `+${ordered.length - MAX_ROWS} more not shown`,
                `另有 ${ordered.length - MAX_ROWS} 个未显示`,
              )}
            </li>
          )}
        </ul>
      )}
    </Panel>
  );
});
