import { ChevronDown, ExternalLink, FileUp, Play } from 'lucide-react';
import { Link } from 'react-router';
import { formatBytes, formatNumber } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { SITE } from '@/lib/site';
import { decoderLabel, familyLabel, type PresetRow, presetNote } from './catalog';

const MODEL_DOCS_URL = `${SITE.sourceUrl.replace(/\/$/, '')}/blob/HEAD/docs/model-assets.md`;

function AvailabilityChip({ row, loading }: { row: PresetRow; loading: boolean }) {
  const { language } = useLanguage();
  if (loading) {
    return <span className="chip">{pick(language, 'checking availability', '正在检查可用状态')}</span>;
  }
  if (row.availability === 'bundled') {
    return <span className="chip chip-signal">{pick(language, 'built in', '已内置')}</span>;
  }
  if (row.availability === 'optional') {
    return <span className="chip chip-amber">{pick(language, 'import .pt', '导入 .pt')}</span>;
  }
  return <span className="chip">{pick(language, 'availability unknown', '可用状态未知')}</span>;
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="mono text-[8.5px] uppercase tracking-[0.12em] text-[var(--color-dim)]">{label}</div>
      <div className="mono mt-1 text-[13px] text-[var(--color-text)]">{value}</div>
    </div>
  );
}

export function PresetCard({
  row,
  bytes,
  expanded,
  onToggle,
  loading = false,
}: {
  row: PresetRow;
  /** Size of the bundled `.tflite`, when this build ships it. */
  bytes?: number;
  expanded: boolean;
  onToggle: () => void;
  /** The manifest request is still in flight; do not claim unavailability. */
  loading?: boolean;
}) {
  const { language } = useLanguage();
  const { model } = row;
  const runnable = !loading && row.availability === 'bundled';
  return (
    <article className="flex flex-col rounded-xl border border-[var(--color-line-soft)] bg-[var(--color-panel)] p-3.5 transition-colors hover:border-[var(--color-line)]">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="truncate text-[13.5px] font-medium">{model.label}</h3>
          <div className="mono mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[9.5px] text-[var(--color-dim)]">
            <span>{familyLabel(model.family)}</span>
            <span>·</span>
            <span>{model.inputSize}²</span>
            <span>·</span>
            <span>{decoderLabel(model.decoder, language)}</span>
          </div>
        </div>
        <div className="flex shrink-0 flex-col items-end gap-1.5">
          <span className="chip">{model.size}</span>
          <AvailabilityChip row={row} loading={loading} />
        </div>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2 border-y border-[var(--color-line-soft)] py-2.5">
        <Metric label={pick(language, 'params', '参数量')} value={`${formatNumber(model.paramsM, 2)} M`} />
        <Metric label={pick(language, 'gflops', 'GFLOPS')} value={formatNumber(model.gflops, 1)} />
        <Metric label={pick(language, 'coco map', 'COCO mAP')} value={formatNumber(model.map5095, 1)} />
      </div>

      <div className="mono mt-2.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[9.5px] text-[var(--color-dim)]">
        <span>{model.file}</span>
        {bytes !== undefined && (
          <>
            <span>·</span>
            <span>{formatBytes(bytes)}</span>
          </>
        )}
        <span>·</span>
        <span>{model.license}</span>
      </div>

      {loading ? (
        <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
          {pick(
            language,
            'The model list is still loading; availability will appear here.',
            '模型清单仍在加载，可用状态稍后显示。',
          )}
        </p>
      ) : row.availability === 'optional' ? (
        <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-amber)]">
          {pick(
            language,
            'This model is not built in. Download the official .pt and add it with the file picker in Your models above.',
            '本站尚未包含此模型。请下载官方 .pt，并用上方「你的模型」的文件选择按钮添加。',
          )}
        </p>
      ) : row.availability === 'unknown' ? (
        <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
          {pick(
            language,
            'Availability is unknown because the model list could not be read.',
            '无法读取模型列表，因此暂时无法确认是否可直接运行。',
          )}
        </p>
      ) : null}

      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        {loading ? (
          <button type="button" className="btn btn-sm" disabled>
            {pick(language, 'Checking…', '检查中…')}
          </button>
        ) : runnable ? (
          <Link className="btn btn-sm btn-primary" to={`/playground?model=${encodeURIComponent(model.id)}`}>
            <Play size={11} /> {pick(language, 'Run', '运行')}
          </Link>
        ) : (
          <Link className="btn btn-sm btn-primary" to="/zoo#your-models">
            <FileUp size={11} /> {pick(language, 'Import', '导入')}
          </Link>
        )}
        <a className="btn btn-sm" href={model.ptUrl} target="_blank" rel="noreferrer">
          <ExternalLink size={11} /> .pt
        </a>
        <button type="button" className="btn btn-sm btn-ghost" onClick={onToggle} aria-expanded={expanded}>
          <ChevronDown size={11} className={expanded ? 'rotate-180 transition-transform' : 'transition-transform'} />
          {expanded ? pick(language, 'Less', '收起') : pick(language, 'Details', '详情')}
        </button>
      </div>

      {expanded && (
        <div className="mt-3 space-y-2 border-t border-[var(--color-line-soft)] pt-3 text-[11px] leading-relaxed text-[var(--color-muted)]">
          <p>
            {presetNote(model, language) ??
              pick(
                language,
                'Exported with the official Ultralytics model settings.',
                '导出使用官方 Ultralytics 模型设置。',
              )}
          </p>
          <dl className="mono grid grid-cols-[84px_minmax(0,1fr)] gap-x-2 gap-y-1 text-[10px] text-[var(--color-dim)]">
            <dt>{pick(language, 'file', '文件')}</dt>
            <dd className="truncate text-[var(--color-muted)]">{model.file}</dd>
            <dt>{pick(language, 'source', '来源')}</dt>
            <dd className="truncate text-[var(--color-muted)]">{model.ptUrl.replace(/^.*\//, '')}</dd>
            <dt>{pick(language, 'input', '输入')}</dt>
            <dd className="text-[var(--color-muted)]">
              {model.inputSize} × {model.inputSize}, {pick(language, 'letterbox', 'letterbox 缩放')}
            </dd>
            <dt>{pick(language, 'decoder', '解码器')}</dt>
            <dd className="text-[var(--color-muted)]">{decoderLabel(model.decoder, language)}</dd>
            <dt>{pick(language, 'license', '许可')}</dt>
            <dd className="text-[var(--color-muted)]">
              {model.license} ·{' '}
              {pick(language, 'derivative of the Ultralytics checkpoint', 'Ultralytics 检查点的衍生作品')}
            </dd>
          </dl>
          <a
            className="link inline-flex items-center gap-1 text-[10.5px]"
            href={MODEL_DOCS_URL}
            target="_blank"
            rel="noreferrer"
          >
            {pick(language, 'Export and licensing notes', '导出与许可说明')} <ExternalLink size={10} />
          </a>
        </div>
      )}
    </article>
  );
}
