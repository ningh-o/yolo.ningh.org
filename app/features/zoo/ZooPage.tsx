import { Boxes, Filter, Play, Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Link, useLocation } from 'react-router';
import { Callout, EmptyState, PageHeader, Panel } from '@/components/ui';
import { pick, useLanguage } from '@/lib/i18n';
import { type LitertManifest, litertAsset, litertIds } from '@/lib/inference/litert-assets';
import { loadLitertManifest } from '@/lib/model-assets';
import { MODEL_SIZES, PRESET_FAMILIES, PRESET_MODELS } from '@/lib/model-catalog';
import { SITE } from '@/lib/site';
import {
  EMPTY_ZOO_FILTERS,
  familyCounts,
  familyNote,
  filterPresets,
  filtersActive,
  groupPresets,
  missingBundledSizes,
  presetRows,
  sizeCounts,
  sortPresets,
  ZOO_SORTS,
  type ZooFilters,
  type ZooSort,
} from './catalog';
import { PresetCard } from './PresetCard';
import { TaskHeads } from './TaskHeads';
import { YourModels } from './YourModels';

const MODEL_DOCS_URL = `${SITE.sourceUrl.replace(/\/$/, '')}/blob/HEAD/docs/model-assets.md`;

type ManifestState = 'loading' | 'ready' | 'unavailable';

export default function ZooPage() {
  const { language } = useLanguage();
  const location = useLocation();
  const [inventory, setInventory] = useState<LitertManifest | null>(null);
  const [manifestState, setManifestState] = useState<ManifestState>('loading');
  const [filters, setFilters] = useState<ZooFilters>(EMPTY_ZOO_FILTERS);
  const [sort, setSort] = useState<ZooSort>('catalog');
  const [expanded, setExpanded] = useState<string | null>(null);

  // Client-side links to `/zoo#your-models` change the hash via pushState, so
  // the browser never scrolls on its own — the Import buttons depend on this.
  // The timeout hops past <ScrollRestoration/>, which resets the window to
  // the top after a route change.
  useEffect(() => {
    if (!location.hash) return;
    const target = document.getElementById(location.hash.slice(1));
    if (!target) return;
    const timer = window.setTimeout(() => target.scrollIntoView({ block: 'start' }), 50);
    return () => window.clearTimeout(timer);
  }, [location.hash]);

  useEffect(() => {
    let alive = true;
    void loadLitertManifest().then((manifest) => {
      if (!alive) return;
      setInventory(manifest);
      setManifestState(manifest ? 'ready' : 'unavailable');
    });
    return () => {
      alive = false;
    };
  }, []);

  const bundledIds = useMemo(
    () => (manifestState === 'ready' ? litertIds(inventory) : null),
    [inventory, manifestState],
  );
  const allRows = useMemo(() => presetRows(bundledIds), [bundledIds]);
  const rows = useMemo(() => sortPresets(filterPresets(allRows, filters), sort), [allRows, filters, sort]);
  const groups = useMemo(() => groupPresets(rows), [rows]);
  const families = useMemo(() => familyCounts(allRows), [allRows]);
  const sizes = useMemo(() => sizeCounts(allRows), [allRows]);
  const bundledCount = useMemo(() => allRows.filter((row) => row.availability === 'bundled').length, [allRows]);
  const missingSizes = useMemo(() => missingBundledSizes(allRows), [allRows]);
  const missingPtUrl = useMemo(
    () => PRESET_MODELS.find((model) => missingSizes.includes(model.size))?.ptUrl,
    [missingSizes],
  );

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'Official models', '官方模型')}
        title={pick(language, 'Model zoo', '模型库')}
        description={pick(
          language,
          'Compare four supported YOLO families across five sizes, with parameters, FLOPs and COCO mAP. A release build bundles the nano and small graphs; any model missing from this checkout compiles from an official .pt in your browser.',
          '对比四个受支持的 YOLO 家族与五种规格，查看参数量、FLOPs 和 COCO mAP。发布构建内置 nano 与 small 计算图；本次构建缺少的模型可在浏览器中从官方 .pt 编译。',
        )}
        actions={
          <Link className="btn btn-primary" to="/playground">
            <Play size={14} /> {pick(language, 'Playground', '推理台')}
          </Link>
        }
        meta={
          <>
            <span className="chip">
              <Boxes size={10} /> {PRESET_MODELS.length} {pick(language, 'detection presets', '个检测预置模型')}
            </span>
            <span className="chip">
              {PRESET_FAMILIES.length} {pick(language, 'families', '个家族')}
            </span>
            <span className={manifestState === 'unavailable' ? 'chip chip-amber' : 'chip chip-signal'}>
              {manifestState === 'loading'
                ? pick(language, 'checking availability', '正在检查可用状态')
                : manifestState === 'unavailable'
                  ? pick(language, 'availability unavailable', '可用状态读取失败')
                  : `${bundledCount} ${pick(language, 'built in', '个已内置')}`}
            </span>
          </>
        }
      />

      <YourModels />

      <TaskHeads inventory={inventory} state={manifestState} />

      <Panel
        title={pick(language, 'Filters', '筛选')}
        subtitle={pick(
          language,
          'Grouped by generation; filters and sorting apply to the catalogue.',
          '按世代分组；筛选与排序作用于整个目录。',
        )}
        className="mb-5"
        actions={
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => setFilters(EMPTY_ZOO_FILTERS)}
            disabled={!filtersActive(filters)}
          >
            {pick(language, 'Clear filters', '清除筛选')}
          </button>
        }
      >
        <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_170px]">
          <div>
            <label className="label" htmlFor="zoo-search">
              {pick(language, 'Search', '搜索')}
            </label>
            <div className="relative">
              <Search
                size={13}
                className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--color-dim)]"
              />
              <input
                id="zoo-search"
                className="field pl-8"
                placeholder={pick(language, 'Name, file or family', '名称、文件或家族')}
                value={filters.query}
                onChange={(event) => setFilters({ ...filters, query: event.target.value })}
              />
            </div>
          </div>
          <div>
            <label className="label" htmlFor="zoo-sort">
              {pick(language, 'Sort', '排序')}
            </label>
            <select
              id="zoo-sort"
              className="field"
              value={sort}
              onChange={(event) => setSort(event.target.value as ZooSort)}
            >
              {ZOO_SORTS.map((option) => (
                <option key={option.value} value={option.value}>
                  {pick(language, option.label.en, option.label.zh)}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <Filter size={12} className="mr-1 text-[var(--color-dim)]" />
          <button
            type="button"
            className={filters.family === 'all' ? 'chip chip-signal' : 'chip'}
            aria-pressed={filters.family === 'all'}
            onClick={() => setFilters({ ...filters, family: 'all' })}
          >
            {pick(language, 'All families', '全部家族')} · {allRows.length}
          </button>
          {PRESET_FAMILIES.map((family) => (
            <button
              key={family.id}
              type="button"
              className={filters.family === family.id ? 'chip chip-signal' : 'chip'}
              aria-pressed={filters.family === family.id}
              onClick={() => setFilters({ ...filters, family: family.id })}
            >
              {family.label} · {families.get(family.id) ?? 0}
            </button>
          ))}
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="mono mr-1 text-[9px] uppercase tracking-[0.12em] text-[var(--color-dim)]">
            {pick(language, 'size', '尺寸')}
          </span>
          <button
            type="button"
            className={filters.size === 'all' ? 'chip chip-signal' : 'chip'}
            aria-pressed={filters.size === 'all'}
            onClick={() => setFilters({ ...filters, size: 'all' })}
          >
            {pick(language, 'all', '全部')}
          </button>
          {MODEL_SIZES.map((size) => (
            <button
              key={size}
              type="button"
              className={filters.size === size ? 'chip chip-signal' : 'chip'}
              aria-pressed={filters.size === size}
              onClick={() => setFilters({ ...filters, size })}
            >
              {size} · {sizes.get(size) ?? 0}
            </button>
          ))}
          <label className="ml-1 inline-flex cursor-pointer items-center gap-2 text-[11px] text-[var(--color-muted)]">
            <input
              type="checkbox"
              className="checkbox"
              checked={filters.bundledOnly}
              onChange={(event) => setFilters({ ...filters, bundledOnly: event.target.checked })}
            />
            {pick(language, 'Only built-in models', '仅显示已内置模型')}
          </label>
        </div>
      </Panel>

      {manifestState === 'unavailable' && (
        <Callout tone="warn" title={pick(language, 'AVAILABILITY UNAVAILABLE', '可用状态读取失败')} className="mb-4">
          {pick(
            language,
            'The site could not read its model list, so availability is unknown. Refresh the page or contact the maintainer if this continues.',
            '本站无法读取模型列表，因此可用状态未知。请刷新页面；如果问题持续，请联系维护者。',
          )}
        </Callout>
      )}

      {manifestState === 'ready' && missingSizes.length > 0 && (
        <Callout
          tone="note"
          title={pick(language, 'LARGER MODELS COMPILE LOCALLY', '更大的模型在本地编译')}
          className="mb-4"
        >
          {pick(language, 'This site directly provides nano and small models;', '本站直接提供 nano 与 small 模型；')}{' '}
          {missingSizes.join(', ')} {pick(language, 'are not built in.', '尚未内置。')}{' '}
          {missingPtUrl && (
            <a className="link" href={missingPtUrl} target="_blank" rel="noreferrer">
              {pick(language, 'Download the official .pt', '下载官方 .pt')}
            </a>
          )}{' '}
          {pick(language, 'and add it with the file picker in', '并用文件选择按钮添加到')}{' '}
          <a className="link" href="#your-models">
            {pick(language, 'Your models', '你的模型')}
          </a>
          {pick(language, ' above — it converts automatically.', '即可自动转换。')}{' '}
          <a className="link" href={MODEL_DOCS_URL} target="_blank" rel="noreferrer">
            {pick(language, 'Export notes', '导出说明')}
          </a>
          {pick(language, '.', '。')}
        </Callout>
      )}

      {groups.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<Search size={16} />}
            title={pick(language, 'No model matches those filters', '没有模型符合这些筛选条件')}
            action={
              <button type="button" className="btn" onClick={() => setFilters(EMPTY_ZOO_FILTERS)}>
                {pick(language, 'Reset filters', '清除筛选')}
              </button>
            }
          >
            {pick(
              language,
              'Clear the search or widen the family and size selection. Models you compiled are listed in Your models above and in the playground picker.',
              '清空搜索，或放宽家族与尺寸的选择。你编译的模型列在上方「你的模型」和推理台的模型选择里。',
            )}
          </EmptyState>
        </Panel>
      ) : (
        <div className="space-y-6">
          {groups.map((group) => (
            <section key={group.family.id}>
              <div className="mb-2.5 flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--color-line-soft)] pb-2">
                <div className="flex items-baseline gap-2">
                  <h2 className="text-[13px] font-medium">{group.family.label}</h2>
                  <span className="mono text-[9.5px] text-[var(--color-dim)]">
                    {group.family.year} · {familyNote(group.family.id, language)}
                  </span>
                </div>
                <span className="mono text-[9.5px] text-[var(--color-dim)]">
                  {group.rows.length} {pick(language, 'results', '个结果')}
                </span>
              </div>
              <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                {group.rows.map((row) => (
                  <PresetCard
                    key={row.model.id}
                    row={row}
                    loading={manifestState === 'loading'}
                    bytes={litertAsset(inventory, row.model.id)?.bytes}
                    expanded={expanded === row.model.id}
                    onToggle={() => setExpanded((current) => (current === row.model.id ? null : row.model.id))}
                  />
                ))}
              </div>
            </section>
          ))}
        </div>
      )}
    </>
  );
}
