import familiesFile from '@content/families.json';
import { ArrowRight, BookOpen, Cpu, GitBranch, HardDrive, ScanEye, Zap } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router';
import { useAppStatus } from '@/components/app-status';
import { formatBytes } from '@/lib/format';
import { type Language, pick, useLanguage } from '@/lib/i18n';
import { monthLabel } from '@/lib/learn';

interface LocalizedText {
  en: string;
  zh: string;
}

type FamiliesFile = typeof familiesFile;

/** Stable keys for the lineage skeleton shown while the Chinese chunk loads. */
const LINEAGE_PLACEHOLDERS = ['one', 'two', 'three', 'four', 'five', 'six'] as const;

const LINEAGE_STATUS: Record<string, LocalizedText> = {
  latest: { en: 'latest', zh: '最新' },
  supported: { en: 'supported', zh: '维护中' },
  legacy: { en: 'legacy', zh: '旧版' },
  historic: { en: 'historic', zh: '历史' },
};

function lineageStatusLabel(status: string, language: Language): string {
  const entry = LINEAGE_STATUS[status];
  return entry ? pick(language, entry.en, entry.zh) : status;
}

const FACTS: { eyebrow: LocalizedText; title: LocalizedText; body: LocalizedText }[] = [
  {
    eyebrow: { en: 'ONE PASS', zh: '一次前向' },
    title: { en: 'One network, one pass', zh: '单网络、单次前向' },
    body: {
      en: 'A YOLO detector reads the whole image once and outputs boxes, classes and scores together. No region-proposal stage stands in the way, which is what makes it fast enough for live video.',
      zh: 'YOLO 检测器一次读入整张图像，同时输出边界框、类别与置信度。中间没有区域提议阶段，这正是它快到能跑实时视频的原因。',
    },
  },
  {
    eyebrow: { en: 'MANY TASKS', zh: '多种任务' },
    title: { en: 'One family, many heads', zh: '一个家族、多个任务头' },
    body: {
      en: 'The same architecture spawns task heads: detection, pose estimation, instance segmentation, oriented boxes, classification and depth. A release build bundles a runnable demo model for each task; anything missing from this checkout compiles from an official .pt.',
      zh: '同一套架构衍生出多种任务头：检测、姿态估计、实例分割、旋转框、分类与深度。发布构建为每种任务内置了可直接运行的演示模型；本次构建缺少的模型可从官方 .pt 编译。',
    },
  },
  {
    eyebrow: { en: 'A DECADE LONG', zh: '十年谱系' },
    title: { en: 'From 2015 to today', zh: '从 2015 到今天' },
    body: {
      en: 'YOLOv1 framed detection as one regression; later generations added anchors, then removed them again, and YOLO26 decodes end to end without NMS. Every generation on that road is covered here.',
      zh: 'YOLOv1 把检测建模为一次回归；后续世代引入锚框、又将其移除，YOLO26 更以端到端解码省去了 NMS。这条路上的每一代在这里都有讲解。',
    },
  },
  {
    eyebrow: { en: 'THIS LAB', zh: '本站能做什么' },
    title: { en: 'Learn, explore, infer', zh: '学、看、跑' },
    body: {
      en: 'Study the bilingual curriculum, browse the lineage, and run official checkpoints on your own camera, video or images. Inference and .pt compilation happen in your browser; nothing is uploaded.',
      zh: '学习中英双语课程、浏览模型谱系，用自己的摄像头、视频或图片运行官方检查点。推理与 .pt 编译都发生在浏览器里，不上传任何数据。',
    },
  },
];

const PILLARS: {
  to: string;
  accent: 'signal' | 'cyan' | 'violet';
  icon: typeof BookOpen;
  label: LocalizedText;
  body: LocalizedText;
  cta: LocalizedText;
}[] = [
  {
    to: '/learn',
    accent: 'signal',
    icon: BookOpen,
    label: { en: 'Learn', zh: '学习' },
    body: {
      en: 'A full bilingual curriculum — foundations, datasets, training and every YOLO generation — with interactive diagrams, quizzes and a glossary.',
      zh: '完整的中英双语课程：基础、数据集、训练与每一代 YOLO，配有交互图示、测验与术语表。',
    },
    cta: { en: 'Start the curriculum', zh: '开始课程' },
  },
  {
    to: '/playground',
    accent: 'cyan',
    icon: ScanEye,
    label: { en: 'Run inference', zh: '在线推理' },
    body: {
      en: 'Run official checkpoints and task heads on camera, video or still images. WebGPU is used when available, with WASM as the fallback.',
      zh: '在摄像头、视频或图片上运行官方检查点与任务头。优先使用 WebGPU，不可用时回退 WASM。',
    },
    cta: { en: 'Open the playground', zh: '打开推理台' },
  },
  {
    to: '/timeline',
    accent: 'violet',
    icon: GitBranch,
    label: { en: 'Explore the lineage', zh: '探索谱系' },
    body: {
      en: 'Three eras of YOLO history with per-family pages, an architecture comparison table and the metrics behind the numbers.',
      zh: '三个时代的 YOLO 历史，配每个家族的详情页、架构对比表与指标解读。',
    },
    cta: { en: 'See the evolution', zh: '查看演进' },
  },
];

type ZhFamiliesLoader = () => Promise<FamiliesFile>;

const loadZhFamiliesChunk: ZhFamiliesLoader = () =>
  import('@content/families.zh.json').then((module) => module.default as unknown as FamiliesFile);

interface HomePageProps {
  /** Test seam for the lazy Chinese chunk; the route always uses the default. */
  loadZhFamilies?: ZhFamiliesLoader;
}

export default function HomePage({ loadZhFamilies = loadZhFamiliesChunk }: HomePageProps = {}) {
  const { language } = useLanguage();
  const status = useAppStatus();
  // The Chinese families file lives in its own chunk: fetch it only when the
  // visitor actually reads Chinese, so the English prerender (and the first
  // client render, which matches it) never carries the 41 KB translation.
  const [zhFamilies, setZhFamilies] = useState<FamiliesFile | null>(null);
  const [zhError, setZhError] = useState(false);
  // Bumping the token re-runs a failed import without a language toggle.
  const [zhRetry, setZhRetry] = useState(0);
  const loaderRef = useRef(loadZhFamilies);
  useEffect(() => {
    loaderRef.current = loadZhFamilies;
  }, [loadZhFamilies]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: zhRetry is the Retry trigger, not a value read here
  useEffect(() => {
    if (language !== 'zh' || zhFamilies) return;
    let alive = true;
    setZhError(false);
    void loaderRef.current().then(
      (loaded) => {
        if (alive) setZhFamilies(loaded);
      },
      () => {
        if (alive) setZhError(true);
      },
    );
    return () => {
      alive = false;
    };
  }, [language, zhFamilies, zhRetry]);

  // While the Chinese file is in flight the strip must not fall back to
  // English taglines; it shows skeletons instead. A failed import stops the
  // skeleton and offers a retry rather than waiting forever.
  const zhPending = language === 'zh' && zhFamilies === null && !zhError;
  const zhLoadFailed = language === 'zh' && zhFamilies === null && zhError;
  const file = language === 'zh' && zhFamilies ? zhFamilies : familiesFile;
  const lineage = useMemo(
    () => (zhPending || zhLoadFailed ? [] : [...file.families].sort((a, b) => a.year - b.year)),
    [file, zhPending, zhLoadFailed],
  );
  const eraCount = file.eras.length;
  const detecting = pick(language, 'detecting…', '检测中…');

  return (
    <>
      <section className="hero panel overflow-hidden">
        <div className="hero-body">
          <div className="eyebrow eyebrow-signal">
            {pick(language, 'A BROWSER-ONLY YOLO LAB', '浏览器里的 YOLO 实验站')}
          </div>
          <h1 className="hero-title display">
            {pick(language, 'Understand the family.', '看懂这个家族。')}
            <br />
            <span className="hero-title-accent">{pick(language, 'Run it right here.', '就在这里运行。')}</span>
          </h1>
          <p className="hero-lede">
            {pick(
              language,
              'YOLO — You Only Look Once — is the family of real-time object detectors that reframed vision as a single forward pass. This lab teaches the lineage from YOLOv1 to YOLO26 and runs the official checkpoints with WebGPU when available and a WASM fallback, entirely on your device.',
              'YOLO（You Only Look Once）是把目标检测重构为一次前向传播的实时检测器家族。本站讲解从 YOLOv1 到 YOLO26 的谱系，并在你的设备上以 WebGPU（不可用时回退 WASM）运行官方检查点——完全本地。',
            )}
          </p>
          <div className="hero-actions">
            <Link className="btn btn-primary" to="/playground">
              <Zap size={14} /> {pick(language, 'Run inference now', '立即体验推理')}
            </Link>
            <Link className="btn" to="/learn">
              {pick(language, 'Start learning', '开始学习')} <ArrowRight size={14} />
            </Link>
          </div>
          <div className="hero-status">
            <span className="chip">
              {status.loading ? (
                detecting
              ) : (
                <>
                  <span
                    className={
                      status.capabilities.webgpu
                        ? 'h-1.5 w-1.5 rounded-full bg-[var(--color-signal)]'
                        : 'h-1.5 w-1.5 rounded-full bg-[var(--color-amber)]'
                    }
                  />
                  {status.capabilities.webgpu
                    ? pick(language, 'WebGPU available', 'WebGPU 可用')
                    : pick(language, 'WASM available', 'WASM 可用')}
                </>
              )}
            </span>
            <Link to="/zoo" className="chip hover:text-[var(--color-text)]">
              <Cpu size={10} />
              {status.loading
                ? detecting
                : pick(
                    language,
                    `${status.compiledModels} ${status.compiledModels === 1 ? 'local model' : 'local models'}`,
                    `${status.compiledModels} 个本地模型`,
                  )}
            </Link>
            <Link to="/about" className="chip hover:text-[var(--color-text)]">
              <HardDrive size={10} />
              {status.loading
                ? detecting
                : status.storage
                  ? status.storage.usage > 0
                    ? pick(
                        language,
                        `${formatBytes(status.storage.usage)} stored`,
                        `已存储 ${formatBytes(status.storage.usage)}`,
                      )
                    : pick(language, '0 B stored', '尚未存储')
                  : pick(language, 'local storage', '本地存储')}
            </Link>
          </div>
        </div>
        <figure className="hero-visual">
          <div className="hero-frame">
            <img
              src={`${import.meta.env.BASE_URL}samples/hero-detections.jpg`}
              alt={pick(
                language,
                'A YOLO11n detection frame from the playground, with boxes and confidence labels drawn over a street scene',
                '推理台截取的一帧 YOLO11n 检测结果，街景上绘有检测框与置信度标签',
              )}
              width={760}
              height={1014}
              loading="lazy"
              decoding="async"
            />
            <span className="hero-frame-corner hero-frame-corner-tl" aria-hidden="true" />
            <span className="hero-frame-corner hero-frame-corner-tr" aria-hidden="true" />
            <span className="hero-frame-corner hero-frame-corner-bl" aria-hidden="true" />
            <span className="hero-frame-corner hero-frame-corner-br" aria-hidden="true" />
          </div>
          <figcaption className="hero-frame-caption mono">
            <Zap size={10} />
            {pick(language, 'YOLO11n · local inference', 'YOLO11n · 本地推理')}
          </figcaption>
        </figure>
      </section>

      <section className="mt-6">
        <div className="mb-3 flex items-baseline justify-between gap-3">
          <h2 className="display text-[19px]">{pick(language, 'YOLO in sixty seconds', '六十秒读懂 YOLO')}</h2>
          <Link to="/learn" className="link text-[11.5px]">
            {pick(language, 'Full curriculum →', '完整课程 →')}
          </Link>
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          {FACTS.map((fact) => (
            <article key={fact.title.en} className="panel fact-card">
              <div className="eyebrow">{pick(language, fact.eyebrow.en, fact.eyebrow.zh)}</div>
              <h3 className="mt-2 text-[14px] font-medium">{pick(language, fact.title.en, fact.title.zh)}</h3>
              <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-muted)]">
                {pick(language, fact.body.en, fact.body.zh)}
              </p>
            </article>
          ))}
        </div>
      </section>

      <section className="mt-6">
        <div className="mb-3 flex items-baseline justify-between gap-3">
          <h2 className="display text-[19px]">{pick(language, 'Three ways in', '三条路径')}</h2>
        </div>
        <div className="grid gap-3 lg:grid-cols-3">
          {PILLARS.map((pillar) => {
            const Icon = pillar.icon;
            return (
              <Link key={pillar.to} to={pillar.to} className={`panel pillar-card pillar-${pillar.accent}`}>
                <div className="pillar-icon">
                  <Icon size={17} strokeWidth={1.8} />
                </div>
                <h3 className="mt-3 text-[14.5px] font-medium">{pick(language, pillar.label.en, pillar.label.zh)}</h3>
                <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-muted)]">
                  {pick(language, pillar.body.en, pillar.body.zh)}
                </p>
                <span className="pillar-cta">
                  {pick(language, pillar.cta.en, pillar.cta.zh)} <ArrowRight size={12} />
                </span>
              </Link>
            );
          })}
        </div>
      </section>

      <section className="panel mt-6">
        <div className="flex items-center justify-between gap-3 border-b border-[var(--color-line-soft)] px-4 py-3">
          <div>
            <h2 className="text-[13px] font-medium">{pick(language, 'The lineage', '模型谱系')}</h2>
            <p className="mt-0.5 text-[11px] text-[var(--color-dim)]">
              {pick(
                language,
                'Every family the curriculum covers, from the 2015 original to today.',
                '课程覆盖的每一个家族，从 2015 年的原点到今天。',
              )}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <Link className="btn btn-sm btn-ghost" to="/timeline">
              <GitBranch size={11} /> {pick(language, 'Evolution', '演进')}
            </Link>
            <Link className="btn btn-sm btn-ghost" to="/compare">
              {pick(language, 'Compare', '对比')}
            </Link>
          </div>
        </div>
        <div className="p-4">
          {zhLoadFailed && (
            <div
              role="alert"
              className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[rgba(255,180,84,0.3)] bg-[rgba(255,180,84,0.06)] px-3 py-2 text-[11.5px] leading-relaxed text-[var(--color-muted)]"
            >
              <span>
                {pick(
                  language,
                  'The Chinese lineage could not load, so no cards are shown here.',
                  '中文谱系加载失败，因此这里暂时没有卡片。',
                )}
              </span>
              <button type="button" className="btn btn-sm" onClick={() => setZhRetry((value) => value + 1)}>
                {pick(language, 'Retry', '重试')}
              </button>
            </div>
          )}
          <div className="scroll-thin -mx-1 flex gap-2 overflow-x-auto px-1 pb-1" aria-busy={zhPending}>
            {zhPending ? (
              <>
                <span className="sr-only">{pick(language, 'Loading the lineage', '正在加载谱系')}</span>
                {LINEAGE_PLACEHOLDERS.map((key) => (
                  <div
                    key={key}
                    aria-hidden="true"
                    className="min-w-[168px] flex-1 animate-pulse rounded-lg border border-[var(--color-line-soft)] p-3"
                  >
                    <div className="h-2.5 w-2/3 rounded bg-white/[0.06]" />
                    <div className="mt-2 h-3 w-1/2 rounded bg-white/[0.06]" />
                    <div className="mt-2 h-2 w-full rounded bg-white/[0.05]" />
                    <div className="mt-1.5 h-2 w-4/5 rounded bg-white/[0.05]" />
                  </div>
                ))}
              </>
            ) : (
              lineage.map((family) => (
                <Link
                  key={family.id}
                  to={`/timeline#family-${family.id}`}
                  className="lineage-card min-w-[168px] flex-1 rounded-lg border border-[var(--color-line-soft)] p-3 transition-colors hover:border-[var(--color-line)]"
                >
                  <div className="mono flex items-center justify-between text-[10px] text-[var(--color-dim)]">
                    <span>
                      {family.year} · {monthLabel(family.month, language)}
                    </span>
                    <span
                      className={
                        family.status === 'latest'
                          ? 'text-[var(--color-signal)]'
                          : family.status === 'supported'
                            ? 'text-[var(--color-cyan)]'
                            : ''
                      }
                    >
                      {lineageStatusLabel(family.status, language)}
                    </span>
                  </div>
                  <div className="mt-1.5 text-[12.5px] font-medium">{family.name}</div>
                  <p className="mt-1 text-[10.5px] leading-relaxed text-[var(--color-muted)]">{family.tagline}</p>
                </Link>
              ))
            )}
          </div>
          <div className="mono mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10px] text-[var(--color-dim)]">
            <span>
              {file.families.length} {pick(language, 'families', '个家族')}
            </span>
            <span>·</span>
            <span>
              {eraCount} {pick(language, 'eras', '个时代')}
            </span>
            <span className="ml-auto inline-flex items-center gap-1">
              <HardDrive size={9} /> {pick(language, 'content included with the site', '内容随站点提供')}
            </span>
          </div>
        </div>
      </section>
    </>
  );
}
