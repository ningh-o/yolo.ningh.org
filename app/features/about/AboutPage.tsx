import { Code2, Database, ExternalLink, HardDrive, Info, RotateCcw, ServerOff } from 'lucide-react';
import { useEffect, useState } from 'react';
import { useAppStatus } from '@/components/app-status';
import { KeyValue } from '@/components/charts';
import { Callout, Modal, PageHeader, Panel, Progress, Spinner } from '@/components/ui';
import { notifyDataChanged } from '@/lib/events';
import { localizeError, pick, useLanguage } from '@/lib/i18n';
import { resetAllLocalData } from '@/lib/reset';
import { SITE } from '@/lib/site';
import { requestPersistentStorage } from '@/lib/storage';
import { isResetConfirmationValid, resetConfirmationPhrase, storageReport } from './storage-report';

const REPO = SITE.sourceUrl.replace(/\/$/, '');

interface LocalizedText {
  en: string;
  zh: string;
}

const DOC_LINKS: { path: string; title: LocalizedText; body: LocalizedText }[] = [
  {
    path: 'docs/architecture.md',
    title: { en: 'Architecture', zh: '架构' },
    body: { en: 'Static boundaries, worker split, persistence.', zh: '静态边界、worker 拆分与持久化。' },
  },
  {
    path: 'docs/model-assets.md',
    title: { en: 'Model assets', zh: '模型资产' },
    body: {
      en: 'LiteRT graphs, weights lock, release assets and licenses.',
      zh: 'LiteRT 计算图、权重锁定、发布资源与许可。',
    },
  },
  {
    path: 'docs/deployment.md',
    title: { en: 'Deployment', zh: '部署' },
    body: {
      en: 'Static hosting, WASM headers and asset budgets.',
      zh: '静态托管、WASM 响应头与资源体积预算。',
    },
  },
  {
    path: 'docs/content.md',
    title: { en: 'Content rules', zh: '内容规则' },
    body: {
      en: 'How benchmark numbers and lineage claims are sourced.',
      zh: '基准数字与谱系说法的来源方式。',
    },
  },
];

const POLICY_POINTS: LocalizedText[] = [
  {
    en: 'No analytics, telemetry, error reporting or remote logs.',
    zh: '不做分析统计、遥测、错误上报或远程日志。',
  },
  {
    en: 'No accounts, no API routes and no server-side database.',
    zh: '没有账号，没有 API 路由，也没有服务端数据库。',
  },
  {
    en: 'Models you compile stay in this browser only.',
    zh: '你编译的模型只保存在此浏览器中。',
  },
  {
    en: 'Network requests are limited to this site and its model files.',
    zh: '网络请求仅限于本站及其模型文件。',
  },
  {
    en: 'Nothing you capture on a webcam or compile from your own checkpoint is uploaded.',
    zh: '你在摄像头中采集的内容或从自己的检查点编译的模型都不会被上传。',
  },
];

export default function AboutPage() {
  const { language } = useLanguage();
  const status = useAppStatus();
  const report = storageReport(status.storage);
  const quotaText = report.quota > 0 ? report.quotaLabel : pick(language, 'unknown quota', '容量未知');
  const storageTone: 'signal' | 'amber' | 'rose' =
    report.pressure === 'critical' ? 'rose' : report.pressure === 'tight' ? 'amber' : 'signal';

  const [persisted, setPersisted] = useState<boolean | null>(null);
  const [persistBusy, setPersistBusy] = useState(false);
  const [persistMessage, setPersistMessage] = useState<LocalizedText | null>(null);

  const [resetOpen, setResetOpen] = useState(false);
  const [confirmText, setConfirmText] = useState('');
  const [resetBusy, setResetBusy] = useState(false);
  const [resetError, setResetError] = useState<LocalizedText | null>(null);
  const [resetDone, setResetDone] = useState(false);

  useEffect(() => {
    const storage = navigator.storage;
    if (!storage?.persisted) {
      setPersisted(null);
      return;
    }
    let alive = true;
    void storage
      .persisted()
      .then((value) => {
        if (alive) setPersisted(value);
      })
      .catch(() => {
        if (alive) setPersisted(null);
      });
    return () => {
      alive = false;
    };
  }, []);

  async function requestPersistence() {
    if (!navigator.storage?.persist) {
      setPersisted(null);
      setPersistMessage({
        en: 'This browser does not expose the persistent-storage API.',
        zh: '此浏览器未提供持久化存储 API。',
      });
      return;
    }
    setPersistBusy(true);
    setPersistMessage(null);
    try {
      const granted = await requestPersistentStorage();
      setPersisted(granted);
      setPersistMessage(
        granted
          ? {
              en: 'Persistent storage granted. The browser will not evict this data silently.',
              zh: '已获得持久化存储。浏览器不会再静默清除这些数据。',
            }
          : {
              en: 'The browser declined persistent storage. Data can be evicted when the disk is under pressure.',
              zh: '浏览器拒绝了持久化存储。磁盘紧张时数据可能被清除。',
            },
      );
      status.refresh();
    } catch {
      setPersistMessage({ en: 'Could not request persistent storage.', zh: '无法申请持久化存储。' });
    } finally {
      setPersistBusy(false);
    }
  }

  function closeReset() {
    setResetOpen(false);
    setConfirmText('');
    setResetError(null);
  }

  async function resetStorage() {
    if (!isResetConfirmationValid(confirmText, language)) return;
    setResetBusy(true);
    setResetError(null);
    try {
      await resetAllLocalData();
      notifyDataChanged();
      status.refresh();
      closeReset();
      setResetDone(true);
    } catch (error) {
      // Storage errors surface as runtime text from the database layer; the
      // Chinese slot runs it through the shared error map so the dialog never
      // shows an English-only sentence in Chinese mode.
      setResetError(
        error instanceof Error
          ? { en: error.message, zh: localizeError(error, 'zh') }
          : { en: 'Could not reset local data.', zh: '无法重置本地数据。' },
      );
    } finally {
      setResetBusy(false);
    }
  }

  const persistenceLabel =
    persisted === null
      ? pick(language, 'not supported', '浏览器不支持')
      : persisted
        ? pick(language, 'protection enabled', '已启用保护')
        : pick(language, 'protection not enabled', '未启用保护');
  const confirmValid = isResetConfirmationValid(confirmText, language);
  const confirmPhrase = resetConfirmationPhrase(language);
  // Capabilities and storage are measured after hydration; until then the
  // prerendered HTML shows a neutral label instead of guessing.
  const detecting = pick(language, 'detecting…', '检测中…');

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'License & limits', '许可与边界')}
        title={pick(language, 'About', '关于')}
        description={pick(
          language,
          'Why this project is AGPL, exactly what runs in the browser, which weights you are dealing with, and how to wipe everything it stores.',
          '这个项目为什么采用 AGPL、浏览器里究竟运行着什么、你要处理的权重来自哪里，以及如何彻底清除它保存的一切。',
        )}
        actions={
          <>
            <a className="btn btn-primary" href={SITE.sourceUrl} target="_blank" rel="noreferrer">
              <Code2 size={14} /> {pick(language, 'Source code', '源代码')}
            </a>
            <a className="btn" href={`${REPO}/blob/HEAD/LICENSE`} target="_blank" rel="noreferrer">
              {pick(language, 'License text', '许可证全文')}
            </a>
          </>
        }
        meta={<span className="chip">{SITE.domain}</span>}
      />

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel
          title={pick(language, 'License', '许可证')}
          subtitle={pick(
            language,
            'GNU Affero General Public License v3.0 or later',
            'GNU Affero 通用公共许可证 v3.0 或更高版本',
          )}
        >
          <div className="space-y-3 text-[12.5px] leading-relaxed text-[var(--color-muted)]">
            <p>
              {pick(
                language,
                'YOLO Lab is free software: you may run, study, share and modify it under the terms of the AGPL-3.0-or-later. Redistributions must keep the same license and carry the source offer. There is no warranty.',
                'YOLO Lab 是自由软件：你可以依据 AGPL-3.0-or-later 的条款运行、研究、分享和修改它。再分发时必须保留相同的许可证，并附带源代码提供方式。本软件不提供任何担保。',
              )}
            </p>
            <Callout tone="warn" title={pick(language, 'SECTION 13 · NETWORK USE', '第 13 条 · 网络使用')}>
              {pick(
                language,
                'If you deploy a modified version and let other people use it over a network, the AGPL requires that those users be offered the Corresponding Source. The source link in the app chrome comes from',
                '如果你部署了修改版并让他人通过网络使用，AGPL 要求向这些用户提供对应源代码。应用框架里的源码链接来自',
              )}{' '}
              <code className="mono">VITE_SOURCE_URL</code>
              {pick(
                language,
                '; keep it public and in sync with the deployed build.',
                '；请保持其公开，并与已部署的构建保持一致。',
              )}
            </Callout>
            <KeyValue
              rows={[
                { label: pick(language, 'License', '许可证'), value: SITE.license },
                { label: pick(language, 'Version', '版本'), value: SITE.version },
                {
                  label: pick(language, 'Source', '源码'),
                  value: (
                    <a
                      className="link inline-flex items-center gap-1"
                      href={SITE.sourceUrl}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {pick(language, 'repository', '仓库')} <ExternalLink size={10} />
                    </a>
                  ),
                },
                {
                  label: pick(language, 'Copyright', '版权'),
                  value: `${SITE.copyrightYear} ningh-o`,
                },
                {
                  label: pick(language, 'NOTICE', '第三方声明'),
                  value: (
                    <a
                      className="link inline-flex items-center gap-1"
                      href={`${REPO}/blob/HEAD/NOTICE`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {pick(language, 'third-party terms', '第三方条款')} <ExternalLink size={10} />
                    </a>
                  ),
                },
              ]}
            />
          </div>
        </Panel>

        <Panel
          title={pick(language, 'Weights & third-party code', '权重与第三方代码')}
          subtitle={pick(language, 'Model files keep their upstream licenses.', '模型文件保留其上游许可证。')}
        >
          <ul className="divide-y divide-[var(--color-line-soft)]">
            {SITE.modelLicenses.map((item) => (
              <li key={item.name} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                <div className="min-w-0">
                  <div className="text-[12px] text-[var(--color-text)]">{item.name}</div>
                  <div className="mono text-[10px] text-[var(--color-dim)]">{item.license}</div>
                </div>
                <a
                  className="btn btn-sm btn-ghost"
                  href={item.url}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={pick(language, `${item.name} license`, `${item.name} 许可证`)}
                >
                  <ExternalLink size={11} /> {pick(language, 'terms', '条款')}
                </a>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
            {pick(
              language,
              'The bundled LiteRT graphs and engine weight parts are derivative weights of official Ultralytics checkpoints and are distributed under AGPL-3.0. Their COCO mAP values are the published family numbers, not re-measured here. Do not publish these exports under more permissive terms than the checkpoints they came from.',
              '随包分发的 LiteRT 计算图与引擎权重分片是官方 Ultralytics 检查点的衍生权重，按 AGPL-3.0 分发。它们的 COCO mAP 数值是已公布的家族数据，并未在此重新测量。请勿以比其来源检查点更宽松的条款发布这些导出文件。',
            )}
          </p>
        </Panel>

        <Panel
          title={pick(language, 'Local data policy', '本地数据策略')}
          subtitle={pick(language, 'No accounts, no uploads, no telemetry.', '没有账号，没有上传，没有遥测。')}
        >
          <ul className="space-y-2.5">
            {POLICY_POINTS.map((point) => (
              <li key={point.en} className="flex gap-2 text-[12px] leading-relaxed text-[var(--color-muted)]">
                <ServerOff size={13} className="mt-0.5 shrink-0 text-[var(--color-signal)]" />
                <span>{pick(language, point.en, point.zh)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[11.5px] leading-relaxed text-[var(--color-dim)]">
            {pick(
              language,
              'Clearing site data or resetting below removes compiled models and weights permanently. There is no remote copy to restore.',
              '清除站点数据或在下方重置，会永久删除已编译模型与权重。没有远程副本可供恢复。',
            )}
          </p>
        </Panel>

        <Panel
          title={pick(language, 'What runs on your machine', '在你设备上运行的是什么')}
          subtitle={pick(language, 'Local inference, local compilation.', '本地推理，本地编译。')}
        >
          <div className="space-y-3 text-[12.5px] leading-relaxed text-[var(--color-muted)]">
            <p>
              {pick(
                language,
                'Every model runs in your browser. A bundled preset is downloaded once and then served from this device; a `.pt` you upload is converted in the tab and cached on this device too. Nothing is ever uploaded.',
                '每个模型都运行在你的浏览器里。内置预置模型首次下载后会保存在本设备；你上传的 `.pt` 同样在标签页内转换并缓存在本设备。任何内容都不会被上传。',
              )}
            </p>
            <p>
              {pick(
                language,
                'Annotation and fine-tuning are not part of this build. The lab focuses on running, compiling and studying models.',
                '标注与微调不属于当前版本。实验台专注于运行、编译与研究模型。',
              )}
            </p>
            <Callout tone="note" title={pick(language, 'WHAT YOU GET', '你会得到什么')}>
              {pick(
                language,
                'Official checkpoints that match a bundled architecture compile here — detection for v5u / v8 / YOLO11 / YOLO26, plus the task-head architectures listed in the zoo.',
                '与内置模板匹配的官方检查点可以在这里编译——v5u / v8 / YOLO11 / YOLO26 的检测模型，以及模型库中列出的各任务头。',
              )}
            </Callout>
          </div>
        </Panel>

        <Panel
          title={pick(language, 'Capabilities', '能力')}
          subtitle={pick(
            language,
            'These values are detected in your browser; this page does not load a model.',
            '这些状态由当前浏览器检测；本页不会加载模型。',
          )}
        >
          <KeyValue
            rows={[
              {
                label: 'WebGPU',
                value: status.loading
                  ? detecting
                  : status.capabilities.webgpu
                    ? pick(language, 'available', '可用')
                    : pick(language, 'unavailable', '不可用'),
              },
              {
                label: pick(language, 'Inference backend', '推理后端'),
                value: status.loading
                  ? detecting
                  : status.capabilities.webgpu
                    ? pick(language, 'WebGPU, WASM fallback', 'WebGPU，WASM 回退')
                    : 'WASM',
              },
              {
                label: pick(language, 'Hardware concurrency', '硬件并发'),
                value: status.loading
                  ? detecting
                  : `${status.capabilities.cores} ${pick(
                      language,
                      status.capabilities.cores === 1 ? 'thread' : 'threads',
                      '线程',
                    )}`,
              },
              {
                label: pick(language, 'Cross-origin isolation', '跨源隔离'),
                value: status.loading
                  ? detecting
                  : status.capabilities.crossOriginIsolated
                    ? pick(language, 'enabled', '已启用')
                    : pick(language, 'disabled', '未启用'),
              },
              {
                label: pick(language, 'Persistent storage', '持久化存储'),
                value: status.loading ? detecting : persistenceLabel,
              },
            ]}
          />
          <p className="mt-3 text-[11px] leading-relaxed text-[var(--color-dim)]">
            {pick(
              language,
              'Without WebGPU the playground falls back to WASM; everything still runs locally.',
              '没有 WebGPU 时，推理台回退到 WASM，一切仍然在本地运行。',
            )}
          </p>
        </Panel>

        <Panel
          title={pick(language, 'Local storage', '本地存储')}
          subtitle={pick(
            language,
            'IndexedDB stores the bundled graphs already downloaded and the models you compiled; localStorage stores language, lesson progress and the playground’s remembered model selection.',
            'IndexedDB 保存已下载的内置计算图与你编译的模型；localStorage 保存语言、课程进度与实验台记住的模型选择。',
          )}
        >
          <div className="mb-2 flex items-baseline justify-between gap-3">
            <span className="mono text-[11px] text-[var(--color-text)]">
              {status.loading ? detecting : report.usedLabel}{' '}
              <span className="text-[var(--color-dim)]">/ {status.loading ? detecting : quotaText}</span>
            </span>
            <span className="mono text-[10px] text-[var(--color-dim)]">
              {status.loading ? detecting : `${report.percent}%`}
            </span>
          </div>
          <Progress value={status.loading ? 0 : report.percent} max={100} tone={storageTone} />
          <div className="mt-3">
            <KeyValue
              rows={[
                { label: pick(language, 'Used', '已用'), value: status.loading ? detecting : report.usedLabel },
                { label: pick(language, 'Quota', '配额'), value: status.loading ? detecting : quotaText },
                {
                  label: pick(language, 'Persistent storage', '持久化存储'),
                  value: status.loading ? detecting : persistenceLabel,
                },
              ]}
            />
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void requestPersistence()}
              disabled={persistBusy || persisted === true}
            >
              <HardDrive size={11} />{' '}
              {persistBusy
                ? pick(language, 'Requesting…', '正在请求…')
                : pick(language, 'Request storage protection', '申请存储保护')}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger"
              onClick={() => {
                setResetDone(false);
                setResetOpen(true);
              }}
            >
              <RotateCcw size={11} /> {pick(language, 'Reset all data', '重置所有数据')}
            </button>
          </div>
          {resetDone && (
            <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-signal)]" role="status">
              {pick(
                language,
                'All local data was deleted. Compiled models, downloaded graphs, lesson progress and the language setting are gone.',
                '所有本地数据已删除：已编译模型、已下载的内置计算图、课程进度与语言设置均已清除。',
              )}
            </p>
          )}
          {persistMessage && (
            <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-muted)]">
              {pick(language, persistMessage.en, persistMessage.zh)}
            </p>
          )}
          <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
            {pick(
              language,
              'Persistent storage asks the browser to protect this origin from automatic eviction. It does not sync anything.',
              '持久化存储会请浏览器保护此源不被自动清除。它不会同步任何数据。',
            )}
          </p>
        </Panel>

        <Panel
          title={pick(language, 'Documentation', '文档')}
          subtitle={pick(language, 'Implementation details and design documents.', '实现细节与设计文档。')}
          className="lg:col-span-2"
        >
          <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {DOC_LINKS.map((doc) => (
              <a
                key={doc.path}
                className="group flex items-start gap-2.5 rounded-lg border border-[var(--color-line-soft)] p-3 transition-colors hover:border-[var(--color-line)]"
                href={`${REPO}/blob/HEAD/${doc.path}`}
                target="_blank"
                rel="noreferrer"
              >
                <Database size={14} className="mt-0.5 shrink-0 text-[var(--color-signal)]" />
                <span className="min-w-0">
                  <span className="flex items-center gap-1 text-[12px] text-[var(--color-text)]">
                    {pick(language, doc.title.en, doc.title.zh)}{' '}
                    <ExternalLink size={10} className="text-[var(--color-dim)]" />
                  </span>
                  <span className="mt-0.5 block text-[10.5px] leading-relaxed text-[var(--color-dim)]">
                    {pick(language, doc.body.en, doc.body.zh)}
                  </span>
                  <span className="mono mt-1 block truncate text-[10px] text-[var(--color-dim)]">{doc.path}</span>
                </span>
              </a>
            ))}
          </div>
          <p className="mt-3 flex items-center gap-2 text-[10.5px] text-[var(--color-dim)]">
            <Info size={11} />{' '}
            {pick(
              language,
              'This is a static site. The source repository links to the documentation and release history.',
              '本站是静态站点。源代码仓库中提供了文档与发布记录。',
            )}
          </p>
        </Panel>
      </div>

      <Modal
        open={resetOpen}
        onClose={closeReset}
        title={pick(language, 'Reset all local data', '重置所有本地数据')}
        footer={
          <>
            <button type="button" className="btn btn-ghost" onClick={closeReset}>
              {pick(language, 'Cancel', '取消')}
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={!confirmValid || resetBusy}
              onClick={() => void resetStorage()}
            >
              {resetBusy ? (
                <Spinner label={pick(language, 'Resetting', '正在重置')} />
              ) : (
                pick(language, 'Delete all data', '删除全部数据')
              )}
            </button>
          </>
        }
      >
        <div className="space-y-3">
          <Callout tone="warn" title={pick(language, 'THIS CANNOT BE UNDONE', '此操作无法撤销')}>
            {pick(
              language,
              'This deletes every compiled LiteRT model and its bytes, the lesson progress and the language setting in this browser. There is no backup and no remote copy.',
              '这会删除此浏览器中的每个已编译 LiteRT 模型及其字节、课程进度与语言设置。没有备份，也没有远程副本。',
            )}
          </Callout>
          <div>
            <label className="label" htmlFor="reset-confirm">
              {pick(language, 'Type the phrase to confirm', '输入确认短语')}
            </label>
            <input
              id="reset-confirm"
              className="field mono"
              value={confirmText}
              placeholder={confirmPhrase}
              autoComplete="off"
              spellCheck={false}
              onChange={(event) => {
                setConfirmText(event.target.value);
                setResetError(null);
              }}
            />
            <p className="mt-1.5 text-[10.5px] text-[var(--color-dim)]">
              {pick(language, 'Confirmation phrase:', '确认短语：')}{' '}
              <span className="mono text-[var(--color-rose)]">{confirmPhrase}</span>
            </p>
          </div>
          {resetError && (
            <p className="text-[11.5px] text-[var(--color-rose)]">{pick(language, resetError.en, resetError.zh)}</p>
          )}
        </div>
      </Modal>
    </>
  );
}
