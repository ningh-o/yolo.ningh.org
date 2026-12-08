import { ArrowRight, BookOpen, Boxes, Info, LayoutDashboard, ScanEye } from 'lucide-react';
import { Link } from 'react-router';
import { PageHeader } from '@/components/ui';
import { pick, useLanguage } from '@/lib/i18n';

const LINKS = [
  {
    to: '/',
    label: { en: 'Home', zh: '首页' },
    body: { en: 'What YOLO is and where to go next.', zh: 'YOLO 是什么，以及下一步去哪。' },
    icon: LayoutDashboard,
  },
  {
    to: '/playground',
    label: { en: 'Playground', zh: '推理台' },
    body: { en: 'Run a built-in model on a webcam, video or image.', zh: '用摄像头、视频或图片运行内置模型。' },
    icon: ScanEye,
  },
  {
    to: '/zoo',
    label: { en: 'Model zoo', zh: '模型库' },
    body: {
      en: '20 detection presets, or a model you compiled from a .pt.',
      zh: '20 个检测预置模型，或你从 .pt 编译的模型。',
    },
    icon: Boxes,
  },
  {
    to: '/compare',
    label: { en: 'Compare', zh: '对比' },
    body: { en: 'Compare model families side by side.', zh: '并排比较模型家族。' },
    icon: Info,
  },
  {
    to: '/learn',
    label: { en: 'Curriculum', zh: '课程' },
    body: { en: 'The ideas behind the architecture lineage.', zh: '架构演进背后的核心概念。' },
    icon: BookOpen,
  },
  {
    to: '/about',
    label: { en: 'About', zh: '关于' },
    body: { en: 'License, limits and storage controls.', zh: '许可、限制与存储管理。' },
    icon: Info,
  },
];

export default function NotFoundPage() {
  const { language } = useLanguage();
  return (
    <>
      <PageHeader
        eyebrow="404"
        title={pick(language, 'Outside the frame.', '超出画面。')}
        description={pick(
          language,
          'That route is not part of the lab. Nothing was lost — use one of these entry points to get back inside.',
          '这个路径不属于本实验室。数据没有丢失——从下面的入口重新进入即可。',
        )}
        actions={
          <Link className="btn btn-primary" to="/">
            {pick(language, 'Back to overview', '返回总览')} <ArrowRight size={14} />
          </Link>
        }
      />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {LINKS.map((item) => {
          const Icon = item.icon;
          return (
            <Link
              key={item.to}
              to={item.to}
              className="group rounded-xl border border-[var(--color-line-soft)] bg-[var(--color-panel)] p-4 transition-colors hover:border-[var(--color-line)]"
            >
              <div className="mb-3 flex items-center justify-between">
                <Icon size={15} className="text-[var(--color-signal)]" />
                <span className="mono text-[9px] text-[var(--color-dim)]">{item.to}</span>
              </div>
              <div className="text-[13px] font-medium">{pick(language, item.label.en, item.label.zh)}</div>
              <p className="mt-1 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                {pick(language, item.body.en, item.body.zh)}
              </p>
            </Link>
          );
        })}
      </div>

      <p className="mt-6 text-[11px] text-[var(--color-dim)]">
        {pick(
          language,
          'This link may be outdated. Choose an entry point below to continue.',
          '此链接可能已失效。请从下方入口继续。',
        )}
      </p>
    </>
  );
}
