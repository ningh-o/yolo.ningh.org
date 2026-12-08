import type { ReactNode } from 'react';
import { PageHeader } from '@/components/ui';
import { pick, useLanguage } from '@/lib/i18n';

export function PageLoader() {
  const { language } = useLanguage();
  return (
    <div className="flex min-h-[50vh] flex-col items-center justify-center gap-3">
      <div className="relative h-8 w-8">
        <div className="absolute inset-0 rounded-full border border-[var(--color-line)]" />
        <div className="absolute inset-0 animate-spin rounded-full border border-transparent border-t-[var(--color-signal)]" />
      </div>
      <div className="mono text-[10px] tracking-[0.16em] text-[var(--color-dim)]">
        {pick(language, 'LOADING MODULE', '正在加载模块')}
      </div>
    </div>
  );
}

export function PlaceholderPage({
  eyebrow,
  title,
  description,
  icon,
  status,
  children,
}: {
  eyebrow: string;
  title: string;
  description: string;
  icon?: ReactNode;
  status?: string;
  children?: ReactNode;
}) {
  const { language } = useLanguage();
  return (
    <>
      <PageHeader
        eyebrow={eyebrow}
        title={title}
        description={description}
        meta={
          status ? (
            <span className="chip">
              {icon}
              {status}
            </span>
          ) : undefined
        }
      />
      <div className="panel dot-grid relative overflow-hidden p-8">
        <div className="scanline" />
        <div className="relative z-10 max-w-2xl">
          <div className="eyebrow eyebrow-signal mb-3">{pick(language, 'MODULE IN PROGRESS', '模块建设中')}</div>
          <p className="text-[14px] leading-relaxed text-[var(--color-muted)]">
            {pick(
              language,
              'This surface is wired into the static shell and ready for its feature module. The lab keeps working without a server: data, weights and runs live in IndexedDB.',
              '这个界面已经接入静态外壳，功能模块即将就绪。实验室无需服务器也能工作：数据、权重和运行记录都保存在 IndexedDB 中。',
            )}
          </p>
          {children && <div className="mt-6">{children}</div>}
        </div>
      </div>
    </>
  );
}
