import { pick, useLanguage } from '@/lib/i18n';

/**
 * The one warning for a refused localStorage write. The Learn room keeps its
 * marks in this browser only, so a quota or private-mode failure must not be
 * silent on the curriculum, lesson or course page.
 */
export function ProgressSaveNotice({ className }: { className?: string }) {
  const { language } = useLanguage();
  return (
    <p
      role="status"
      className={[
        'rounded-lg border border-[rgba(255,180,84,0.3)] bg-[rgba(255,180,84,0.06)] px-3 py-2 text-[11.5px] leading-relaxed text-[var(--color-muted)]',
        className ?? '',
      ].join(' ')}
    >
      {pick(
        language,
        'This browser refused the last progress write, so your marks last for this visit only. Free some storage or allow site data, then mark again.',
        '浏览器拒绝了上一次进度写入，因此标记只在本次访问中有效。请释放一些存储空间或允许站点数据后重新标记。',
      )}
    </p>
  );
}
