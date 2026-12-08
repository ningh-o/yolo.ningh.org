import { ChevronRight, Copy, LoaderCircle, X } from 'lucide-react';
import { type ReactNode, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Link } from 'react-router';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';

export function PageHeader({
  eyebrow,
  title,
  description,
  actions,
  meta,
}: {
  eyebrow?: string;
  title: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
  meta?: ReactNode;
}) {
  return (
    <header className="mb-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          {eyebrow && <div className="eyebrow mb-2">{eyebrow}</div>}
          <h1 className="display text-[clamp(28px,3.6vw,46px)]">{title}</h1>
          {description && <p className="muted mt-3 max-w-2xl text-[14px] leading-relaxed">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
      {meta && <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2">{meta}</div>}
    </header>
  );
}

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
  padded = true,
}: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
  padded?: boolean;
}) {
  return (
    <section className={cn('panel overflow-hidden', className)}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-3 border-b border-[var(--color-line-soft)] px-4 py-3">
          <div className="min-w-0">
            {title && <h2 className="text-[13px] font-medium text-[var(--color-text)]">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-[11px] text-[var(--color-dim)]">{subtitle}</p>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cn(padded && 'p-4', bodyClassName)}>{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  detail,
  accent = 'text',
}: {
  label: string;
  value: ReactNode;
  detail?: ReactNode;
  accent?: 'text' | 'signal' | 'cyan' | 'amber' | 'rose';
}) {
  const color = {
    text: 'text-[var(--color-text)]',
    signal: 'text-[var(--color-signal)]',
    cyan: 'text-[var(--color-cyan)]',
    amber: 'text-[var(--color-amber)]',
    rose: 'text-[var(--color-rose)]',
  }[accent];
  return (
    <div>
      <div className="eyebrow">{label}</div>
      <div className={cn('mono mt-2 text-[22px] leading-none tracking-tight', color)}>{value}</div>
      {detail && <div className="mt-2 text-[11px] leading-relaxed text-[var(--color-dim)]">{detail}</div>}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  children,
  action,
}: {
  icon?: ReactNode;
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
      {icon && (
        <div className="mb-4 grid h-10 w-10 place-items-center rounded-lg border border-[var(--color-line)] bg-[var(--color-panel-2)] text-[var(--color-muted)]">
          {icon}
        </div>
      )}
      <h3 className="text-[14px] font-medium">{title}</h3>
      {children && <div className="muted mt-2 max-w-md text-[12px] leading-relaxed">{children}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-[11px] text-[var(--color-muted)]">
      <LoaderCircle size={13} className="animate-spin" />
      {label}
    </span>
  );
}

export function Progress({
  value,
  max = 1,
  tone = 'signal',
  className,
}: {
  value: number;
  max?: number;
  tone?: 'signal' | 'cyan' | 'amber' | 'rose';
  className?: string;
}) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0;
  const color = {
    signal: 'bg-[var(--color-signal)]',
    cyan: 'bg-[var(--color-cyan)]',
    amber: 'bg-[var(--color-amber)]',
    rose: 'bg-[var(--color-rose)]',
  }[tone];
  return (
    <div
      className={cn('h-1.5 overflow-hidden rounded-full bg-[var(--color-line-soft)]', className)}
      role="progressbar"
      aria-valuenow={Math.round(pct)}
      aria-valuemin={0}
      aria-valuemax={100}
    >
      <div className={cn('h-full transition-[width] duration-300', color)} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function IndeterminateBar({ className }: { className?: string }) {
  return (
    <div
      className={cn('relative h-1.5 overflow-hidden rounded-full bg-[var(--color-line-soft)]', className)}
      aria-hidden="true"
    >
      <div className="absolute inset-y-0 w-1/3 animate-[loader_1.2s_ease-in-out_infinite] rounded-full bg-[var(--color-signal)]" />
    </div>
  );
}

export interface TabItem {
  id: string;
  label: string;
  count?: number;
}

export function Tabs({
  tabs,
  active,
  onChange,
  className,
  panelId,
}: {
  tabs: TabItem[];
  active: string;
  onChange: (id: string) => void;
  className?: string;
  /** When set, tabs name and control the `${panelId}-panel` tabpanel. */
  panelId?: string;
}) {
  const listRef = useRef<HTMLDivElement>(null);
  // Single row, horizontal scroll. When tabs overflow, the right edge fades
  // out so the cut-off tab reads as "scroll for more", not as missing tabs.
  const [cutOff, setCutOff] = useState(false);
  // biome-ignore lint/correctness/useExhaustiveDependencies: re-probe when the tab count changes; ResizeObserver watches the box, not content-driven scrollWidth
  useEffect(() => {
    const el = listRef.current;
    if (!el) return;
    const update = () => setCutOff(el.scrollWidth - el.clientWidth - el.scrollLeft > 1);
    update();
    el.addEventListener('scroll', update, { passive: true });
    // jsdom has no ResizeObserver; the synchronous update above already
    // decided the initial state there.
    if (typeof ResizeObserver === 'undefined') {
      return () => el.removeEventListener('scroll', update);
    }
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => {
      el.removeEventListener('scroll', update);
      observer.disconnect();
    };
  }, [tabs.length]);

  return (
    <div
      ref={listRef}
      className={cn(
        'no-scrollbar flex gap-0.5 overflow-x-auto border-b border-[var(--color-line-soft)] pb-px',
        cutOff && 'tablist-cut',
        className,
      )}
      role="tablist"
      onKeyDown={(event) => {
        const current = tabs.findIndex((tab) => tab.id === active);
        if (current < 0) return;
        let next = -1;
        if (event.key === 'ArrowRight') next = (current + 1) % tabs.length;
        else if (event.key === 'ArrowLeft') next = (current - 1 + tabs.length) % tabs.length;
        else if (event.key === 'Home') next = 0;
        else if (event.key === 'End') next = tabs.length - 1;
        if (next < 0) return;
        event.preventDefault();
        if (next === current) return;
        const target = tabs[next];
        if (!target) return;
        onChange(target.id);
        // Move the roving tab stop with the activation; the button keeps DOM
        // order, so the new active tab is at the same index after the update.
        listRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
      }}
    >
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          id={panelId ? `${panelId}-tab-${tab.id}` : undefined}
          aria-controls={panelId ? `${panelId}-panel` : undefined}
          aria-selected={active === tab.id}
          tabIndex={active === tab.id ? 0 : -1}
          onClick={() => onChange(tab.id)}
          className={cn(
            'relative shrink-0 whitespace-nowrap px-2 py-1.5 text-[11px] transition-colors',
            active === tab.id ? 'text-[var(--color-text)]' : 'text-[var(--color-muted)] hover:text-[var(--color-text)]',
          )}
        >
          {tab.label}
          {tab.count !== undefined && (
            <span className="mono ml-1.5 text-[10px] text-[var(--color-dim)]">{tab.count}</span>
          )}
          {active === tab.id && <span className="absolute inset-x-1.5 -bottom-px h-px bg-[var(--color-signal)]" />}
        </button>
      ))}
    </div>
  );
}

export function Callout({
  tone = 'note',
  title,
  children,
  className,
}: {
  tone?: 'note' | 'warn' | 'tip';
  title?: string;
  children: ReactNode;
  className?: string;
}) {
  const styles = {
    note: 'border-[var(--color-line)] bg-white/[0.02]',
    warn: 'border-[rgba(255,180,84,0.25)] bg-[rgba(255,180,84,0.04)]',
    tip: 'border-[rgba(200,255,77,0.22)] bg-[rgba(200,255,77,0.035)]',
  }[tone];
  const { language } = useLanguage();
  const label = pick(
    language,
    { note: 'NOTE', warn: 'HEADS UP', tip: 'TIP' }[tone],
    { note: '提示', warn: '注意', tip: '技巧' }[tone],
  );
  const color = {
    note: 'text-[var(--color-muted)]',
    warn: 'text-[var(--color-amber)]',
    tip: 'text-[var(--color-signal)]',
  }[tone];
  return (
    <aside className={cn('rounded-lg border p-3.5', styles, className)}>
      <div className={cn('mono mb-1.5 text-[10px] tracking-[0.14em]', color)}>{title ?? label}</div>
      <div className="text-[12.5px] leading-relaxed text-[var(--color-muted)]">{children}</div>
    </aside>
  );
}

export function Modal({
  open,
  onClose,
  title,
  children,
  footer,
  wide = false,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  footer?: ReactNode;
  wide?: boolean;
}) {
  const titleId = useId();
  const { language } = useLanguage();
  const ref = useRef<HTMLDivElement>(null);
  // Callers pass a fresh `onClose` closure on every render. Depend on `open`
  // only and read the latest callback through a ref: otherwise every keystroke
  // in a dialog input re-runs the effect and moves focus to the panel.
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;
      const panel = ref.current;
      if (!panel) return;
      const items = Array.from(
        panel.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
      const first = items[0];
      const last = items[items.length - 1];
      if (!first || !last) return;
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    document.body.style.overflow = 'hidden';
    ref.current?.focus();
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = '';
      previous?.focus();
    };
  }, [open]);

  if (!open) return null;
  return createPortal(
    <div className="fixed inset-0 z-[100] flex items-end justify-center bg-black/70 p-0 backdrop-blur-sm sm:items-center sm:p-6">
      <button
        type="button"
        className="absolute inset-0"
        aria-label={pick(language, 'Close dialog', '关闭对话框')}
        onClick={onClose}
      />
      <div
        ref={ref}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className={cn(
          'panel-raised relative z-10 flex max-h-[92dvh] w-full flex-col overflow-hidden rounded-b-none sm:rounded-xl',
          wide ? 'sm:max-w-3xl' : 'sm:max-w-lg',
        )}
      >
        <header className="flex items-center justify-between border-b border-[var(--color-line)] px-4 py-3">
          <h2 id={titleId} className="text-[13px] font-medium">
            {title}
          </h2>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label={pick(language, 'Close dialog', '关闭对话框')}
          >
            <X size={15} />
          </button>
        </header>
        <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-4">{children}</div>
        {footer && (
          <footer className="flex items-center justify-end gap-2 border-t border-[var(--color-line)] px-4 py-3">
            {footer}
          </footer>
        )}
      </div>
    </div>,
    document.body,
  );
}

export function CopyButton({ text, label }: { text: string; label?: string }) {
  const { language } = useLanguage();
  return (
    <button
      type="button"
      className="btn btn-sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
        } catch {
          /* clipboard permissions are best-effort */
        }
      }}
    >
      <Copy size={11} /> {label ?? pick(language, 'Copy', '复制')}
    </button>
  );
}

export function Breadcrumb({ items }: { items: { label: string; to?: string }[] }) {
  return (
    <div className="flex min-w-0 items-center gap-1.5 text-[11px] text-[var(--color-dim)]">
      {items.map((item, index) => (
        <span key={item.to ?? item.label} className="flex min-w-0 items-center gap-1.5">
          {index > 0 && <ChevronRight size={10} className="shrink-0" />}
          {item.to ? (
            <Link
              to={item.to}
              className={cn(
                'truncate transition-colors hover:text-[var(--color-text)]',
                index === items.length - 1 && 'text-[var(--color-muted)]',
              )}
            >
              {item.label}
            </Link>
          ) : (
            <span className={index === items.length - 1 ? 'truncate text-[var(--color-muted)]' : 'truncate'}>
              {item.label}
            </span>
          )}
        </span>
      ))}
    </div>
  );
}

export function SectionTitle({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="mb-3 flex items-center justify-between gap-3">
      <h2 className="eyebrow">{children}</h2>
      {action}
    </div>
  );
}

export function KeyHint({ children }: { children: ReactNode }) {
  return <span className="kbd">{children}</span>;
}
