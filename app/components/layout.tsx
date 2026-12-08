import { Code2, Menu, ShieldCheck, X } from 'lucide-react';
import { type RefObject, useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router';
import { useAppStatus } from '@/components/app-status';
import { Spinner } from '@/components/ui';
import { cn, formatBytes } from '@/lib/format';
import { LanguageToggle, pick, t, useLanguage } from '@/lib/i18n';
import { NAV_GROUPS, routeLabel } from '@/lib/nav';
import { SITE } from '@/lib/site';

function Logo() {
  return (
    <span className="relative grid h-7 w-7 shrink-0 place-items-center overflow-hidden rounded-md">
      <svg width="28" height="28" viewBox="0 0 64 64" fill="none" aria-hidden="true">
        <rect x="2" y="2" width="60" height="60" rx="14" fill="#c8ff4d" />
        <path
          d="M18 26v-6h6 M38 20h6v6 M46 38v6h-6 M26 46h-6v-6"
          stroke="#0a0c0e"
          strokeWidth="5"
          strokeLinecap="round"
        />
        <circle cx="32" cy="33" r="4.5" fill="#0a0c0e" />
      </svg>
    </span>
  );
}

function RailContent({
  close,
  closeButtonRef,
}: {
  close?: () => void;
  closeButtonRef?: RefObject<HTMLButtonElement | null>;
}) {
  const status = useAppStatus();
  const { language } = useLanguage();
  const usage = status.storage?.usage ?? 0;
  const quota = status.storage?.quota ?? 0;
  const usedPct = quota > 0 ? Math.min(100, (usage / quota) * 100) : 0;

  return (
    <>
      <div className="rail-head">
        <Logo />
        <div className="min-w-0">
          <div className="text-[13.5px] font-semibold tracking-[-0.01em]">
            YOLO <span className="text-[var(--color-signal)]">Lab</span>
          </div>
        </div>
        {close && (
          <button
            ref={closeButtonRef}
            type="button"
            className="icon-btn ml-auto"
            onClick={close}
            aria-label={pick(language, 'Close navigation', '关闭导航')}
          >
            <X size={15} />
          </button>
        )}
      </div>

      <nav className="rail-body scroll-thin">
        {NAV_GROUPS.map((group) => (
          <div className="nav-group" key={group.label}>
            <div className="nav-group-label">{t(group.label, language)}</div>
            {group.items.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === '/'}
                  onClick={close}
                  className={({ isActive }) => cn('nav-item', isActive && 'active')}
                >
                  <Icon size={14} strokeWidth={1.8} />
                  <span>{t(item.label, language)}</span>
                </NavLink>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="rail-foot">
        <div className="mb-2 flex items-center justify-between">
          <span>{t('LOCAL STORAGE', language)}</span>
          <span>{status.loading ? '…' : usage > 0 ? formatBytes(usage) : language === 'zh' ? '空' : 'empty'}</span>
        </div>
        <div className="mb-3 h-1 overflow-hidden rounded-full bg-white/[0.06]">
          <div className="h-full bg-[var(--color-signal)]/70" style={{ width: `${usedPct}%` }} />
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck size={10} /> {SITE.license}
          </span>
          <a
            className="inline-flex items-center gap-1.5 hover:text-[var(--color-text)]"
            href={SITE.sourceUrl}
            target="_blank"
            rel="noreferrer"
          >
            <Code2 size={10} /> {pick(language, 'source', '源码')}
          </a>
        </div>
        <div className="mt-2 text-[10px] leading-relaxed text-[var(--color-dim)]">
          {t('Nothing is uploaded automatically; exports are initiated by you.', language)}
        </div>
      </div>
    </>
  );
}

function Rail() {
  return (
    <aside className="rail">
      <RailContent />
    </aside>
  );
}

export default function Layout() {
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  const status = useAppStatus();
  const { language } = useLanguage();
  const route = routeLabel(location.pathname);
  const label = t(route.label, language);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const drawerRef = useRef<HTMLElement>(null);

  // Navigation closes the mobile menu. Scroll position is left to
  // <ScrollRestoration/>: it restores Back/Forward positions and scrolls to a
  // hash target, both of which an unconditional scroll-to-top would discard.
  // biome-ignore lint/correctness/useExhaustiveDependencies: pathname is the navigation trigger
  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  // The mobile drawer is a modal surface: focus moves into it, the page behind
  // cannot scroll or receive focus, and focus returns to the trigger when it
  // closes. Tab is trapped because the drawer declares aria-modal.
  useEffect(() => {
    if (!menuOpen) return;
    closeButtonRef.current?.focus();
    document.body.style.overflow = 'hidden';
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMenuOpen(false);
        return;
      }
      if (event.key !== 'Tab') return;
      const drawer = drawerRef.current;
      if (!drawer) return;
      const focusable = Array.from(
        drawer.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (!first || !last) {
        event.preventDefault();
        return;
      }
      const active = document.activeElement;
      const activeInside = active instanceof Node && drawer.contains(active);
      if (event.shiftKey) {
        if (!activeInside || active === first) {
          event.preventDefault();
          last.focus();
        }
      } else if (!activeInside || active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = '';
      // The hamburger is the only way to open the drawer; some browsers do not
      // focus a button on click, so restore focus explicitly.
      menuButtonRef.current?.focus();
    };
  }, [menuOpen]);

  // The route meta is prerendered in English; the tab title follows the UI
  // language. Lesson and course pages set their own localized title, so the
  // room-level label must not overwrite theirs on the way there.
  useEffect(() => {
    if (location.pathname.startsWith('/learn/')) return;
    document.title = `${label} · ${SITE.name}`;
  }, [label, location.pathname]);

  const cores = status.capabilities.cores;
  const coresLabel = language === 'zh' ? `${cores} 核心` : `${cores} ${cores === 1 ? 'core' : 'cores'}`;
  const models = status.compiledModels;
  const modelsLabel =
    language === 'zh' ? `${models} 个本地模型` : `${models} ${models === 1 ? 'local model' : 'local models'}`;
  const detecting = pick(language, 'detecting…', '检测中…');

  return (
    <div className="app-shell">
      <Rail />
      {menuOpen && (
        <div className="fixed inset-0 z-50 hidden max-[901px]:block">
          <button
            type="button"
            className="absolute inset-0 bg-black/60 backdrop-blur-sm"
            onClick={() => setMenuOpen(false)}
            aria-label={pick(language, 'Close navigation', '关闭导航')}
          />
          <aside
            ref={drawerRef}
            className="rail is-open"
            id="mobile-navigation"
            role="dialog"
            aria-modal="true"
            aria-label={pick(language, 'Navigation', '导航')}
          >
            <RailContent close={() => setMenuOpen(false)} closeButtonRef={closeButtonRef} />
          </aside>
        </div>
      )}
      <div className="main-col" inert={menuOpen}>
        <header className="topbar">
          <div className="hidden max-[901px]:block">
            <button
              ref={menuButtonRef}
              type="button"
              className="icon-btn"
              onClick={() => setMenuOpen(true)}
              aria-label={pick(language, 'Open navigation', '打开导航')}
              aria-expanded={menuOpen}
              aria-controls="mobile-navigation"
            >
              <Menu size={17} />
            </button>
          </div>
          <div className="min-w-0">
            <div className="text-[12px] font-medium">{pick(language, 'Browser lab', '浏览器实验台')}</div>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <LanguageToggle />
            <span className="chip hidden sm:inline-flex">
              {status.loading ? (
                detecting
              ) : (
                <>
                  <span
                    className={cn(
                      'h-1.5 w-1.5 rounded-full',
                      status.capabilities.webgpu ? 'bg-[var(--color-signal)]' : 'bg-[var(--color-amber)]',
                    )}
                  />
                  {status.capabilities.webgpu
                    ? pick(language, 'WebGPU available', 'WebGPU 可用')
                    : pick(language, 'WASM available', 'WASM 可用')}
                </>
              )}
            </span>
            <span className="chip hidden md:inline-flex">{pick(language, 'local runtime', '本地运行')}</span>
          </div>
        </header>

        <main className="page">
          <Outlet />
          <footer className="mt-14 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--color-line-soft)] pt-4 text-[10px] text-[var(--color-dim)]">
            <span className="inline-flex items-center gap-2">{status.loading ? <Spinner /> : modelsLabel}</span>
            <span>
              {SITE.name} · {status.loading ? detecting : coresLabel}
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
