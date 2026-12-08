import katex from 'katex';
import { useEffect, useMemo, useRef, useState } from 'react';
import { pick, useLanguage } from '@/lib/i18n';
import 'katex/dist/katex.min.css';

/**
 * Small KaTeX wrapper for lesson formulas. The LaTeX comes from the bundled
 * content files, never from user input, and KaTeX runs with `trust: false` so
 * `\href`-style commands stay inert. Rendering still falls back to the raw
 * source when the expression is malformed.
 */
export function KatexFormula({ latex, caption }: { latex: string; caption?: string }) {
  const { language } = useLanguage();
  const contentRef = useRef<HTMLDivElement>(null);
  // Prerender and the first client render both say "fits"; the measurement
  // happens after mount so the hint can never cause a hydration mismatch.
  const [overflowing, setOverflowing] = useState(false);
  const rendered = useMemo(() => {
    const source = latex?.trim();
    if (!source) return null;
    try {
      return katex.renderToString(source, {
        displayMode: true,
        throwOnError: true,
        trust: false,
        strict: 'ignore',
      });
    } catch {
      return null;
    }
  }, [latex]);

  const hint = pick(language, '⇆ scroll sideways for the full formula', '⇆ 横向滑动查看完整公式');
  const label = pick(language, 'Formula wider than the column; scroll sideways', '公式宽于栏宽，可横向滚动');

  useEffect(() => {
    if (!rendered) return;
    // The project stylesheet puts `overflow-x: auto` on KaTeX's own display
    // element, so that is the box that actually scrolls — measure it, not the
    // outer wrapper, and mark it as the focusable scroller.
    const display = contentRef.current?.querySelector<HTMLElement>('.katex-display') ?? null;
    if (!display) {
      setOverflowing(false);
      return;
    }
    let active = true;
    const apply = () => {
      if (!active) return;
      // One pixel of slack keeps sub-pixel layout from flickering the hint.
      const overflows = display.scrollWidth > display.clientWidth + 1;
      setOverflowing(overflows);
      if (overflows) {
        display.tabIndex = 0;
        display.setAttribute('role', 'group');
        display.setAttribute('aria-label', label);
      } else {
        display.removeAttribute('tabindex');
        display.removeAttribute('role');
        display.removeAttribute('aria-label');
      }
    };
    apply();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(apply);
    observer?.observe(display);
    // A viewer resize changes the column width; observer support is uneven.
    window.addEventListener('resize', apply);
    document.fonts?.ready.then(apply).catch(() => {
      // Font loading is best-effort; the initial measurement still stands.
    });
    return () => {
      active = false;
      observer?.disconnect();
      window.removeEventListener('resize', apply);
    };
  }, [label, rendered]);

  return (
    <figure className="panel overflow-hidden">
      <div className="scroll-thin overflow-x-auto px-4 py-1">
        {rendered ? (
          <div
            ref={contentRef}
            className="text-[var(--color-text)]"
            // biome-ignore lint/security/noDangerouslySetInnerHtml: KaTeX output is generated locally from trusted content; no user input reaches it.
            dangerouslySetInnerHTML={{ __html: rendered }}
          />
        ) : (
          <div className="my-4">
            <div className="mono mb-1 text-[9px] tracking-[0.14em] text-[var(--color-amber)]">
              {pick(language, 'FORMULA UNAVAILABLE', '公式无法渲染')}
            </div>
            <pre className="mono scroll-thin overflow-x-auto text-[12px] text-[var(--color-muted)]">{latex}</pre>
          </div>
        )}
      </div>
      {overflowing && (
        <p className="border-t border-[var(--color-line-soft)] px-4 py-1.5 text-[10.5px] text-[var(--color-dim)]">
          {hint}
        </p>
      )}
      {caption && (
        <figcaption className="border-t border-[var(--color-line-soft)] px-4 py-2 text-[11px] text-[var(--color-dim)]">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
