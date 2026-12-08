import { BookA, Check, Copy, Link2, Search, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { EmptyState, PageHeader, Panel } from '@/components/ui';
import type { GlossaryCategory, GlossaryEntry, Lesson } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import {
  filterGlossary,
  filterGlossaryByLetter,
  GLOSSARY_CATEGORY_ORDER,
  glossaryCategoryGroups,
  glossaryLetterGroups,
  groupGlossaryByCategory,
} from '@/lib/learn';
import { glossaryEntryFor, glossaryFor, glossaryLabelFor, glossaryLessonsFor } from './content';

function isGlossaryCategory(value: string | null): value is GlossaryCategory {
  return value !== null && GLOSSARY_CATEGORY_ORDER.some((category) => category === value);
}

function termLink(id: string): string {
  const url = new URL(window.location.href);
  url.hash = '';
  url.search = '';
  url.searchParams.set('term', id);
  return url.toString();
}

/**
 * Clipboard writes are best-effort: the async API is used when available, then
 * a hidden textarea and execCommand. The caller renders the link if both fail.
 * All DOM access lives in the click handler, never in render.
 */
async function writeClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Permission or a missing clipboard implementation falls through.
  }
  try {
    const field = document.createElement('textarea');
    field.value = text;
    field.setAttribute('readonly', '');
    field.style.position = 'fixed';
    field.style.opacity = '0';
    document.body.appendChild(field);
    try {
      field.select();
      return document.execCommand('copy');
    } finally {
      field.remove();
    }
  } catch {
    return false;
  }
}

interface CopyFeedback {
  id: string;
  ok: boolean;
  link: string;
}

interface GlossaryCardProps {
  entry: GlossaryEntry;
  language: 'en' | 'zh';
  active: boolean;
  feedback: CopyFeedback | null;
  lessons: Lesson[];
  onRelated: (id: string) => void;
  onCopy: (entry: GlossaryEntry) => void;
  register: (id: string, node: HTMLElement | null) => void;
}

function GlossaryCard({ entry, language, active, feedback, lessons, onRelated, onCopy, register }: GlossaryCardProps) {
  return (
    <article
      ref={(node) => register(entry.id, node)}
      aria-current={active ? 'true' : undefined}
      data-term-active={active ? 'true' : undefined}
      className={cn(
        'panel min-w-0 scroll-mt-[calc(var(--topbar)+20px)] p-4',
        active && 'border-[rgba(200,255,77,0.55)] bg-[rgba(200,255,77,0.04)]',
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
            <h3 className="text-[13.5px] font-medium text-[var(--color-text)]">{entry.term}</h3>
            {entry.expansion && (
              <span className="mono text-[9.5px] tracking-[0.04em] text-[var(--color-dim)]">{entry.expansion}</span>
            )}
          </div>
        </div>
        <button
          type="button"
          className="icon-btn shrink-0"
          aria-label={pick(language, `Copy link to ${entry.term}`, `复制“${entry.term}”的链接`)}
          title={pick(language, 'Copy a link to this entry', '复制此条目的链接')}
          onClick={() => onCopy(entry)}
        >
          {feedback?.id === entry.id && feedback.ok ? <Check size={13} /> : <Copy size={13} />}
        </button>
      </div>

      <p className="mt-1.5 text-[12px] leading-relaxed text-[var(--color-muted)]">{entry.body}</p>

      {feedback?.id === entry.id && (
        <div className="mt-2 flex flex-wrap items-center gap-2" aria-live="polite">
          <span
            className={cn('mono text-[9.5px]', feedback.ok ? 'text-[var(--color-signal)]' : 'text-[var(--color-rose)]')}
          >
            {feedback.ok
              ? pick(language, 'Link copied', '链接已复制')
              : pick(language, 'Copy failed — select the link:', '复制失败，请选择链接：')}
          </span>
          {!feedback.ok && (
            <input
              className="field mono min-w-0 flex-1 text-[10px]"
              readOnly
              value={feedback.link}
              aria-label={pick(language, 'Term link', '术语链接')}
              onFocus={(event) => event.currentTarget.select()}
            />
          )}
        </div>
      )}

      {(entry.related ?? []).length > 0 && (
        <div className="mt-2.5 flex flex-wrap items-center gap-1">
          <span className="mono mr-1 text-[9px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
            {pick(language, 'related', '相关')}
          </span>
          {(entry.related ?? []).map((id) => (
            <button
              key={id}
              type="button"
              className="chip chip-wrap hover:border-[rgba(200,255,77,0.35)] hover:text-[var(--color-signal)]"
              onClick={() => onRelated(id)}
            >
              {glossaryLabelFor(id, language)}
            </button>
          ))}
        </div>
      )}

      {lessons.length > 0 && (
        <div className="mt-2.5 flex flex-wrap items-center gap-1">
          <span className="mono mr-1 text-[9px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
            {pick(language, 'Used in lessons', '相关课程')}
          </span>
          {lessons.map((lesson) => (
            <Link
              key={lesson.slug}
              to={`/learn/${lesson.slug}`}
              className="chip chip-wrap hover:border-[rgba(88,217,255,0.35)] hover:text-[var(--color-cyan)]"
            >
              {lesson.title}
            </Link>
          ))}
        </div>
      )}
    </article>
  );
}

export default function GlossaryPage() {
  const { language } = useLanguage();
  const glossary = glossaryFor(language);
  const [params, setParams] = useSearchParams();
  const [query, setQueryState] = useState('');
  const [category, setCategoryState] = useState<GlossaryCategory | null>(null);
  const [letter, setLetter] = useState<string | null>(null);
  const [activeTerm, setActiveTerm] = useState<string | null>(null);
  const [copyFeedback, setCopyFeedback] = useState<CopyFeedback | null>(null);
  const cardRefs = useRef(new Map<string, HTMLElement>());

  const sorted = useMemo(
    () => [...glossary].sort((a, b) => a.term.localeCompare(b.term, language === 'zh' ? 'zh' : 'en')),
    [glossary, language],
  );
  const scoped = useMemo(
    () => filterGlossary(sorted, query, { category: category ?? undefined, language }),
    [sorted, query, category, language],
  );
  const letters = useMemo(() => glossaryLetterGroups(scoped), [scoped]);
  const effectiveLetter =
    language === 'en' && letter && letters.some((group) => group.letter === letter) ? letter : null;
  const entries = useMemo(() => filterGlossaryByLetter(scoped, effectiveLetter), [scoped, effectiveLetter]);
  const grouped = !query.trim() && !category && !effectiveLetter;
  const groups = useMemo(
    () => (grouped ? groupGlossaryByCategory(entries, language) : []),
    [grouped, entries, language],
  );
  const categoryGroups = useMemo(() => glossaryCategoryGroups(glossary, language), [glossary, language]);
  const activeEntry = activeTerm ? glossaryEntryFor(activeTerm, language) : undefined;

  // Keep SSR/prerender output query-free, then adopt ?term=, ?category= or ?q= after hydration.
  useEffect(() => {
    const term = params.get('term');
    const linked = term ? glossaryEntryFor(term, language) : undefined;
    if (linked) {
      setQueryState(linked.term);
      setCategoryState(null);
      setActiveTerm(linked.id);
      return;
    }
    const categoryParam = params.get('category');
    setQueryState(params.get('q') ?? '');
    setCategoryState(isGlossaryCategory(categoryParam) ? categoryParam : null);
    setActiveTerm(null);
  }, [params, language]);

  // Scroll only after the deep-linked card has committed to the DOM.
  useEffect(() => {
    if (!activeTerm) return;
    const node = cardRefs.current.get(activeTerm);
    if (node && typeof node.scrollIntoView === 'function') {
      node.scrollIntoView({ block: 'center' });
    }
  }, [activeTerm]);

  // The A–Z bar does not exist in Chinese, so a hidden letter filter must not survive a swap.
  useEffect(() => {
    if (language === 'zh') setLetter(null);
  }, [language]);

  const registerCard = (id: string, node: HTMLElement | null) => {
    if (node) cardRefs.current.set(id, node);
    else cardRefs.current.delete(id);
  };

  const replaceParams = (next: URLSearchParams) => {
    setParams(next, { replace: true });
  };

  const setQuery = (value: string) => {
    setQueryState(value);
    setActiveTerm(null);
    setLetter(null);
    setCopyFeedback(null);
    const next = new URLSearchParams(params);
    next.delete('term');
    if (value.trim()) next.set('q', value);
    else next.delete('q');
    replaceParams(next);
  };

  const clearSearch = () => {
    setQuery('');
  };

  const setCategory = (next: GlossaryCategory | null) => {
    setCategoryState(next);
    setActiveTerm(null);
    setLetter(null);
    setCopyFeedback(null);
    const nextParams = new URLSearchParams(params);
    nextParams.delete('term');
    if (query.trim()) nextParams.set('q', query);
    else nextParams.delete('q');
    if (next) nextParams.set('category', next);
    else nextParams.delete('category');
    replaceParams(nextParams);
  };

  const setLetterFilter = (next: string | null) => {
    setLetter(next);
    setActiveTerm(null);
    setCopyFeedback(null);
    // Keep the current query when leaving a term link, but drop the stale anchor.
    const nextParams = new URLSearchParams(params);
    nextParams.delete('term');
    if (query.trim()) nextParams.set('q', query);
    else nextParams.delete('q');
    replaceParams(nextParams);
  };

  const openTerm = (id: string) => {
    const entry = glossaryEntryFor(id, language);
    if (!entry) return;
    setQueryState(entry.term);
    setCategoryState(null);
    setLetter(null);
    setActiveTerm(entry.id);
    setCopyFeedback(null);
    const next = new URLSearchParams();
    next.set('term', entry.id);
    replaceParams(next);
  };

  const copyTerm = async (entry: GlossaryEntry) => {
    const link = termLink(entry.id);
    const ok = await writeClipboard(link);
    setCopyFeedback({ id: entry.id, ok, link });
  };

  const clearAll = () => {
    setQueryState('');
    setCategoryState(null);
    setLetter(null);
    setActiveTerm(null);
    setCopyFeedback(null);
    replaceParams(new URLSearchParams());
  };

  const emptyTitle = query.trim()
    ? pick(language, `No entry matches “${query}”`, `没有匹配“${query}”的条目`)
    : pick(language, 'No entries in this filter', '当前筛选下没有条目');
  const emptySuggestion = query.trim()
    ? pick(
        language,
        'Try a shorter term, an alias or the full expansion, for example “Non-Maximum”.',
        '试试更短的词、别名或完整全称，例如“Non-Maximum”。',
      )
    : category
      ? pick(language, 'Switch to All, or search for a term.', '切换到“全部”，或直接搜索术语。')
      : pick(language, 'Clear the letter filter or choose another category.', '清除首字母筛选，或选择其他类别。');

  const renderCard = (entry: GlossaryEntry) => (
    <GlossaryCard
      key={entry.id}
      entry={entry}
      language={language}
      active={activeTerm === entry.id}
      feedback={copyFeedback}
      lessons={glossaryLessonsFor(entry.id, language, 3)}
      onRelated={openTerm}
      onCopy={(candidate) => void copyTerm(candidate)}
      register={registerCard}
    />
  );

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'Reference · vocabulary', '参考 · 词汇表')}
        title={pick(language, 'Glossary', '术语表')}
        description={pick(
          language,
          'The detection vocabulary used across the lessons and the lab UI. Filter by category or initial, search terms, expansions, aliases and body text, then follow a related entry or open the lessons that use it.',
          '课程和实验室界面中使用的检测术语。可按类别筛选，搜索术语、全称、别名与正文，并沿相关条目继续阅读或打开使用该术语的课程。',
        )}
        meta={
          <>
            <span className="chip">
              {glossary.length} {pick(language, 'entries', '条')}
            </span>
            {query && (
              <span className="chip chip-signal chip-wrap">
                {pick(language, 'filtered', '筛选')}: {query}
              </span>
            )}
          </>
        }
      />

      <Panel className="mb-3">
        <div className="relative">
          <Search
            size={14}
            className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-[var(--color-dim)]"
          />
          <input
            className="field pr-9 pl-8"
            type="search"
            value={query}
            placeholder={pick(language, 'Search anchors, DFL, TAL, letterbox…', '搜索 anchor、DFL、TAL、letterbox…')}
            aria-label={pick(language, 'Search the glossary', '搜索术语表')}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== 'Escape') return;
              event.preventDefault();
              clearSearch();
            }}
          />
          {query && (
            <button
              type="button"
              className="icon-btn absolute top-1/2 right-0.5 -translate-y-1/2"
              aria-label={pick(language, 'Clear search', '清除搜索')}
              onClick={clearSearch}
            >
              <X size={13} />
            </button>
          )}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <span
            role="status"
            aria-live="polite"
            className="mono text-[9.5px] tracking-[0.06em] text-[var(--color-dim)]"
          >
            {entries.length} {pick(language, entries.length === 1 ? 'result' : 'results', '个结果')}
          </span>
          {activeEntry && (
            <span className="chip chip-signal">
              <Link2 size={10} /> {pick(language, 'linked entry', '已定位')}: {activeEntry.term}
            </span>
          )}
        </div>
      </Panel>

      <Panel className="mb-4">
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label={pick(language, 'Filter by category', '按类别筛选')}
        >
          <button
            type="button"
            className={cn('chip cursor-pointer', !category && 'chip-signal')}
            aria-label={pick(language, 'All', '全部')}
            aria-pressed={!category}
            onClick={() => setCategory(null)}
          >
            {pick(language, 'All', '全部')}
            <span aria-hidden="true" className="mono text-[9px] text-[var(--color-dim)]">
              {glossary.length}
            </span>
          </button>
          {categoryGroups.map((group) => (
            <button
              key={group.category}
              type="button"
              className={cn('chip cursor-pointer', category === group.category && 'chip-signal')}
              aria-label={group.label}
              aria-pressed={category === group.category}
              onClick={() => setCategory(group.category)}
            >
              {group.label}
              <span aria-hidden="true" className="mono text-[9px] text-[var(--color-dim)]">
                {group.count}
              </span>
            </button>
          ))}
        </div>

        {language === 'en' && letters.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-[var(--color-line-soft)] pt-3">
            <span className="mono mr-1 text-[9px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
              {pick(language, 'A–Z', 'A–Z')}
            </span>
            <div
              className="flex flex-wrap items-center gap-1"
              role="group"
              aria-label={pick(language, 'Filter by initial', '按首字母筛选')}
            >
              {letters.map((group) => (
                <button
                  key={group.letter}
                  type="button"
                  className={cn('chip cursor-pointer', effectiveLetter === group.letter && 'chip-signal')}
                  aria-label={group.letter}
                  aria-pressed={effectiveLetter === group.letter}
                  onClick={() => setLetterFilter(effectiveLetter === group.letter ? null : group.letter)}
                >
                  {group.letter}
                  <span aria-hidden="true" className="mono text-[9px] text-[var(--color-dim)]">
                    {group.count}
                  </span>
                </button>
              ))}
              {effectiveLetter && (
                <button type="button" className="chip cursor-pointer" onClick={() => setLetterFilter(null)}>
                  {pick(language, 'All letters', '全部字母')}
                </button>
              )}
            </div>
          </div>
        )}
      </Panel>

      {entries.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<BookA size={16} />}
            title={emptyTitle}
            action={
              <button type="button" className="btn btn-sm" onClick={clearAll}>
                {query.trim()
                  ? pick(language, 'Clear search', '清除搜索')
                  : pick(language, 'Clear filters', '清除筛选')}
              </button>
            }
          >
            {glossary.length === 0
              ? pick(language, 'Glossary entries are being prepared.', '术语内容正在整理中。')
              : emptySuggestion}
          </EmptyState>
        </Panel>
      ) : grouped ? (
        <div className="space-y-6">
          {groups.map((group) => (
            <section key={group.category} aria-labelledby={`glossary-category-${group.category}`}>
              <div className="mb-2 flex items-baseline gap-2">
                <h2 id={`glossary-category-${group.category}`} className="eyebrow eyebrow-signal">
                  {group.label}
                </h2>
                <span className="mono text-[10px] text-[var(--color-dim)]">{group.entries.length}</span>
              </div>
              <div className="grid grid-cols-[minmax(0,1fr)] gap-3 md:grid-cols-2">{group.entries.map(renderCard)}</div>
            </section>
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-3 md:grid-cols-2">{entries.map(renderCard)}</div>
      )}
    </>
  );
}
