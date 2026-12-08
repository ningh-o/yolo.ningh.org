import { Fragment } from 'react';
import { cn } from '@/lib/format';
import { type InlineSpan, parseMarkdown } from '@/lib/learn';

function Spans({ spans }: { spans: InlineSpan[] }) {
  return (
    <>
      {spans.map((span, index) => {
        if (span.kind === 'strong') {
          return (
            <strong key={index} className="font-medium text-[var(--color-text)]">
              {span.text}
            </strong>
          );
        }
        if (span.kind === 'code') {
          return (
            <code
              key={index}
              className="mono rounded border border-[var(--color-line-soft)] bg-white/[0.05] px-1 text-[0.88em]"
            >
              {span.text}
            </code>
          );
        }
        return <Fragment key={index}>{span.text}</Fragment>;
      })}
    </>
  );
}

/**
 * Renders the lesson prose dialect through `.prose-lab` (or a compact variant
 * inside callouts). Blocks arrive from `parseMarkdown`, which emits typed spans
 * only — content can never inject HTML.
 */
export function MarkdownLite({ source, compact = false }: { source: string; compact?: boolean }) {
  const blocks = parseMarkdown(source);
  return (
    <div className={cn(compact ? 'space-y-2' : 'prose-lab')}>
      {blocks.map((block, index) => {
        if (block.kind === 'heading') {
          const Heading = block.level === 2 ? 'h2' : 'h3';
          return (
            <Heading
              key={index}
              className={cn(
                'font-medium tracking-[-0.02em] text-[var(--color-text)]',
                compact ? 'text-[12px]' : block.level === 2 ? 'text-[18px]' : 'text-[14px]',
              )}
            >
              <Spans spans={block.spans} />
            </Heading>
          );
        }
        if (block.kind === 'list') {
          return (
            <ul
              key={index}
              className={cn('space-y-1', compact ? 'pl-4' : 'pl-[18px]')}
              style={{ listStyleType: 'square' }}
            >
              {block.items.map((item, itemIndex) => (
                <li key={itemIndex}>
                  <Spans spans={item} />
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={index}>
            <Spans spans={block.spans} />
          </p>
        );
      })}
    </div>
  );
}
