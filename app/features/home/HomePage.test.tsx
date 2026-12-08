import familiesZh from '@content/families.zh.json';
import { fireEvent, render, screen } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { LanguageProvider } from '@/lib/i18n';
import HomePage from './HomePage';

function renderPage(node: ReactNode) {
  return render(
    <MemoryRouter>
      <LanguageProvider>{node}</LanguageProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  localStorage.clear();
});

describe('HomePage', () => {
  it('renders the English introduction by default', () => {
    renderPage(<HomePage />);
    expect(screen.getByRole('heading', { name: /Understand the family/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'YOLO in sixty seconds' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Three ways in' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'The lineage' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'One network, one pass' })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Start the curriculum/i })).toHaveAttribute('href', '/learn');
    expect(screen.getByRole('link', { name: /Open the playground/i })).toHaveAttribute('href', '/playground');
    expect(screen.getByRole('link', { name: /See the evolution/i })).toHaveAttribute('href', '/timeline');
  });

  it('shows the lineage from the content files', () => {
    renderPage(<HomePage />);
    expect(screen.getByText('YOLOv1')).toBeInTheDocument();
    expect(screen.getByText('One network, one pass, no region proposals.')).toBeInTheDocument();
    expect(screen.getByText(/14 families/)).toBeInTheDocument();
    expect(screen.getByText(/3 eras/)).toBeInTheDocument();
    expect(screen.getByText('YOLOv1').closest('a')).toHaveAttribute('href', '/timeline#family-v1');
  });

  it('carries no dashboard management panels', () => {
    renderPage(<HomePage />);
    expect(screen.queryByRole('heading', { name: 'Capabilities' })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Quick start' })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Latest activity' })).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Local storage' })).not.toBeInTheDocument();
  });

  it('stops the skeleton and offers a retry when the Chinese lineage chunk fails', async () => {
    localStorage.setItem('yolo-lab-language', 'zh');
    const loadZhFamilies = vi
      .fn<() => Promise<typeof familiesZh>>()
      .mockRejectedValueOnce(new Error('chunk failed'))
      .mockResolvedValueOnce(familiesZh);
    renderPage(<HomePage loadZhFamilies={loadZhFamilies} />);

    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('中文谱系加载失败');
    expect(screen.queryByText('正在加载谱系')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '重试' }));
    expect(await screen.findByText('一个网络、一次前向、无需区域提议。')).toBeInTheDocument();
    expect(loadZhFamilies).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('uses Chinese month names in the lineage strip', async () => {
    localStorage.setItem('yolo-lab-language', 'zh');
    renderPage(<HomePage loadZhFamilies={() => Promise.resolve(familiesZh)} />);
    expect(await screen.findByText('2024 · 9月')).toBeInTheDocument();
    expect(screen.queryByText(/September/)).not.toBeInTheDocument();
  });

  it('renders the Chinese copy when the stored language is zh', async () => {
    localStorage.setItem('yolo-lab-language', 'zh');
    renderPage(<HomePage />);
    expect(screen.getByRole('heading', { name: '六十秒读懂 YOLO' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '三条路径' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '模型谱系' })).toBeInTheDocument();
    // Until the Chinese families chunk resolves, the strip is a skeleton —
    // never the English taglines.
    expect(screen.getByText('正在加载谱系')).toBeInTheDocument();
    expect(screen.queryByText('One network, one pass, no region proposals.')).not.toBeInTheDocument();
    // The Chinese families file is a lazy chunk, so the strip fills in after
    // the language is adopted.
    expect(await screen.findByText('一个网络、一次前向、无需区域提议。')).toBeInTheDocument();
    expect(screen.queryByText('正在加载谱系')).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: /打开推理台/ })).toHaveAttribute('href', '/playground');
    expect(screen.queryByRole('heading', { name: 'YOLO in sixty seconds' })).not.toBeInTheDocument();
    expect(screen.queryByText('One network, one pass, no region proposals.')).not.toBeInTheDocument();
  });
});
