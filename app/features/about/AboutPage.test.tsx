import 'fake-indexeddb/auto';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AppStatusProvider } from '@/components/app-status';
import { LanguageProvider } from '@/lib/i18n';
import { resetAllLocalData } from '@/lib/reset';
import AboutPage from './AboutPage';

vi.mock('@/lib/reset', () => ({ resetAllLocalData: vi.fn().mockResolvedValue(undefined) }));

function renderPage(node: ReactNode) {
  return render(
    <MemoryRouter>
      <LanguageProvider>
        <AppStatusProvider>{node}</AppStatusProvider>
      </LanguageProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => localStorage.clear());

describe('AboutPage', () => {
  it('renders the English copy by default', async () => {
    renderPage(<AboutPage />);
    expect(screen.getByRole('heading', { name: 'About' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'License' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Reset all data/ })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Capabilities' })).not.toBeNull();
    // The capability/storage probe settles after hydration; waiting for it
    // keeps the state update inside the test's act scope.
    expect((await screen.findAllByText('unknown quota')).length).toBeGreaterThan(0);
    // Branch-agnostic GitHub links: HEAD resolves to the deployed default branch.
    const license = screen.getByRole('link', { name: 'License text' });
    expect(license.getAttribute('href')).toMatch(/\/blob\/HEAD\/LICENSE$/);
  });

  it('renders the Chinese copy when the stored language is zh', async () => {
    localStorage.setItem('yolo-lab-language', 'zh');
    renderPage(<AboutPage />);
    expect(screen.getByRole('heading', { name: '关于' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '许可证' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /重置所有数据/ })).toBeInTheDocument();
    // The quota is measured after hydration; the settled state replaces the
    // neutral "detecting…" placeholder.
    expect((await screen.findAllByText('容量未知')).length).toBeGreaterThan(0);
    expect(screen.queryByText('unknown quota')).not.toBeInTheDocument();
    expect(screen.getByText(/localStorage 保存语言、课程进度/)).toBeInTheDocument();
    expect(screen.getByText(/标注与微调不属于当前版本/)).toBeInTheDocument();
    expect(screen.queryByText('NOTICE')).not.toBeInTheDocument();
    expect(screen.getByText('第三方声明')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'About' })).not.toBeInTheDocument();
  });

  it('resets with the Chinese confirmation phrase in Chinese mode', async () => {
    localStorage.setItem('yolo-lab-language', 'zh');
    renderPage(<AboutPage />);

    fireEvent.click(screen.getByRole('button', { name: /重置所有数据/ }));
    fireEvent.change(screen.getByLabelText('输入确认短语'), { target: { value: '删除所有数据' } });
    fireEvent.click(screen.getByRole('button', { name: '删除全部数据' }));

    await waitFor(() => expect(resetAllLocalData).toHaveBeenCalledTimes(1));
    expect(await screen.findByText(/所有本地数据已删除/)).toBeInTheDocument();
  });
});
