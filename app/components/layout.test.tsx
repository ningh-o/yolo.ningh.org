import 'fake-indexeddb/auto';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router';
import { beforeEach, describe, expect, it } from 'vitest';
import { AppStatusProvider } from '@/components/app-status';
import { LanguageProvider } from '@/lib/i18n';
import Layout from './layout';

function renderShell() {
  return render(
    <MemoryRouter initialEntries={['/']}>
      <LanguageProvider>
        <AppStatusProvider>
          <Routes>
            <Route path="/" element={<Layout />} />
          </Routes>
        </AppStatusProvider>
      </LanguageProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => localStorage.clear());

describe('mobile navigation drawer', () => {
  it('is a modal dialog that takes focus, locks scroll and returns focus', async () => {
    renderShell();
    // Let the capability/storage probe settle inside the test's act scope.
    await waitFor(() => expect(screen.queryByText('detecting…')).not.toBeInTheDocument());
    const trigger = screen.getByRole('button', { name: 'Open navigation' });
    fireEvent.click(trigger);

    const dialog = screen.getByRole('dialog', { name: 'Navigation' });
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    const close = within(dialog).getByRole('button', { name: 'Close navigation' });
    expect(close).toHaveFocus();
    expect(document.body.style.overflow).toBe('hidden');

    // Tab is trapped: from the last drawer link it wraps to the close button,
    // and Shift+Tab from the close button wraps back to the last link.
    const links = within(dialog).getAllByRole('link');
    const last = links[links.length - 1];
    if (!last) throw new Error('the drawer needs at least one navigation link');
    last.focus();
    fireEvent.keyDown(document, { key: 'Tab' });
    expect(close).toHaveFocus();
    fireEvent.keyDown(document, { key: 'Tab', shiftKey: true });
    expect(last).toHaveFocus();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: 'Navigation' })).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
    expect(document.body.style.overflow).toBe('');
  });
});
