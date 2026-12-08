import { fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { MemoryRouter } from 'react-router';
import { describe, expect, it, vi } from 'vitest';
import { LanguageProvider } from '@/lib/i18n';
import { Breadcrumb, Modal, Tabs } from './ui';

/**
 * A dialog owner that re-renders on every keystroke, exactly like the dataset
 * and reset dialogs do. `onClose` is therefore a new closure each render.
 */
function TypingDialog({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState('');
  return (
    <Modal open onClose={onClose} title="Confirm">
      <input aria-label="phrase" value={text} onChange={(event) => setText(event.target.value)} />
    </Modal>
  );
}

function renderDialog(onClose: () => void) {
  return render(
    <LanguageProvider>
      <TypingDialog onClose={onClose} />
    </LanguageProvider>,
  );
}

function TabsHarness() {
  const [active, setActive] = useState('a');
  return (
    <Tabs
      panelId="demo"
      tabs={[
        { id: 'a', label: 'Alpha' },
        { id: 'b', label: 'Beta' },
        { id: 'c', label: 'Gamma' },
      ]}
      active={active}
      onChange={setActive}
    />
  );
}

describe('Tabs', () => {
  it('moves the roving tab stop with arrow, Home and End keys', () => {
    render(<TabsHarness />);
    const alpha = screen.getByRole('tab', { name: 'Alpha' });
    const beta = screen.getByRole('tab', { name: 'Beta' });
    const gamma = screen.getByRole('tab', { name: 'Gamma' });
    expect(alpha).toHaveAttribute('tabindex', '0');
    expect(beta).toHaveAttribute('tabindex', '-1');
    expect(alpha).toHaveAttribute('aria-controls', 'demo-panel');
    expect(alpha).toHaveAttribute('id', 'demo-tab-a');

    fireEvent.keyDown(alpha, { key: 'ArrowRight' });
    expect(beta).toHaveFocus();
    expect(beta).toHaveAttribute('aria-selected', 'true');
    expect(beta).toHaveAttribute('tabindex', '0');
    expect(alpha).toHaveAttribute('tabindex', '-1');

    fireEvent.keyDown(beta, { key: 'End' });
    expect(gamma).toHaveFocus();
    expect(gamma).toHaveAttribute('aria-selected', 'true');

    fireEvent.keyDown(gamma, { key: 'Home' });
    expect(alpha).toHaveFocus();

    fireEvent.keyDown(alpha, { key: 'ArrowLeft' });
    expect(gamma).toHaveFocus();
  });
});

describe('Breadcrumb', () => {
  it('renders a crumb with a destination as a router link', () => {
    render(
      <LanguageProvider>
        <MemoryRouter>
          <Breadcrumb items={[{ label: 'Curriculum', to: '/learn' }, { label: 'Lesson' }]} />
        </MemoryRouter>
      </LanguageProvider>,
    );
    expect(screen.getByRole('link', { name: 'Curriculum' })).toHaveAttribute('href', '/learn');
    expect(screen.getByText('Lesson')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Lesson' })).toBeNull();
  });
});

describe('Modal', () => {
  it('keeps focus in a dialog input while the owner re-renders', () => {
    renderDialog(() => undefined);
    const input = screen.getByLabelText('phrase');
    input.focus();

    fireEvent.change(input, { target: { value: 'y' } });
    fireEvent.change(input, { target: { value: 'yo' } });

    // Re-running the focus effect on every parent render would move focus to
    // the dialog panel, so a confirmation phrase could only be typed one
    // character per click.
    expect(document.activeElement).toBe(input);
  });

  it('closes on Escape even when the owner passes a new callback each render', () => {
    const onClose = vi.fn();
    renderDialog(onClose);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
