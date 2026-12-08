import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { LanguageProvider } from '@/lib/i18n';
import { YourModels } from './YourModels';

const META: CompiledModelMeta = {
  id: 'local-1',
  name: 'yolo11n-cls',
  sourceName: 'yolo11n-cls.pt',
  source: 'pt',
  modelId: 'pt-yolo11n-cls-abc',
  labels: ['tench'],
  task: 'cls',
  inputSize: 224,
  decoder: 'yolov8',
  bytes: 11 * 1024 * 1024,
  createdAt: 1,
};

const mocks = vi.hoisted(() => ({
  list: vi.fn(),
  remove: vi.fn(),
  reset: vi.fn(),
}));

vi.mock('@/lib/engine/store', () => ({
  listCompiledModels: mocks.list,
  deleteCompiledModel: mocks.remove,
}));

vi.mock('@/lib/events', () => ({ notifyDataChanged: vi.fn() }));

vi.mock('./use-compile-model', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./use-compile-model')>();
  return {
    ...actual,
    useCompileModel: () => ({
      state: { status: 'ready', phase: 'store', progress: 1, error: null, model: META, reused: false },
      compilePt: vi.fn(),
      reset: mocks.reset,
    }),
  };
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

function renderYourModels() {
  return render(
    <LanguageProvider>
      <MemoryRouter>
        <YourModels />
      </MemoryRouter>
    </LanguageProvider>,
  );
}

describe('zoo Your models', () => {
  it('shows a loading state before the first compiled-model read resolves', () => {
    mocks.list.mockReturnValue(new Promise(() => undefined));
    renderYourModels();
    expect(screen.getByText(/Reading models stored in this browser/)).toBeInTheDocument();
    expect(screen.queryByText(/No models added yet/)).toBeNull();
  });

  it('links Run straight to the compiled model instead of a bare playground', async () => {
    mocks.list.mockResolvedValue([META]);
    renderYourModels();
    const run = await screen.findByRole('link', { name: 'Run' });
    expect(run).toHaveAttribute('href', `/playground?model=${encodeURIComponent('local:local-1')}`);
  });

  it('clears the compile success line when the model is deleted', async () => {
    mocks.list.mockResolvedValue([META]);
    mocks.remove.mockResolvedValue(undefined);
    renderYourModels();
    await screen.findByText('yolo11n-cls');
    fireEvent.click(screen.getByRole('button', { name: 'Delete yolo11n-cls' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(mocks.reset).toHaveBeenCalled());
  });
});
