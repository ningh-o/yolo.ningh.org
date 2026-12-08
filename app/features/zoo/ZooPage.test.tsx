import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { LanguageProvider } from '@/lib/i18n';
import { LITERT_MANIFEST_FORMAT, type LitertManifest } from '@/lib/inference/litert-assets';
import { PRESET_MODELS } from '@/lib/model-catalog';
import ZooPage from './ZooPage';

const manifest = vi.hoisted(() => ({
  promise: Promise.resolve(null) as Promise<LitertManifest | null>,
}));

// The filter chips do not depend on either async lane; the default is a pending
// inventory so the test only exercises synchronous filter state. The task-head
// test resolves it explicitly.
vi.mock('@/lib/model-assets', () => ({
  loadLitertManifest: () => manifest.promise,
}));

vi.mock('./YourModels', () => ({
  YourModels: () => <div data-testid="your-models" />,
}));

beforeEach(() => {
  manifest.promise = new Promise<LitertManifest | null>(() => undefined);
});

function manifestWith(): LitertManifest {
  return {
    format: LITERT_MANIFEST_FORMAT,
    inputSize: 640,
    models: [
      {
        id: 'yolo11n-pose',
        file: 'yolo11n-pose.tflite',
        task: 'pose',
        inputSize: 640,
        bytes: 1024,
        sha256: 'a'.repeat(64),
        parts: ['yolo11n-pose.tflite'],
      },
      {
        id: 'yolo11n-cls',
        file: 'yolo11n-cls.tflite',
        task: 'cls',
        inputSize: 224,
        bytes: 1024,
        sha256: 'b'.repeat(64),
        parts: ['yolo11n-cls.tflite'],
      },
    ],
  };
}

function renderZoo() {
  return render(
    <LanguageProvider>
      <MemoryRouter>
        <ZooPage />
      </MemoryRouter>
    </LanguageProvider>,
  );
}

describe('ZooPage filters', () => {
  it('shows a checking state instead of claiming unavailability while the inventory loads', () => {
    renderZoo();
    expect(screen.getByRole('heading', { name: 'Task heads' })).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(/Checking which task heads/);
    expect(screen.getAllByText('checking availability').length).toBeGreaterThan(0);
    expect(screen.queryByRole('link', { name: /^Import/ })).toBeNull();
  });

  it('lists bundled task heads with a run link for each', async () => {
    manifest.promise = Promise.resolve(manifestWith());
    renderZoo();
    const pose = await screen.findByRole('link', { name: /yolo11n-pose/ });
    expect(pose).toHaveAttribute('href', '/playground?model=yolo11n-pose');
    expect(screen.getByRole('link', { name: /yolo11n-cls/ })).toHaveAttribute('href', '/playground?model=yolo11n-cls');
    expect(screen.getByRole('heading', { name: 'Pose' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Classification' })).toBeInTheDocument();
  });

  it('exposes the active family and size filters with aria-pressed', () => {
    renderZoo();
    const allFamilies = screen.getByRole('button', { name: /^All families/ });
    const yolo11 = screen.getByRole('button', { name: /^YOLO11/ });
    expect(allFamilies).toHaveAttribute('aria-pressed', 'true');
    expect(yolo11).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(yolo11);
    expect(yolo11).toHaveAttribute('aria-pressed', 'true');
    expect(allFamilies).toHaveAttribute('aria-pressed', 'false');

    const allSizes = screen.getByRole('button', { name: /^all$/ });
    const nanoCount = PRESET_MODELS.filter((model) => model.size === 'n').length;
    const nano = screen.getByRole('button', { name: new RegExp(`^n · ${nanoCount}$`) });
    expect(allSizes).toHaveAttribute('aria-pressed', 'true');
    expect(nano).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(nano);
    expect(nano).toHaveAttribute('aria-pressed', 'true');
    expect(allSizes).toHaveAttribute('aria-pressed', 'false');
  });
});
