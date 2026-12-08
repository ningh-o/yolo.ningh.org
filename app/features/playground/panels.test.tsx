import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { LanguageProvider } from '@/lib/i18n';
import { LITERT_MANIFEST_FORMAT, type LitertManifest, taskForModelId } from '@/lib/inference/litert-assets';
import type { Detection } from '@/lib/types';
import { DetectionsPanel } from './DetectionsPanel';
import { ModelPicker } from './ModelPicker';
import { StageLoadError } from './PlaygroundPage';

const DETECTIONS: Detection[] = [{ cls: 0, label: 'person', conf: 0.87, x1: 0, y1: 0, x2: 10, y2: 10 }];

const COMPILE_IDLE = {
  status: 'idle',
  phase: 'import',
  progress: 0,
  error: null,
  model: null,
  reused: false,
} as const;

/** A minimal but valid inventory for the ids a test cares about. */
function manifestWith(ids: string[], inputSize = 640): LitertManifest {
  return {
    format: LITERT_MANIFEST_FORMAT,
    inputSize,
    models: ids.map((id) => ({
      id,
      file: `${id}.tflite`,
      task: taskForModelId(id),
      inputSize,
      bytes: 1024,
      sha256: 'a'.repeat(64),
      parts: [`${id}.tflite`],
    })),
  };
}

function compiledModel(partial: Partial<CompiledModelMeta> = {}): CompiledModelMeta {
  return {
    id: 'local-1',
    name: 'yolo11n-cls',
    sourceName: 'yolo11n-cls.pt',
    source: 'pt',
    modelId: 'yolo11n-cls',
    labels: Array.from({ length: 1000 }, (_, index) => `class_${index}`),
    task: 'cls',
    inputSize: 224,
    decoder: 'yolov8',
    bytes: 11 * 1024 * 1024,
    createdAt: 1,
    ...partial,
  };
}

function renderZh(node: React.ReactNode) {
  window.localStorage.setItem('yolo-lab-language', 'zh');
  return render(
    <LanguageProvider>
      <MemoryRouter>{node}</MemoryRouter>
    </LanguageProvider>,
  );
}

function renderEn(node: React.ReactNode) {
  return render(
    <LanguageProvider>
      <MemoryRouter>{node}</MemoryRouter>
    </LanguageProvider>,
  );
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

function picker(overrides: Partial<React.ComponentProps<typeof ModelPicker>> = {}) {
  const props: React.ComponentProps<typeof ModelPicker> = {
    selection: { kind: 'preset', id: 'yolo11n' },
    onSelect: () => undefined,
    litert: null,
    compiledModels: [],
    compileState: COMPILE_IDLE,
    onCompilePt: () => undefined,
    loading: false,
    phase: 'runtime',
    progress: 0,
    error: null,
    onRetry: () => undefined,
    deadEngine: false,
    task: 'detect',
    ...overrides,
  };
  return props;
}

describe('playground panels in Chinese', () => {
  it('translates the detections panel header and rows', async () => {
    renderZh(<DetectionsPanel detections={DETECTIONS} maxDet={100} labels={['人']} hasSource hasResult />);
    expect(await screen.findByText('检测结果')).toBeInTheDocument();
    expect(screen.getByText('显示 1 个')).toBeInTheDocument();
    // The display label comes from the page (Chinese COCO names in zh mode).
    expect(screen.getByText('人')).toBeInTheDocument();
  });

  it('distinguishes an idle stage from a run with no detections', async () => {
    const { rerender } = renderZh(<DetectionsPanel detections={[]} maxDet={100} hasSource={false} hasResult={false} />);
    expect(await screen.findByText('选择素材后开始推理')).toBeInTheDocument();
    rerender(
      <LanguageProvider>
        <MemoryRouter>
          <DetectionsPanel detections={[]} maxDet={100} hasSource hasResult />
        </MemoryRouter>
      </LanguageProvider>,
    );
    expect(screen.getByText('本次未检测到目标')).toBeInTheDocument();
    expect(screen.getByText(/请尝试其他素材/)).toBeInTheDocument();
  });

  it('reports the all-classes-hidden state instead of waiting forever', async () => {
    renderZh(<DetectionsPanel detections={[]} maxDet={100} hasSource hasResult allHidden labels={['人', '车']} />);
    expect(await screen.findByText('已隐藏全部类别')).toBeInTheDocument();
    expect(screen.getByText('至少显示一个类别后再运行推理。')).toBeInTheDocument();
  });

  it('gives semantic segmentation a class legend instead of a detection empty state', async () => {
    renderZh(
      <DetectionsPanel
        detections={[]}
        maxDet={100}
        hasSource
        hasResult
        task="sem"
        labels={['road', 'sidewalk']}
        extras={{ kind: 'sem', map: { width: 2, height: 1, data: new Uint8Array([0, 1]) } }}
      />,
    );
    expect(await screen.findByText('语义分割')).toBeInTheDocument();
    expect(screen.getByText('这一帧共 2 个类别')).toBeInTheDocument();
    expect(screen.getByText('road')).toBeInTheDocument();
    expect(screen.getByText('sidewalk')).toBeInTheDocument();
    expect(screen.queryByText('本次未检测到目标')).not.toBeInTheDocument();
  });

  it('gives depth a range legend instead of a detection empty state', async () => {
    renderZh(
      <DetectionsPanel
        detections={[]}
        maxDet={100}
        hasSource
        hasResult
        task="depth"
        labels={['depth']}
        extras={{ kind: 'depth', map: { width: 2, height: 1, data: new Uint8Array([12, 200]) } }}
      />,
    );
    expect(await screen.findByText('深度')).toBeInTheDocument();
    expect(screen.getByText('这一帧的相对深度')).toBeInTheDocument();
    expect(screen.getByText(/这一帧范围为 12–200/)).toBeInTheDocument();
  });

  it('translates the model picker headers, presets and compiled-model section', async () => {
    renderZh(<ModelPicker {...picker()} />);
    expect(await screen.findByRole('button', { name: /YOLO11n/ })).toBeEnabled();
    // The panel starts directly with the family tabs; no header text above.
    expect(screen.getByRole('tab', { name: 'YOLO11' })).toBeInTheDocument();
    // The local-model lane lives behind its own tab.
    fireEvent.click(screen.getByRole('tab', { name: '本地 .pt' }));
    expect(screen.getByText('本地模型')).toBeInTheDocument();
    expect(screen.getByText(/与内置模板匹配的官方检查点/)).toBeInTheDocument();
  });

  it('turns medium and larger presets into links to the zoo import lane', async () => {
    renderZh(<ModelPicker {...picker({ litert: manifestWith(['yolo11n', 'yolo11s']) })} />);
    expect(await screen.findByRole('button', { name: /YOLO11n/ })).toBeEnabled();
    // m/l/x are not dead disabled rows: "导入 .pt" leads to the zoo.
    expect(screen.getByRole('link', { name: /YOLO11m/ })).toHaveAttribute('href', '/zoo#your-models');
    expect(screen.getByRole('link', { name: /YOLO11l/ })).toHaveAttribute('href', '/zoo#your-models');
    expect(screen.getByText(/仅当构建中包含对应计算图/)).toBeInTheDocument();
    // The bundled rows show their actual file size and input size.
    expect(screen.getAllByText('1.0 KB').length).toBeGreaterThan(0);
    expect(screen.getAllByText('640px').length).toBeGreaterThan(0);
  });

  it('sends a nano/small preset missing from the manifest to the zoo', async () => {
    renderZh(<ModelPicker {...picker({ litert: manifestWith(['yolo11n']) })} />);
    expect(await screen.findByRole('button', { name: /YOLO11n/ })).toBeEnabled();
    expect(screen.getByRole('link', { name: /YOLO11s/ })).toHaveAttribute('href', '/zoo#your-models');
  });

  it('keeps the detect picker to detection presets only', async () => {
    renderZh(<ModelPicker {...picker({ litert: manifestWith(['yolo11n', 'yolo11n-pose', 'yolo11n-seg']) })} />);
    expect(await screen.findByRole('button', { name: /YOLO11n/ })).toBeInTheDocument();
    // Task heads are reached through their task chips, not mixed in here.
    expect(screen.queryByRole('button', { name: /yolo11n-pose/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /yolo11n-seg/ })).not.toBeInTheDocument();
  });

  it('follows the stage task: only families with a task head keep their tab', async () => {
    renderZh(
      <ModelPicker
        {...picker({
          selection: { kind: 'preset', id: 'yolo11n-pose' },
          litert: manifestWith(['yolo11n', 'yolo11n-pose', 'yolo11n-seg', 'yolo26n-pose']),
          task: 'pose',
        })}
      />,
    );
    // Families that ship the task stay, and the active family lists only its
    // pose head…
    expect(await screen.findByRole('tab', { name: 'YOLO11' })).toBeInTheDocument();
    expect(screen.getByText('1 个模型')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /yolo11n-pose/ })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /yolo11n-seg/ })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /YOLO11n$/ })).not.toBeInTheDocument();
    // …families without a pose model lose their tab entirely…
    expect(screen.queryByRole('tab', { name: 'YOLOv5u' })).not.toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'YOLOv8' })).not.toBeInTheDocument();
    // …while the YOLO26 tab holds its own.
    fireEvent.click(screen.getByRole('tab', { name: 'YOLO26' }));
    expect(await screen.findByRole('button', { name: /yolo26n-pose/ })).toBeInTheDocument();
  });

  it('tags compiled models and warns when they shadow a bundled graph at another input size', async () => {
    renderZh(
      <ModelPicker
        {...picker({
          litert: manifestWith(['yolo11n-cls']),
          compiledModels: [compiledModel()],
          task: 'cls',
        })}
      />,
    );
    fireEvent.click(await screen.findByRole('tab', { name: '本地 .pt' }));
    expect(screen.getByText('本机编译')).toBeInTheDocument();
    expect(screen.getByText(/与内置计算图同名（输入 640px），此副本使用 224px/)).toBeInTheDocument();
  });
});

describe('playground panels: load failures', () => {
  it('shows a load failure on the stage itself, with a retry', async () => {
    const onRetry = vi.fn();
    renderZh(<StageLoadError error="Could not download yolo11n.tflite (network)." onRetry={onRetry} />);
    expect(await screen.findByText('无法下载 yolo11n.tflite（网络错误）。')).toBeInTheDocument();
    expect(screen.getByText('模型加载失败')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '重试' }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('keeps the zoo advice and dead-engine wording on the stage overlay', async () => {
    const onRetry = vi.fn();
    renderEn(<StageLoadError error="yolo11n.tflite is not part of this build." onRetry={onRetry} deadEngine />);
    expect(await screen.findByRole('link', { name: 'Open the model zoo' })).toHaveAttribute('href', '/zoo');
    fireEvent.click(screen.getByRole('button', { name: 'Reload model' }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('offers a retry without the .pt advice for a download failure', async () => {
    const onRetry = vi.fn();
    renderEn(<ModelPicker {...picker({ error: 'Could not download yolo11n.tflite (network).', onRetry })} />);
    expect(await screen.findByText('Could not download yolo11n.tflite (network).')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Open the model zoo' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('sends a missing compiled artifact to the zoo and reloads a dead engine', async () => {
    renderEn(
      <ModelPicker
        {...picker({
          error: 'That compiled model is no longer stored in this browser.',
          selection: { kind: 'local', id: 'local-1' },
          deadEngine: true,
        })}
      />,
    );
    expect(await screen.findByRole('link', { name: 'Open the model zoo' })).toHaveAttribute('href', '/zoo');
    expect(screen.getByRole('button', { name: 'Reload model' })).toBeInTheDocument();
  });
});
