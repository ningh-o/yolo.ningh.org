import { afterEach, describe, expect, it } from 'vitest';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { LITERT_MANIFEST_FORMAT, type LitertManifest, taskForModelId } from '@/lib/inference/litert-assets';
import { emptyRemembered, loadRememberedModels, rememberModel, selectionRunnable } from './model-memory';

const KEY = 'yolo-lab-playground-models';

afterEach(() => {
  window.localStorage.clear();
});

function manifestWith(ids: string[]): LitertManifest {
  return {
    format: LITERT_MANIFEST_FORMAT,
    inputSize: 640,
    models: ids.map((id) => ({
      id,
      file: `${id}.tflite`,
      task: taskForModelId(id),
      inputSize: 640,
      bytes: 1024,
      sha256: 'a'.repeat(64),
      parts: [`${id}.tflite`],
    })),
  };
}

describe('loadRememberedModels', () => {
  it('reads empty when nothing was stored', () => {
    expect(loadRememberedModels()).toEqual(emptyRemembered());
  });

  it('round-trips per-task selections and keeps other tasks when one is updated', () => {
    rememberModel('pose', { kind: 'preset', id: 'yolo11n-pose' });
    rememberModel('detect', { kind: 'preset', id: 'yolo26n' });
    rememberModel('pose', { kind: 'preset', id: 'yolo26n-pose' });

    const stored = loadRememberedModels();
    expect(stored.last).toEqual({ kind: 'preset', id: 'yolo26n-pose' });
    expect(stored.perTask.pose).toEqual({ kind: 'preset', id: 'yolo26n-pose' });
    expect(stored.perTask.detect).toEqual({ kind: 'preset', id: 'yolo26n' });
  });

  it('treats corrupt JSON as nothing remembered', () => {
    window.localStorage.setItem(KEY, '{not json');
    expect(loadRememberedModels()).toEqual(emptyRemembered());
  });

  it('drops malformed entries instead of failing the whole store', () => {
    window.localStorage.setItem(
      KEY,
      JSON.stringify({
        last: { kind: 'weird', id: 'x' },
        perTask: {
          pose: { kind: 'preset' },
          'not-a-task': { kind: 'preset', id: 'yolo11n-pose' },
          obb: { kind: 'local', id: 'local-1' },
        },
      }),
    );
    const stored = loadRememberedModels();
    expect(stored.last).toBeNull();
    expect(stored.perTask).toEqual({ obb: { kind: 'local', id: 'local-1' } });
  });
});

describe('selectionRunnable', () => {
  const manifest = manifestWith(['yolo11n-pose', 'yolo26n-obb']);

  it('accepts bundled n/s presets and manifest task heads', () => {
    expect(selectionRunnable({ kind: 'preset', id: 'yolo11n' }, null, [])).toBe(true);
    expect(selectionRunnable({ kind: 'preset', id: 'yolov5su' }, null, [])).toBe(true);
    expect(selectionRunnable({ kind: 'preset', id: 'yolo11n-pose' }, manifest, [])).toBe(true);
  });

  it('rejects unbundled sizes, unknown presets and heads missing from the manifest', () => {
    expect(selectionRunnable({ kind: 'preset', id: 'yolo11m' }, null, [])).toBe(false);
    expect(selectionRunnable({ kind: 'preset', id: 'not-a-model' }, manifest, [])).toBe(false);
    expect(selectionRunnable({ kind: 'preset', id: 'yolo26n-depth' }, manifest, [])).toBe(false);
  });

  it('accepts a local model only while it still exists in this browser', () => {
    const compiled: CompiledModelMeta[] = [
      {
        id: 'local-1',
        name: 'local-1',
        sourceName: 'local-1.pt',
        source: 'pt',
        modelId: 'local-1',
        task: 'detect',
        labels: ['object'],
        inputSize: 640,
        decoder: 'yolov8',
        bytes: 8,
        createdAt: 0,
      },
    ];
    expect(selectionRunnable({ kind: 'local', id: 'local-1' }, null, compiled)).toBe(true);
    expect(selectionRunnable({ kind: 'local', id: 'local-2' }, null, compiled)).toBe(false);
  });
});
