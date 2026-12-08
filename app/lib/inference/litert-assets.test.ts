import { describe, expect, it } from 'vitest';
import {
  CLS_CLASSES,
  chooseAccelerator,
  expectedOutputLayout,
  formatShape,
  headAnchors,
  isTaskHead,
  isTaskModelId,
  LITERT_MANIFEST_FORMAT,
  type LitertManifest,
  litertAsset,
  litertAssetUrls,
  litertIds,
  litertWasmBase,
  OBB_CHANNELS,
  outputMatches,
  POSE_CHANNELS,
  parseLitertManifest,
  reportedBackend,
  SEG_MASK_CHANNELS,
  taskForModelId,
  withWasmFallback,
} from './litert-assets';

const SHA = 'a'.repeat(64);

function manifestOf(entries: Array<Partial<LitertManifest['models'][number]> & { id: string }>): unknown {
  return {
    format: LITERT_MANIFEST_FORMAT,
    inputSize: 640,
    models: entries.map((entry) => ({
      file: `${entry.id}.tflite`,
      task: taskForModelId(entry.id),
      inputSize: 640,
      bytes: 1024,
      sha256: SHA,
      parts: [`${entry.id}.tflite`],
      ...entry,
    })),
  };
}

describe('LiteRT manifest', () => {
  it('accepts the shape prepare-litert writes', () => {
    const manifest = parseLitertManifest(manifestOf([{ id: 'yolo11n' }, { id: 'yolo26n-depth', task: 'depth' }]));
    expect(manifest).not.toBeNull();
    expect(manifest?.inputSize).toBe(640);
    expect(manifest?.models.map((model) => model.task)).toEqual(['detect', 'depth']);
  });

  it('rejects a manifest the app cannot trust', () => {
    expect(parseLitertManifest(null)).toBeNull();
    expect(parseLitertManifest([])).toBeNull();
    expect(parseLitertManifest({ format: 'something-else', inputSize: 640, models: [] })).toBeNull();
    expect(parseLitertManifest({ format: LITERT_MANIFEST_FORMAT, models: [] })).toBeNull();
    expect(parseLitertManifest({ format: LITERT_MANIFEST_FORMAT, inputSize: 640, models: 'x' })).toBeNull();
    expect(parseLitertManifest({ ...(manifestOf([{ id: 'a' }]) as object), models: [{}] })).toBeNull();
    // A malformed digest and an empty part list are both unusable assets.
    expect(parseLitertManifest(manifestOf([{ id: 'a', sha256: 'zz' }]))).toBeNull();
    expect(parseLitertManifest(manifestOf([{ id: 'a', parts: [] }]))).toBeNull();
    // Two models claiming the same id would make resolution ambiguous.
    expect(parseLitertManifest(manifestOf([{ id: 'a' }, { id: 'a' }]))).toBeNull();
  });

  it('resolves an asset and its ids by preset id', () => {
    const manifest = parseLitertManifest(manifestOf([{ id: 'yolo11n' }, { id: 'yolov5su' }]));
    expect(litertAsset(manifest, 'yolov5su')?.file).toBe('yolov5su.tflite');
    expect(litertAsset(manifest, 'yolo11m')).toBeNull();
    expect(litertAsset(null, 'yolo11n')).toBeNull();
    expect(litertIds(manifest)).toEqual(new Set(['yolo11n', 'yolov5su']));
    // A catalogue-only size is not in the inventory, so the UI says "upload".
    expect(litertIds(manifest).has('yolo11l')).toBe(false);
  });

  it('builds part URLs against the app base, keeping the manifest order', () => {
    const manifest = parseLitertManifest(
      manifestOf([
        { id: 'yolov8s', parts: ['yolov8s.tflite.part-00', 'yolov8s.tflite.part-01', 'yolov8s.tflite.part-02'] },
      ]),
    );
    const asset = litertAsset(manifest, 'yolov8s');
    if (!asset) throw new Error('fixture asset missing');
    expect(litertAssetUrls(asset, 'https://example.test/')).toEqual([
      'https://example.test/litert/yolov8s.tflite.part-00',
      'https://example.test/litert/yolov8s.tflite.part-01',
      'https://example.test/litert/yolov8s.tflite.part-02',
    ]);
    expect(litertAssetUrls(asset, 'https://example.test/app/')).toEqual([
      'https://example.test/app/litert/yolov8s.tflite.part-00',
      'https://example.test/app/litert/yolov8s.tflite.part-01',
      'https://example.test/app/litert/yolov8s.tflite.part-02',
    ]);
    expect(litertWasmBase('https://example.test/app/')).toBe('https://example.test/app/litert/wasm/');
  });
});

describe('LiteRT task heads', () => {
  it('maps every bundled id to its head', () => {
    const tasks: Record<string, string> = {};
    for (const id of [
      'yolov5nu',
      'yolov5su',
      'yolov8n',
      'yolov8s',
      'yolo11n',
      'yolo11s',
      'yolo26n',
      'yolo26s',
      'yolo11n-pose',
      'yolo11n-obb',
      'yolo11n-seg',
      'yolo11n-cls',
      'yolo26n-pose',
      'yolo26n-obb',
      'yolo26n-cls',
      'yolo26n-sem',
      'yolo26n-depth',
    ]) {
      tasks[id] = taskForModelId(id);
    }
    expect(tasks.yolo11n).toBe('detect');
    expect(tasks['yolo26n-depth']).toBe('depth');
    expect(tasks['yolo26n-sem']).toBe('sem');
    expect(tasks['yolo11n-cls']).toBe('cls');
    expect(Object.values(tasks).filter((task) => task === 'detect')).toHaveLength(8);
    expect(isTaskModelId('yolo11n-pose')).toBe(true);
    expect(isTaskModelId('yolo11n')).toBe(false);
    expect(isTaskHead('detect')).toBe(false);
    expect(isTaskHead('pose')).toBe(true);
  });

  it('expects the measured output layout of each exported head', () => {
    // 640px: 80² + 40² + 20² anchors.
    expect(headAnchors(640)).toBe(8400);
    const options = { inputSize: 640, labelCount: 80 };
    expect(expectedOutputLayout('detect', options)).toEqual([{ kind: 'head', channels: 84, anchors: 8400 }]);
    expect(expectedOutputLayout('pose', options)).toEqual([{ kind: 'head', channels: POSE_CHANNELS, anchors: 8400 }]);
    expect(POSE_CHANNELS).toBe(56);
    expect(expectedOutputLayout('obb', options)).toEqual([{ kind: 'head', channels: OBB_CHANNELS, anchors: 8400 }]);
    expect(OBB_CHANNELS).toBe(20);
    expect(expectedOutputLayout('seg', options)).toEqual([
      { kind: 'head', channels: 4 + 80 + SEG_MASK_CHANNELS, anchors: 8400 },
      { kind: 'mask', channels: SEG_MASK_CHANNELS, size: 160 },
    ]);
    expect(expectedOutputLayout('cls', options)).toEqual([{ kind: 'classes', classes: CLS_CLASSES }]);
    expect(expectedOutputLayout('sem', options)).toEqual([{ kind: 'mask', channels: 80, size: 640 }]);
    expect(expectedOutputLayout('depth', options)).toEqual([{ kind: 'mask', channels: 1, size: 640 }]);
  });

  it('checks a reported tensor against its expected layout', () => {
    const head = { kind: 'head', channels: 84, anchors: 8400 } as const;
    expect(outputMatches(head, [1, 84, 8400])).toBe(true);
    // A transposed or batched-differently head is not what the decoder expects.
    expect(outputMatches(head, [1, 8400, 84])).toBe(false);
    expect(outputMatches(head, [84, 8400])).toBe(false);
    const depth = { kind: 'mask', channels: 1, size: 640 } as const;
    expect(outputMatches(depth, [1, 1, 640, 640])).toBe(true);
    expect(outputMatches(depth, [1, 1, 320, 320])).toBe(false);
    const semantic = { kind: 'mask', channels: 19, size: 640 } as const;
    expect(outputMatches(semantic, [1, 19, 640, 640])).toBe(true);
    expect(outputMatches(semantic, [1, 1, 640, 640])).toBe(false);
    expect(outputMatches(semantic, [1, 19, 160, 160])).toBe(false);
    expect(outputMatches({ kind: 'classes', classes: 1000 }, [1, 1000])).toBe(true);
    expect(outputMatches({ kind: 'classes', classes: 1000 }, [1, 1001])).toBe(false);
    expect(formatShape([1, 84, 8400])).toBe('[1, 84, 8400]');
  });
});

describe('LiteRT backend selection', () => {
  it('only asks for WebGPU when the realm exposes it', () => {
    expect(chooseAccelerator('auto', true)).toBe('webgpu');
    expect(chooseAccelerator('auto', false)).toBe('wasm');
    // The UI's WASM choice wins even on a WebGPU-capable browser.
    expect(chooseAccelerator('wasm', true)).toBe('wasm');
    expect(chooseAccelerator('wasm', false)).toBe('wasm');
  });

  it('never claims WebGPU for a model that fell back to WASM', () => {
    expect(reportedBackend('webgpu', true)).toBe('webgpu');
    expect(reportedBackend('webgpu', false)).toBe('wasm');
    expect(reportedBackend('wasm', true)).toBe('wasm');
    expect(reportedBackend('wasm', false)).toBe('wasm');
  });

  it('retries a failed WebGPU attempt on WASM exactly once', async () => {
    const attempts: Array<'webgpu' | 'wasm'> = [];
    const outcome = await withWasmFallback('webgpu', async (accelerator) => {
      attempts.push(accelerator);
      if (accelerator === 'webgpu') throw new Error('device lost');
      return 'session';
    });
    expect(attempts).toEqual(['webgpu', 'wasm']);
    expect(outcome).toEqual({ value: 'session', accelerator: 'wasm' });
  });

  it('does not retry when WASM was already requested or the retry fails', async () => {
    const attempts: Array<'webgpu' | 'wasm'> = [];
    await expect(
      withWasmFallback('wasm', async (accelerator) => {
        attempts.push(accelerator);
        throw new Error('no backend');
      }),
    ).rejects.toThrow('no backend');
    expect(attempts).toEqual(['wasm']);

    const retried: Array<'webgpu' | 'wasm'> = [];
    await expect(
      withWasmFallback('webgpu', async (accelerator) => {
        retried.push(accelerator);
        throw new Error(accelerator);
      }),
    ).rejects.toThrow('wasm');
    expect(retried).toEqual(['webgpu', 'wasm']);
  });
});
