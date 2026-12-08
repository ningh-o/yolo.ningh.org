import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import type { PtCheckpointInfo } from './pt';
import { fuseBatchNorm, importPtCheckpoint, inspectPtCheckpoint, sizeFromTemplateId } from './pt';

const MODEL_IDS = [
  'yolov5nu',
  'yolov5su',
  'yolov5mu',
  'yolov5lu',
  'yolov5xu',
  'yolov8n',
  'yolov8s',
  'yolov8m',
  'yolov8l',
  'yolov8x',
  'yolo11n',
  'yolo11s',
  'yolo11m',
  'yolo11l',
  'yolo11x',
  'yolo26n',
  'yolo26s',
  'yolo26m',
  'yolo26l',
  'yolo26x',
];

const POSE_IDS = ['yolo11n-pose', 'yolo11s-pose', 'yolo11m-pose', 'yolo26n-pose', 'yolo26s-pose', 'yolo26m-pose'];
const OBB_IDS = ['yolo11n-obb', 'yolo11s-obb', 'yolo11m-obb', 'yolo26n-obb', 'yolo26s-obb', 'yolo26m-obb'];
const SEG_IDS = ['yolo11n-seg', 'yolo11s-seg', 'yolo11m-seg'];
const CLS_IDS = ['yolo11n-cls', 'yolo11s-cls', 'yolo11m-cls', 'yolo26n-cls', 'yolo26s-cls', 'yolo26m-cls'];
const SEM_IDS = ['yolo26n-sem', 'yolo26s-sem', 'yolo26m-sem'];
const DEPTH_IDS = ['yolo26n-depth', 'yolo26s-depth', 'yolo26m-depth'];

// `YOLO_PT_DIR` points at a maintainer's checkpoint directory. CI restores the
// same official checkpoint into `.assets-pt` before the suite runs, so fall back
// to it instead of skipping the only real-`.pt` assertion.
const fixtureDir = process.env.YOLO_PT_DIR ?? path.join(process.cwd(), '.assets-pt');
const fixture = path.join(fixtureDir, 'yolov8n.pt');
const hasFixture = existsSync(fixture);
const sFixture = path.join(fixtureDir, 'yolo11s.pt');
const hasS = existsSync(sFixture);
const segFixture = path.join(fixtureDir, 'yolo11n-seg.pt');
const hasSeg = existsSync(segFixture);
const clsFixture = path.join(fixtureDir, 'yolo11n-cls.pt');
const hasCls = existsSync(clsFixture);
const poseFixture = path.join(fixtureDir, 'yolo11n-pose.pt');
const hasPose = existsSync(poseFixture);
const depthFixture = path.join(fixtureDir, 'yolo26n-depth.pt');
const hasDepth = existsSync(depthFixture);

/** Checkpoint bytes as an exact-length ArrayBuffer, as the file picker hands them over. */
function readCheckpoint(file: string): ArrayBuffer {
  const raw = readFileSync(file);
  return raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
}

/** Serve template JSON from `public/engine/templates` without touching the network. */
function stubTemplateFetch(): () => void {
  const original = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request) => {
    const name = String(url).split('/').pop() ?? '';
    return new Response(readFileSync(path.join(process.cwd(), 'public/engine/templates', name)), { status: 200 });
  }) as typeof fetch;
  return () => {
    globalThis.fetch = original;
  };
}

function checkpointInfo(state: Record<string, number[]>, bnEps: [string, number][] = []): PtCheckpointInfo {
  return {
    templateId: 'yolo11n',
    family: 'v11',
    size: 'n',
    task: 'detect',
    numClasses: 80,
    inputSize: 640,
    stateDict: new Map(Object.entries(state).map(([name, values]) => [name, new Float32Array(values)])),
    shapes: new Map(),
    bnEps: new Map(bnEps),
  };
}

describe('engine .pt templates', () => {
  it('reads the size letter from every template id shape', () => {
    expect(sizeFromTemplateId('yolov5nu')).toBe('n');
    expect(sizeFromTemplateId('yolov8s')).toBe('s');
    expect(sizeFromTemplateId('yolo11n-pose')).toBe('n');
    expect(sizeFromTemplateId('yolo26m-sem')).toBe('m');
  });

  it('ships a template for every official detection model', () => {
    for (const modelId of MODEL_IDS) {
      const file = path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`);
      const template = JSON.parse(readFileSync(file, 'utf8')) as {
        format: string;
        modelId: string;
        initializers?: unknown[];
        constants?: Record<string, string>;
      };
      expect(template.format).toBe('yolo-engine-template/1');
      expect(template.modelId).toBe(modelId);
      expect(template.initializers?.length).toBeGreaterThan(100);
      expect(Object.keys(template.constants ?? {}).length).toBeGreaterThan(0);
    }
  });

  it('ships pose templates with the keypoint adapter', () => {
    for (const modelId of POSE_IDS) {
      const file = path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`);
      const template = JSON.parse(readFileSync(file, 'utf8')) as {
        task?: string;
        keypoints?: { count: number; dims: number };
        numClasses?: number;
      };
      expect(template.task).toBe('pose');
      expect(template.keypoints).toEqual({ count: 17, dims: 3 });
      expect(template.numClasses).toBe(1);
    }
  });

  it('ships OBB templates with 15 classes and the rotated task', () => {
    for (const modelId of OBB_IDS) {
      const file = path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`);
      const template = JSON.parse(readFileSync(file, 'utf8')) as { task?: string; numClasses?: number };
      expect(template.task).toBe('obb');
      expect(template.numClasses).toBe(15);
    }
  });

  it('ships segmentation templates with two outputs and proto masks', () => {
    for (const modelId of SEG_IDS) {
      const file = path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`);
      const template = JSON.parse(readFileSync(file, 'utf8')) as {
        task?: string;
        numClasses?: number;
        maskProtos?: { channels: number; height: number; width: number };
        outputNames?: string[];
      };
      expect(template.task).toBe('segment');
      expect(template.numClasses).toBe(80);
      expect(template.maskProtos).toEqual({ channels: 32, height: 160, width: 160 });
      expect(template.outputNames).toHaveLength(2);
    }
  });

  it('ships classification and dense templates', () => {
    for (const modelId of CLS_IDS) {
      const template = JSON.parse(
        readFileSync(path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`), 'utf8'),
      ) as { task?: string; inputSize?: number };
      expect(template.task).toBe('classify');
      expect(template.inputSize).toBe(224);
    }
    for (const modelId of SEM_IDS) {
      const template = JSON.parse(
        readFileSync(path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`), 'utf8'),
      ) as { task?: string; semantic?: { classes: number } };
      expect(template.task).toBe('semantic');
      expect(template.semantic?.classes).toBe(19);
    }
    for (const modelId of DEPTH_IDS) {
      const template = JSON.parse(
        readFileSync(path.join(process.cwd(), 'public/engine/templates', `${modelId}.json`), 'utf8'),
      ) as { task?: string; depth?: { height: number; width: number } };
      expect(template.task).toBe('depth');
      expect(template.depth).toEqual({ height: 640, width: 640 });
    }
  });

  it.skipIf(!hasFixture)(
    'parses an official .pt and compiles its graph',
    async () => {
      const raw = readFileSync(fixture!);
      const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
      const info = inspectPtCheckpoint(buffer, path.basename(fixture!));
      expect(info.templateId).toBe('yolov8n');
      expect(info.numClasses).toBe(80);
      expect(info.stateDict.size).toBeGreaterThan(100);
      expect(info.stateDict.get('model.0.conv.weight')?.length).toBe(16 * 3 * 3 * 3);

      const originalFetch = globalThis.fetch;
      globalThis.fetch = (async (url: string | URL | Request) => {
        const name = String(url).split('/').pop() ?? '';
        return new Response(readFileSync(path.join(process.cwd(), 'public/engine/templates', name)), { status: 200 });
      }) as typeof fetch;
      try {
        const compiled = await importPtCheckpoint(buffer, path.basename(fixture!));
        expect(compiled.graph.modelId).toContain('yolov8n');
        expect(compiled.graph.initializers.length).toBeGreaterThan(100);
        expect(compiled.weights.byteLength).toBe(compiled.graph.weightBytes);
      } finally {
        globalThis.fetch = originalFetch;
      }
    },
    120_000,
  );

  it('folds BatchNorm with the module epsilon, defaulting to 1e-3', () => {
    const state = {
      'model.0.conv.weight': [2],
      'model.0.bn.weight': [3],
      'model.0.bn.bias': [0],
      'model.0.bn.running_mean': [0],
      'model.0.bn.running_var': [1],
    };
    const tight = fuseBatchNorm('model.0.conv.weight', null, checkpointInfo(state, [['model.0.bn', 1e-5]]));
    expect(tight.weight[0]).toBeCloseTo((2 * 3) / Math.sqrt(1 + 1e-5), 6);
    expect(tight.bias[0]).toBeCloseTo(0, 6);

    // No recorded epsilon keeps the Ultralytics default, so existing
    // checkpoints fold exactly as before.
    const fallback = fuseBatchNorm('model.0.conv.weight', null, checkpointInfo(state));
    expect(fallback.weight[0]).toBeCloseTo((2 * 3) / Math.sqrt(1 + 1e-3), 6);
    const explicit = fuseBatchNorm('model.0.conv.weight', null, checkpointInfo(state, [['model.0.bn', 1e-3]]));
    expect(explicit.weight[0]).toBe(fallback.weight[0]);
  });

  it.skipIf(!hasCls)('reads the classification checkpoint BatchNorm epsilon from each module', () => {
    const info = inspectPtCheckpoint(readCheckpoint(clsFixture), 'yolo11n-cls.pt');
    expect(info.templateId).toBe('yolo11n-cls');
    expect(info.bnEps.size).toBeGreaterThan(0);
    expect(new Set(info.bnEps.values())).toEqual(new Set([1e-5]));
  });

  it.skipIf(!hasFixture)('keeps the 1e-3 epsilon of the detection checkpoints', () => {
    const info = inspectPtCheckpoint(readCheckpoint(fixture), 'yolov8n.pt');
    expect(info.bnEps.size).toBeGreaterThan(0);
    expect(new Set(info.bnEps.values())).toEqual(new Set([1e-3]));
  });

  it.skipIf(!hasPose)('accepts the official pose checkpoint', () => {
    const info = inspectPtCheckpoint(readCheckpoint(poseFixture), 'yolo11n-pose.pt');
    expect(info.templateId).toBe('yolo11n-pose');
    expect(info.task).toBe('pose');
    expect(info.numClasses).toBe(1);
    expect(info.keypoints).toEqual({ count: 17, dims: 3 });
  });

  it.skipIf(!hasDepth)('accepts the official depth checkpoint', () => {
    const info = inspectPtCheckpoint(readCheckpoint(depthFixture), 'yolo26n-depth.pt');
    expect(info.templateId).toBe('yolo26n-depth');
    expect(info.task).toBe('depth');
    expect(info.numClasses).toBe(1);
  });

  it.skipIf(!hasS)(
    'prefers the checkpoint YAML over a misleading file name',
    async () => {
      const buffer = readCheckpoint(sFixture);
      const info = inspectPtCheckpoint(buffer, 'yolo11n.pt');
      expect(info.templateId).toBe('yolo11s');
      expect(info.size).toBe('s');
      const restore = stubTemplateFetch();
      try {
        const compiled = await importPtCheckpoint(buffer, 'yolo11n.pt');
        expect(compiled.graph.size).toBe('s');
        expect(compiled.graph.family).toBe('v11');
      } finally {
        restore();
      }
    },
    120_000,
  );

  it.skipIf(!hasSeg)(
    'imports learned segmentation proto weights instead of baking them',
    async () => {
      const buffer = readCheckpoint(segFixture);
      const info = inspectPtCheckpoint(buffer, 'yolo11n-seg.pt');
      const expected = info.stateDict.get('model.23.proto.upsample.weight');
      expect(expected).toBeDefined();
      const restore = stubTemplateFetch();
      try {
        const compiled = await importPtCheckpoint(buffer, 'yolo11n-seg.pt');
        const initializer = compiled.graph.initializers.find(
          (entry) => entry.name === 'model.23.proto.upsample.weight',
        );
        expect(initializer?.trainable).toBe(true);
        if (!initializer || !expected) throw new Error('The segmentation proto weights were not imported.');
        const values = new Float32Array(compiled.weights, initializer.offset, initializer.length);
        expect(Array.from(values)).toEqual(Array.from(expected));
      } finally {
        restore();
      }
    },
    120_000,
  );

  it('rejects a non-ZIP file with the specific message', () => {
    const bytes = new TextEncoder().encode('not a checkpoint');
    expect(() => inspectPtCheckpoint(bytes.slice().buffer, 'yolo11n.pt')).toThrow(
      'This is not a ZIP-based PyTorch .pt checkpoint.',
    );
  });

  it('wraps a truncated zip into the corrupt-checkpoint error', () => {
    const bytes = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0x00, 0x00]);
    expect(() => inspectPtCheckpoint(bytes.buffer, 'yolo11n.pt')).toThrow('This .pt file is corrupt or truncated.');
  });
});
