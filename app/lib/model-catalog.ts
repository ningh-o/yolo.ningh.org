import type { RuntimePresetModel } from '@/lib/types';

/**
 * The runnable presets. Nano and small checkpoints ship as LiteRT `.tflite`
 * graphs; a medium/large/x checkpoint is compiled in the browser from its
 * official `.pt` (see docs/litert.md), because the `.tflite` set is published
 * separately from the site.
 *
 * Parameters/FLOPs are measured from the exact exported graphs in this build;
 * mAP is the COCO val2017 number published by Ultralytics for each family. For
 * YOLO26 that is the with-NMS validation of the one-to-many head this build
 * actually ships — not the end-to-end headline, which is 0.6–0.8 lower.
 */
export const PRESET_MODELS: RuntimePresetModel[] = [
  // YOLOv5u — the anchor-free Ultralytics re-release of YOLOv5.
  {
    id: 'yolov5nu',
    family: 'yolov5',
    label: 'YOLOv5nu',
    size: 'n',
    inputSize: 640,
    decoder: 'yolov8',
    paramsM: 2.65,
    gflops: 7.84,
    map5095: 34.3,
    file: 'yolov5nu.tflite',
    ptUrl: 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5nu.pt',
    license: 'AGPL-3.0',
    note: 'Anchor-free YOLOv5u head. The original anchor-based v5n cannot be loaded by modern Ultralytics runtimes.',
  },
  {
    id: 'yolov5su',
    family: 'yolov5',
    label: 'YOLOv5su',
    size: 's',
    inputSize: 640,
    decoder: 'yolov8',
    paramsM: 9.15,
    gflops: 24.21,
    map5095: 43.0,
    file: 'yolov5su.tflite',
    ptUrl: 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5su.pt',
    license: 'AGPL-3.0',
  },
  {
    id: 'yolov5mu',
    family: 'yolov5',
    label: 'YOLOv5mu',
    size: 'm',
    inputSize: 640,
    decoder: 'yolov8',
    paramsM: 25.11,
    gflops: 64.6,
    map5095: 49.3,
    file: 'yolov5mu.tflite',
    ptUrl: 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5mu.pt',
    license: 'AGPL-3.0',
  },
  {
    id: 'yolov5lu',
    family: 'yolov5',
    label: 'YOLOv5lu',
    size: 'l',
    inputSize: 640,
    decoder: 'yolov8',
    paramsM: 53.23,
    gflops: 135.62,
    map5095: 52.3,
    file: 'yolov5lu.tflite',
    ptUrl: 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5lu.pt',
    license: 'AGPL-3.0',
  },
  {
    id: 'yolov5xu',
    family: 'yolov5',
    label: 'YOLOv5xu',
    size: 'x',
    inputSize: 640,
    decoder: 'yolov8',
    paramsM: 97.28,
    gflops: 247.31,
    map5095: 53.2,
    file: 'yolov5xu.tflite',
    ptUrl: 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov5xu.pt',
    license: 'AGPL-3.0',
  },

  // YOLOv8
  ...(['n', 's', 'm', 'l', 'x'] as const).map((size, index) => {
    const rows = [
      [3.16, 8.86, 37.3],
      [11.17, 28.81, 44.9],
      [25.9, 79.31, 50.2],
      [43.69, 165.73, 52.9],
      [68.23, 258.54, 53.9],
    ] as const;
    const [paramsM, gflops, map5095] = rows[index]!;
    return {
      id: `yolov8${size}`,
      family: 'yolov8' as const,
      label: `YOLOv8${size}`,
      size,
      inputSize: 640,
      decoder: 'yolov8' as const,
      paramsM,
      gflops,
      map5095,
      file: `yolov8${size}.tflite`,
      ptUrl: `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8${size}.pt`,
      license: 'AGPL-3.0',
    };
  }),

  // YOLO11
  ...(['n', 's', 'm', 'l', 'x'] as const).map((size, index) => {
    const rows = [
      [2.62, 6.67, 39.5],
      [9.46, 21.84, 47.0],
      [20.11, 68.64, 51.5],
      [25.37, 87.85, 53.4],
      [56.97, 196.32, 54.7],
    ] as const;
    const [paramsM, gflops, map5095] = rows[index]!;
    return {
      id: `yolo11${size}`,
      family: 'yolo11' as const,
      label: `YOLO11${size}`,
      size,
      inputSize: 640,
      decoder: 'yolov8' as const,
      paramsM,
      gflops,
      map5095,
      file: `yolo11${size}.tflite`,
      ptUrl: `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11${size}.pt`,
      license: 'AGPL-3.0',
    };
  }),

  // YOLO26 — the released model is end-to-end, but this build exports the raw
  // one-to-many head, so NMS stays in the browser like every other family.
  ...(['n', 's', 'm', 'l', 'x'] as const).map((size, index) => {
    const rows = [
      [2.57, 6.24, 40.9],
      [10.01, 23.08, 48.6],
      [21.9, 75.64, 53.1],
      [26.3, 94.16, 55.0],
      [58.99, 210.07, 57.5],
    ] as const;
    const [paramsM, gflops, map5095] = rows[index]!;
    return {
      id: `yolo26${size}`,
      family: 'yolo26' as const,
      label: `YOLO26${size}`,
      size,
      inputSize: 640,
      decoder: 'yolov8' as const,
      paramsM,
      gflops,
      map5095,
      file: `yolo26${size}.tflite`,
      ptUrl: `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26${size}.pt`,
      license: 'AGPL-3.0',
      note: 'This build exports the raw [1, 84, 8400] one-to-many head decoded like YOLOv8, so NMS runs in your browser. mAP is the with-NMS validation; the official end-to-end (no-NMS) mode scores 0.6–0.8 lower.',
    };
  }),
];

export const PRESET_FAMILIES = [
  { id: 'yolov5', label: 'YOLOv5', year: '2020', note: 'Anchor-free v5u checkpoints' },
  { id: 'yolov8', label: 'YOLOv8', year: '2023', note: 'Anchor-free + DFL' },
  { id: 'yolo11', label: 'YOLO11', year: '2024', note: 'C3k2 + C2PSA' },
  { id: 'yolo26', label: 'YOLO26', year: '2026', note: 'End-to-end by design; raw head + browser NMS here' },
] as const;

export const MODEL_SIZES = ['n', 's', 'm', 'l', 'x'] as const;

export function findPreset(id: string): RuntimePresetModel | undefined {
  return PRESET_MODELS.find((model) => model.id === id);
}

export function presetsForFamily(family: RuntimePresetModel['family']): RuntimePresetModel[] {
  return PRESET_MODELS.filter((model) => model.family === family);
}

export function findPresetByFile(file: string): RuntimePresetModel | undefined {
  return PRESET_MODELS.find((model) => model.file === file);
}

export function totalParams(models: RuntimePresetModel[] = PRESET_MODELS): number {
  return models.reduce((sum, model) => sum + model.paramsM, 0);
}
