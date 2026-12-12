import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import {
  createCompiledModel,
  getCachedGraph,
  getCompiledModelBytes,
  listCompiledModels,
  putCachedGraph,
} from '@/lib/engine/store';
import { LANGUAGE_STORAGE_KEY } from '@/lib/i18n';
import { LEARN_PROGRESS_KEY } from '@/lib/learn';
import { PLAYGROUND_MODELS_KEY } from '@/lib/storage';
import { resetAllLocalData } from './reset';

beforeEach(async () => {
  await resetAllLocalData();
  window.localStorage.clear();
});

describe('resetAllLocalData', () => {
  it('clears compiled models, bundled graphs and every localStorage key the app owns', async () => {
    await createCompiledModel(
      {
        id: 'compiled_reset',
        name: 'Uploaded',
        sourceName: 'yolov8n.pt',
        source: 'pt',
        modelId: 'yolov8n',
        labels: ['shape'],
        task: 'detect',
        inputSize: 640,
        decoder: 'yolov8',
        bytes: 8,
        createdAt: 3,
      },
      new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer,
    );
    window.localStorage.setItem(LANGUAGE_STORAGE_KEY, 'zh');
    window.localStorage.setItem(LEARN_PROGRESS_KEY, JSON.stringify({ version: 1, completed: { x: 1 } }));
    window.localStorage.setItem(PLAYGROUND_MODELS_KEY, JSON.stringify({ last: null, perTask: {} }));
    await putCachedGraph('yolo11n', 'a'.repeat(64), new Uint8Array([1, 2]));

    await resetAllLocalData();

    // A compiled `.tflite` is user data too: its metadata and its bytes go.
    expect(await listCompiledModels()).toEqual([]);
    expect(await getCompiledModelBytes('compiled_reset')).toBeUndefined();
    // The bundled graph cache is this browser's copy of build output; a reset
    // means the visitor asked for a clean device, not a browser-cache sweep.
    expect(await getCachedGraph('yolo11n', 'a'.repeat(64), 2)).toBeNull();
    expect(window.localStorage.getItem(LANGUAGE_STORAGE_KEY)).toBeNull();
    expect(window.localStorage.getItem(LEARN_PROGRESS_KEY)).toBeNull();
    expect(window.localStorage.getItem(PLAYGROUND_MODELS_KEY)).toBeNull();
  });
});
