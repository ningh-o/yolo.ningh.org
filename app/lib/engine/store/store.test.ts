import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import type { CompiledModelMeta } from '../export/local-model';
import { resetEngineData } from './index';

const model: CompiledModelMeta = {
  id: 'local_1',
  name: 'Uploaded detector',
  sourceName: 'yolov8n.pt',
  source: 'pt',
  modelId: 'yolov8n',
  labels: ['a', 'b'],
  task: 'detect',
  inputSize: 640,
  decoder: 'yolov8',
  bytes: 4,
  createdAt: 5,
};

beforeEach(async () => {
  await resetEngineData();
});

describe('compiled LiteRT models', () => {
  it('creates exactly the compiled-model stores on a fresh database', async () => {
    const { getEngineDb } = await import('./index');
    const db = await getEngineDb();
    expect(Array.from(db.objectStoreNames).sort()).toEqual(['compiledBytes', 'compiledModels']);
  });

  it('stores artifact metadata and bytes together', async () => {
    const { createCompiledModel, deleteCompiledModel, getCompiledModel, getCompiledModelBytes, listCompiledModels } =
      await import('./index');
    await createCompiledModel(model, new Uint8Array([1, 2, 3, 4]).buffer);
    expect(await listCompiledModels()).toMatchObject([{ id: model.id, labels: ['a', 'b'], task: 'detect' }]);
    expect(await getCompiledModel(model.id)).toMatchObject({ inputSize: 640, bytes: 4 });
    expect(Array.from(new Uint8Array((await getCompiledModelBytes(model.id))!))).toEqual([1, 2, 3, 4]);
    await deleteCompiledModel(model.id);
    expect(await getCompiledModel(model.id)).toBeUndefined();
    expect(await getCompiledModelBytes(model.id)).toBeUndefined();
  });

  it('clears compiled artifacts on a reset', async () => {
    const { createCompiledModel, listCompiledModels } = await import('./index');
    await createCompiledModel({ ...model, id: 'local_2', bytes: 2 }, new Uint8Array([9, 9]).buffer);
    expect(await listCompiledModels()).toHaveLength(1);
    await resetEngineData();
    expect(await listCompiledModels()).toHaveLength(0);
  });
});
