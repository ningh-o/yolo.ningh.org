import { describe, expect, it } from 'vitest';
import { taskLabel } from './task-labels';

describe('taskLabel', () => {
  it('uses one learner-facing vocabulary for dataset and graph task ids', () => {
    expect(taskLabel('detect', 'zh')).toBe('检测');
    expect(taskLabel('segment', 'zh')).toBe('实例分割');
    expect(taskLabel('seg', 'zh')).toBe('实例分割');
    expect(taskLabel('classify', 'zh')).toBe('分类');
    expect(taskLabel('cls', 'zh')).toBe('分类');
    expect(taskLabel('semantic', 'zh')).toBe('语义分割');
    expect(taskLabel('sem', 'zh')).toBe('语义分割');
    expect(taskLabel('depth', 'en')).toBe('Depth');
  });
});
