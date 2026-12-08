import { describe, expect, it } from 'vitest';
import {
  isResetConfirmationValid,
  RESET_CONFIRM_PHRASE,
  RESET_CONFIRM_PHRASE_ZH,
  storageReport,
} from './storage-report';

describe('storageReport', () => {
  it('handles missing storage', () => {
    const report = storageReport(null);
    expect(report).toMatchObject({
      usage: 0,
      quota: 0,
      percent: 0,
      usedLabel: '0 B',
      quotaLabel: 'unknown quota',
      pressure: 'empty',
    });
  });

  it('formats a healthy estimate', () => {
    const report = storageReport({ usage: 5 * 1024 * 1024, quota: 100 * 1024 * 1024 });
    expect(report.usedLabel).toBe('5.0 MB');
    expect(report.quotaLabel).toBe('100 MB');
    expect(report.percent).toBe(5);
    expect(report.pressure).toBe('comfortable');
  });

  it('rounds the share to one decimal and clamps over-quota usage', () => {
    const report = storageReport({ usage: 999, quota: 1000 });
    expect(report.percent).toBe(99.9);
    expect(report.pressure).toBe('critical');

    const over = storageReport({ usage: 2000, quota: 1000 });
    expect(over.percent).toBe(100);
    expect(over.pressure).toBe('critical');
  });

  it('flags tight storage before it is critical', () => {
    expect(storageReport({ usage: 70, quota: 100 }).pressure).toBe('tight');
    expect(storageReport({ usage: 69, quota: 100 }).pressure).toBe('comfortable');
  });

  it('sanitizes negative and non-finite values', () => {
    const report = storageReport({ usage: -10, quota: Number.NaN });
    expect(report.usage).toBe(0);
    expect(report.quota).toBe(0);
    expect(report.percent).toBe(0);
    expect(report.usedLabel).toBe('0 B');
    expect(report.pressure).toBe('empty');
  });
});

describe('isResetConfirmationValid', () => {
  it('accepts the exact phrase regardless of case and padding', () => {
    expect(isResetConfirmationValid(RESET_CONFIRM_PHRASE)).toBe(true);
    expect(isResetConfirmationValid('  RESET ALL DATA  ')).toBe(true);
  });

  it('accepts the exact Chinese phrase without accepting the English one', () => {
    expect(isResetConfirmationValid(RESET_CONFIRM_PHRASE_ZH, 'zh')).toBe(true);
    expect(isResetConfirmationValid(RESET_CONFIRM_PHRASE, 'zh')).toBe(false);
  });

  it('rejects partial or different phrases', () => {
    expect(isResetConfirmationValid('')).toBe(false);
    expect(isResetConfirmationValid('reset')).toBe(false);
    expect(isResetConfirmationValid('reset all')).toBe(false);
    expect(isResetConfirmationValid(`${RESET_CONFIRM_PHRASE}!`)).toBe(false);
  });
});
