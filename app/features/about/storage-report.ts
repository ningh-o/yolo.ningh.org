import { formatBytes } from '@/lib/format';
import type { Language } from '@/lib/i18n';

/** The phrase a user must type before the destructive storage reset is enabled. */
export const RESET_CONFIRM_PHRASE = 'reset all data';
export const RESET_CONFIRM_PHRASE_ZH = '删除所有数据';

export function resetConfirmationPhrase(language: Language): string {
  return language === 'zh' ? RESET_CONFIRM_PHRASE_ZH : RESET_CONFIRM_PHRASE;
}

export type StoragePressure = 'empty' | 'comfortable' | 'tight' | 'critical';

export interface StorageReport {
  usage: number;
  quota: number;
  /** Share of the quota in use, 0..100 with one decimal. */
  percent: number;
  usedLabel: string;
  quotaLabel: string;
  pressure: StoragePressure;
}

function safeBytes(value: number | undefined): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return 0;
  return value;
}

export function storageReport(storage: { usage: number; quota: number } | null | undefined): StorageReport {
  const usage = safeBytes(storage?.usage);
  const quota = safeBytes(storage?.quota);
  const percent = quota > 0 ? Math.min(100, Math.max(0, Math.round((usage / quota) * 1000) / 10)) : 0;
  const pressure: StoragePressure =
    usage <= 0 ? 'empty' : percent >= 90 ? 'critical' : percent >= 70 ? 'tight' : 'comfortable';
  return {
    usage,
    quota,
    percent,
    usedLabel: usage > 0 ? formatBytes(usage) : '0 B',
    quotaLabel: quota > 0 ? formatBytes(quota) : 'unknown quota',
    pressure,
  };
}

export function isResetConfirmationValid(input: string, language: Language = 'en'): boolean {
  const phrase = resetConfirmationPhrase(language);
  return language === 'zh' ? input.trim() === phrase : input.trim().toLowerCase() === phrase.toLowerCase();
}
