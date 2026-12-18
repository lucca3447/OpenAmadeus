import type { SetupDoctorCheck } from './backendService.ts';

export interface DoctorLocaleStrings {
  checkIds: Record<string, string>;
  codes: {
    storage_writable: string;
    storage_not_writable: string;
    storage_low_space: string;
    gpu_detected: string;
    gpu_missing: string;
    offline_voice_ready: string;
    offline_voice_missing: string;
    gpu_runtime_missing: string;
    gpu_runtime_ready: string;
    gpu_runtime_drift: string;
  };
  voiceTiers: Record<string, string>;
}

export function formatMb(mb: number | null | undefined): string {
  if (mb == null || !Number.isFinite(mb) || mb < 0) return '—';
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(1)} GB`;
  }
  return `${Math.round(mb)} MB`;
}

export function formatDoctorCheckLabel(checkId: string, strings: DoctorLocaleStrings): string {
  return strings.checkIds[checkId] || checkId;
}

export function formatDoctorCheckDetail(
  check: SetupDoctorCheck,
  strings: DoctorLocaleStrings,
): string {
  const code = check.code as keyof DoctorLocaleStrings['codes'] | undefined;
  const template = code ? strings.codes[code] : undefined;
  if (!template) return check.detail;

  const params = check.params || {};
  return template.replace(/\{(\w+)\}/g, (_match, key: string) => {
    const val = params[key];
    if (val == null) return '';
    if (key === 'free_mb' || key === 'vram_total_mb') {
      return formatMb(Number(val));
    }
    return String(val);
  });
}

export function formatVoiceTierLabel(tier: string, strings: DoctorLocaleStrings): string {
  return strings.voiceTiers[tier] || tier;
}
