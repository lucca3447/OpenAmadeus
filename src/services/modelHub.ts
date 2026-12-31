import type { ModelHubGpuInfo, ModelHubItem, ModelHubJobEvent } from './backendService.ts';
import { formatMb } from './systemDoctor.ts';

export type ModelHubFilter = 'tts' | 'stt' | 'avatar' | 'vision' | 'memory' | 'all';
export type ModelHubBlockReason = 'no_nvidia_gpu' | 'vram_too_low' | 'low_disk' | null;

const REPAIR_PRESERVED_WEIGHTS_MIN_FREE_MB = 6144;

export function getHubItemMinDiskMb(
  item: Pick<ModelHubItem, 'min_free_mb' | 'size_mb' | 'needs_repair' | 'drift_details'>,
): number {
  if (item.needs_repair && item.drift_details?.weights_present) {
    return REPAIR_PRESERVED_WEIGHTS_MIN_FREE_MB;
  }
  return item.min_free_mb ?? item.size_mb + 150;
}

export function getHubItemBlockReason(
  item: Pick<ModelHubItem, 'requires_gpu' | 'min_vram_mb' | 'min_free_mb' | 'size_mb' | 'installed' | 'needs_repair' | 'drift_details'>,
  gpu: ModelHubGpuInfo | null | undefined,
  freeDiskMb: number | null | undefined,
): ModelHubBlockReason {
  if (item.installed) return null;
  if (item.requires_gpu) {
    if (!gpu?.available) return 'no_nvidia_gpu';
    const minVram = item.min_vram_mb ?? 0;
    if (minVram > 0 && (gpu.vram_total_mb || 0) < minVram) {
      return 'vram_too_low';
    }
  }
  const minFree = getHubItemMinDiskMb(item);
  if (typeof freeDiskMb === 'number' && Number.isFinite(freeDiskMb) && freeDiskMb < minFree) {
    return 'low_disk';
  }
  return null;
}

export function formatHubDriftReasons(
  reasons: string[] | null | undefined,
  labels: Record<string, string>,
): string {
  if (!reasons || reasons.length === 0) return '';
  return reasons.map((r) => labels[r] || r).join(' • ');
}

export function isHubItemLowVramWarning(
  item: Pick<ModelHubItem, 'requires_gpu' | 'min_vram_mb' | 'recommended_vram_mb'>,
  gpu: ModelHubGpuInfo | null | undefined,
): boolean {
  if (!item.requires_gpu || !gpu?.available) return false;
  const vram = gpu.vram_total_mb || 0;
  const minVram = item.min_vram_mb ?? 0;
  const recVram = item.recommended_vram_mb ?? 0;
  return recVram > 0 && vram >= minVram && vram < recVram;
}

export function formatHubVramTooLowDesc(
  template: string,
  vramTotalMb: number | null | undefined,
  minVramMb: number | null | undefined,
  packName: string,
): string {
  return template
    .replace('{vram}', formatMb(vramTotalMb))
    .replace('{min}', formatMb(minVramMb))
    .replace('{name}', packName);
}

export function filterHubItems(items: ModelHubItem[], filter: ModelHubFilter): ModelHubItem[] {
  if (filter === 'all') return items;
  return items.filter((item) => item.tier === filter);
}

export function formatHubEta(etaSeconds: number | null | undefined): string {
  if (etaSeconds == null || !Number.isFinite(etaSeconds) || etaSeconds <= 0) return '';
  const rounded = Math.round(etaSeconds);
  if (rounded < 60) return `${rounded}s`;
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

export function formatHubStageLabel(
  stage: string,
  stageLabels: Record<string, string>,
): string {
  return stageLabels[stage] || stage;
}

export function formatHubProgressLine(
  ev: Pick<ModelHubJobEvent, 'stage' | 'percent' | 'downloaded_mb' | 'total_mb' | 'eta_s'>,
  stageLabels: Record<string, string>,
): string {
  const stageText = formatHubStageLabel(ev.stage, stageLabels);
  const pct = Math.max(0, Math.min(100, Math.round(ev.percent || 0)));
  const parts: string[] = [`${stageText} (${pct}%)`];
  if (ev.total_mb > 0 && ev.downloaded_mb > 0) {
    parts.push(`${formatMb(ev.downloaded_mb)} / ${formatMb(ev.total_mb)}`);
  }
  const eta = formatHubEta(ev.eta_s);
  if (eta && !ev.stage.startsWith('done')) {
    parts.push(`~${eta}`);
  }
  return parts.join(' • ');
}
