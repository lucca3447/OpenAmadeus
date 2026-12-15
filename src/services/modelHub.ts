import type { ModelHubItem, ModelHubJobEvent } from './backendService.ts';
import { formatMb } from './systemDoctor.ts';

export type ModelHubFilter = 'tts' | 'stt' | 'all';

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
