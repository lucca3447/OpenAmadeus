import type { FillerReason, ToolExecutionEvent } from '../../types/amadeus.ts';

const BLOCKED_STATUSES = new Set([
  'approval_required',
  'blocked',
  'failed',
  'invalid_args',
  'timeout',
]);

const ALLOWED_REASONS = new Set<FillerReason>([
  'mcp_tool',
  'document_extract',
  'inspect_visual_high',
]);

/**
 * Fail-closed client policy: vocal micro-fillers only play for slow MCP tools
 * or explicit HIGH-resolution `inspect_visual_now` calls (never normal chat or MEDIUM).
 */
export function resolveToolFillerReason(ev: ToolExecutionEvent): FillerReason | null {
  if (!ev || BLOCKED_STATUSES.has(String(ev.status || '').toLowerCase())) {
    return null;
  }

  // Respect explicit backend metadata when present (including explicit null for medium).
  if (ev.filler_reason !== undefined) {
    if (ev.filler_reason && ALLOWED_REASONS.has(ev.filler_reason)) {
      return ev.filler_reason;
    }
    return null;
  }

  if (ev.tool_name === 'inspect_visual_now') {
    const res = String(ev.resolution ?? 'high').trim().toLowerCase();
    return res === 'high' ? 'inspect_visual_high' : null;
  }

  if (ev.server_id && ev.server_id !== 'amadeus_builtin' && ev.server_id !== 'unknown') {
    return 'mcp_tool';
  }

  return null;
}
