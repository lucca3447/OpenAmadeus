import assert from 'node:assert/strict';
import { resolveToolFillerReason } from './fillerPolicy.ts';
import type { ToolExecutionEvent } from '../../types/amadeus.ts';

const base: ToolExecutionEvent = {
  tool_name: 'web_search',
  server_id: 'mcp_web',
  mcp_name: 'search',
  risk_level: 'read_only',
  status: 'running',
};

// 1. External MCP read-only running tool -> mcp_tool
assert.equal(resolveToolFillerReason(base), 'mcp_tool');

// 2. Approval required / blocked / failed -> never play filler
for (const status of ['approval_required', 'blocked', 'failed', 'invalid_args', 'timeout'] as const) {
  assert.equal(resolveToolFillerReason({ ...base, status }), null);
}

// 3. inspect_visual_now HIGH (explicit or default) -> inspect_visual_high
assert.equal(
  resolveToolFillerReason({
    ...base,
    tool_name: 'inspect_visual_now',
    server_id: 'amadeus_builtin',
    mcp_name: 'inspect_visual_now',
    resolution: 'high',
  }),
  'inspect_visual_high'
);
assert.equal(
  resolveToolFillerReason({
    ...base,
    tool_name: 'inspect_visual_now',
    server_id: 'amadeus_builtin',
    mcp_name: 'inspect_visual_now',
  }),
  'inspect_visual_high'
);

// 4. inspect_visual_now MEDIUM -> blocked (null)
assert.equal(
  resolveToolFillerReason({
    ...base,
    tool_name: 'inspect_visual_now',
    server_id: 'amadeus_builtin',
    mcp_name: 'inspect_visual_now',
    resolution: 'medium',
  }),
  null
);

// 5. Explicit backend filler_reason=null overrides fallback
assert.equal(
  resolveToolFillerReason({
    ...base,
    filler_reason: null,
  }),
  null
);

// 6. Unknown builtin tool -> null
assert.equal(
  resolveToolFillerReason({
    ...base,
    tool_name: 'other_builtin',
    server_id: 'amadeus_builtin',
  }),
  null
);

console.log('fillerPolicy.check.ts OK');
