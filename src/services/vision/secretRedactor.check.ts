// Self-check: node --experimental-strip-types src/services/vision/secretRedactor.check.ts
import assert from 'node:assert/strict';
import { estimateTextTokens, redactSecretsClient } from './secretRedactor.ts';

const sample = [
  'OPENAI_API_KEY=sk-proj-1234567890abcdefghij',
  'GROQ=gsk_abcdefghijklmnopqrstuvwx',
  'GEMINI=AIzaSyDummyKey123456789012345678',
  'Authorization: Bearer supersecretbearertoken1234567890',
  'DB_PASSWORD=myStrongPassword99!',
  'SAFE_FLAG=false',
].join('\n');

const { text, redactedCount } = redactSecretsClient(sample);
assert.ok(redactedCount >= 5, `expected >=5 redacted, got ${redactedCount}`);
assert.ok(!text.includes('sk-proj-1234567890abcdefghij'));
assert.ok(!text.includes('gsk_abcdefghijklmnopqrstuvwx'));
assert.ok(!text.includes('AIzaSyDummyKey123456789012345678'));
assert.ok(!text.includes('supersecretbearertoken1234567890'));
assert.ok(!text.includes('myStrongPassword99!'));
assert.ok(text.includes('SAFE_FLAG=false'));
assert.equal(estimateTextTokens('abcd1234'), 2);
assert.equal(estimateTextTokens(''), 0);

console.log('secretRedactor: all checks passed');
