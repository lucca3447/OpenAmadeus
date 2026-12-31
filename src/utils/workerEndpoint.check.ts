import assert from 'node:assert/strict';
import { maskWorkerUrlSecrets, parseWorkerEndpointInput } from './workerEndpoint.ts';

// 1. Plain URL without fragment
{
  const res = parseWorkerEndpointInput('  https://abc-123.trycloudflare.com/  ');
  assert.equal(res.url, 'https://abc-123.trycloudflare.com');
  assert.equal(res.token, null);
  assert.equal(res.extractedToken, false);
}

// 2. 1-click Colab URL with #token=...
{
  const res = parseWorkerEndpointInput('https://abc-123.trycloudflare.com/#token=my_secret_token_42');
  assert.equal(res.url, 'https://abc-123.trycloudflare.com');
  assert.equal(res.token, 'my_secret_token_42');
  assert.equal(res.extractedToken, true);
}

// 3. Multi-param fragment with token
{
  const res = parseWorkerEndpointInput('https://worker.openamadeus.tech#mode=gpu&token=tok_999&v=1');
  assert.equal(res.url, 'https://worker.openamadeus.tech');
  assert.equal(res.token, 'tok_999');
  assert.equal(res.extractedToken, true);
}

// 4. Empty or unrelated fragment
{
  const res = parseWorkerEndpointInput('https://worker.openamadeus.tech#section');
  assert.equal(res.url, 'https://worker.openamadeus.tech');
  assert.equal(res.token, null);
  assert.equal(res.extractedToken, false);
}

// 5. Secret masking
{
  assert.equal(
    maskWorkerUrlSecrets('https://x.trycloudflare.com#token=super_secret_123'),
    'https://x.trycloudflare.com#token=[REDACTED]',
  );
  assert.equal(
    maskWorkerUrlSecrets('https://x.trycloudflare.com?token=super_secret_123'),
    'https://x.trycloudflare.com?token=[REDACTED]',
  );
}

console.log('workerEndpoint.check.ts PASS');
