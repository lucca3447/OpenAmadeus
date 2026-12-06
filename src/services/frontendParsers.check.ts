// Self-check: node --experimental-strip-types src/services/frontendParsers.check.ts
import assert from 'node:assert/strict';
import {
  splitSseBlocks,
  parseSseJsonBlock,
  stripSpeechMarkdownAndBold,
  stripThinkingTagsText,
} from './frontendParsers.ts';

// 1. SSE chunking across CRLF / LF boundaries & EOF flush
const first = splitSseBlocks('data: {"event":"meta","emotion":"smile"}\r\n\r\ndata: {"event":"sen');
assert.equal(first.blocks.length, 1);
assert.equal(first.rest, 'data: {"event":"sen');

const second = splitSseBlocks(first.rest + 'tence","text":"Olá."}\r\ndata: {"extra":1}');
assert.equal(second.blocks.length, 0);

const eof = splitSseBlocks(second.rest, true);
assert.equal(eof.blocks.length, 1);
assert.equal(eof.rest, '');

// 2. SSE JSON parsing: valid, multi-line data, heartbeat comment, and malformed JSON resilience
assert.deepEqual(parseSseJsonBlock(first.blocks[0]), { event: 'meta', emotion: 'smile' });
assert.deepEqual(
  parseSseJsonBlock('event: sentence\ndata: {"event":\ndata: "sentence","text":"Ok"}'),
  { event: 'sentence', text: 'Ok' }
);
assert.equal(parseSseJsonBlock(': keepalive heartbeat'), null);
assert.equal(parseSseJsonBlock('data: {broken json'), null);

// 3. Speech cleaning preserves **bold** words, drops *stage* actions, comments, code blocks and links
const cleaned = stripSpeechMarkdownAndBold(
  '<!--emotion:happy--> *sorri* Isso é **muito importante** e veja [este link](https://example.com) ```py\nx = 1\n```.'
);
assert.ok(cleaned.includes('muito importante'), 'bold inner text preserved');
assert.ok(!cleaned.includes('sorri'), 'stage action removed');
assert.ok(!cleaned.includes('emotion:happy'), 'comment removed');
assert.ok(!cleaned.includes('x = 1'), 'code block removed');
assert.ok(cleaned.includes('este link') && !cleaned.includes('https://'), 'link text preserved without URL');

// 4. Thinking tag stripping (closed and unclosed)
assert.equal(
  stripThinkingTagsText('<think>internal <!--emotion:sad--></think>Resposta final.'),
  'Resposta final.'
);
assert.equal(
  stripThinkingTagsText('Texto visível.<thought>cortado sem fechar'),
  'Texto visível.'
);

console.log('frontendParsers: all checks passed');
