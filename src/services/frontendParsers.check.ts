// Self-check: node --experimental-strip-types src/services/frontendParsers.check.ts
import assert from 'node:assert/strict';
import {
  splitSseBlocks,
  parseSseJsonBlock,
  normalizeInlineCodeForSpeech,
  stripSpeechMarkdownAndBold,
  stripThinkingTagsText,
  getUniqueEntityTags,
} from './frontendParsers.ts';
import { normalizeForSpeech } from './speechDsp.ts';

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

// 5. Defense-in-depth: stripSpeechMarkdownAndBold & normalizeForSpeech drop thinking blocks before TTS
const speechCleaned = stripSpeechMarkdownAndBold(
  '<think>raciocínio **interno** secreto</think> **Olá**, operador!'
);
assert.ok(speechCleaned.includes('Olá, operador!'), 'visible speech kept');
assert.ok(!speechCleaned.includes('interno') && !speechCleaned.includes('raciocínio'), 'thinking stripped from speech');
assert.equal(normalizeForSpeech('<reasoning>apenas pensamento interno</reasoning>', 'pt-BR'), '');
assert.equal(normalizeForSpeech('<scratchpad>cortado sem fechar', 'pt-BR'), '');
assert.equal(
  normalizeForSpeech('**Thinking Process:**\n1. Plan reply\n\nOlá, mundo!', 'pt-BR'),
  'Olá, mundo!'
);
assert.equal(
  normalizeForSpeech('thought\nThe user said hi.\n<!--emotion:smile--> Olá, operador!', 'pt-BR'),
  'Olá, operador!'
);
assert.equal(
  normalizeForSpeech('<|channel>thought\nInternal check.\n<channel|>Tudo certo por aqui.', 'pt-BR'),
  'Tudo certo por aqui.'
);
assert.equal(
  normalizeForSpeech('Raciocínio vazado.</thought><!--emotion:neutral--> Resposta visível.', 'pt-BR'),
  'Resposta visível.'
);
assert.deepEqual(
  parseSseJsonBlock('event: thinking\ndata: {"event":"thinking","text":"passo 1"}'),
  { event: 'thinking', text: 'passo 1' }
);
assert.deepEqual(
  parseSseJsonBlock('event: thinking_reset\ndata: {"event":"thinking_reset"}'),
  { event: 'thinking_reset' }
);

// 6. Inline code normalization & non-speakable punctuation guard
assert.equal(normalizeInlineCodeForSpeech('for i in range'), 'for i in range');
assert.equal(normalizeInlineCodeForSpeech('range(10)'), 'range 10');
assert.equal(normalizeInlineCodeForSpeech('const fn = (x) => x?.a ?? {};'), '');
assert.equal(normalizeInlineCodeForSpeech('C:\\Users\\foo\\bar.py'), '');
const inlineSpoken = normalizeForSpeech('Hehe, vai começar um loop agora? `for i in range` ...', 'pt-BR');
assert.ok(inlineSpoken.includes('for i in range'), 'short readable inline code preserved for speech');
assert.equal(normalizeForSpeech('...', 'pt-BR'), '');
assert.equal(normalizeForSpeech('`const x = () => {};` ...', 'pt-BR'), '');

// 7. Italicized song/game/anime titles and emphasis are spoken while roleplay stage actions are dropped
const titlesSpoken = normalizeForSpeech(
  '*sorri de leve* Você está jogando *Hollow Knight*, assistindo *Steins;Gate* e ouvindo *Hacking to the Gate* ou *Smile*? Isso é *realmente* bom! *sighs softly*',
  'pt-BR'
);
assert.ok(titlesSpoken.includes('Hollow Knight'), 'game title preserved');
assert.ok(titlesSpoken.includes('Steins Gate'), 'anime title preserved and phonetically normalized');
assert.ok(titlesSpoken.includes('Hacking to the Gate'), 'song title preserved');
assert.ok(titlesSpoken.includes('Smile'), 'capitalized single-word title preserved');
assert.ok(titlesSpoken.includes('realmente'), 'italic emphasis preserved');
assert.ok(!titlesSpoken.includes('sorri') && !titlesSpoken.includes('sighs'), 'stage directions stripped');

// 8. Mind v2 entityTags deduplication against triggerKeywords and max-6 cap
assert.deepEqual(
  getUniqueEntityTags(
    ['Rust', ' #async ', 'tokio', 'cargo', 'Tokio', '', 'serde', 'sqlx', 'wasm', 'axum', 'extra'],
    ['rust', 'async']
  ),
  ['tokio', 'cargo', 'serde', 'sqlx', 'wasm', 'axum']
);
assert.deepEqual(getUniqueEntityTags(undefined, ['rust']), []);
assert.deepEqual(getUniqueEntityTags(['#Rust'], ['rust']), []);

console.log('frontendParsers: all checks passed');
