import assert from 'node:assert/strict';
import { matchWakeWord, parseWakeWordPhrases } from './wakeWord.ts';

const phrases = parseWakeWordPhrases('Amadeus, Kurisu, 紅莉栖, アマデウス');
assert.deepEqual(phrases, ['amadeus', 'kurisu', '紅莉栖', 'アマデウス']);

// Non-matching background chatter is rejected
const miss = matchWakeWord('acho que vou pegar um café agora', phrases);
assert.equal(miss.matched, false);

// Bare wake word -> matched with empty remainder (opens active window)
const bare = matchWakeWord('Ei Amadeus!', phrases);
assert.equal(bare.matched, true);
assert.equal(bare.matchedPhrase, 'amadeus');
assert.equal(bare.remainder, '');

// Leading wake word + command -> strips prefix cleanly
const cmdPt = matchWakeWord('Olá Kurisu, qual é a temperatura hoje?', phrases);
assert.equal(cmdPt.matched, true);
assert.equal(cmdPt.matchedPhrase, 'kurisu');
assert.equal(cmdPt.remainder, 'qual é a temperatura hoje?');

// English & accent-folded
const cmdEn = matchWakeWord('Hey Amadéus: explain quantum tunneling', phrases);
assert.equal(cmdEn.matched, true);
assert.equal(cmdEn.remainder, 'explain quantum tunneling');

// Japanese wake word
const cmdJa = matchWakeWord('ねえ紅莉栖、今日の予定は？', phrases);
assert.equal(cmdJa.matched, true);
assert.equal(cmdJa.matchedPhrase, '紅莉栖');
assert.equal(cmdJa.remainder, '今日の予定は？');

// Mid-sentence mention preserves full sentence
const mid = matchWakeWord('eu estava pensando no projeto amadeus ontem', phrases);
assert.equal(mid.matched, true);
assert.equal(mid.remainder, 'eu estava pensando no projeto amadeus ontem');

console.log('wakeWord.check.ts OK');
