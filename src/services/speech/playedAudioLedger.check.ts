import assert from 'node:assert/strict';
import { PlayedAudioLedger, truncateProportionally } from './playedAudioLedger.ts';

// 1. Complete sentence + proportional mid-sentence cut + unplayed prefetched sentence discarded
const ledger = new PlayedAudioLedger();
ledger.beginTurn('turn_abc123', 'sess_1');
ledger.recordSentenceWindow('turn_abc123', 0, 'Primeira frase completa.', 10.0, 12.0, true);
ledger.recordSentenceWindow('turn_abc123', 1, 'Segunda frase bem longa sendo falada agora.', 12.0, 16.0, false);
ledger.recordSentenceWindow('turn_abc123', 2, 'Terceira frase ainda na fila.', 16.0, 19.0, false);

const snapMid = ledger.snapshotPlayed(14.0); // 50% of sentence 1
assert.ok(snapMid);
assert.equal(snapMid.turnId, 'turn_abc123');
assert.equal(snapMid.spokenSentenceCount, 2);
assert.equal(snapMid.cutAtRatio, 0.5);
assert.ok(snapMid.playedText.startsWith('Primeira frase completa. Segunda frase'));
assert.ok(!snapMid.playedText.includes('Terceira frase'));

// 2. Interrupt before first sentence becomes audible -> empty playedText
const ledger2 = new PlayedAudioLedger();
ledger2.beginTurn('turn_early', 'sess_1');
ledger2.recordSentenceWindow('turn_early', 0, 'Ainda no jitter buffer.', 20.5, 23.0, false);
const snapEarly = ledger2.snapshotPlayed(20.1);
assert.ok(snapEarly);
assert.equal(snapEarly.playedText, '');
assert.equal(snapEarly.spokenSentenceCount, 0);

// 3. Stale turnId writes are ignored; CJK proportional truncation works without spaces
ledger2.recordSentenceWindow('turn_old', 0, 'Ignorado', 1.0, 2.0, true);
assert.equal(ledger2.snapshotPlayed(20.1)?.playedText, '');
assert.equal(truncateProportionally('これはテストの文章です。', 0.5), 'これはテスト');

console.log('playedAudioLedger.check.ts: ALL PASSED');
