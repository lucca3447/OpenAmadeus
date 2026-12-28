import assert from 'node:assert/strict';
import { PT_UI_TEXT } from './pt.ts';
import { EN_UI_TEXT } from './en.ts';
import { JA_UI_TEXT } from './ja.ts';
import { ZH_UI_TEXT } from './zh.ts';
import { EMOTION_LABELS, getBcp47Lang, getUiText, normalizeAppLang } from './index.ts';

function collectLeafPaths(obj: unknown, prefix = ''): Map<string, string> {
  const out = new Map<string, string>();
  if (Array.isArray(obj)) {
    out.set(prefix, `array(${obj.length})`);
    obj.forEach((item, idx) => {
      for (const [k, v] of collectLeafPaths(item, `${prefix}[${idx}]`)) {
        out.set(k, v);
      }
    });
    return out;
  }
  if (obj && typeof obj === 'object') {
    for (const [k, v] of Object.entries(obj)) {
      const next = prefix ? `${prefix}.${k}` : k;
      for (const [ck, cv] of collectLeafPaths(v, next)) {
        out.set(ck, cv);
      }
    }
    return out;
  }
  out.set(prefix, typeof obj);
  if (typeof obj === 'string') {
    assert.ok(obj.trim().length > 0, `Empty i18n string at ${prefix}`);
  }
  return out;
}

const baseline = collectLeafPaths(EN_UI_TEXT);
for (const [code, dict] of [
  ['pt', PT_UI_TEXT],
  ['ja', JA_UI_TEXT],
  ['zh', ZH_UI_TEXT],
] as const) {
  const cur = collectLeafPaths(dict);
  const missing = [...baseline.keys()].filter((k) => !cur.has(k));
  const extra = [...cur.keys()].filter((k) => !baseline.has(k));
  assert.deepEqual(missing, [], `${code}.ts missing keys: ${missing.slice(0, 10).join(', ')}`);
  assert.deepEqual(extra, [], `${code}.ts extra keys: ${extra.slice(0, 10).join(', ')}`);
  for (const [k, typ] of baseline) {
    assert.equal(cur.get(k), typ, `${code}.ts type/shape mismatch at ${k}`);
  }
}

// Emotion labels parity across all 4 languages
const enEmotions = Object.keys(EMOTION_LABELS.en).sort();
for (const lc of ['pt', 'ja', 'zh'] as const) {
  assert.deepEqual(Object.keys(EMOTION_LABELS[lc]).sort(), enEmotions, `EMOTION_LABELS.${lc} mismatch`);
  for (const emo of enEmotions) {
    assert.ok(EMOTION_LABELS[lc][emo as keyof typeof EMOTION_LABELS.en].trim().length > 0);
  }
}

// Language normalization & BCP-47 mapping
assert.equal(normalizeAppLang('zh'), 'zh');
assert.equal(normalizeAppLang('zh-CN'), 'zh');
assert.equal(normalizeAppLang('zh-Hans'), 'zh');
assert.equal(normalizeAppLang('ja-JP'), 'ja');
assert.equal(normalizeAppLang('en-US'), 'en');
assert.equal(normalizeAppLang('pt-BR'), 'pt');
assert.equal(getBcp47Lang('zh'), 'zh-CN');
assert.equal(getBcp47Lang('zh-CN'), 'zh-CN');
assert.equal(getUiText('zh-CN'), ZH_UI_TEXT);

console.log('i18n.check.ts OK');
