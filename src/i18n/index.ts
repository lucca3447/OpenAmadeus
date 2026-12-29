import type { AppLanguage, Emotion } from '../types/amadeus.ts';
import { PT_UI_TEXT } from './pt.ts';
import { EN_UI_TEXT } from './en.ts';
import { JA_UI_TEXT } from './ja.ts';
import { ZH_UI_TEXT } from './zh.ts';

export function normalizeAppLang(lang?: string): AppLanguage {
  const l = (lang || 'pt').toLowerCase().trim();
  if (l.startsWith('en')) return 'en';
  if (l.startsWith('ja') || l.startsWith('jp')) return 'ja';
  if (l.startsWith('zh') || l.startsWith('cn')) return 'zh';
  return 'pt';
}

export function getBcp47Lang(lang?: string): 'pt-BR' | 'en-US' | 'ja-JP' | 'zh-CN' {
  const code = normalizeAppLang(lang);
  if (code === 'en') return 'en-US';
  if (code === 'ja') return 'ja-JP';
  if (code === 'zh') return 'zh-CN';
  return 'pt-BR';
}

export const EMOTION_LABELS: Record<AppLanguage, Record<Emotion, string>> = {
  pt: {
    neutral: 'NEUTRA / ATENTA',
    happy: 'FELIZ / SORRINDO',
    smile: 'SORRISO SUAVE',
    wink: 'PISCADELA',
    annoyed: 'IRRITADA',
    stern: 'SÉRIA / FIRME',
    serious: 'SÉRIA',
    blushing: 'CORADA / TÍMIDA',
    flustered: 'DESCONCERTADA',
    tsundere: 'TSUNDERE / ORGULHOSA',
    thinking: 'PENSATIVA',
    analytical: 'ANALÍTICA / CIENTÍFICA',
    worried: 'PREOCUPADA',
    sad: 'MELANCÓLICA',
    holding_back_tears: 'SEGURANDO LÁGRIMAS',
    surprised: 'SURPRESA',
    disdain: 'DESDÉM / SARCASMO',
    smug: 'CONFIANTE / PRESUNÇOSA',
    look_side: 'OLHAR LATERAL',
    eyes_closed: 'OLHOS FECHADOS',
    puzzled: 'INTRIGADA',
    desperate: 'AFLITA',
  },
  en: {
    neutral: 'NEUTRAL / ATTENTIVE',
    happy: 'HAPPY / SMILING',
    smile: 'GENTLE SMILE',
    wink: 'WINKING',
    annoyed: 'ANNOYED',
    stern: 'STERN / FIRM',
    serious: 'SERIOUS',
    blushing: 'BLUSHING / SHY',
    flustered: 'FLUSTERED',
    tsundere: 'TSUNDERE / PROUD',
    thinking: 'THINKING',
    analytical: 'ANALYTICAL / SCIENTIFIC',
    worried: 'WORRIED',
    sad: 'MELANCHOLIC',
    holding_back_tears: 'HOLDING BACK TEARS',
    surprised: 'SURPRISED',
    disdain: 'DISDAIN / SARCASM',
    smug: 'SMUG / CONFIDENT',
    look_side: 'LOOKING AWAY',
    eyes_closed: 'EYES CLOSED',
    puzzled: 'PUZZLED',
    desperate: 'DISTRESSED',
  },
  ja: {
    neutral: '通常 / 傾聴',
    happy: '笑顔 / 喜び',
    smile: '微笑み',
    wink: 'ウインク',
    annoyed: '苛立ち / 怒り',
    stern: '真剣 / 毅然',
    serious: 'シリアス',
    blushing: '赤面 / 照れ',
    flustered: '動揺 / 焦り',
    tsundere: 'ツンデレ / 強がり',
    thinking: '思案中',
    analytical: '分析 / 科学的考察',
    worried: '心配 / 懸念',
    sad: '憂鬱',
    holding_back_tears: '涙を堪える',
    surprised: '驚き',
    disdain: '呆れ / 皮肉',
    smug: '得意げ / ドヤ顔',
    look_side: '視線を逸らす',
    eyes_closed: '目を閉じる',
    puzzled: '困惑',
    desperate: '切迫',
  },
  zh: {
    neutral: '平静 / 专注',
    happy: '开心 / 欢笑',
    smile: '微笑',
    wink: '眨眼',
    annoyed: '恼火 / 烦躁',
    stern: '严肃 / 坚定',
    serious: '认真',
    blushing: '脸红 / 害羞',
    flustered: '慌乱 / 局促',
    tsundere: '傲娇 / 嘴硬',
    thinking: '思考中',
    analytical: '理性分析',
    worried: '担忧',
    sad: '失落 / 忧郁',
    holding_back_tears: '强忍泪水',
    surprised: '惊讶',
    disdain: '无奈 / 嘲讽',
    smug: '得意 / 自信',
    look_side: '移开视线',
    eyes_closed: '闭目沉思',
    puzzled: '困惑',
    desperate: '焦急',
  },
};

export const UI_TEXT = {
  pt: PT_UI_TEXT,
  en: EN_UI_TEXT,
  ja: JA_UI_TEXT,
  zh: ZH_UI_TEXT,
} as const;

export function getUiText(lang?: string) {
  return UI_TEXT[normalizeAppLang(lang)];
}
