/** Trilingual (PT / EN / JA) visual intent detector for Economy / On-Demand capture mode. */

export interface VisualVoiceTriggerMatch {
  wantScreen: boolean;
  wantCamera: boolean;
}

const SCREEN_TRIGGER_RE =
  /(?:\b(?:olha|olhe|olhar|v[eê]|veja|confere|confira|analisa|analise|l[eê]|leia|revisa|revise|comenta|comente)\b.{0,28}\b(?:tela|monitor|c[oó]digo|erro|terminal|bug|janela|site|p[aá]gina|print|post|reddit|meme|coment[aá]rios?|thread|v[ií]deo|imagem|not[ií]cia|isso aqui|isso a[ií]|aqui)\b|\b(?:o que (?:est[aá]|t[aá]) (?:errado|acontecendo) (?:aqui|nesse c[oó]digo|na tela)|o que (?:voc[eê] )?achou (?:disso|desse post|desse meme|desse v[ií]deo|dessa thread|desses coment[aá]rios)|olha isso)\b|\b(?:look at|check|see|read|review|inspect|comment on)\b.{0,24}\b(?:my screen|the screen|this code|this error|my monitor|this window|this page|this bug|this post|this meme|this thread|this video|these comments|reddit)\b|画面(?:を)?見|スクリーン(?:を)?見|このコード(?:を)?見|このエラー(?:を)?見|この投稿(?:を)?見|このコメント(?:を)?見|このスレ(?:を)?見|この動画(?:を)?見)/i;

const CAMERA_TRIGGER_RE =
  /(?:\b(?:olha|olhe|olhar|v[eê]|veja)\b.{0,24}\b(?:pra mim|para mim|minha cara|meu rosto|c[aâ]mera|webcam|isso na minha m[aã]o|o que eu t[oô] segurando)\b|\b(?:t[aá] me vendo|est[aá] me vendo|consegue me ver|t[oô] bonito|estou bonito|como eu t[oô]|o que achou do meu)\b|\b(?:look at me|can you see me|check the camera|on camera|what am i holding|how do i look)\b|カメラ(?:を)?見|私を見て|顔を見て|見えてる)/i;

export function detectVisualVoiceTrigger(text: string): VisualVoiceTriggerMatch {
  const clean = (text || '').trim();
  if (!clean) return { wantScreen: false, wantCamera: false };
  return {
    wantScreen: SCREEN_TRIGGER_RE.test(clean),
    wantCamera: CAMERA_TRIGGER_RE.test(clean),
  };
}
