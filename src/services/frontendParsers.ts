export function splitSseBlocks(
  buffer: string,
  final = false
): { blocks: string[]; rest: string } {
  const parts = buffer.split(/\r?\n\r?\n/);
  if (final) {
    return {
      blocks: parts.filter((b) => b.trim().length > 0),
      rest: '',
    };
  }
  const rest = parts.pop() ?? '';
  return {
    blocks: parts.filter((b) => b.trim().length > 0),
    rest,
  };
}

export function parseSseJsonBlock(block: string): Record<string, any> | null {
  const dataLines = block
    .split(/\r?\n/)
    .filter((l) => l.startsWith('data:'))
    .map((l) => l.slice(5).trimStart());
  if (dataLines.length === 0) return null;
  const rawPayload = dataLines.join('\n').trim();
  if (!rawPayload) return null;
  try {
    const parsed = JSON.parse(rawPayload);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, any>) : null;
  } catch {
    return null;
  }
}

const DENSE_CODE_SYNTAX_RE = /:\/\/|[\\/]\S+[\\/]|[{};]|=>|::|&&|\|\||<\/|\/>|==|!=|<=|>=|[$@\\]/;
const TITLE_PUNCT_OR_DIGIT_RE = /[\d:;/@#&+=()]/;
const LOWERCASE_ONLY_STAGE_RE =
  /^(?:pausa|sil[eê]ncio|sorriso|risos|risada|silence|sigh|smile|laugh|blush|chuckle|giggle|smirk|grin|frown|pout|scoff|huff|shrug|nod|wink|blink|stare|glance|cough|yawn|sip|mutter|whisper|pause)$/;
const STAGE_ACTION_RE =
  /^(?:sorri(?:ndo|r)?|suspir(?:a|ando|o)|cora(?:ndo)?|ri(?:ndo|adinha)?|d[aá]\s+(?:uma\s+risad|um\s+sorriso|de\s+ombros)|cruz(?:a|ando)\s+os\s+bra[çc]os|desvi(?:a|ando)\s+o\s+olhar|revir(?:a|ando)\s+os\s+olhos|balan[çc](?:a|ando)\s+a\s+cabe[çc]a|inclin(?:a|ando)\s+a\s+cabe[çc]a|co[çc](?:a|ando)\s+a\s+cabe[çc]a|franz(?:e|indo)\s+a\s+testa|fic(?:a|ando)\s+(?:pensativ[oa]|quiet[oa]|corad[oa]|envergonhad[oa]|brav[oa]|irritad[oa]|emburrad[oa]|surpres[oa]|triste|confus[oa])|olh(?:a|ando)\s+(?:para|pro|pra|de\s+lado|fixamente)|acen(?:a|ando)|pisc(?:a|ando)|buf(?:a|ando)|pigarrei(?:a|ando)|bocej(?:a|ando)|tom(?:a|ando)\s+um\s+gole|beb(?:e|endo)\s+(?:caf[eé]|um\s+gole|[aá]gua)|murmur(?:a|ando)|sussurr(?:a|ando)|encar(?:a|ando)|sighs|sighing|smiles|smiling|blushes|blushing|laughs|laughing|chuckles|chuckling|giggles|giggling|smirks|smirking|grins|grinning|frowns|frowning|pouts|pouting|scoffs|scoffing|huffs|huffing|shrugs|shrugging|nods|nodding|winks|winking|blinks|blinking|stares|staring|glances|glancing|looks?\s+(?:away|up|down|aside)|rolls?\s+(?:her\s+|my\s+)?eyes|cross(?:es|ing)\s+(?:her\s+|my\s+)?arms|tilts?\s+(?:her\s+|my\s+)?head|shakes?\s+(?:her\s+|my\s+)?head|clears?\s+(?:her\s+|my\s+)?throat|coughs|coughing|yawns|yawning|sips|sipping|takes?\s+a\s+sip|mutters|muttering|whispers|whispering|pauses|pausing|微笑む|笑う|ため息|照れる|うなずく|首をかしげる|視線を逸らす|腕を組む|目をそらす|沈黙)(?:\b|$)/i;

/** Returns true only for roleplay stage actions (*sorri*, *sighs softly*), never italicized titles (*Hollow Knight*, *Steins;Gate*). */
export function isStageDirectionText(inner: string): boolean {
  const trimmed = (inner || '').trim();
  if (!trimmed || trimmed.length > 56 || TITLE_PUNCT_OR_DIGIT_RE.test(trimmed)) {
    return false;
  }
  const words = trimmed.split(/\s+/);
  if (words.length >= 2 && words.slice(1).some((w) => /^\p{Lu}/u.test(w))) {
    return false;
  }
  return LOWERCASE_ONLY_STAGE_RE.test(trimmed) || STAGE_ACTION_RE.test(trimmed);
}

/**
 * Keeps short, pronounceable inline code spans (e.g. `for i in range`, `range(10)`)
 * while dropping long or symbol-dense code snippets from speech.
 */
export function normalizeInlineCodeForSpeech(inner: string): string {
  const trimmed = (inner || '').trim();
  if (!trimmed || trimmed.length > 48 || DENSE_CODE_SYNTAX_RE.test(trimmed)) {
    return '';
  }
  const nonSpace = trimmed.replace(/\s+/g, '');
  if (!nonSpace) return '';
  const speakableChars = (nonSpace.match(/[\p{L}\p{N}]/gu) || []).length;
  if (speakableChars === 0 || (nonSpace.length - speakableChars) / nonSpace.length > 0.3) {
    return '';
  }
  return trimmed
    .replace(/[_()[\]:,/\-.]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function stripSpeechMarkdownAndBold(rawText: string): string {
  // Defense in depth: strip any internal thinking blocks before markdown/TTS cleanup.
  let text = stripThinkingTagsText(rawText || '');
  text = text.replace(/<!--[\s\S]*?(?:-->|-+>|>+|$)/gi, '');
  text = text.replace(/\*\*([^*]+)\*\*/g, '$1');
  text = text.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, (_m, inner: string) =>
    isStageDirectionText(inner) ? '' : inner
  );
  text = text.replace(/[:;]-?[)(DPpOdD]/g, '');
  text = text.replace(/^(?:claro[,. ]+)?aqui vai um sorriso para voc[eê][.,! ]*/i, 'Um sorriso? Se você faz tanta questão... ');
  text = text.replace(/^(?:aqui est[aá] o meu sorriso|aqui vai o meu sorriso)[.,!:]*/i, '');
  text = text.replace(/```[\s\S]*?(?:```|$)/g, '');
  text = text.replace(/`([^`\n]+)`/g, (_m, inner: string) => {
    const spoken = normalizeInlineCodeForSpeech(inner);
    return spoken ? ` ${spoken} ` : ' ';
  });
  text = text.replace(/`/g, '');
  text = text.replace(/[*_~#]/g, '');
  text = text.replace(/\[(.*?)\]\(.*?\)/g, '$1');
  text = text.replace(/https?:\/\/\S+/gi, '');
  return text;
}

export function stripThinkingTagsText(
  rawText: string | null | undefined,
  isScratchpadFn?: (text: string) => boolean
): string {
  if (!rawText) return '';
  let text = rawText;
  text = text.replace(/<\|channel>\s*thought\b[\s\S]*?<channel\|>/gi, '');
  text = text.replace(/<\|thought\|>[\s\S]*?<\|\/thought\|>/gi, '');
  text = text.replace(/<(think|thought|reasoning|reflection|internal|scratchpad)(?:\s[^>]*)?>[\s\S]*?<\/\1\s*>/gi, '');
  text = text.replace(/<(think|thought|reasoning|reflection|internal|scratchpad)(?:\s[^>]*)?>[\s\S]*?(?=<!--\s*emotion\s*:|$)/gi, '');
  text = text.replace(/^[\s\S]*?<\/(?:think|thought|reasoning|reflection|internal|scratchpad)\s*>/i, (match) =>
    /<!--\s*emotion\s*:/i.test(match) ? match : ''
  );
  text = text.replace(
    /^\s*(?:thought[ \t]*\r?\n|\*{0,2}(?:thinking(?:\s+process)?|thought(?:\s+process)?|reasoning|racioc[íi]nio|pensamento|思考过程|推理过程)\s*:\*{0,2}[ \t]*\r?\n?|\[(?:SUBTEXTO INTERNO|PRIVATE SUBTEXT BEAT|内部サブテキスト|私密潜台词)\]\s*:[ \t]*)[\s\S]*?(?=<!--\s*(?:emotion|ja)\s*:|\r?\n[ \t]*\r?\n|$)/i,
    ''
  );
  if (isScratchpadFn && isScratchpadFn(text)) {
    return '';
  }
  return text.trim();
}

export function getUniqueEntityTags(
  entityTags?: string[],
  triggerKeywords?: string[],
  maxTags = 6
): string[] {
  if (!Array.isArray(entityTags) || entityTags.length === 0 || maxTags <= 0) return [];
  const seen = new Set(
    (Array.isArray(triggerKeywords) ? triggerKeywords : [])
      .map((kw) => String(kw ?? '').trim().replace(/^#+/, '').toLowerCase())
      .filter(Boolean)
  );
  const out: string[] = [];
  for (const raw of entityTags) {
    if (typeof raw !== 'string') continue;
    const cleaned = raw.trim().replace(/^#+/, '');
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
    if (out.length >= maxTags) break;
  }
  return out;
}
