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

export function stripSpeechMarkdownAndBold(rawText: string): string {
  let text = rawText || '';
  text = text.replace(/<!--[\s\S]*?(?:-->|-+>|>+|$)/gi, '');
  text = text.replace(/\*\*([^*]+)\*\*/g, '$1');
  text = text.replace(/\*[^*]+\*/g, '');
  text = text.replace(/[:;]-?[)(DPpOdD]/g, '');
  text = text.replace(/^(?:claro[,. ]+)?aqui vai um sorriso para voc[eê][.,! ]*/i, 'Um sorriso? Se você faz tanta questão... ');
  text = text.replace(/^(?:aqui est[aá] o meu sorriso|aqui vai o meu sorriso)[.,!:]*/i, '');
  text = text.replace(/```[\s\S]*?(?:```|$)/g, '');
  text = text.replace(/`.*?`/g, '');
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
  text = text.replace(/<(think|thought|reasoning|reflection|internal|scratchpad)>[\s\S]*?<\/\1>/gi, '');
  text = text.replace(/<(think|thought|reasoning|reflection|internal|scratchpad)>[\s\S]*$/gi, '');
  text = text.replace(/\*{0,2}(?:thinking(?:\s+process)?|racioc[íi]nio|pensamento):\*{0,2}[\s\S]*?\n\n/gi, '');
  if (isScratchpadFn && isScratchpadFn(text)) {
    return '';
  }
  return text.trim();
}
