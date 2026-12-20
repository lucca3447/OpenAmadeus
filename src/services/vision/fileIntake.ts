import { estimateTextTokens, redactSecretsClient } from './secretRedactor.ts';
import {
  CapturedFrame,
  estimateImageTokens,
  TextAttachmentItem,
  VISION_QUALITY_PRESETS,
  VisionQualityPreset,
  VisionSourceKind,
} from './types.ts';

const CODE_EXTENSIONS = new Set([
  'py', 'ts', 'tsx', 'js', 'jsx', 'mjs', 'cjs', 'rs', 'go', 'java', 'kt', 'cs',
  'c', 'h', 'cpp', 'hpp', 'html', 'css', 'scss', 'sql', 'sh', 'ps1', 'yaml', 'yml', 'toml', 'json', 'xml',
]);

const TEXT_EXTENSIONS = new Set(['txt', 'md', 'csv', 'log', 'ini', 'cfg', 'env']);

const DOCUMENT_EXTENSIONS = new Set(['pdf', 'docx', 'pptx', 'xlsx', 'odt', 'ods', 'odp', 'epub', 'rtf']);
const DOCUMENT_MIMES = new Set([
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  'application/vnd.oasis.opendocument.text',
  'application/vnd.oasis.opendocument.spreadsheet',
  'application/vnd.oasis.opendocument.presentation',
  'application/epub+zip',
  'application/rtf',
  'text/rtf',
]);

const MAX_CLIENT_TEXT_CHARS = 12_000;
const makeAttId = (prefix: string) => `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

export interface PdfExtractionResult {
  ok: boolean;
  name: string;
  text: string;
  totalPages: number;
  pagesRead: number;
  truncated: boolean;
  redactedCount: number;
  chars: number;
}

export function compressImageFile(
  file: Blob,
  preset: VisionQualityPreset,
  source: VisionSourceKind,
  label?: string
): Promise<CapturedFrame> {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const spec = VISION_QUALITY_PRESETS[preset].file;
        const scale = img.naturalWidth > spec.maxWidth ? spec.maxWidth / img.naturalWidth : 1;
        const targetW = Math.max(1, Math.round(img.naturalWidth * scale));
        const targetH = Math.max(1, Math.round(img.naturalHeight * scale));
        const canvas = document.createElement('canvas');
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D context unavailable.');
        ctx.drawImage(img, 0, 0, targetW, targetH);
        const mimeType = 'image/jpeg' as const;
        const dataUrl = canvas.toDataURL(mimeType, spec.quality);
        const commaIdx = dataUrl.indexOf(',');
        const b64Len = commaIdx >= 0 ? dataUrl.length - commaIdx - 1 : dataUrl.length;
        resolve({
          id: makeAttId(source),
          dataUrl,
          mimeType,
          source,
          width: targetW,
          height: targetH,
          byteEstimate: Math.round((b64Len * 3) / 4),
          estimatedTokens: estimateImageTokens(targetW, targetH),
          label: label || (file instanceof File ? file.name : undefined),
          capturedAt: Date.now(),
        });
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error('Failed to decode image file.'));
    };
    img.src = objectUrl;
  });
}

export async function intakeAttachmentFile(
  file: File,
  opts: {
    preset: VisionQualityPreset;
    redactSecrets: boolean;
    source?: VisionSourceKind;
    extractPdf?: (pdfFile: File, redact: boolean) => Promise<PdfExtractionResult>;
    extractDocument?: (docFile: File, redact: boolean) => Promise<PdfExtractionResult>;
  }
): Promise<{ image?: CapturedFrame; textFile?: TextAttachmentItem }> {
  const mime = (file.type || '').toLowerCase();
  const ext = (file.name.split('.').pop() || '').toLowerCase();

  if (mime.startsWith('image/') || ['png', 'jpg', 'jpeg', 'webp'].includes(ext)) {
    const frame = await compressImageFile(file, opts.preset, opts.source || 'file', file.name);
    return { image: frame };
  }

  if (DOCUMENT_MIMES.has(mime) || DOCUMENT_EXTENSIONS.has(ext)) {
    const extractor = opts.extractDocument ?? opts.extractPdf;
    if (!extractor) {
      throw new Error(`Document extractor unavailable for: ${file.name}`);
    }
    const res = await extractor(file, opts.redactSecrets);
    return {
      textFile: {
        id: makeAttId(ext === 'pdf' ? 'pdf' : 'doc'),
        name: res.name || file.name,
        content: res.text,
        kind: ext === 'pdf' ? 'pdf' : 'text',
        redactedCount: res.redactedCount,
        truncated: res.truncated,
        estimatedTokens: estimateTextTokens(res.text),
      },
    };
  }

  if (mime.startsWith('text/') || CODE_EXTENSIONS.has(ext) || TEXT_EXTENSIONS.has(ext)) {
    const raw = await file.text();
    const truncated = raw.length > MAX_CLIENT_TEXT_CHARS;
    const bounded = truncated ? raw.slice(0, MAX_CLIENT_TEXT_CHARS) : raw;
    const { text, redactedCount } = opts.redactSecrets
      ? redactSecretsClient(bounded)
      : { text: bounded, redactedCount: 0 };
    return {
      textFile: {
        id: makeAttId('file'),
        name: file.name,
        content: text,
        kind: CODE_EXTENSIONS.has(ext) ? 'code' : 'text',
        redactedCount,
        truncated,
        estimatedTokens: estimateTextTokens(text),
      },
    };
  }

  throw new Error(`Unsupported file type: ${file.name}`);
}
