import React from 'react';
import { FileCode, FileText, Loader2, ShieldCheck, X } from 'lucide-react';
import type { CapturedFrame, TextAttachmentItem } from '../../services/vision/types';
import { getUiText } from '../../i18n';

export type PreviewableAttachment =
  | { kind: 'image'; item: CapturedFrame }
  | { kind: 'text'; item: TextAttachmentItem };

interface AttachmentTrayProps {
  images: CapturedFrame[];
  textFiles: TextAttachmentItem[];
  isExtracting?: boolean;
  onRemoveImage: (id: string) => void;
  onRemoveTextFile: (id: string) => void;
  onPreview: (target: PreviewableAttachment) => void;
  lang?: string;
}

export const AttachmentTray: React.FC<AttachmentTrayProps> = ({
  images,
  textFiles,
  isExtracting = false,
  onRemoveImage,
  onRemoveTextFile,
  onPreview,
  lang,
}) => {
  if (images.length === 0 && textFiles.length === 0 && !isExtracting) return null;

  const t = getUiText(lang).vision;
  const totalEstTokens =
    images.reduce((acc, i) => acc + i.estimatedTokens, 0) +
    textFiles.reduce((acc, f) => acc + f.estimatedTokens, 0);

  return (
    <div className="flex flex-wrap items-center gap-1.5 pb-2 border-b border-amber-900/30 font-mono">
      {images.map((img) => (
        <div
          key={img.id}
          className="group relative flex items-center gap-1.5 pl-1 pr-1.5 py-1 rounded border border-amber-900/60 bg-black/75 hover:border-orange-400/70 transition-colors"
        >
          <button
            type="button"
            onClick={() => onPreview({ kind: 'image', item: img })}
            className="flex items-center gap-1.5 text-left"
            title={t.previewAttachmentTitle}
          >
            <img
              src={img.dataUrl}
              alt={img.label || img.source}
              className="w-8 h-6 object-cover rounded-sm border border-zinc-700"
            />
            <span className="text-[10px] text-amber-100 max-w-[110px] truncate">
              {img.label || (img.source === 'screen' ? t.screenShort : img.source === 'camera' ? t.cameraShort : 'Image')}
            </span>
          </button>
          <button
            type="button"
            onClick={() => onRemoveImage(img.id)}
            aria-label={t.removeAttachmentTitle}
            className="p-0.5 text-zinc-400 hover:text-rose-400"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      ))}

      {textFiles.map((file) => (
        <div
          key={file.id}
          className="flex items-center gap-1.5 px-2 py-1 rounded border border-amber-900/60 bg-black/75 hover:border-orange-400/70 transition-colors"
        >
          <button
            type="button"
            onClick={() => onPreview({ kind: 'text', item: file })}
            className="flex items-center gap-1.5 text-left"
            title={t.previewAttachmentTitle}
          >
            {file.kind === 'code' ? (
              <FileCode className="w-3.5 h-3.5 text-sky-400 shrink-0" />
            ) : (
              <FileText className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            )}
            <span className="text-[10px] text-amber-100 max-w-[130px] truncate">{file.name}</span>
            {file.redactedCount > 0 && (
              <span
                title={t.secretsRedactedBadge.replace('{n}', String(file.redactedCount))}
                className="inline-flex items-center gap-0.5 px-1 py-0.2 rounded bg-emerald-950/70 border border-emerald-500/40 text-[9px] text-emerald-300"
              >
                <ShieldCheck className="w-2.5 h-2.5" />
                {file.redactedCount}
              </span>
            )}
          </button>
          <button
            type="button"
            onClick={() => onRemoveTextFile(file.id)}
            aria-label={t.removeAttachmentTitle}
            className="p-0.5 text-zinc-400 hover:text-rose-400"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      ))}

      {isExtracting && (
        <div className="flex items-center gap-1.5 px-2 py-1 rounded border border-orange-500/40 bg-orange-950/30 text-[10px] text-orange-300">
          <Loader2 className="w-3 h-3 animate-spin" />
          <span>{t.extractingFileLabel}</span>
        </div>
      )}

      {totalEstTokens > 0 && (
        <span className="ml-auto text-[10px] text-zinc-400 px-1.5 py-0.5 rounded bg-zinc-900/80 border border-zinc-800">
          ~{totalEstTokens >= 1000 ? `${(totalEstTokens / 1000).toFixed(1)}k` : totalEstTokens} tok
        </span>
      )}
    </div>
  );
};
