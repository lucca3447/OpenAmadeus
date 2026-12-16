import React from 'react';

interface EngravedToggleRowProps {
  label: string;
  description?: React.ReactNode;
  active: boolean;
  onChange: (next: boolean) => void;
  onLabel?: string;
  offLabel?: string;
  className?: string;
}

export const EngravedToggleRow: React.FC<EngravedToggleRowProps> = ({
  label,
  description,
  active,
  onChange,
  onLabel = 'ON',
  offLabel = 'OFF',
  className = 'space-y-1.5 pt-2',
}) => (
  <div className={className}>
    <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1">
      <span className="engraved-label">{label}</span>
      <div className="dotted-leader hidden sm:block min-w-[16px]" />
      <div className="flex flex-wrap items-center gap-1.5 sm:gap-2 shrink-0 max-w-full">
        <button
          type="button"
          className="engraved-toggle"
          data-active={active}
          onClick={() => onChange(true)}
        >
          {onLabel}
        </button>
        <span className="text-zinc-600 font-serif">/</span>
        <button
          type="button"
          className="engraved-toggle"
          data-active={!active}
          onClick={() => onChange(false)}
        >
          {offLabel}
        </button>
      </div>
    </div>
    {description && (
      <p className="text-[11px] text-zinc-400 font-sans">{description}</p>
    )}
  </div>
);
