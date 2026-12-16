import React from 'react';

interface PlasmaMeterProps {
  label: string;
  displayValue: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (val: number) => void;
}

export const PlasmaMeter: React.FC<PlasmaMeterProps> = ({
  label,
  displayValue,
  min,
  max,
  step,
  value,
  onChange,
}) => {
  const clamped = Math.max(min, Math.min(max, value));
  const pct = Math.round(((clamped - min) / (max - min || 1)) * 100);

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-baseline justify-between gap-1.5">
        <span className="engraved-label">{label}</span>
        <span className="font-mono text-xs text-amber-300">{displayValue}</span>
      </div>
      <div className="bg-black/90 border border-zinc-800 p-1 relative">
        <div className="flex items-center justify-between px-2 py-0.5 text-[10px] font-mono text-zinc-300 tracking-widest uppercase">
          <span>MIN</span>
          <div className="flex-1 mx-3 h-[1px] bg-zinc-700 relative">
            <div className="absolute -top-1 left-1/2 w-[1px] h-2 bg-zinc-500" />
          </div>
          <span>MAX</span>
        </div>
        <div className="plasma-meter-track">
          <div className="plasma-meter-fill transition-all duration-75" style={{ width: `${pct}%` }} />
          <input
            type="range"
            min={min}
            max={max}
            step={step}
            value={value}
            aria-label={label}
            onChange={(e) => onChange(parseFloat(e.target.value))}
            className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10"
          />
        </div>
      </div>
    </div>
  );
};
