import React from 'react';

/** 05 Wide Counter master mark path in 64x64 coordinate space. */
export const WIDE_COUNTER_MARK_PATH =
  'M4 56 L39 26 H47 V28.57 L15 56 H4 Z M52 14.86 L60 8 V56 H52 V46 H31.67 L38.67 40 H52 V14.86 Z';

/** OA Display "OPEN" path (2.5u letter gap), placed at translate(4, 15) scale(0.625). */
const OPEN_DISPLAY_PATH =
  'M0.0 0 H14.5 L17.0 2.5 V16 H2.5 L0.0 13.5 V0 Z M5.0 3 H12.0 V13 H5.0 V3 Z ' +
  'M19.5 0 H34.0 L36.5 2.5 V10 H24.5 V16 H22.0 L19.5 13.5 V0 Z M24.5 3 H31.5 V7 H24.5 V3 Z ' +
  'M39.0 0 H54.0 L51.0 3 H44.0 V6.5 H52.0 V9.5 H44.0 V13 H54.0 L51.0 16 H41.5 L39.0 13.5 V0 Z ' +
  'M59.0 16 L56.5 13.5 V0 H61.5 L68.5 10 V0 H71.0 L73.5 2.5 V16 H68.5 L61.5 6 V16 H59.0 Z';

/** OA Display "madeus" path (lockup ascender 9.6u), placed at translate(64, 46) scale(0.625). */
const MADEUS_DISPLAY_PATH =
  'M2.5 16 L0 13.5 V0 H22.5 L25 2.5 V16 H20 V3 H15 V16 H10 V3 H5 V16 H2.5 Z ' +
  'M28 0 H42.5 L45 2.5 V16 H30.5 L28 13.5 V6 H40 V3 H28 V0 Z M33 9 H40 V13 H33 V9 Z ' +
  'M48 0 H60 V-5.3143 L65 -9.6000 V16 H50.5 L48 13.5 V0 Z M53 3 H60 V13 H53 V3 Z ' +
  'M68 0 H82.5 L85 2.5 V9.5 H73 V13 H85 L82 16 H70.5 L68 13.5 V0 Z M73 3 H80 V6.5 H73 V3 Z ' +
  'M88 0 H93 V13 H100 V0 H105 V16 H90.5 L88 13.5 V0 Z ' +
  'M108 0 H125 L122 3 H113 V6.5 H122.5 L125 9 V16 H108 L111 13 H120 V9.5 H108 V0 Z';

interface MarkProps {
  className?: string;
  showDockAccent?: boolean;
  markColor?: string;
  accentColor?: string;
  title?: string;
}

/** Standalone 64x64 05 Wide Counter mark for compact UI badges (< 28px) and icons. */
export const OpenAmadeusMark: React.FC<MarkProps> = ({
  className = 'w-6 h-6',
  showDockAccent = false,
  markColor = '#F4F0E8',
  accentColor = '#FFB000',
  title,
}) => (
  <svg
    viewBox="0 0 64 64"
    fill="none"
    className={className}
    role={title ? 'img' : undefined}
    aria-label={title}
    aria-hidden={title ? undefined : true}
  >
    <path d={WIDE_COUNTER_MARK_PATH} fill={markColor} />
    {showDockAccent && <rect x="39" y="21" width="11" height="4" fill={accentColor} />}
  </svg>
);

interface LockupProps {
  className?: string;
  variant?: 'color' | 'mono';
  /** Tight viewBox crops the outer 8u/4u clear-space margins for compact UI bars. */
  tight?: boolean;
  title?: string;
}

/** Joined OPEN + A (05 Wide Counter) + madeus horizontal lockup (146x64 or tight 138.2x48 viewBox). */
export const OpenAmadeusLockup: React.FC<LockupProps> = ({
  className = 'h-8 w-auto',
  variant = 'color',
  tight = false,
  title,
}) => {
  const mainFill = variant === 'mono' ? 'currentColor' : '#F4F0E8';
  const openFill = variant === 'mono' ? 'currentColor' : '#FFB000';
  return (
    <svg
      viewBox={tight ? '4 8 138.2 48' : '0 0 146 64'}
      fill="none"
      className={className}
      role={title ? 'img' : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
    >
      <path d={WIDE_COUNTER_MARK_PATH} fill={mainFill} />
      <path
        d={OPEN_DISPLAY_PATH}
        transform="translate(4, 15) scale(0.625)"
        fill={openFill}
        fillRule="evenodd"
        clipRule="evenodd"
      />
      <path
        d={MADEUS_DISPLAY_PATH}
        transform="translate(64, 46) scale(0.625)"
        fill={mainFill}
        fillRule="evenodd"
        clipRule="evenodd"
      />
    </svg>
  );
};
