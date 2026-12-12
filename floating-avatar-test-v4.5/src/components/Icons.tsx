// src/components/Icons.tsx
//
// Inline stroke icons replacing the bare emoji (🎤 💬 ⚙ 📝) in the chat bar and
// shell header. Emoji render at the mercy of the system font, can't inherit
// hover/disabled color, and sit inconsistently on the baseline — all of which
// shows once the controls are glass.
//
// Deliberately hand-rolled SVG rather than an icon package: the project carries
// a standing "no new npm packages" constraint, and these are five glyphs.
// `stroke="currentColor"` means every icon inherits its button's color state
// (hover, :disabled opacity, recording accent) with no extra CSS.
//
// Presentational only — no IPC, no state. Each is aria-hidden; the accessible
// name lives on the parent <button>'s aria-label.
import React from 'react';

type IconProps = { size?: number; className?: string };

const base = (size: number, className?: string) => ({
  width: size,
  height: size,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.75,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  focusable: 'false' as const,
  className,
});

export const MicIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)}>
    <rect x="9" y="2" width="6" height="12" rx="3" />
    <path d="M5 11a7 7 0 0 0 14 0" />
    <line x1="12" y1="18" x2="12" y2="22" />
  </svg>
);

// Shown while a capture is in flight — a filled square reads as "stop" at 16px
// far better than a second microphone variant.
export const StopIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)} fill="currentColor" stroke="none">
    <rect x="6" y="6" width="12" height="12" rx="2.5" />
  </svg>
);

export const SendIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)}>
    <path d="M4 12 20 4l-3.2 16-4.6-6.2z" />
    <path d="M12.2 13.8 20 4" />
  </svg>
);

// Sliders rather than a gear: a gear's teeth turn to mush below ~20px, sliders
// stay legible at 16.
export const SettingsIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)}>
    <line x1="4" y1="7" x2="20" y2="7" />
    <line x1="4" y1="12" x2="20" y2="12" />
    <line x1="4" y1="17" x2="20" y2="17" />
    <circle cx="9" cy="7" r="2" fill="currentColor" stroke="none" />
    <circle cx="15" cy="12" r="2" fill="currentColor" stroke="none" />
    <circle cx="8" cy="17" r="2" fill="currentColor" stroke="none" />
  </svg>
);

export const SkillIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)}>
    <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
    <path d="M14 3v5h5" />
    <line x1="9" y1="13" x2="15" y2="13" />
    <line x1="9" y1="17" x2="13" y2="17" />
  </svg>
);

export const CloseIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg {...base(size, className)}>
    <line x1="6" y1="6" x2="18" y2="18" />
    <line x1="18" y1="6" x2="6" y2="18" />
  </svg>
);
