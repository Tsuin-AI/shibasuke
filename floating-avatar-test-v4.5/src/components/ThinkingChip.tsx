// src/components/ThinkingChip.tsx
//
// The "thinking" state indicator. Replaces the rotating ring that used to
// orbit the avatar: an abstract spinner tells you something is happening but
// not what, and against the avatar it read as background noise rather than
// status. A labelled chip says it in words.
//
// The dots animate; the word does not. Under prefers-reduced-motion the dots
// go static and the label still reads "Thinking…", so the state survives with
// no motion at all.
import React from 'react';

const ThinkingChip: React.FC = () => (
  <div className="thinking-chip" aria-hidden="true">
    <span className="thinking-chip__label">Thinking</span>
    <span className="thinking-chip__dots">
      <span className="thinking-chip__dot" />
      <span className="thinking-chip__dot" />
      <span className="thinking-chip__dot" />
    </span>
  </div>
);

export default ThinkingChip;
