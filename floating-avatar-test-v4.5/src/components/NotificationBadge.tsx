// src/components/NotificationBadge.tsx
//
// D-01(b): the default, least-intrusive delivery mode. Renders an
// accent-colored dot with the pending count, opening the response surface
// on click. Renders nothing when count is 0 — no "0" badge is ever shown.
import React from 'react';
import '../design-tokens.css';
import { useT } from '../i18n';

interface NotificationBadgeProps {
  count: number;
  onClick: () => void;
}

const NotificationBadge: React.FC<NotificationBadgeProps> = ({ count, onClick }) => {
  const { t } = useT();
  if (!count || count <= 0) return null;

  const label = t('badgePendingHypotheses').replace('{count}', String(count));
  return (
    <button
      type="button"
      className="notification-badge no-drag"
      aria-label={label}
      title={label}
      onClick={onClick}
    >
      {count}
    </button>
  );
};

export default NotificationBadge;
