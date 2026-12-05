import type { EngineStatus } from '../types';
import { Icon } from './Icon';

interface Props {
  status: EngineStatus | null;
  onToggleSidebar: () => void;
  onToggleRail: () => void;
  busy: boolean;
}

export function Header({ status, onToggleSidebar, onToggleRail, busy }: Props) {
  const verified = status?.verified ?? false;
  const state = status?.state ?? 'probing';
  return (
    <header className="topbar">
      <button type="button" className="icon-btn mobile-only" onClick={onToggleSidebar} aria-label="Open conversations">
        <Icon name="menu" />
      </button>
      <div className="topbar-title">
        <span className="eyebrow">target model</span>
        <div className="model-line">
          <h1>Qwen4-35B-A3B</h1>
          <span className={`chip ${verified ? 'chip-ok' : 'chip-warn'}`}>
            <span className={`dot ${verified ? 'ok' : 'warn'}`} />
            {verified ? 'loaded' : state === 'blocked' ? 'not loaded' : state}
          </span>
        </div>
      </div>
      <div className="topbar-actions">
        {busy && (
          <span className="chip chip-live">
            <span className="dot live" /> generating
          </span>
        )}
        <span className="topbar-note">no external inference</span>
        <button type="button" className="btn btn-ghost btn-sm rail-toggle" onClick={onToggleRail}>
          <Icon name="activity" size={14} /> diagnostics
        </button>
      </div>
    </header>
  );
}
