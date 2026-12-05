import type { Blocker, EngineStatus } from '../types';
import { formatBytes } from '../lib/format';
import { Icon } from './Icon';

interface Props {
  status: EngineStatus;
  onInspect: () => void;
}

export function BlockedNotice({ status, onInspect }: Props) {
  const { feasibility, loadLimit } = status;
  return (
    <div className="blocked-notice" role="status">
      <div className="blocked-icon">
        <Icon name="shield" size={18} />
      </div>
      <div className="blocked-body">
        <div className="blocked-heading">
          <strong>Inference blocked by deployment limits</strong>
          <span className="chip chip-danger">no fallback used</span>
        </div>
        <p>
          Qwen4-35B-A3B needs <b>{formatBytes(feasibility.totalRequiredBytes)}</b> of weights (
          {status.quantization?.toUpperCase() ?? 'FP8'}), with a paged-expert resident floor of{' '}
          <b>{formatBytes(feasibility.minimumResidentBytes)}</b>. This Netlify function has{' '}
          <b>{formatBytes(loadLimit.functionMemoryBytes)}</b> of memory and a{' '}
          <b>{formatBytes(loadLimit.bundleBytes)}</b> bundle cap. Nothing is substituted, proxied, or
          simulated.
        </p>
        <div className="blocked-actions">
          <button type="button" className="btn btn-ghost btn-sm" onClick={onInspect}>
            Inspect constraints <Icon name="arrow" size={13} />
          </button>
          <span className="blocked-note">Read docs/FEASIBILITY.md for the full analysis.</span>
        </div>
      </div>
    </div>
  );
}

export function BlockerList({ blockers, compact = false }: { blockers: Blocker[]; compact?: boolean }) {
  if (blockers.length === 0) return null;
  return (
    <ul className={`blocker-list ${compact ? 'compact' : ''}`}>
      {blockers.map((blocker) => (
        <li key={`${blocker.code}-${blocker.title}`}>
          <div className="blocker-head">
            <span className="mono blocker-code">{blocker.code}</span>
            <strong>{blocker.title}</strong>
          </div>
          <p>{blocker.detail}</p>
          {blocker.measuredBytes !== undefined && blocker.limitBytes !== undefined && (
            <div className="blocker-meter">
              <div className="meter-track">
                <div
                  className="meter-fill danger"
                  style={{ width: `${Math.min(100, (blocker.measuredBytes / Math.max(blocker.measuredBytes, blocker.limitBytes)) * 100)}%` }}
                />
                <div
                  className="meter-limit"
                  style={{ left: `${(blocker.limitBytes / Math.max(blocker.measuredBytes, blocker.limitBytes)) * 100}%` }}
                />
              </div>
              <span className="mono">
                {formatBytes(blocker.measuredBytes)} required / {formatBytes(blocker.limitBytes)} limit
              </span>
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}
