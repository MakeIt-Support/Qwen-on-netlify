import { useState } from 'react';
import type { Blocker, UiMessage } from '../types';
import { formatBytes, formatMs, formatNumber } from '../lib/format';
import { Icon } from './Icon';
import { Markdown } from './Markdown';

interface Props {
  message: UiMessage;
  modelName: string | null;
  canRegenerate: boolean;
  busy: boolean;
  onRegenerate: () => void;
}

export function MessageView({ message, modelName, canRegenerate, busy, onRegenerate }: Props) {
  const [copied, setCopied] = useState(false);

  if (message.role === 'error') {
    return <ErrorMessage message={message} />;
  }

  if (message.role === 'user') {
    return (
      <article className="message user">
        <div className="avatar user-avatar">you</div>
        <div className="message-body">
          <div className="message-meta">
            <span>You</span>
            <span className="mono">{new Date(message.createdAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
          </div>
          <div className="user-bubble">{message.content}</div>
        </div>
      </article>
    );
  }

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      /* clipboard unavailable */
    }
  };

  const verified = Boolean(message.model);
  const stats = message.stats;

  return (
    <article className="message assistant">
      <div className={`avatar model-avatar ${verified ? 'verified' : ''}`}>Q4</div>
      <div className="message-body">
        <div className="message-meta">
          <span className="model-tag">
            {verified ? modelName ?? message.model : 'Qwen4 engine'}
            {!verified && <span className="tag-muted">unverified</span>}
          </span>
          {message.state === 'streaming' && <span className="streaming-dot" />}
          {message.state === 'stopped' && <span className="chip chip-muted">stopped</span>}
        </div>

        {message.content ? (
          <Markdown content={message.content} />
        ) : message.state === 'streaming' ? (
          <div className="thinking">
            <span />
            <span />
            <span />
            <em>running local forward pass…</em>
          </div>
        ) : null}

        {message.error && (
          <div className="inline-error">
            <Icon name="alert" size={15} />
            <div>
              <strong>{message.error.error.replace(/_/g, ' ')}</strong>
              <p>{message.error.message}</p>
            </div>
          </div>
        )}

        <div className="message-footer">
          <div className="message-actions">
            {message.content && (
              <button type="button" className="ghost-action" onClick={copy}>
                <Icon name={copied ? 'check' : 'copy'} size={13} /> {copied ? 'Copied' : 'Copy'}
              </button>
            )}
            {canRegenerate && (
              <button type="button" className="ghost-action" onClick={onRegenerate} disabled={busy}>
                <Icon name="refresh" size={13} /> Regenerate
              </button>
            )}
          </div>
          {stats && (
            <div className="token-stats mono" title="Measured by the engine on this host">
              <span>{stats.completionTokens} tok</span>
              <span>{stats.tokensPerSecond.toFixed(stats.tokensPerSecond < 10 ? 2 : 1)} tok/s</span>
              <span>ttft {formatMs(stats.timeToFirstTokenMs)}</span>
              <span>{stats.expertLoads} expert loads</span>
              <span>{stats.stopReason}</span>
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

function ErrorMessage({ message }: { message: UiMessage }) {
  const payload = message.error;
  const blockers: Blocker[] = payload?.blockers ?? [];
  const feasibility = payload?.feasibility;
  return (
    <article className="message error-message">
      <div className="avatar error-avatar">!</div>
      <div className="error-panel">
        <div className="error-panel-head">
          <div>
            <span className="eyebrow">request refused</span>
            <h3>No inference was performed</h3>
          </div>
          <span className="chip chip-danger mono">{payload?.error ?? 'ERROR'}</span>
        </div>
        <p className="error-lead">{payload?.message ?? 'The engine could not run.'}</p>

        {feasibility && (
          <div className="error-facts">
            <div>
              <span>required weights</span>
              <b>{formatBytes(feasibility.totalRequiredBytes)}</b>
            </div>
            <div>
              <span>resident floor</span>
              <b>{formatBytes(feasibility.minimumResidentBytes)}</b>
            </div>
            <div>
              <span>function cap</span>
              <b>{formatBytes(feasibility.availableMemoryBytes)}</b>
            </div>
            <div>
              <span>bundle cap</span>
              <b>{formatBytes(feasibility.bundleLimitBytes)}</b>
            </div>
          </div>
        )}

        {blockers.length > 0 && (
          <div className="error-blockers">
            {blockers.slice(0, 4).map((blocker) => (
              <div key={`${blocker.code}-${blocker.title}`} className="error-blocker">
                <div className="error-blocker-head">
                  <span className="mono">{blocker.code}</span>
                  <strong>{blocker.title}</strong>
                </div>
                <p>{blocker.detail}</p>
                {blocker.measuredBytes !== undefined && blocker.limitBytes !== undefined && (
                  <div className="meter-track slim">
                    <div
                      className="meter-fill danger"
                      style={{
                        width: `${Math.min(100, (blocker.measuredBytes / Math.max(blocker.measuredBytes, blocker.limitBytes)) * 100)}%`,
                      }}
                    />
                    <div
                      className="meter-limit"
                      style={{
                        left: `${(blocker.limitBytes / Math.max(blocker.measuredBytes, blocker.limitBytes)) * 100}%`,
                      }}
                    />
                  </div>
                )}
              </div>
            ))}
          </div>
        )}

        <div className="error-next">
          <Icon name="info" size={14} />
          <span>
            The chat interface never falls back to an external API or another model. To attempt real
            inference, run the same engine on a host with the official checkpoint and ≥64 GB RAM —
            see <span className="mono">docs/FEASIBILITY.md</span>.
          </span>
        </div>
        {message.durationMs !== undefined && (
          <div className="error-foot mono">refused in {formatNumber(message.durationMs)} ms · zero tokens generated</div>
        )}
      </div>
    </article>
  );
}
