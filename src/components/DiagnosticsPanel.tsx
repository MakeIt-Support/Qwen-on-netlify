import { useCallback, useEffect, useState } from 'react';
import type { DiagnosticsPayload, EngineStatus } from '../types';
import { fetchDiagnostics } from '../lib/api';
import { formatBytes, formatCompact, formatNumber } from '../lib/format';
import { Icon } from './Icon';

interface Props {
  status: EngineStatus | null;
  open: boolean;
  onClose: () => void;
}

export function DiagnosticsPanel({ status, open, onClose }: Props) {
  const [data, setData] = useState<DiagnosticsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchDiagnostics());
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, status?.measuredAt]);

  const feasibility = status?.feasibility;
  const loadLimit = status?.loadLimit;
  const verified = status?.verified ?? false;

  return (
    <>
      {open && <div className="scrim rail-scrim" onClick={onClose} />}
      <aside className={`rail ${open ? 'open' : ''}`}>
        <div className="rail-head">
          <div>
            <span className="eyebrow">engineering</span>
            <h2>Diagnostics</h2>
          </div>
          <div className="rail-actions">
            <button type="button" className="icon-btn" onClick={load} aria-label="Refresh diagnostics" disabled={loading}>
              <Icon name="refresh" size={15} className={loading ? 'spin' : ''} />
            </button>
            <button type="button" className="icon-btn rail-close" onClick={onClose} aria-label="Close diagnostics">
              <Icon name="close" size={15} />
            </button>
          </div>
        </div>

        <div className="rail-scroll">
          <section className={`verdict-card ${verified ? 'ok' : 'blocked'}`}>
            <div className="verdict-top">
              <span className={`dot ${verified ? 'ok' : 'warn'}`} />
              <b>{verified ? 'Verified & loaded' : 'Blocked'}</b>
              <span className="mono">{status?.state ?? 'probing'}</span>
            </div>
            <p>
              {verified
                ? 'Every token is produced by Qwen4-35B-A3B on this host.'
                : 'No model is loaded. The chat endpoint refuses requests instead of returning simulated text.'}
            </p>
            {status && (
              <div className="verdict-meta mono">
                <span>arch {status.architectureMatch ? 'match' : 'mismatch'}</span>
                <span>{status.quantization?.toUpperCase()}</span>
                <span>{status.weights.shardCount} shards</span>
              </div>
            )}
          </section>

          {feasibility && loadLimit && (
            <section className="rail-section">
              <SectionTitle icon="database" label="Memory budget" />
              <BudgetRow
                label="total weights"
                value={feasibility.totalRequiredBytes}
                limit={loadLimit.bundleBytes}
                limitLabel="bundle cap"
              />
              <BudgetRow
                label="resident floor"
                value={feasibility.minimumResidentBytes}
                limit={loadLimit.functionMemoryBytes}
                limitLabel="function cap"
              />
              <BudgetRow
                label="KV cache @1M"
                value={feasibility.kvCacheBytesAtOneMillionTokens}
                limit={loadLimit.functionMemoryBytes}
                limitLabel="function cap"
              />
              <div className="kv-note mono">
                QSA layers keep KV ({formatBytes(feasibility.kvCacheBytesPerToken)}/token); 30 DeltaNet layers keep a fixed state.
              </div>
            </section>
          )}

          <section className="rail-section">
            <SectionTitle icon="activity" label="Runtime" />
            <dl className="stat-list">
              <div>
                <dt>CPU</dt>
                <dd>{status?.host.cpuModel ?? 'unknown'}</dd>
              </div>
              <div>
                <dt>cores</dt>
                <dd className="mono">{status?.host.cpuCount ?? '—'}</dd>
              </div>
              <div>
                <dt>RAM total / free</dt>
                <dd className="mono">
                  {formatBytes(status?.host.totalMemoryBytes)} / {formatBytes(status?.host.freeMemoryBytes)}
                </dd>
              </div>
              <div>
                <dt>process RSS</dt>
                <dd className="mono">{formatBytes(status?.host.processRssBytes)}</dd>
              </div>
              <div>
                <dt>node</dt>
                <dd className="mono">{status?.host.nodeVersion ?? '—'}</dd>
              </div>
              <div>
                <dt>measured</dt>
                <dd className="mono">
                  {status ? new Date(status.measuredAt).toLocaleTimeString() : '—'}
                </dd>
              </div>
            </dl>
          </section>

          <section className="rail-section">
            <SectionTitle icon="layers" label="Expert cache" />
            {status?.cache ? (
              <>
                <div className="mini-grid">
                  <MiniStat label="cached" value={String(status.cache.expert.entries)} />
                  <MiniStat label="hits" value={formatCompact(status.cache.expert.hits)} />
                  <MiniStat label="loads" value={formatCompact(status.cache.expert.loads)} />
                  <MiniStat label="evictions" value={formatCompact(status.cache.expert.evictions)} />
                </div>
                <div className="cache-bar">
                  <div className="meter-track">
                    <div
                      className="meter-fill accent"
                      style={{
                        width: `${Math.min(100, (status.cache.expert.cachedBytes / Math.max(1, status.cache.expert.budgetBytes)) * 100)}%`,
                      }}
                    />
                  </div>
                  <span className="mono">
                    {formatBytes(status.cache.expert.cachedBytes)} / {formatBytes(status.cache.expert.budgetBytes)}
                  </span>
                </div>
              </>
            ) : (
              <p className="rail-muted">
                No cache is allocated: the engine refuses to initialize without a verified checkpoint and a
                resident floor that fits.
              </p>
            )}
          </section>

          <section className="rail-section">
            <SectionTitle icon="cpu" label="Capabilities" />
            <ul className="capability-list">
              {status?.capabilities.map((capability) => (
                <li key={capability.id} title={capability.detail}>
                  <span className={`status-pip ${capability.status}`} />
                  <span className="cap-label">{capability.label}</span>
                  <span className="cap-status mono">
                    {capability.status === 'implemented'
                      ? 'ok'
                      : capability.status === 'implemented-unverified'
                        ? 'unverified'
                        : 'blocked'}
                  </span>
                </li>
              ))}
            </ul>
            {status && (
              <div className="cap-summary mono">
                {status.capabilitySummary.implemented} implemented · {status.capabilitySummary.unverified} unverified ·{' '}
                {status.capabilitySummary.blocked} blocked
              </div>
            )}
          </section>

          <section className="rail-section">
            <SectionTitle icon="shield" label="Deployment checks" />
            {error && <p className="rail-error">{error}</p>}
            <ul className="check-list">
              {(data?.checks ?? []).map((check) => (
                <li key={check.id}>
                  <span className={`check-mark ${check.status}`}>
                    {check.status === 'pass' ? 'PASS' : check.status === 'fail' ? 'FAIL' : 'SKIP'}
                  </span>
                  <div>
                    <b>{check.label}</b>
                    <p>{check.detail}</p>
                  </div>
                </li>
              ))}
              {!data && <li className="rail-muted">Collecting checks…</li>}
            </ul>
          </section>

          {data && (
            <section className="rail-section">
              <SectionTitle icon="database" label="Weight accounting" />
              <div className="accounting">
                {[...data.account.components]
                  .sort((a, b) => b.bytes - a.bytes)
                  .slice(0, 6)
                  .map((component) => (
                    <div key={component.id} className="accounting-row">
                      <div className="accounting-head">
                        <span>{component.label}</span>
                        <span className="mono">{formatBytes(component.bytes, 0)}</span>
                      </div>
                      <div className="meter-track slim">
                        <div
                          className="meter-fill soft"
                          style={{ width: `${(component.bytes / data.account.totalBytes) * 100}%` }}
                        />
                      </div>
                    </div>
                  ))}
              </div>
              <div className="accounting-total mono">
                {formatNumber(data.account.totalParameters)} params · {formatBytes(data.account.totalBytes)}
              </div>
            </section>
          )}

          <section className="rail-section">
            <SectionTitle icon="info" label="Checkpoint" />
            <dl className="stat-list tight">
              <div>
                <dt>path</dt>
                <dd className="mono ellipsis" title={status?.weights.directory}>
                  {status?.weights.directory ?? '—'}
                </dd>
              </div>
              <div>
                <dt>index</dt>
                <dd>{status?.weights.indexPresent ? 'present' : 'missing'}</dd>
              </div>
              <div>
                <dt>tensors</dt>
                <dd className="mono">{status?.weights.tensorCount ?? '—'}</dd>
              </div>
              <div>
                <dt>on disk</dt>
                <dd className="mono">{formatBytes(status?.weights.shardBytes)}</dd>
              </div>
              <div>
                <dt>tokenizer</dt>
                <dd>{status?.weights.tokenizerPresent ? `${formatCompact(status.tokenizer?.vocabSize)} vocab` : 'missing'}</dd>
              </div>
            </dl>
          </section>

          <footer className="rail-foot">
            <span className="mono">pid {data?.pid ?? '—'}</span>
            <span>Qwen4 Native Inference Lab v0.1.0</span>
          </footer>
        </div>
      </aside>
    </>
  );
}

function SectionTitle({ icon, label }: { icon: 'activity' | 'cpu' | 'database' | 'layers' | 'info' | 'shield'; label: string }) {
  return (
    <div className="section-title">
      <Icon name={icon} size={13} />
      <span>{label}</span>
    </div>
  );
}

function BudgetRow({
  label,
  value,
  limit,
  limitLabel,
}: {
  label: string;
  value: number;
  limit: number;
  limitLabel: string;
}) {
  const ratio = value / limit;
  return (
    <div className="budget-row">
      <div className="budget-head">
        <span>{label}</span>
        <span className="mono">
          {formatBytes(value)} <em>vs {formatBytes(limit)} {limitLabel}</em>
        </span>
      </div>
      <div className="meter-track slim">
        <div className={`meter-fill ${ratio > 1 ? 'danger' : 'accent'}`} style={{ width: `${Math.min(100, ratio * 100)}%` }} />
        {ratio > 1 && <div className="meter-limit" style={{ left: `${(1 / ratio) * 100}%` }} />}
      </div>
      <div className={`budget-ratio mono ${ratio > 1 ? 'danger-text' : ''}`}>
        {ratio > 1 ? `${ratio.toFixed(1)}× over limit` : `${(ratio * 100).toFixed(0)}% of limit`}
      </div>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="mini-stat">
      <span>{label}</span>
      <b className="mono">{value}</b>
    </div>
  );
}
