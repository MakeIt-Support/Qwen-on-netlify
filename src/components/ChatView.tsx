import { useEffect, useRef, useState } from 'react';
import type { Conversation, EngineStatus, SamplingSettings } from '../types';
import { formatBytes } from '../lib/format';
import { BlockedNotice } from './BlockedNotice';
import { Composer } from './Composer';
import { Icon } from './Icon';
import { MessageView } from './Message';

interface Props {
  conversation: Conversation | null;
  status: EngineStatus | null;
  busy: boolean;
  settings: SamplingSettings;
  onSettings: (settings: SamplingSettings) => void;
  onSend: (text: string) => void;
  onStop: () => void;
  onRegenerate: () => void;
  onInspect: () => void;
}

export function ChatView({
  conversation,
  status,
  busy,
  settings,
  onSettings,
  onSend,
  onStop,
  onRegenerate,
  onInspect,
}: Props) {
  const [seed, setSeed] = useState('');
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const [pinned, setPinned] = useState(true);

  const messages = conversation?.messages ?? [];
  const lastMessage = messages[messages.length - 1];

  useEffect(() => {
    if (pinned) bottomRef.current?.scrollIntoView({ block: 'end' });
  }, [messages.length, lastMessage?.content, busy, pinned]);

  const onScroll = () => {
    const element = scrollRef.current;
    if (!element) return;
    const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
    setPinned(distance < 140);
  };

  const isEmpty = messages.length === 0;
  const verified = status?.verified ?? false;

  return (
    <section className="chat-column">
      {status && !status.verified && (
        <BlockedNotice status={status} onInspect={onInspect} />
      )}

      <div className="messages" ref={scrollRef} onScroll={onScroll}>
        {isEmpty ? (
          <EmptyState
            status={status}
            onPick={(prompt) => setSeed(prompt)}
          />
        ) : (
          <div className="message-stack">
            {messages.map((message, index) => (
              <MessageView
                key={message.id}
                message={message}
                modelName={status?.modelName ?? null}
                canRegenerate={
                  message.role === 'assistant' &&
                  index === messages.length - 1 &&
                  !busy &&
                  verified
                }
                busy={busy}
                onRegenerate={onRegenerate}
              />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <Composer
        onSend={onSend}
        onStop={onStop}
        busy={busy}
        settings={settings}
        onSettings={onSettings}
        disabledReason={!verified ? 'not-loaded' : null}
        seed={seed}
        onSeedConsumed={() => setSeed('')}
      />
    </section>
  );
}

function EmptyState({ status, onPick }: { status: EngineStatus | null; onPick: (prompt: string) => void }) {
  const prompts = [
    'Why is Qwen4-35B-A3B infeasible on Netlify Functions?',
    'Walk through selective expert loading.',
    'What would it take to run this model locally?',
  ];
  return (
    <div className="empty-state">
      <div className="hero-mark">
        <div className="hero-grid">
          {Array.from({ length: 16 }, (_, index) => (
            <span key={index} style={{ animationDelay: `${index * 70}ms` }} />
          ))}
        </div>
      </div>
      <span className="eyebrow">experiment 004 · netlify runtime</span>
      <h2>
        A 35B Mixture-of-Experts,
        <br />
        inside a Netlify Function.
      </h2>
      <p className="hero-copy">
        This lab attempts genuine Qwen4-35B-A3B inference entirely inside Netlify: no inference
        provider, no external GPU, no weight downloads at runtime. The engine measures whether that is
        physically possible and refuses to impersonate the model when it is not.
      </p>

      <div className="hero-facts">
        <Fact label="total weights" value={formatBytes(status?.feasibility.totalRequiredBytes)} tone="danger" />
        <Fact label="function memory" value={formatBytes(status?.loadLimit.functionMemoryBytes)} />
        <Fact label="bundle cap" value={formatBytes(status?.loadLimit.bundleBytes)} />
        <Fact
          label="experts / token"
          value={status?.config ? `${status.config.numExpertsPerTok} of ${status.config.numExperts}` : '8 of 256'}
        />
      </div>

      <div className="prompt-grid">
        {prompts.map((prompt) => (
          <button key={prompt} type="button" className="prompt-card" onClick={() => onPick(prompt)}>
            <span>{prompt}</span>
            <Icon name="arrow" size={14} />
          </button>
        ))}
      </div>

      <div className="hero-status">
        <span className={`dot ${status?.verified ? 'ok' : 'warn'}`} />
        <span>
          {status
            ? status.verified
              ? 'Verified checkpoint loaded — generation is live.'
              : 'No verified checkpoint loaded. Messages are refused with measured constraints.'
            : 'Probing the runtime…'}
        </span>
      </div>
    </div>
  );
}

function Fact({ label, value, tone }: { label: string; value: string; tone?: 'danger' }) {
  return (
    <div className="hero-fact">
      <span>{label}</span>
      <b className={`mono ${tone === 'danger' ? 'danger-text' : ''}`}>{value}</b>
    </div>
  );
}
