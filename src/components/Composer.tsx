import { useEffect, useRef, useState } from 'react';
import type { SamplingSettings } from '../types';
import { Icon } from './Icon';

interface Props {
  onSend: (text: string) => void;
  onStop: () => void;
  busy: boolean;
  settings: SamplingSettings;
  onSettings: (settings: SamplingSettings) => void;
  disabledReason: string | null;
  seed: string;
  onSeedConsumed: () => void;
}

const suggestions = [
  'Explain the Qwen4 hybrid attention stack.',
  'Why can’t a 60 GB checkpoint fit in a Netlify Function?',
  'Show the expert paging algorithm.',
];

export function Composer({
  onSend,
  onStop,
  busy,
  settings,
  onSettings,
  disabledReason,
  seed,
  onSeedConsumed,
}: Props) {
  const [value, setValue] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  const textarea = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!seed) return;
    setValue(seed);
    textarea.current?.focus();
    onSeedConsumed();
  }, [seed, onSeedConsumed]);

  useEffect(() => {
    const element = textarea.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${Math.min(220, element.scrollHeight)}px`;
  }, [value]);

  const submit = () => {
    if (!value.trim() || busy) return;
    onSend(value);
    setValue('');
  };

  return (
    <div className="composer-wrap">
      <div className="suggestions">
        {suggestions.map((suggestion) => (
          <button
            key={suggestion}
            type="button"
            className="suggestion"
            onClick={() => {
              setValue(suggestion);
              textarea.current?.focus();
            }}
          >
            {suggestion}
          </button>
        ))}
      </div>

      <div className={`composer ${busy ? 'busy' : ''}`}>
        <textarea
          ref={textarea}
          value={value}
          rows={1}
          placeholder={
            disabledReason
              ? 'The model is not loaded — messages will be refused, not answered.'
              : 'Ask the locally loaded model…'
          }
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
          aria-label="Message"
        />
        <div className="composer-bar">
          <div className="composer-tools">
            <button
              type="button"
              className={`icon-btn ${showSettings ? 'active' : ''}`}
              onClick={() => setShowSettings((open) => !open)}
              aria-label="Sampling settings"
            >
              <Icon name="settings" size={16} />
            </button>
            <span className="composer-hint mono">
              temp {settings.temperature.toFixed(2)} · top-p {settings.topP.toFixed(2)} · max {settings.maxTokens}
            </span>
          </div>
          <div className="composer-send">
            <span className="char-count mono">{value.length}</span>
            {busy ? (
              <button type="button" className="btn btn-stop" onClick={onStop}>
                <Icon name="stop" size={14} /> Stop
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-primary"
                onClick={submit}
                disabled={!value.trim()}
                aria-label="Send message"
              >
                <Icon name="send" size={15} /> Send
              </button>
            )}
          </div>
        </div>

        {showSettings && (
          <div className="sampling-panel">
            <Range
              label="temperature"
              value={settings.temperature}
              min={0.05}
              max={2}
              step={0.05}
              onChange={(temperature) => onSettings({ ...settings, temperature })}
            />
            <Range
              label="top-p"
              value={settings.topP}
              min={0.1}
              max={1}
              step={0.01}
              onChange={(topP) => onSettings({ ...settings, topP })}
            />
            <Range
              label="top-k"
              value={settings.topK}
              min={1}
              max={100}
              step={1}
              onChange={(topK) => onSettings({ ...settings, topK })}
            />
            <Range
              label="max tokens"
              value={settings.maxTokens}
              min={32}
              max={2048}
              step={32}
              onChange={(maxTokens) => onSettings({ ...settings, maxTokens })}
            />
            <Range
              label="repetition penalty"
              value={settings.repetitionPenalty}
              min={1}
              max={2}
              step={0.05}
              onChange={(repetitionPenalty) => onSettings({ ...settings, repetitionPenalty })}
            />
          </div>
        )}
      </div>
      <div className="composer-foot">
        <span>
          <Icon name="shield" size={12} /> Responses must come from a verified local forward pass.
        </span>
        <span className="mono">Enter to send · Shift+Enter for newline</span>
      </div>
    </div>
  );
}

function Range({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="range">
      <span>{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <b className="mono">{value}</b>
    </label>
  );
}
