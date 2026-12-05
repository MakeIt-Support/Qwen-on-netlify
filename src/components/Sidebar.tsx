import type { Conversation, EngineStatus } from '../types';
import { relativeTime } from '../lib/format';
import { Icon } from './Icon';

interface Props {
  conversations: Conversation[];
  activeId: string | null;
  status: EngineStatus | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onClear: () => void;
  open: boolean;
  onClose: () => void;
}

export function Sidebar({
  conversations,
  activeId,
  status,
  onSelect,
  onNew,
  onDelete,
  onClear,
  open,
  onClose,
}: Props) {
  return (
    <>
      {open && <div className="scrim" onClick={onClose} />}
      <aside className={`sidebar ${open ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-mark">
            <span />
            <span />
            <span />
          </div>
          <div>
            <div className="brand-name">QWEN//NETLIFY</div>
            <div className="brand-sub">native inference lab</div>
          </div>
          <button type="button" className="icon-btn mobile-only sidebar-close" onClick={onClose} aria-label="Close">
            <Icon name="close" />
          </button>
        </div>

        <button type="button" className="btn btn-primary new-chat" onClick={onNew}>
          <Icon name="plus" size={15} /> New conversation
        </button>

        <div className="section-label">
          <span>history</span>
          {conversations.length > 0 && (
            <button type="button" className="link-btn" onClick={onClear}>
              clear
            </button>
          )}
        </div>

        <nav className="conversation-list" aria-label="Conversations">
          {conversations.length === 0 && (
            <p className="empty-history">
              No conversations yet. Prompts are stored only in this browser.
            </p>
          )}
          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`conversation ${conversation.id === activeId ? 'active' : ''}`}
            >
              <button type="button" className="conversation-main" onClick={() => onSelect(conversation.id)}>
                <span className="conversation-title">{conversation.title}</span>
                <span className="conversation-meta">
                  {relativeTime(conversation.updatedAt)} · {conversation.messages.length} msg
                </span>
              </button>
              <button
                type="button"
                className="icon-btn conversation-delete"
                onClick={() => onDelete(conversation.id)}
                aria-label={`Delete ${conversation.title}`}
              >
                <Icon name="trash" size={13} />
              </button>
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="engine-card">
            <div className="engine-card-head">
              <Icon name="cpu" size={14} />
              <span>engine</span>
              <span className={`dot ${status?.verified ? 'ok' : 'warn'}`} />
            </div>
            <div className="engine-row">
              <span>state</span>
              <b>{status?.state ?? 'probing'}</b>
            </div>
            <div className="engine-row">
              <span>quant</span>
              <b>{status?.quantization?.toUpperCase() ?? 'FP8'}</b>
            </div>
            <div className="engine-row">
              <span>providers</span>
              <b>none</b>
            </div>
          </div>
          <p className="sidebar-disclaimer">
            Research experiment. Inference requires the real checkpoint and ~64 GB of RAM; Netlify Functions
            cannot provide either.
          </p>
        </div>
      </aside>
    </>
  );
}
