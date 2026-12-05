import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  ChatMessage,
  Conversation,
  EngineStatus,
  GenerationStats,
  SamplingSettings,
  UiMessage,
} from '../types';
import { ApiError, streamChat } from '../lib/api';

const STORAGE_KEY = 'qwen4.lab.conversations.v2';
const SETTINGS_KEY = 'qwen4.lab.settings.v2';

const newId = (): string =>
  typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;

const defaultSettings: SamplingSettings = {
  temperature: 0.7,
  topP: 0.8,
  topK: 20,
  maxTokens: 512,
  repetitionPenalty: 1.5,
};

function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as Conversation[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadSettings(): SamplingSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return defaultSettings;
    return { ...defaultSettings, ...(JSON.parse(raw) as Partial<SamplingSettings>) };
  } catch {
    return defaultSettings;
  }
}

function titleFor(text: string): string {
  const trimmed = text.trim().replace(/\s+/g, ' ');
  return trimmed.length > 44 ? `${trimmed.slice(0, 44)}…` : trimmed || 'New conversation';
}

export interface UseChat {
  conversations: Conversation[];
  active: Conversation | null;
  activeId: string | null;
  status: EngineStatus | null;
  busy: boolean;
  settings: SamplingSettings;
  setSettings: (settings: SamplingSettings) => void;
  selectConversation: (id: string) => void;
  newConversation: () => void;
  deleteConversation: (id: string) => void;
  clearAll: () => void;
  send: (text: string) => Promise<void>;
  stop: () => void;
  regenerate: () => Promise<void>;
}

export function useChat(status: EngineStatus | null): UseChat {
  const [conversations, setConversations] = useState<Conversation[]>(loadConversations);
  const [activeId, setActiveId] = useState<string | null>(() => loadConversations()[0]?.id ?? null);
  const [busy, setBusy] = useState(false);
  const [settings, setSettingsState] = useState<SamplingSettings>(loadSettings);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
  }, [conversations]);

  useEffect(() => {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  }, [settings]);

  const active = useMemo(
    () => conversations.find((conversation) => conversation.id === activeId) ?? null,
    [conversations, activeId],
  );

  const update = useCallback((id: string, transform: (conversation: Conversation) => Conversation) => {
    setConversations((current) => current.map((conversation) => (conversation.id === id ? transform(conversation) : conversation)));
  }, []);

  const patchMessage = useCallback(
    (conversationId: string, messageId: string, patch: Partial<UiMessage>) => {
      update(conversationId, (conversation) => ({
        ...conversation,
        updatedAt: Date.now(),
        messages: conversation.messages.map((message) =>
          message.id === messageId ? { ...message, ...patch } : message,
        ),
      }));
    },
    [update],
  );

  const appendMessage = useCallback(
    (conversationId: string, message: UiMessage) => {
      update(conversationId, (conversation) => ({
        ...conversation,
        updatedAt: Date.now(),
        messages: [...conversation.messages, message],
      }));
    },
    [update],
  );

  const newConversation = useCallback(() => {
    abortRef.current?.abort();
    const conversation: Conversation = {
      id: newId(),
      title: 'New conversation',
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    setConversations((current) => [conversation, ...current]);
    setActiveId(conversation.id);
  }, []);

  const deleteConversation = useCallback((id: string) => {
    setConversations((current) => {
      const next = current.filter((conversation) => conversation.id !== id);
      setActiveId((activeCurrent) => (activeCurrent === id ? next[0]?.id ?? null : activeCurrent));
      return next;
    });
  }, []);

  const clearAll = useCallback(() => {
    abortRef.current?.abort();
    setConversations([]);
    setActiveId(null);
  }, []);

  const run = useCallback(
    async (conversationId: string, history: ChatMessage[], userText: string) => {
      const controller = new AbortController();
      abortRef.current = controller;
      setBusy(true);

      let assistantId: string | null = null;
      const ensureAssistant = (): string => {
        if (assistantId) return assistantId;
        assistantId = newId();
        appendMessage(conversationId, {
          id: assistantId,
          role: 'assistant',
          content: '',
          createdAt: Date.now(),
          state: 'streaming',
          model: null,
        });
        return assistantId;
      };

      const startedAt = Date.now();
      try {
        await streamChat(
          history,
          settings,
          {
            onMeta: (meta) => {
              const id = ensureAssistant();
              patchMessage(conversationId, id, { model: meta.model });
            },
            onToken: (token) => {
              const id = ensureAssistant();
              update(conversationId, (conversation) => ({
                ...conversation,
                updatedAt: Date.now(),
                messages: conversation.messages.map((message) =>
                  message.id === id ? { ...message, content: message.content + token.text } : message,
                ),
              }));
            },
            onStats: (stats: GenerationStats) => {
              const id = ensureAssistant();
              patchMessage(conversationId, id, {
                state: stats.stopped ? 'stopped' : 'complete',
                stats,
                durationMs: Date.now() - startedAt,
              });
            },
            onError: (error) => {
              const id = ensureAssistant();
              patchMessage(conversationId, id, {
                state: 'error',
                error: {
                  error: error.code,
                  message: error.message,
                  blockers: error.blockers,
                },
                durationMs: Date.now() - startedAt,
              });
            },
          },
          controller.signal,
        );
        if (assistantId) {
          update(conversationId, (conversation) => ({
            ...conversation,
            messages: conversation.messages.map((message) =>
              message.id === assistantId && message.state === 'streaming'
                ? { ...message, state: controller.signal.aborted ? 'stopped' : 'complete' }
                : message,
            ),
          }));
        }
        void userText;
      } catch (error) {
        if (controller.signal.aborted) {
          if (assistantId) {
            patchMessage(conversationId, assistantId, { state: 'stopped' });
          }
          return;
        }
        if (error instanceof ApiError) {
          appendMessage(conversationId, {
            id: newId(),
            role: 'error',
            content: '',
            createdAt: Date.now(),
            state: 'error',
            error: error.payload,
            durationMs: Date.now() - startedAt,
          });
          return;
        }
        appendMessage(conversationId, {
          id: newId(),
          role: 'error',
          content: '',
          createdAt: Date.now(),
          state: 'error',
          error: {
            error: 'NETWORK_ERROR',
            message: (error as Error).message || 'The request failed before reaching the engine.',
          },
          durationMs: Date.now() - startedAt,
        });
      } finally {
        abortRef.current = null;
        setBusy(false);
      }
    },
    [appendMessage, patchMessage, settings, update],
  );

  const send = useCallback(
    async (text: string) => {
      const content = text.trim();
      if (!content || busy) return;
      let conversationId = activeId;
      let history: ChatMessage[] = active?.messages
        .filter((message) => message.role === 'user' || message.role === 'assistant')
        .map((message) => ({ role: message.role as 'user' | 'assistant', content: message.content })) ?? [];

      if (!conversationId || !active) {
        const conversation: Conversation = {
          id: newId(),
          title: titleFor(content),
          createdAt: Date.now(),
          updatedAt: Date.now(),
          messages: [],
        };
        conversationId = conversation.id;
        history = [];
        setConversations((current) => [conversation, ...current]);
        setActiveId(conversation.id);
      }

      const userMessage: UiMessage = {
        id: newId(),
        role: 'user',
        content,
        createdAt: Date.now(),
        state: 'complete',
      };
      appendMessage(conversationId, userMessage);
      if (!active || active.messages.length === 0) {
        update(conversationId, (conversation) => ({ ...conversation, title: titleFor(content) }));
      }
      await run(conversationId, [...history, { role: 'user', content }], content);
    },
    [active, activeId, appendMessage, busy, run, update],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const regenerate = useCallback(async () => {
    if (!active || busy) return;
    const messages = [...active.messages];
    let lastUser: UiMessage | undefined;
    while (messages.length > 0) {
      const message = messages.pop()!;
      if (message.role === 'user') {
        lastUser = message;
        break;
      }
    }
    if (!lastUser) return;
    const history: ChatMessage[] = messages
      .filter((message) => message.role === 'user' || message.role === 'assistant')
      .map((message) => ({ role: message.role as 'user' | 'assistant', content: message.content }));
    history.push({ role: 'user', content: lastUser.content });
    update(active.id, (conversation) => ({ ...conversation, messages }));
    await run(active.id, history, lastUser.content);
  }, [active, busy, run, update]);

  const setSettings = useCallback((next: SamplingSettings) => setSettingsState(next), []);

  return {
    conversations,
    active,
    activeId,
    status,
    busy,
    settings,
    setSettings,
    selectConversation: setActiveId,
    newConversation,
    deleteConversation,
    clearAll,
    send,
    stop,
    regenerate,
  };
}
