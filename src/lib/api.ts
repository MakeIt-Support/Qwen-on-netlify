import type {
  ChatErrorPayload,
  ChatMessage,
  DiagnosticsPayload,
  EngineStatus,
  GenerationStats,
  SamplingSettings,
} from '../types';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly payload: ChatErrorPayload,
  ) {
    super(payload.message ?? `Request failed with ${status}`);
    this.name = 'ApiError';
  }
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: { accept: 'application/json' } });
  if (!response.ok) {
    throw new Error(`${path} responded ${response.status}`);
  }
  return (await response.json()) as T;
}

export const fetchStatus = () => getJson<EngineStatus>('/api/status');
export const fetchDiagnostics = () => getJson<DiagnosticsPayload>('/api/diagnostics');

export interface StreamHandlers {
  onMeta?: (meta: { model: string; quantization: string }) => void;
  onToken: (token: { id: number; text: string; index: number }) => void;
  onStats: (stats: GenerationStats) => void;
  onError: (error: { code: string; message: string; blockers?: ChatErrorPayload['blockers'] }) => void;
}

export async function streamChat(
  messages: ChatMessage[],
  settings: SamplingSettings,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'content-type': 'application/json', accept: 'text/event-stream' },
    body: JSON.stringify({
      messages,
      maxTokens: settings.maxTokens,
      temperature: settings.temperature,
      topP: settings.topP,
      topK: settings.topK,
      repetitionPenalty: settings.repetitionPenalty,
    }),
    signal,
  });

  if (!response.ok) {
    let payload: ChatErrorPayload;
    try {
      payload = (await response.json()) as ChatErrorPayload;
    } catch {
      payload = { error: 'HTTP_ERROR', message: `Server responded ${response.status}` };
    }
    throw new ApiError(response.status, payload);
  }
  if (!response.body) throw new Error('Streaming is not supported by this runtime.');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const dispatch = (chunk: string) => {
    let event = 'message';
    const dataLines: string[] = [];
    for (const line of chunk.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length === 0) return;
    let data: unknown;
    try {
      data = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }
    if (event === 'meta') handlers.onMeta?.(data as { model: string; quantization: string });
    else if (event === 'token') handlers.onToken(data as { id: number; text: string; index: number });
    else if (event === 'stats') handlers.onStats(data as GenerationStats);
    else if (event === 'error') {
      handlers.onError(data as { code: string; message: string; blockers?: ChatErrorPayload['blockers'] });
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() ?? '';
    for (const part of parts) dispatch(part);
  }
  if (buffer.trim()) dispatch(buffer);
}
