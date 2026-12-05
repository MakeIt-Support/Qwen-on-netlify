import type { Config } from '@netlify/functions';
import {
  DEFAULT_SAMPLING,
  getEngine,
  ModelBlockedError,
  type ChatMessage,
  type SamplingParams,
} from '../../engine/index.ts';

export const config: Config & { memory?: string } = {
  path: '/api/chat',
  // 4 GiB is the platform maximum; the model still does not fit (see diagnostics).
  memory: '4096mb',
};

interface ChatRequest {
  messages?: ChatMessage[];
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  repetitionPenalty?: number;
  minP?: number;
}

const json = (body: unknown, status: number): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
  });

function validate(body: ChatRequest): { messages: ChatMessage[]; sampling: SamplingParams; maxTokens: number } {
  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    throw new Error('messages must be a non-empty array');
  }
  const messages = body.messages.map((message) => {
    if (!message || typeof message.content !== 'string') throw new Error('each message needs string content');
    if (!['system', 'user', 'assistant'].includes(message.role)) throw new Error('invalid message role');
    if (message.content.length > 32_000) throw new Error('message exceeds 32,000 characters');
    return { role: message.role, content: message.content };
  });
  if (messages[messages.length - 1].role !== 'user') throw new Error('last message must be from the user');
  const sampling: SamplingParams = {
    temperature: clamp(body.temperature ?? DEFAULT_SAMPLING.temperature, 0.01, 2),
    topK: Math.round(clamp(body.topK ?? DEFAULT_SAMPLING.topK, 1, 200)),
    topP: clamp(body.topP ?? DEFAULT_SAMPLING.topP, 0.01, 1),
    minP: clamp(body.minP ?? DEFAULT_SAMPLING.minP, 0, 1),
    repetitionPenalty: clamp(body.repetitionPenalty ?? DEFAULT_SAMPLING.repetitionPenalty, 1, 2),
  };
  const maxTokens = Math.round(clamp(body.maxTokens ?? 256, 1, 1024));
  return { messages, sampling, maxTokens };
}

const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));

export default async function handler(req: Request): Promise<Response> {
  if (req.method !== 'POST') {
    return json({ error: 'METHOD_NOT_ALLOWED', message: 'Use POST.' }, 405);
  }

  let parsed: ChatRequest;
  try {
    parsed = (await req.json()) as ChatRequest;
  } catch {
    return json({ error: 'INVALID_JSON', message: 'Request body must be valid JSON.' }, 400);
  }

  let request: ReturnType<typeof validate>;
  try {
    request = validate(parsed);
  } catch (error) {
    return json({ error: 'INVALID_REQUEST', message: (error as Error).message }, 400);
  }

  const engine = await getEngine();
  const status = engine.status();

  if (!status.verified) {
    // The decisive honesty boundary: no model, no tokens.
    return json(
      {
        error: 'MODEL_NOT_LOADED',
        message:
          'Qwen4-35B-A3B is not loaded on this deployment, so no response was generated. ' +
          'No external provider or substitute model is used.',
        requestedModel: status.requestedModel,
        modelName: status.modelName,
        verified: false,
        state: status.state,
        blockers: status.blockers,
        feasibility: status.feasibility,
        loadLimit: status.loadLimit,
        measuredAt: status.measuredAt,
      },
      503,
    );
  }

  const encoder = new TextEncoder();
  const abort = new AbortController();
  req.signal?.addEventListener('abort', () => abort.abort(), { once: true });

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: unknown) => {
        controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
      };
      try {
        send('meta', {
          model: 'Qwen4-35B-A3B',
          verified: true,
          quantization: status.quantization,
          startedAt: new Date().toISOString(),
        });
        const { stats } = await engine.generate(request.messages, {
          maxTokens: request.maxTokens,
          sampling: request.sampling,
          signal: abort.signal,
          onToken: (token) => send('token', token),
        });
        send('stats', stats);
        controller.close();
      } catch (error) {
        if (error instanceof ModelBlockedError) {
          send('error', { code: error.code, message: error.message, blockers: error.blockers });
        } else {
          send('error', {
            code: 'INFERENCE_FAILED',
            message: (error as Error).message,
            detail: 'Inference failed on this host. No partial text is presented as a model answer.',
          });
        }
        controller.close();
      }
    },
    cancel() {
      abort.abort();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-store, no-transform',
      connection: 'keep-alive',
      'x-accel-buffering': 'no',
    },
  });
}
