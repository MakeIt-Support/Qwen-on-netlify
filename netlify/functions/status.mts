import type { Config } from '@netlify/functions';
import { getEngine } from '../../engine/model.ts';

export const config: Config & { memory?: string } = {
  path: '/api/status',
  memory: '1024mb',
};

export default async function handler(): Promise<Response> {
  const engine = await getEngine();
  const status = engine.status();
  return new Response(
    JSON.stringify({
      ...status,
      // A short machine-readable verdict for the UI header.
      verdict: status.verified ? 'ready' : 'blocked',
    }),
    {
      status: 200,
      headers: {
        'content-type': 'application/json; charset=utf-8',
        'cache-control': 'no-store',
      },
    },
  );
}
