import type { Config } from '@netlify/functions';
import {
  accountModel,
  NETLIFY_LIMITS,
  getEngine,
  hostSnapshot,
} from '../../engine/index.ts';
import { REFERENCE_CONFIG } from '../../engine/config.ts';

export const config: Config & { memory?: string } = {
  path: '/api/diagnostics',
  memory: '1024mb',
};

export default async function handler(): Promise<Response> {
  const engine = await getEngine();
  const status = engine.status();
  const config = status.config ?? REFERENCE_CONFIG;
  const account = accountModel(config, status.quantization ?? 'fp8');
  const host = hostSnapshot();

  const checks: {
    id: string;
    label: string;
    status: 'pass' | 'fail' | 'skipped';
    detail: string;
  }[] = [
    {
      id: 'config-exact',
      label: 'Exact model configuration',
      status: status.architectureMatch ? 'pass' : 'fail',
      detail: status.architectureMatch
        ? 'Config matches published Qwen4-35B-A3B geometry (40 layers, 256 experts, top-8).'
        : 'Checkpoint config does not match Qwen4-35B-A3B; inference is refused.',
    },
    {
      id: 'weights-present',
      label: 'All required weight shards',
      status: status.weights.indexPresent ? 'pass' : 'fail',
      detail: status.weights.indexPresent
        ? `${status.weights.shardCount} shards, ${status.weights.tensorCount ?? '?'} tensors indexed.`
        : 'No model.safetensors.index.json in the model directory; weights are not bundled.',
    },
    {
      id: 'memory',
      label: 'Memory requirement',
      status:
        status.feasibility.minimumResidentBytes <= NETLIFY_LIMITS.maxFunctionMemoryBytes
          ? 'pass'
          : 'fail',
      detail: `Resident floor ${(status.feasibility.minimumResidentBytes / 2 ** 30).toFixed(2)} GiB vs ${(NETLIFY_LIMITS.maxFunctionMemoryBytes / 2 ** 30).toFixed(0)} GiB Netlify cap.`,
    },
    {
      id: 'deployment',
      label: 'Netlify deployment compatibility',
      status: status.feasibility.verdict === 'infeasible' ? 'fail' : 'pass',
      detail:
        status.feasibility.verdict === 'infeasible'
          ? `Blocked by ${status.feasibility.blockers.map((b) => b.code).join(', ')}.`
          : 'No blocking limit detected for the configured memory and bundle budget.',
    },
    {
      id: 'inference',
      label: 'Genuine inference',
      status: status.verified ? 'pass' : 'skipped',
      detail: status.verified
        ? 'Checkpoint verified and loaded; generation uses the local forward pass.'
        : 'Not attempted: no verified checkpoint is loaded. No simulated output is produced.',
    },
    {
      id: 'provenance',
      label: 'Response provenance',
      status: status.verified ? 'pass' : 'skipped',
      detail: status.verified
        ? 'Every token originates from Qwen4-35B-A3B forward passes on this host.'
        : 'No response can be attributed to Qwen4-35B-A3B on this deployment.',
    },
  ];

  return new Response(
    JSON.stringify({
      status,
      account,
      netlify: NETLIFY_LIMITS,
      host,
      checks,
      pid: process.pid,
      node: process.version,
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
