/**
 * Prints the live engine status and blockers for the current host.
 *
 *   npm run diagnose
 */
import { getEngine } from '../engine/model.ts';
import { formatBytes } from '../engine/host.ts';

const engine = await getEngine();
const status = engine.status();

console.log('Qwen4-35B-A3B — native inference diagnostics');
console.log('='.repeat(64));
console.log(`state              ${status.state}`);
console.log(`verified           ${status.verified}`);
console.log(`architecture match ${status.architectureMatch}`);
console.log(`quantization       ${status.quantization?.toUpperCase()}`);
console.log(`weights directory  ${status.weights.directory}`);
console.log(`index present      ${status.weights.indexPresent}`);
console.log(`shards / tensors   ${status.weights.shardCount} / ${status.weights.tensorCount ?? '—'}`);
console.log(`host RAM           ${formatBytes(status.host.totalMemoryBytes)}`);
console.log(`function cap       ${formatBytes(status.loadLimit.functionMemoryBytes)}`);
console.log(`bundle cap         ${formatBytes(status.loadLimit.bundleBytes)}`);
console.log(`required weights   ${formatBytes(status.feasibility.totalRequiredBytes)}`);
console.log(`resident floor     ${formatBytes(status.feasibility.minimumResidentBytes)}`);
console.log(`feasibility        ${status.feasibility.verdict}`);
console.log('');
if (status.blockers.length === 0) {
  console.log('No blockers. The engine is ready to run genuine inference.');
} else {
  console.log('Blockers:');
  for (const blocker of status.blockers) {
    console.log(`  [${blocker.code}] ${blocker.title}`);
    console.log(`    ${blocker.detail}`);
  }
}
console.log('');
console.log('Capabilities:');
for (const capability of status.capabilities) {
  console.log(`  ${capability.status.padEnd(24)} ${capability.label}`);
}
console.log('');
console.log(`Summary: ${status.capabilitySummary.implemented} implemented, ${status.capabilitySummary.unverified} unverified, ${status.capabilitySummary.blocked} blocked.`);

if (!status.verified) {
  console.log('\nNo tokens will be generated on this host. No external provider is contacted.');
  process.exitCode = 0;
}
