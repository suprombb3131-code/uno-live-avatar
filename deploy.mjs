import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKER_DIR = path.join(__dirname, 'cloudflare-worker');
const WRANGLER_HOST_DIR = 'D:\\Project-ALISE\\cloudflare-worker';

function run(cmd, args, cwd = __dirname) {
  const res = spawnSync(cmd, args, { cwd, stdio: 'inherit', windowsHide: true });
  if (res.status !== 0) {
    throw new Error(`${cmd} ${args.join(' ')} failed with exit code ${res.status}`);
  }
}

console.log('=== 1. Syncing GPU Worker Bundle ===');
run('node', [path.join(__dirname, 'sync-gpu-bundle.mjs')]);

console.log('=== 2. Applying Remote D1 Schema (uno-live-avatar-db) ===');
run(
  'cmd.exe',
  [
    '/c',
    'npx',
    'wrangler',
    'd1',
    'execute',
    'uno-live-avatar-db',
    '--remote',
    `--config=${path.join(WORKER_DIR, 'wrangler.toml')}`,
    `--file=${path.join(WORKER_DIR, 'schema.sql')}`,
  ],
  WRANGLER_HOST_DIR
);

console.log('=== 3. Deploying U-NO Live Avatar Studio to https://live.unoaistudio.com ===');
run(
  'cmd.exe',
  ['/c', 'npx', 'wrangler', 'deploy', `--config=${path.join(WORKER_DIR, 'wrangler.toml')}`],
  WRANGLER_HOST_DIR
);

console.log('🎉 Deployed https://live.unoaistudio.com successfully!');
