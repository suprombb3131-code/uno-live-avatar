import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const readClean = (rel) => fs.readFileSync(path.join(__dirname, rel), 'utf8').replace(/\r\n/g, '\n');

const sh = readClean('gpu-worker/bootstrap-runpod.sh');
const supPy = readClean('gpu-worker/supervisor.py');
const supGzB64 = zlib.gzipSync(Buffer.from(supPy, 'utf8'), { level: 9 }).toString('base64');
const dlPy = readClean('gpu-worker/download_models.py');
const engPy = readClean('gpu-worker/hyperreal_engine.py');
const srvPy = readClean('gpu-worker/server.py');

const content = `// Auto-generated from gpu-worker/ (HyperReal v2.0)
export const GPU_BOOTSTRAP_SH = ${JSON.stringify(sh)};
export const GPU_SUPERVISOR_B64 = ${JSON.stringify(supGzB64)};
export const GPU_DOWNLOAD_MODELS_PY = ${JSON.stringify(dlPy)};
export const GPU_HYPERREAL_ENGINE_PY = ${JSON.stringify(engPy)};
export const GPU_SERVER_PY = ${JSON.stringify(srvPy)};
`;

fs.writeFileSync(path.join(__dirname, 'cloudflare-worker', 'src', 'gpu-bundle.mjs'), content, 'utf8');
console.log('✔ Generated gpu-bundle.mjs (HyperReal v2.0, gzipped UNO_BOOT len=' + supGzB64.length + ' bytes)');
