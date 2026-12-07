// RunPod Multi-Tier GPU Pod Orchestrator & WebRTC STUN/TURN Service (HyperReal v3.0)
// Supports:
//   - Standard Tier (24GB: RTX 4090 / L40S / L4) -> PersonaLive 3D Diffusion + HyperSwap 256 Pro
//   - VIP Full-Body Tier (48-80GB: L40S / H100 / A100-80GB) -> EditaLive + Wan2.2-Animate-14B (133 Joints)
//   - Automatic Worldwide GPU Failover + 3-Minute Warm Reuse Window + $0.00/hr Auto-Terminate

import { GPU_SUPERVISOR_B64 } from './gpu-bundle.mjs';

const RUNPOD_GRAPHQL_URL = 'https://api.runpod.io/graphql';
const WORKER_DIRECT_ORIGIN = 'https://uno-live-avatar-studio.arunsuprom4.workers.dev';
const REQUIRED_ENGINE_VERSION = 'uno-autonomous-twin-v6.1';

export const GPU_COST_ESTIMATES_THB_PER_MIN = {
  'NVIDIA L4': 0.42,
  'NVIDIA GeForce RTX 4090': 0.48,
  'NVIDIA RTX A5000': 0.30,
  'NVIDIA RTX 4000 Ada Generation': 0.22,
  'NVIDIA L40S': 0.64,
  'NVIDIA RTX 6000 Ada Generation': 0.88,
  'NVIDIA A100 80GB PCIe': 1.12,
  'NVIDIA A100-SXM4-80GB': 1.24,
  'NVIDIA H100 PCIe': 1.45,
  'NVIDIA H100 80GB HBM3': 1.78,
};

export function resolvePodTier(engineMode = 'faceswap') {
  const m = String(engineMode || 'faceswap').trim().toLowerCase();
  if (m === 'wan_vip' || m === 'editalive' || m === 'vip' || m === 'wan_animate') {
    return 'vip';
  }
  return 'standard';
}

export function estimateGpuCostPerMin(gpuType = 'NVIDIA GeForce RTX 4090', cloudType = 'SECURE', sharedDivisor = 1) {
  let base = GPU_COST_ESTIMATES_THB_PER_MIN[gpuType] || 0.48;
  if (cloudType === 'COMMUNITY' && gpuType === 'NVIDIA GeForce RTX 4090') {
    base = 0.34;
  }
  const turnAndBuffer = 0.06;
  return Number(((base / Math.max(1, sharedDivisor)) + turnAndBuffer).toFixed(3));
}

export async function generateIceServers(settings, env) {
  const defaultStun = [
    { urls: ['stun:stun.cloudflare.com:3478', 'stun:stun.l.google.com:19302'] },
  ];

  const turnKeyId = (settings.cfTurnKeyId || env.CF_TURN_KEY_ID || '').trim();
  const turnApiToken = (settings.cfTurnApiToken || env.CF_TURN_API_TOKEN || '').trim();

  if (turnKeyId && turnApiToken) {
    try {
      const resp = await fetch(
        `https://rtc.live.cloudflare.com/v1/turn/keys/${encodeURIComponent(turnKeyId)}/credentials/generate`,
        {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${turnApiToken}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({ ttl: 14400 }),
        }
      );
      if (resp.ok) {
        const data = await resp.json();
        if (data?.iceServers) {
          return Array.isArray(data.iceServers) ? data.iceServers : [data.iceServers];
        }
      }
    } catch {
      // Fallback gracefully
    }
  }

  if (settings.customTurnUrl && settings.customTurnUsername && settings.customTurnCredential) {
    return [
      ...defaultStun,
      {
        urls: settings.customTurnUrl.split(',').map((s) => s.trim()).filter(Boolean),
        username: settings.customTurnUsername,
        credential: settings.customTurnCredential,
      },
    ];
  }

  return defaultStun;
}

async function runpodGraphql(apiKey, query, variables = {}) {
  const resp = await fetch(RUNPOD_GRAPHQL_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
      'User-Agent': 'Mozilla/5.0 (compatible; UNO-Live-Avatar/3.0)',
    },
    body: JSON.stringify({ query, variables }),
  });
  const json = await resp.json().catch(() => ({}));
  if (!resp.ok || json.errors?.length) {
    const msg = json.errors?.[0]?.message || `RunPod HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return json.data;
}

export function buildPodProxyOrigin(podId, port = 8765) {
  return `https://${podId}-${port}.proxy.runpod.net`;
}

export async function checkGpuWorkerHealth(endpointUrl, workerSecret = '') {
  const clean = endpointUrl.replace(/\/+$/, '');
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const resp = await fetch(`${clean}/health`, {
      headers: workerSecret ? { 'X-Worker-Secret': workerSecret } : {},
      signal: controller.signal,
    });
    if (!resp.ok) return { ok: false, status: resp.status };
    const body = await resp.json().catch(() => ({}));
    return { ...body, ok: Boolean(body?.ok) };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  } finally {
    clearTimeout(timer);
  }
}

export async function provisionOrAttachGpuPod({ db, settings, env, session, engineMode = 'personalive', callbackOrigin }) {
  const apiKey = (settings.runpodApiKey || env.RUNPOD_API_KEY || '').trim();
  const sharedSecret = (settings.workerSharedSecret || env.WORKER_SHARED_SECRET || session.worker_secret || '').trim();
  const targetTier = resolvePodTier(engineMode);
  const maxSessions = targetTier === 'vip' ? 1 : Math.max(1, Number(settings.maxSessionsPerPod || 8));
  const graceMs = Math.max(30, Number(settings.idleGraceSeconds ?? 180)) * 1000;

  // 1. Check Explicit Warm Pod Endpoint first (if tier-compatible)
  const warmUrl = (settings.warmPodUrl || '').trim().replace(/\/+$/, '');
  if (warmUrl) {
    const health = await checkGpuWorkerHealth(warmUrl, sharedSecret);
    const activeCount = Number(health.active_sessions || 0);
    const tierCompatible = targetTier === 'vip' ? Boolean(health.wan_vip_loaded || health.tier === 'vip') : true;
    if (health.ok && health.engine === REQUIRED_ENGINE_VERSION && tierCompatible && activeCount < maxSessions) {
      return {
        ok: true,
        mode: 'warm_pod',
        tier: targetTier,
        podId: 'warm_shared',
        podEndpoint: warmUrl,
        ready: true,
        estCostPerMin: estimateGpuCostPerMin(
          targetTier === 'vip' ? 'NVIDIA L40S' : 'NVIDIA GeForce RTX 4090',
          settings.cloudType,
          Math.max(1, activeCount + 1)
        ),
      };
    }
  }

  // 1B. Check Multi-Room Shareable Active Pods OR 3-Minute Grace-Warm Pods in D1 (Tier-Matched!)
  if (db) {
    try {
      const graceCutoff = Date.now() - graceMs;
      const tierSql =
        targetTier === 'vip'
          ? `AND engine_mode = 'wan_vip'`
          : `AND engine_mode IN ('autonomous_twin', 'faceswap', 'personalive', 'liveportrait')`;
      const candRows = await db
        .prepare(
          `SELECT pod_id, pod_endpoint,
                  SUM(CASE WHEN status IN ('provisioning', 'ready', 'live') THEN 1 ELSE 0 END) AS active_cnt,
                  MAX(CASE WHEN status = 'provisioning' THEN 1 ELSE 0 END) AS is_booting
           FROM live_sessions
           WHERE pod_id != '' AND pod_id != 'warm_shared'
             ${tierSql}
             AND (status IN ('provisioning', 'ready', 'live') OR ended_at > ?)
           GROUP BY pod_id, pod_endpoint
           ORDER BY active_cnt DESC, MAX(started_at) DESC
           LIMIT 4`
        )
        .bind(graceCutoff)
        .all();

      for (const row of candRows?.results || []) {
        const activeCnt = Number(row.active_cnt || 0);
        if (activeCnt >= maxSessions || !row.pod_endpoint) continue;

        const health = await checkGpuWorkerHealth(row.pod_endpoint, sharedSecret);
        if (!health.ok && activeCnt === 0 && Number(row.is_booting) === 0 && apiKey && row.pod_id) {
          await runpodGraphql(
            apiKey,
            `mutation TerminateDeadGracePod($podId: String!) { podTerminate(input: { podId: $podId }) }`,
            { podId: row.pod_id }
          ).catch(() => null);
          await db
            .prepare(`UPDATE live_sessions SET ended_at = 1 WHERE pod_id = ? AND status = 'ended'`)
            .bind(row.pod_id)
            .run()
            .catch(() => null);
          continue;
        }
        if (health.ok && health.engine !== REQUIRED_ENGINE_VERSION) {
          if (activeCnt === 0 && apiKey && row.pod_id) {
            await runpodGraphql(
              apiKey,
              `mutation TerminateStalePod($podId: String!) { podTerminate(input: { podId: $podId }) }`,
              { podId: row.pod_id }
            ).catch(() => null);
          }
          continue;
        }
        if (health.ok && Number(health.active_sessions || 0) < maxSessions) {
          const tierOk = targetTier === 'vip' ? Boolean(health.wan_vip_loaded || health.tier === 'vip') : true;
          if (tierOk) {
            return {
              ok: true,
              mode: 'shared_gpu_pool',
              tier: targetTier,
              podId: row.pod_id,
              podEndpoint: row.pod_endpoint,
              ready: true,
              estCostPerMin: estimateGpuCostPerMin(
                targetTier === 'vip' ? 'NVIDIA L40S' : 'NVIDIA GeForce RTX 4090',
                settings.cloudType,
                Math.max(1, activeCnt + 1)
              ),
            };
          }
        }
        if (Number(row.is_booting) === 1 && activeCnt > 0 && activeCnt < maxSessions) {
          return {
            ok: true,
            mode: 'shared_booting_pod',
            tier: targetTier,
            podId: row.pod_id,
            podEndpoint: row.pod_endpoint,
            ready: false,
            estCostPerMin: estimateGpuCostPerMin(
              targetTier === 'vip' ? 'NVIDIA L40S' : 'NVIDIA GeForce RTX 4090',
              settings.cloudType,
              Math.max(1, activeCnt + 1)
            ),
          };
        }
      }
    } catch {
      // Proceed cleanly to fresh pod launch
    }
  }

  if (!apiKey) {
    return {
      ok: false,
      code: 'RUNPOD_NOT_CONFIGURED',
      error: 'ยังไม่ได้ตั้งค่า RUNPOD_API_KEY หรือ Warm Pod URL ในหน้าผู้ดูแลระบบ (/admin)',
    };
  }

  const port = Number(settings.gpuWorkerPort || 8765);

  // 2. Resume Reusable Cached Pod if configured (Standard tier only)
  const reusablePodId = targetTier === 'standard' ? (settings.reusablePodId || '').trim() : '';
  if (reusablePodId) {
    try {
      const infoData = await runpodGraphql(
        apiKey,
        `query PodStatus($podId: String!) {
          pod(input: { podId: $podId }) {
            id
            desiredStatus
            gpuCount
          }
        }`,
        { podId: reusablePodId }
      );
      const pod = infoData?.pod;
      if (pod?.id) {
        if (pod.desiredStatus !== 'RUNNING') {
          await runpodGraphql(
            apiKey,
            `mutation ResumePod($podId: String!) {
              podResume(input: { podId: $podId, gpuCount: 1 }) {
                id
                desiredStatus
              }
            }`,
            { podId: reusablePodId }
          );
        }
        const endpoint = buildPodProxyOrigin(reusablePodId, port);
        const health = await checkGpuWorkerHealth(endpoint, sharedSecret);
        return {
          ok: true,
          mode: 'reusable_pod',
          tier: targetTier,
          podId: reusablePodId,
          podEndpoint: endpoint,
          ready: Boolean(health.ok),
          estCostPerMin: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, 1),
        };
      }
    } catch {
      // Host occupied -> fall through seamlessly to Worldwide On-Demand Pod!
    }
  }

  // 3. Spin up Standalone On-Demand GPU Pod on ANY Free Worldwide GPU (Zero Host Lock-In!)
  const rawImage =
    targetTier === 'vip'
      ? (settings.vipDockerImage || settings.dockerImage || 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04')
      : (settings.dockerImage || 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04');
  const imageName = String(rawImage).trim();
  const isPrebakedImage = /uno-live-avatar/i.test(imageName);
  const networkVolumeId = (settings.networkVolumeId || '').trim();
  const volumeInGb = networkVolumeId ? 0 : (isPrebakedImage ? 0 : Number(settings.volumeInGb || 0));
  const containerDiskInGb =
    targetTier === 'vip'
      ? (isPrebakedImage ? 90 : 100)
      : (isPrebakedImage ? 60 : Math.max(60, Number(settings.containerDiskInGb || 60)));

  const podFetchOrigin = settings.workerDirectOrigin || WORKER_DIRECT_ORIGIN || callbackOrigin;
  const bootstrapCmd =
    settings.customDockerArgs ||
    `bash -c 'printenv UNO_BOOT | base64 -d | gunzip > /tmp/supervisor.py && python3 /tmp/supervisor.py'`;

  const defaultUnoKey = (settings.unoDefaultApiKey || env?.UNO_DEFAULT_API_KEY || '').trim();
  const defaultGeminiKey = (settings.geminiApiKey || env?.GEMINI_API_KEY || '').trim();
  const envVars = [
    { key: 'UNO_LIVE_ORIGIN', value: podFetchOrigin },
    { key: 'UNO_SESSION_ID', value: session.id },
    { key: 'UNO_WORKER_SECRET', value: sharedSecret },
    { key: 'UNO_PORT', value: String(port) },
    { key: 'UNO_TIER', value: targetTier },
    { key: 'UNO_PRELOAD_PERSONALIVE', value: '1' },
    { key: 'UNO_PRELOAD_MUSETALK', value: '1' },
    { key: 'UNO_BOOT', value: GPU_SUPERVISOR_B64 },
  ];
  if (defaultUnoKey) {
    envVars.push({ key: 'UNO_API_KEY', value: defaultUnoKey });
  }
  if (defaultGeminiKey) {
    envVars.push({ key: 'GEMINI_API_KEY', value: defaultGeminiKey });
  }

  const candidates =
    targetTier === 'vip'
      ? [
          { gpuTypeId: 'NVIDIA L40S', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA L40S', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA RTX 6000 Ada Generation', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX 6000 Ada Generation', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA H100 PCIe', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA H100 PCIe', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA H100 80GB HBM3', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA A100-SXM4-80GB', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA A100 80GB PCIe', cloudType: 'SECURE' },
        ]
      : [
          // RTX 4090 24GB first, followed by high-availability 16-48GB Ada/Ampere GPUs worldwide (MuseTalk 1.5 FP16 uses ~4.2GB VRAM)
          { gpuTypeId: 'NVIDIA GeForce RTX 4090', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA GeForce RTX 4090', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA L4', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA L4', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA RTX 4000 Ada Generation', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX 4000 Ada Generation', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA GeForce RTX 3090', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA GeForce RTX 3090', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX A5000', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX A5000', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA A40', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX A4500', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX A4500', cloudType: 'COMMUNITY' },
          { gpuTypeId: 'NVIDIA L40S', cloudType: 'SECURE' },
          { gpuTypeId: 'NVIDIA RTX A4000', cloudType: 'COMMUNITY' },
        ];

  let lastErr = '';
  const tried = new Set();
  for (const cand of candidates) {
    const sig = `${cand.gpuTypeId}::${cand.cloudType}`;
    if (tried.has(sig)) continue;
    tried.add(sig);

    const deployInput = {
      cloudType: cand.cloudType,
      gpuCount: 1,
      volumeInGb,
      containerDiskInGb,
      minVcpuCount: targetTier === 'vip' ? 8 : 4,
      minMemoryInGb: targetTier === 'vip' ? 48 : 16,
      gpuTypeId: cand.gpuTypeId,
      name: `uno-live-${targetTier}-${session.id.slice(0, 6)}`,
      imageName,
      dockerArgs: bootstrapCmd,
      ports: `${port}/http`,
      env: envVars,
    };
    if (volumeInGb > 0 || networkVolumeId) {
      deployInput.volumeMountPath = '/workspace';
    }
    if (networkVolumeId) {
      deployInput.networkVolumeId = networkVolumeId;
    }

    try {
      const created = await runpodGraphql(
        apiKey,
        `mutation DeployLivePod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            desiredStatus
            imageName
          }
        }`,
        { input: deployInput }
      );
      const newPodId = created?.podFindAndDeployOnDemand?.id;
      if (newPodId) {
        return {
          ok: true,
          mode: 'ondemand_pod',
          tier: targetTier,
          gpuTypeId: cand.gpuTypeId,
          podId: newPodId,
          podEndpoint: buildPodProxyOrigin(newPodId, port),
          ready: false,
          estCostPerMin: estimateGpuCostPerMin(cand.gpuTypeId, cand.cloudType, 1),
        };
      }
    } catch (err) {
      lastErr = String(err?.message || err);
    }
  }

  throw new Error(lastErr || 'RunPod ไม่มีเครื่องการ์ดจอรุ่นที่เลือกว่างในขณะนี้ กรุณาลองใหม่อีกครั้ง');
}

export async function releaseGpuPodIfIdle({ db, settings, env, podId, podEndpoint, workerSecret, sessionId = '' }) {
  if (!podId || podId === 'warm_shared') return { released: false, reason: 'warm_shared' };
  const warmClean = (settings.warmPodUrl || '').trim().replace(/\/+$/, '');
  const endClean = (podEndpoint || '').trim().replace(/\/+$/, '');
  if (warmClean && endClean && warmClean === endClean) {
    return { released: false, reason: 'warm_pool_keepalive' };
  }

  const otherActive = await db
    .prepare(
      `SELECT COUNT(*) AS cnt FROM live_sessions
       WHERE pod_id = ? AND status IN ('provisioning', 'ready', 'live')`
    )
    .bind(podId)
    .first();

  if (Number(otherActive?.cnt || 0) > 0) {
    if (podEndpoint && sessionId) {
      await fetch(`${podEndpoint.replace(/\/+$/, '')}/session/cleanup`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(workerSecret ? { 'X-Worker-Secret': workerSecret } : {}),
        },
        body: JSON.stringify({ sessionId }),
      }).catch(() => null);
    }
    return { released: false, reason: 'shared_active_sessions' };
  }

  if (podEndpoint) {
    const health = await checkGpuWorkerHealth(podEndpoint, workerSecret);
    if (health.ok && Number(health.active_sessions || 0) > 0) {
      return { released: false, reason: 'worker_has_active_room' };
    }
    await fetch(`${podEndpoint.replace(/\/+$/, '')}/session/cleanup`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(workerSecret ? { 'X-Worker-Secret': workerSecret } : {}),
      },
      body: JSON.stringify({ podId }),
    }).catch(() => null);
  }

  const apiKey = (settings.runpodApiKey || env.RUNPOD_API_KEY || '').trim();
  if (!apiKey) return { released: false, reason: 'no_api_key' };

  const isReusable = podId === (settings.reusablePodId || '').trim();
  if (isReusable) {
    await runpodGraphql(
      apiKey,
      `mutation StopPod($podId: String!) {
        podStop(input: { podId: $podId }) { id desiredStatus }
      }`,
      { podId }
    ).catch(() => null);
    return { released: true, action: 'stopped_reusable_pod' };
  }

  await runpodGraphql(
    apiKey,
    `mutation TerminatePod($podId: String!) {
      podTerminate(input: { podId: $podId })
    }`,
    { podId }
  ).catch(() => null);
  return { released: true, action: 'terminated_ondemand_pod' };
}

export async function pushGpuSessionUpdate(podEndpoint, workerSecret, sessionId, pathSuffix, payload) {
  if (!podEndpoint) return { ok: false, error: 'missing_pod_endpoint' };
  const url = `${podEndpoint.replace(/\/+$/, '')}/session/${encodeURIComponent(sessionId)}${pathSuffix}`;
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(workerSecret ? { 'X-Worker-Secret': workerSecret } : {}),
      },
      body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    return { ok: resp.ok, status: resp.status, data };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
}

export async function renderGpuPreviewMp4(podEndpoint, workerSecret, payload) {
  if (!podEndpoint) return { ok: false, error: 'missing_pod_endpoint' };
  const url = `${podEndpoint.replace(/\/+$/, '')}/preview/render_mp4`;
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(workerSecret ? { 'X-Worker-Secret': workerSecret } : {}),
      },
      body: JSON.stringify(payload),
    });
    const data = await resp.json().catch(() => ({}));
    return { ok: resp.ok && Boolean(data?.ok), status: resp.status, data };
  } catch (err) {
    return { ok: false, error: String(err?.message || err) };
  }
}

export async function controlReusablePod({ settings, env, action = 'status', podIdOverride = '', engineMode = 'personalive' }) {
  const apiKey = (settings.runpodApiKey || env.RUNPOD_API_KEY || '').trim();
  let podId = (podIdOverride || settings.reusablePodId || '').trim();
  const port = Number(settings.gpuWorkerPort || 8765);
  const sharedSecret = (settings.workerSharedSecret || env.WORKER_SHARED_SECRET || '').trim();
  if (!apiKey) {
    return { ok: false, error: 'missing_api_key' };
  }

  if (action === 'terminate_all_uno') {
    const listData = await runpodGraphql(
      apiKey,
      `query ListMyPods { myself { pods { id name desiredStatus costPerHr } } }`
    );
    const pods = listData?.myself?.pods || [];
    const terminated = [];
    for (const p of pods) {
      if (/^uno-/i.test(String(p.name || '')) || p.id === podId) {
        await runpodGraphql(
          apiKey,
          `mutation TerminatePod($podId: String!) { podTerminate(input: { podId: $podId }) }`,
          { podId: p.id }
        ).catch(() => null);
        terminated.push({ id: p.id, name: p.name });
      }
    }
    const afterData = await runpodGraphql(
      apiKey,
      `query VerifyPods { myself { currentSpendPerHr pods { id name desiredStatus costPerHr } } }`
    );
    return {
      ok: true,
      terminated,
      currentSpendPerHr: afterData?.myself?.currentSpendPerHr ?? 0,
      remainingPods: afterData?.myself?.pods || [],
    };
  }

  if (action === 'deploy_fresh') {
    if (podId) {
      await runpodGraphql(
        apiKey,
        `mutation TerminatePod($podId: String!) { podTerminate(input: { podId: $podId }) }`,
        { podId }
      ).catch(() => null);
    }
    const fresh = await provisionOrAttachGpuPod({
      settings: { ...settings, warmPodUrl: '', reusablePodId: '' },
      env,
      engineMode,
      session: { id: 'warmpool', worker_secret: sharedSecret },
      callbackOrigin: WORKER_DIRECT_ORIGIN,
    });
    if (!fresh.ok) return fresh;
    podId = fresh.podId;
    return {
      ok: true,
      deployedFresh: true,
      tier: fresh.tier,
      gpuTypeId: fresh.gpuTypeId,
      podId,
      endpoint: fresh.podEndpoint,
      workerSecret: sharedSecret,
    };
  }

  if (!podId) {
    return { ok: false, error: 'missing_pod_id' };
  }

  if (action === 'stop') {
    await runpodGraphql(
      apiKey,
      `mutation StopPod($podId: String!) { podStop(input: { podId: $podId }) { id desiredStatus } }`,
      { podId }
    );
  } else if (action === 'resume') {
    await runpodGraphql(
      apiKey,
      `mutation ResumePod($podId: String!) { podResume(input: { podId: $podId, gpuCount: 1 }) { id desiredStatus } }`,
      { podId }
    );
  } else if (action === 'restart') {
    await runpodGraphql(
      apiKey,
      `mutation StopPod($podId: String!) { podStop(input: { podId: $podId }) { id desiredStatus } }`,
      { podId }
    ).catch(() => null);
    await new Promise((r) => setTimeout(r, 3500));
    await runpodGraphql(
      apiKey,
      `mutation ResumePod($podId: String!) { podResume(input: { podId: $podId, gpuCount: 1 }) { id desiredStatus } }`,
      { podId }
    );
  }

  const infoData = await runpodGraphql(
    apiKey,
    `query PodStatus($podId: String!) { pod(input: { podId: $podId }) { id desiredStatus runtime { uptimeInSeconds } } }`,
    { podId }
  );
  const endpoint = buildPodProxyOrigin(podId, port);
  const health = await checkGpuWorkerHealth(endpoint, sharedSecret);
  return { ok: true, pod: infoData?.pod || null, endpoint, health };
}
