// RunPod GPU Pod Orchestrator & WebRTC STUN/TURN Credential Service
// Supports:
//   1. Instant Warm Pod Pool (0.3s attach, multi-session up to 2-3 rooms per card)
//   2. Reusable Cached Pod Auto-Resume / Auto-Stop (10-15s wake, $0/s compute when idle)
//   3. Dynamic On-Demand Pod Provisioning / Auto-Terminate (NVIDIA L4 / RTX 4090)
//   4. Cloudflare Realtime TURN + Custom Coturn + STUN fallback for Thai 4G/5G CGNAT

import { GPU_SUPERVISOR_B64 } from './gpu-bundle.mjs';

const RUNPOD_GRAPHQL_URL = 'https://api.runpod.io/graphql';
const WORKER_DIRECT_ORIGIN = 'https://uno-live-avatar-studio.arunsuprom4.workers.dev';

export const GPU_COST_ESTIMATES_THB_PER_MIN = {
  'NVIDIA L4': 0.42,
  'NVIDIA GeForce RTX 4090': 0.52,
  'NVIDIA RTX 4000 Ada Generation': 0.20,
  'NVIDIA L40S': 0.64,
};

export function estimateGpuCostPerMin(gpuType = 'NVIDIA L4', cloudType = 'SECURE', sharedDivisor = 1) {
  let base = GPU_COST_ESTIMATES_THB_PER_MIN[gpuType] || 0.45;
  if (cloudType === 'COMMUNITY' && gpuType === 'NVIDIA GeForce RTX 4090') {
    base = 0.24;
  }
  const turnAndBuffer = 0.06; // TURN relay + spin-up buffer in THB/min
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
      // Fallback gracefully to custom TURN or STUN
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
      'User-Agent': 'Mozilla/5.0 (compatible; UNO-Live-Avatar/1.0)',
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

export async function provisionOrAttachGpuPod({ db, settings, env, session, callbackOrigin }) {
  const apiKey = (settings.runpodApiKey || env.RUNPOD_API_KEY || '').trim();
  const sharedSecret = (settings.workerSharedSecret || env.WORKER_SHARED_SECRET || session.worker_secret || '').trim();
  const maxSessions = Math.max(1, Number(settings.maxSessionsPerPod || 3));
  const graceMs = Math.max(30, Number(settings.idleGraceSeconds ?? 180)) * 1000;

  // 1. Check Explicit Warm Pod Endpoint first (instant <300ms attach, supports multi-session sharing)
  const warmUrl = (settings.warmPodUrl || '').trim().replace(/\/+$/, '');
  if (warmUrl) {
    const health = await checkGpuWorkerHealth(warmUrl, sharedSecret);
    const activeCount = Number(health.active_sessions || 0);
    if (health.ok && activeCount < maxSessions) {
      return {
        ok: true,
        mode: 'warm_pod',
        podId: 'warm_shared',
        podEndpoint: warmUrl,
        ready: true,
        estCostPerMin: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, Math.max(1, activeCount + 1)),
      };
    }
  }

  // 1B. Check Multi-Room Shareable Active Pods OR 3-Minute Grace-Warm Pods in D1!
  if (db) {
    try {
      const graceCutoff = Date.now() - graceMs;
      const candRows = await db
        .prepare(
          `SELECT pod_id, pod_endpoint,
                  SUM(CASE WHEN status IN ('provisioning', 'ready', 'live') THEN 1 ELSE 0 END) AS active_cnt,
                  MAX(CASE WHEN status = 'provisioning' THEN 1 ELSE 0 END) AS is_booting
           FROM live_sessions
           WHERE pod_id != '' AND pod_id != 'warm_shared'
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
        if (health.ok && Number(health.active_sessions || 0) < maxSessions) {
          return {
            ok: true,
            mode: 'shared_gpu_pool',
            podId: row.pod_id,
            podEndpoint: row.pod_endpoint,
            ready: true,
            estCostPerMin: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, Math.max(1, activeCnt + 1)),
          };
        }
        if (Number(row.is_booting) === 1 && activeCnt > 0) {
          return {
            ok: true,
            mode: 'shared_booting_pod',
            podId: row.pod_id,
            podEndpoint: row.pod_endpoint,
            ready: false,
            estCostPerMin: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, Math.max(1, activeCnt + 1)),
          };
        }
      }
    } catch {
      // Proceed cleanly to fresh pod launch if D1 lookup fails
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

  // 2. Resume Reusable Cached Pod if explicitly configured
  const reusablePodId = (settings.reusablePodId || '').trim();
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
          podId: reusablePodId,
          podEndpoint: endpoint,
          ready: Boolean(health.ok),
          estCostPerMin: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, 1),
        };
      }
    } catch {
      // Host machine GPU may be occupied; fall through seamlessly to Worldwide On-Demand Pod!
    }
  }

  // 3. Spin up Standalone On-Demand GPU Pod on ANY Free Worldwide GPU (Zero Host Lock-In!)
  const primaryGpu = settings.gpuTypeId || 'NVIDIA L4';
  const primaryCloud = settings.cloudType || 'SECURE';
  const imageName = (settings.dockerImage || 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04').trim();
  const isPrebakedImage = /uno-live-avatar/i.test(imageName);
  const networkVolumeId = (settings.networkVolumeId || '').trim();
  // Use volumeInGb = 0 for stateless on-demand pods so $0.00 volume storage is ever billed & zero host lock-in!
  const volumeInGb = networkVolumeId ? 0 : (isPrebakedImage ? 0 : Number(settings.volumeInGb || 0));
  const containerDiskInGb = isPrebakedImage ? 25 : Math.max(40, Number(settings.containerDiskInGb || 40));

  const podFetchOrigin = settings.workerDirectOrigin || WORKER_DIRECT_ORIGIN || callbackOrigin;
  const bootstrapCmd = isPrebakedImage
    ? (settings.customDockerArgs || '')
    : (settings.customDockerArgs ||
      `bash -c 'printenv UNO_BOOT | base64 -d | gunzip > /tmp/supervisor.py && python3 /tmp/supervisor.py'`);

  const envVars = [
    { key: 'UNO_LIVE_ORIGIN', value: podFetchOrigin },
    { key: 'UNO_SESSION_ID', value: session.id },
    { key: 'UNO_WORKER_SECRET', value: sharedSecret },
    { key: 'UNO_PORT', value: String(port) },
  ];
  if (!isPrebakedImage) {
    envVars.push({ key: 'UNO_BOOT', value: GPU_SUPERVISOR_B64 });
  }

  const candidates = [
    { gpuTypeId: primaryGpu, cloudType: primaryCloud },
    { gpuTypeId: 'NVIDIA L4', cloudType: 'SECURE' },
    { gpuTypeId: 'NVIDIA L4', cloudType: 'COMMUNITY' },
    { gpuTypeId: 'NVIDIA GeForce RTX 4090', cloudType: 'SECURE' },
    { gpuTypeId: 'NVIDIA GeForce RTX 4090', cloudType: 'COMMUNITY' },
    { gpuTypeId: 'NVIDIA L40S', cloudType: 'SECURE' },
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
      minVcpuCount: 4,
      minMemoryInGb: 16,
      gpuTypeId: cand.gpuTypeId,
      name: `uno-live-${session.id.slice(0, 8)}`,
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

  // Check if any OTHER active session is sharing this same podId right now!
  const otherActive = await db
    .prepare(
      `SELECT COUNT(*) AS cnt FROM live_sessions
       WHERE pod_id = ? AND status IN ('provisioning', 'ready', 'live')`
    )
    .bind(podId)
    .first();

  if (Number(otherActive?.cnt || 0) > 0) {
    // Only clean up the specific ended sessionId on the shared GPU worker, NOT other live rooms!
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

  // Also verify no new session attached within the last few seconds via /health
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

export async function controlReusablePod({ settings, env, action = 'status', podIdOverride = '' }) {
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
      session: { id: 'warmpool', worker_secret: sharedSecret },
      callbackOrigin: WORKER_DIRECT_ORIGIN,
    });
    if (!fresh.ok) return fresh;
    podId = fresh.podId;
    return { ok: true, deployedFresh: true, podId, endpoint: fresh.podEndpoint };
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
