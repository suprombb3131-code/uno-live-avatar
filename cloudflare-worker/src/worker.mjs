import {
  CREDIT_PACKAGES,
  CHARACTER_PRESETS,
  STUDIO_SCENES,
  RVC_VOICES,
  RTMP_PLATFORM_PRESETS,
} from './presets.mjs';
import {
  generateIceServers,
  provisionOrAttachGpuPod,
  releaseGpuPodIfIdle,
  checkGpuWorkerHealth,
  pushGpuSessionUpdate,
  estimateGpuCostPerMin,
  controlReusablePod,
} from './runpod-turn.mjs';
import {
  GPU_BOOTSTRAP_SH,
  GPU_DOWNLOAD_MODELS_PY,
  GPU_HYPERREAL_ENGINE_PY,
  GPU_SERVER_PY,
} from './gpu-bundle.mjs';

const OFFICIAL_ORIGIN = 'https://live.unoaistudio.com';

const DEFAULT_SETTINGS = {
  welcomeBonusCredits: 6,
  rateBasePerMin: 2,
  rateRvcPerMin: 3,
  gpuTypeId: 'NVIDIA L4',
  cloudType: 'SECURE',
  gpuWorkerPort: 8765,
  maxSessionsPerPod: 3,
  idleGraceSeconds: 180,
  dockerImage: 'runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04',
  volumeInGb: 0,
  containerDiskInGb: 40,
  networkVolumeId: '',
  warmPodUrl: '',
  reusablePodId: '',
  runpodApiKey: '',
  stripeSecretKey: '',
  cfTurnKeyId: '',
  cfTurnApiToken: '',
  customTurnUrl: '',
  customTurnUsername: '',
  customTurnCredential: '',
  workerSharedSecret: '',
  adminPasswordHash: '',
};

let schemaInitialized = false;

async function ensureSchema(db) {
  if (schemaInitialized) return;
  await db
    .prepare(
      'CREATE TABLE IF NOT EXISTS kv_settings (k TEXT PRIMARY KEY, v TEXT NOT NULL, updated_at INTEGER NOT NULL)'
    )
    .run();
  schemaInitialized = true;
}

function jsonRes(status, body, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
      ...extraHeaders,
    },
  });
}

function randomHex(bytes = 16) {
  const arr = new Uint8Array(bytes);
  crypto.getRandomValues(arr);
  return Array.from(arr, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function sha256Hex(input) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(String(input)));
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function hashPassword(password, saltHex = null) {
  const salt = saltHex || randomHex(16);
  const enc = new TextEncoder();
  const keyMat = await crypto.subtle.importKey('raw', enc.encode(password), 'PBKDF2', false, ['deriveBits']);
  const bits = await crypto.subtle.deriveBits(
    { name: 'PBKDF2', salt: enc.encode(salt), iterations: 100000, hash: 'SHA-256' },
    keyMat,
    256
  );
  const hashHex = Array.from(new Uint8Array(bits), (b) => b.toString(16).padStart(2, '0')).join('');
  return `pbkdf2$${salt}$${hashHex}`;
}

async function verifyPassword(password, stored) {
  if (!stored || !stored.startsWith('pbkdf2$')) return false;
  const parts = stored.split('$');
  if (parts.length !== 3) return false;
  const computed = await hashPassword(password, parts[1]);
  return computed === stored;
}

async function getSettings(db, env) {
  await ensureSchema(db);
  const row = await db.prepare('SELECT v FROM kv_settings WHERE k = ?').bind('system_settings').first();
  let saved = {};
  if (row?.v) {
    try {
      saved = JSON.parse(row.v);
    } catch {
      saved = {};
    }
  }
  const merged = { ...DEFAULT_SETTINGS, ...saved };
  if (!merged.stripeSecretKey && env.STRIPE_SECRET_KEY) merged.stripeSecretKey = env.STRIPE_SECRET_KEY;
  if (!merged.runpodApiKey && env.RUNPOD_API_KEY) merged.runpodApiKey = env.RUNPOD_API_KEY;
  if (!merged.workerSharedSecret) {
    merged.workerSharedSecret = env.WORKER_SHARED_SECRET || ('unolive_' + randomHex(16));
    await saveSettings(db, merged);
  }
  return merged;
}

async function saveSettings(db, settingsObj) {
  const now = Date.now();
  await db
    .prepare(
      'INSERT INTO kv_settings (k, v, updated_at) VALUES (?, ?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v, updated_at = excluded.updated_at'
    )
    .bind('system_settings', JSON.stringify(settingsObj), now)
    .run();
}

function maskSecret(val) {
  const s = String(val || '').trim();
  if (!s) return '';
  if (s.length <= 8) return '••••••••';
  return `${s.slice(0, 4)}••••••••${s.slice(-4)}`;
}

function parseCookies(cookieHeader) {
  const out = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(';')) {
    const idx = part.indexOf('=');
    if (idx > 0) {
      out[part.slice(0, idx).trim()] = decodeURIComponent(part.slice(idx + 1).trim());
    }
  }
  return out;
}

async function getAuthenticatedUser(request, db) {
  const authHeader = request.headers.get('Authorization') || '';
  let rawToken = '';
  if (authHeader.startsWith('Bearer ')) {
    rawToken = authHeader.slice(7).trim();
  } else {
    const cookies = parseCookies(request.headers.get('Cookie') || '');
    rawToken = cookies.uno_live_token || '';
  }
  if (!rawToken || rawToken.length < 24) return null;

  const tokenHash = await sha256Hex(rawToken);
  const now = Date.now();
  const sess = await db
    .prepare('SELECT user_id, expires_at FROM auth_sessions WHERE token_hash = ?')
    .bind(tokenHash)
    .first();
  if (!sess || Number(sess.expires_at) <= now) return null;

  const user = await db
    .prepare(
      'SELECT id, email, display_name, credits, total_topped_up, total_minutes_streamed, role, created_at FROM users WHERE id = ?'
    )
    .bind(sess.user_id)
    .first();
  return user || null;
}

async function verifyAdminAccess(request, db, env) {
  const headerKey = (request.headers.get('X-Admin-Key') || '').trim();
  if (!headerKey) return { ok: false, status: 401, error: 'กรุณาระบุรหัสผ่านผู้ดูแลระบบ (Admin Key)' };

  const settings = await getSettings(db, env);
  const envAdminKey = (env.ADMIN_KEY || '').trim();

  if (envAdminKey && headerKey === envAdminKey) {
    return { ok: true, settings };
  }

  const inputHash = await sha256Hex(headerKey);
  if (!settings.adminPasswordHash && !envAdminKey) {
    // First-time bootstrap: lock in the owner's chosen Admin Key on first setup!
    if (headerKey.length < 8) {
      return { ok: false, status: 400, error: 'การตั้งรหัสแอดมินครั้งแรก ต้องมีความยาวอย่างน้อย 8 ตัวอักษรครับ' };
    }
    settings.adminPasswordHash = inputHash;
    await saveSettings(db, settings);
    return { ok: true, settings, bootstrapped: true };
  }

  if (settings.adminPasswordHash && inputHash === settings.adminPasswordHash) {
    return { ok: true, settings };
  }

  return { ok: false, status: 403, error: 'รหัสผู้ดูแลระบบไม่ถูกต้อง' };
}

async function adjustUserCreditsAtomic(db, { userId, delta, reason, refId = '', meta = {} }) {
  const now = Date.now();
  const ledgerId = `ldg_${now.toString(36)}_${randomHex(4)}`;

  if (delta < 0) {
    const absCost = Math.abs(delta);
    const upd = await db
      .prepare(
        `UPDATE users
         SET credits = credits - ?,
             total_minutes_streamed = total_minutes_streamed + ?
         WHERE id = ? AND credits >= ?`
      )
      .bind(absCost, reason === 'live_minute_tick' ? 1 : 0, userId, absCost)
      .run();

    if (!upd.meta?.changes) {
      const cur = await db.prepare('SELECT credits FROM users WHERE id = ?').bind(userId).first();
      return { ok: false, insufficient: true, credits: Number(cur?.credits || 0) };
    }
  } else {
    const isTopup = reason === 'stripe_promptpay_topup';
    await db
      .prepare(
        `UPDATE users
         SET credits = credits + ?,
             total_topped_up = total_topped_up + ?
         WHERE id = ?`
      )
      .bind(delta, isTopup ? delta : 0, userId)
      .run();
  }

  const updated = await db.prepare('SELECT credits FROM users WHERE id = ?').bind(userId).first();
  const balanceAfter = Number(updated?.credits || 0);

  await db
    .prepare(
      `INSERT INTO credit_ledger (id, user_id, delta, balance_after, reason, ref_id, meta_json, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(ledgerId, userId, delta, balanceAfter, reason, refId, JSON.stringify(meta), now)
    .run();

  return { ok: true, credits: balanceAfter, ledgerId };
}

async function resolveCharacterImageData(db, userId, characterId) {
  if (!characterId || !characterId.startsWith('cust_')) return null;
  const row = await db
    .prepare('SELECT data_url FROM custom_assets WHERE id = ? AND user_id = ?')
    .bind(characterId, userId)
    .first();
  return row?.data_url || null;
}

async function resolveSceneImageData(db, userId, sceneId) {
  if (!sceneId || !sceneId.startsWith('cust_')) return null;
  const row = await db
    .prepare('SELECT data_url FROM custom_assets WHERE id = ? AND user_id = ?')
    .bind(sceneId, userId)
    .first();
  return row?.data_url || null;
}

// ============================================================================
// Durable Object: LiveSessionCoordinator
// Enforces exact per-minute billing (2 credits/min base, 3 credits/min w/ RVC),
// free GPU warm-up window, 45s mobile disconnect cutoff, and instant RunPod release.
// ============================================================================
export class LiveSessionCoordinator {
  constructor(ctx, env) {
    this.ctx = ctx;
    this.env = env;
  }

  async getState() {
    return (await this.ctx.storage.get('room_state')) || null;
  }

  async saveState(state) {
    await this.ctx.storage.put('room_state', state);
  }

  async fetch(request) {
    const url = new URL(request.url);
    const body = request.method === 'POST' ? await request.json().catch(() => ({})) : {};
    const now = Date.now();

    if (url.pathname === '/init') {
      const state = {
        sessionId: body.sessionId,
        userId: body.userId,
        status: 'provisioning',
        rvcEnabled: Boolean(body.rvcEnabled),
        ratePerMin: Number(body.ratePerMin || 2),
        rateBase: Number(body.rateBase || 2),
        rateRvc: Number(body.rateRvc || 3),
        estCostPerMin: Number(body.estCostPerMin || 0.45),
        podId: body.podId || '',
        podEndpoint: body.podEndpoint || '',
        workerSecret: body.workerSecret || '',
        startedAt: now,
        liveAt: 0,
        lastMinuteChargedAt: 0,
        lastHeartbeatAt: now,
        billedMinutes: 0,
        creditsCharged: 0,
        estCostThb: 0,
        rtmpActive: false,
        endReason: '',
      };
      await this.saveState(state);
      await this.ctx.storage.setAlarm(now + 30000);
      return jsonRes(200, { ok: true, state });
    }

    const state = await this.getState();
    if (!state) return jsonRes(404, { ok: false, error: 'session_not_found' });

    if (url.pathname === '/status') {
      return jsonRes(200, { ok: true, state });
    }

    if (url.pathname === '/touch') {
      if (state.status !== 'ended') {
        state.lastHeartbeatAt = now;
        await this.saveState(state);
      }
      return jsonRes(200, { ok: true, state });
    }

    if (url.pathname === '/mark-live') {
      if (state.status === 'ended') {
        return jsonRes(409, { ok: false, error: 'ห้องไลฟ์สดนี้จบการทำงานไปแล้ว', state });
      }
      state.lastHeartbeatAt = now;
      if (state.status !== 'live') {
        // Charge Minute #1 immediately upon verified WebRTC live media start
        const charge = await adjustUserCreditsAtomic(this.env.DB, {
          userId: state.userId,
          delta: -state.ratePerMin,
          reason: 'live_minute_tick',
          refId: state.sessionId,
          meta: { minute: 1, rvc: state.rvcEnabled, rate: state.ratePerMin },
        });
        if (!charge.ok) {
          await this.terminateRoom(state, 'insufficient_credits');
          return jsonRes(402, { ok: false, error: 'เครดิตไม่เพียงพอสำหรับเริ่มไลฟ์สด', state });
        }
        state.status = 'live';
        state.liveAt = now;
        state.lastMinuteChargedAt = now;
        state.billedMinutes = 1;
        state.creditsCharged += state.ratePerMin;
        state.estCostThb = Number((state.estCostThb + state.estCostPerMin).toFixed(3));

        await this.env.DB.prepare(
          `UPDATE live_sessions
           SET status = 'live', live_at = ?, last_heartbeat_at = ?, billed_minutes = ?, credits_charged = ?, est_cost_thb = ?
           WHERE id = ?`
        )
          .bind(now, now, state.billedMinutes, state.creditsCharged, state.estCostThb, state.sessionId)
          .run();

        await this.saveState(state);
        await this.ctx.storage.setAlarm(now + 20000);
        return jsonRes(200, { ok: true, state, remainingCredits: charge.credits });
      }
      await this.saveState(state);
      return jsonRes(200, { ok: true, state });
    }

    if (url.pathname === '/heartbeat') {
      if (state.status === 'ended') {
        const u = await this.env.DB.prepare('SELECT credits FROM users WHERE id = ?').bind(state.userId).first();
        return jsonRes(200, { ok: true, state, remainingCredits: Number(u?.credits || 0) });
      }
      state.lastHeartbeatAt = now;
      await this.processBillingTickIfDue(state, now);
      await this.saveState(state);
      await this.env.DB.prepare('UPDATE live_sessions SET last_heartbeat_at = ? WHERE id = ?')
        .bind(now, state.sessionId)
        .run();
      const u = await this.env.DB.prepare('SELECT credits FROM users WHERE id = ?').bind(state.userId).first();
      return jsonRes(200, { ok: true, state, remainingCredits: Number(u?.credits || 0) });
    }

    if (url.pathname === '/update-config') {
      if (state.status === 'ended') {
        return jsonRes(409, { ok: false, error: 'ห้องไลฟ์สดจบแล้ว' });
      }
      if (typeof body.rvcEnabled === 'boolean') {
        state.rvcEnabled = body.rvcEnabled;
        state.ratePerMin = state.rvcEnabled ? state.rateRvc : state.rateBase;
      }
      if (typeof body.rtmpActive === 'boolean') {
        state.rtmpActive = body.rtmpActive;
      }
      state.lastHeartbeatAt = now;
      await this.saveState(state);
      await this.env.DB.prepare(
        'UPDATE live_sessions SET rvc_enabled = ?, rate_per_min = ?, last_heartbeat_at = ? WHERE id = ?'
      )
        .bind(state.rvcEnabled ? 1 : 0, state.ratePerMin, now, state.sessionId)
        .run();
      return jsonRes(200, { ok: true, state });
    }

    if (url.pathname === '/stop') {
      await this.terminateRoom(state, body.reason || 'user_stopped');
      const u = await this.env.DB.prepare('SELECT credits FROM users WHERE id = ?').bind(state.userId).first();
      return jsonRes(200, { ok: true, state, remainingCredits: Number(u?.credits || 0) });
    }

    return jsonRes(404, { ok: false, error: 'unknown_do_route' });
  }

  async processBillingTickIfDue(state, now) {
    if (state.status !== 'live' || !state.lastMinuteChargedAt) return;
    while (now - state.lastMinuteChargedAt >= 60000) {
      const nextMinuteNumber = state.billedMinutes + 1;
      const charge = await adjustUserCreditsAtomic(this.env.DB, {
        userId: state.userId,
        delta: -state.ratePerMin,
        reason: 'live_minute_tick',
        refId: state.sessionId,
        meta: { minute: nextMinuteNumber, rvc: state.rvcEnabled, rate: state.ratePerMin },
      });

      if (!charge.ok) {
        await this.terminateRoom(state, 'insufficient_credits');
        return;
      }

      state.lastMinuteChargedAt += 60000;
      state.billedMinutes = nextMinuteNumber;
      state.creditsCharged += state.ratePerMin;
      state.estCostThb = Number((state.estCostThb + state.estCostPerMin).toFixed(3));

      await this.env.DB.prepare(
        `UPDATE live_sessions
         SET billed_minutes = ?, credits_charged = ?, est_cost_thb = ?
         WHERE id = ?`
      )
        .bind(state.billedMinutes, state.creditsCharged, state.estCostThb, state.sessionId)
        .run();
    }
  }

  async terminateRoom(state, reason) {
    if (state.status === 'ended') return;
    const now = Date.now();
    state.status = 'ended';
    state.endedAt = now;
    state.endReason = reason;
    state.rtmpActive = false;
    state.graceCleanupPending = true;
    await this.saveState(state);

    await this.env.DB.prepare(
      `UPDATE live_sessions
       SET status = 'ended', ended_at = ?, end_reason = ?
       WHERE id = ?`
    )
      .bind(now, reason, state.sessionId)
      .run();

    // Tear down ONLY this session's room/RTMP on the GPU worker immediately,
    // while keeping the GPU pod warm for idleGraceSeconds (default 180s = 3 mins)
    // so re-clicking Go Live or another customer joining connects in <0.5s!
    if (state.podEndpoint && state.sessionId) {
      await fetch(`${state.podEndpoint.replace(/\/+$/, '')}/session/cleanup`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(state.workerSecret ? { 'X-Worker-Secret': state.workerSecret } : {}),
        },
        body: JSON.stringify({ sessionId: state.sessionId }),
      }).catch(() => null);
    }

    const settings = await getSettings(this.env.DB, this.env);
    const graceSec = reason === 'provision_timeout' ? 1 : Math.max(0, Number(settings.idleGraceSeconds ?? 180));
    if (graceSec <= 2) {
      state.graceCleanupPending = false;
      await this.saveState(state);
      await releaseGpuPodIfIdle({
        db: this.env.DB,
        settings,
        env: this.env,
        podId: state.podId,
        podEndpoint: state.podEndpoint,
        workerSecret: state.workerSecret,
        sessionId: state.sessionId,
      });
    } else {
      await this.ctx.storage.setAlarm(now + graceSec * 1000);
    }
  }

  async alarm() {
    const state = await this.getState();
    if (!state) return;
    const now = Date.now();

    // Post-stream 3-minute idle grace cleanup -> auto-terminates pod to $0.00/hr if nobody else joined!
    if (state.status === 'ended') {
      if (state.graceCleanupPending) {
        state.graceCleanupPending = false;
        await this.saveState(state);
        const settings = await getSettings(this.env.DB, this.env);
        await releaseGpuPodIfIdle({
          db: this.env.DB,
          settings,
          env: this.env,
          podId: state.podId,
          podEndpoint: state.podEndpoint,
          workerSecret: state.workerSecret,
          sessionId: state.sessionId,
        });
      }
      return;
    }

    // 1. Provisioning safety timeout (10 minutes max if pod fails to wake)
    if (state.status !== 'live' && now - state.startedAt > 600000) {
      await this.terminateRoom(state, 'provision_timeout');
      return;
    }

    // 2. Heartbeat disconnect timeout (45s when live, 240s while waiting in lobby)
    const maxSilenceMs = state.status === 'live' ? 45000 : 240000;
    if (now - state.lastHeartbeatAt > maxSilenceMs) {
      await this.terminateRoom(state, 'heartbeat_timeout');
      return;
    }

    // 3. Atomic 60-second credit deduction
    if (state.status === 'live') {
      await this.processBillingTickIfDue(state, now);
      await this.saveState(state);
    }

    if (state.status !== 'ended') {
      await this.ctx.storage.setAlarm(Date.now() + 20000);
    }
  }
}

// ============================================================================
// Stripe Instant PromptPay Helper
// ============================================================================
async function createStripePromptPayIntent(stripeSecretKey, { amountThb, email, orderId, userId }) {
  const form = new URLSearchParams();
  form.set('amount', String(amountThb * 100)); // satang
  form.set('currency', 'thb');
  form.set('payment_method_types[0]', 'promptpay');
  form.set('payment_method_data[type]', 'promptpay');
  form.set('payment_method_data[billing_details][email]', email || 'customer@live.unoaistudio.com');
  form.set('confirm', 'true');
  form.set('description', `U-NO Live Avatar Credits (${orderId})`);
  form.set('metadata[order_id]', orderId);
  form.set('metadata[user_id]', userId);
  form.set('metadata[platform]', 'live.unoaistudio.com');

  const resp = await fetch('https://api.stripe.com/v1/payment_intents', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${stripeSecretKey}`,
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: form.toString(),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data?.error?.message || `Stripe error HTTP ${resp.status}`);
  }
  const qr = data?.next_action?.promptpay_display_qr_code;
  return {
    paymentIntentId: data.id,
    status: data.status,
    qrPngUrl: qr?.image_url_png || qr?.image_url_svg || '',
    expiresAt: qr?.expires_at ? qr.expires_at * 1000 : Date.now() + 900000,
  };
}

async function fetchStripePaymentIntent(stripeSecretKey, piId) {
  const resp = await fetch(`https://api.stripe.com/v1/payment_intents/${encodeURIComponent(piId)}`, {
    headers: { Authorization: `Bearer ${stripeSecretKey}` },
  });
  if (!resp.ok) return null;
  return await resp.json();
}

// ============================================================================
// Main Cloudflare Worker Router
// ============================================================================
export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;

    if (request.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: {
          'Access-Control-Allow-Origin': url.origin,
          'Access-Control-Allow-Methods': 'GET, HEAD, POST, OPTIONS',
          'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Admin-Key',
        },
      });
    }

    try {
      // ----------------------------------------------------------------------
      // 1. RunPod Self-Bootstrap Endpoints (Zero-Docker-Build GPU Pod Setup!)
      // ----------------------------------------------------------------------
      if (pathname === '/api/gpu-bootstrap.sh' && request.method === 'GET') {
        return new Response(GPU_BOOTSTRAP_SH, {
          status: 200,
          headers: { 'Content-Type': 'text/x-shellscript; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/gpu-download-models.py' && request.method === 'GET') {
        return new Response(GPU_DOWNLOAD_MODELS_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/gpu-hyperreal-engine.py' && request.method === 'GET') {
        return new Response(GPU_HYPERREAL_ENGINE_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/gpu-worker-bundle.py' && request.method === 'GET') {
        return new Response(GPU_SERVER_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }

      if (pathname === '/api/internal/pod-control' && request.method === 'POST') {
        const settings = await getSettings(env.DB, env);
        const secret = (request.headers.get('X-Worker-Secret') || '').trim();
        if (!secret || secret !== settings.workerSharedSecret) {
          return jsonRes(403, { ok: false, error: 'forbidden' });
        }
        const body = await request.json().catch(() => ({}));
        const res = await controlReusablePod({
          settings,
          env,
          action: String(body.action || 'status'),
          podIdOverride: String(body.podId || ''),
        });
        return jsonRes(200, res);
      }

      // ----------------------------------------------------------------------
      // 2. Public Health & Studio Catalog
      // ----------------------------------------------------------------------
      if (pathname === '/api/health') {
        const settings = await getSettings(env.DB, env);
        return jsonRes(200, {
          ok: true,
          service: 'uno-live-avatar-studio',
          domain: OFFICIAL_ORIGIN,
          rates: {
            baseCreditsPerMin: Number(settings.rateBasePerMin || 2),
            rvcCreditsPerMin: Number(settings.rateRvcPerMin || 3),
          },
          gpuConfigured: Boolean(settings.warmPodUrl || settings.runpodApiKey),
          stripeConfigured: Boolean(settings.stripeSecretKey),
          timestamp: Date.now(),
        });
      }

      if (pathname === '/api/public/catalog' && request.method === 'GET') {
        const settings = await getSettings(env.DB, env);
        return jsonRes(200, {
          ok: true,
          rates: {
            basePerMin: Number(settings.rateBasePerMin || 2),
            rvcPerMin: Number(settings.rateRvcPerMin || 3),
            welcomeBonusCredits: Number(settings.welcomeBonusCredits ?? 6),
          },
          gpuReady: Boolean(settings.warmPodUrl || settings.runpodApiKey),
          stripeReady: Boolean(settings.stripeSecretKey),
          packages: CREDIT_PACKAGES,
          characters: CHARACTER_PRESETS,
          scenes: STUDIO_SCENES,
          voices: RVC_VOICES,
          rtmpPlatforms: RTMP_PLATFORM_PRESETS,
        });
      }

      // ----------------------------------------------------------------------
      // 3. Authentication & Profile (/api/auth/*, /api/me)
      // ----------------------------------------------------------------------
      if (pathname === '/api/auth/register' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const email = String(body.email || '').trim().toLowerCase();
        const password = String(body.password || '');
        const displayName = String(body.displayName || email.split('@')[0] || 'Creator').trim().slice(0, 48);

        if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
          return jsonRes(400, { ok: false, error: 'รูปแบบอีเมลไม่ถูกต้องครับ' });
        }
        if (password.length < 6) {
          return jsonRes(400, { ok: false, error: 'รหัสผ่านต้องมีความยาวอย่างน้อย 6 ตัวอักษรครับ' });
        }

        const existing = await env.DB.prepare('SELECT id FROM users WHERE email = ?').bind(email).first();
        if (existing) {
          return jsonRes(409, { ok: false, error: 'อีเมลนี้มีบัญชีอยู่แล้ว กรุณากดเข้าสู่ระบบครับ' });
        }

        const settings = await getSettings(env.DB, env);
        const ip = (request.headers.get('cf-connecting-ip') || 'local').trim();
        const dayAgo = Date.now() - 86400000;
        const recentIpCount = await env.DB.prepare(
          'SELECT COUNT(*) AS cnt FROM users WHERE signup_ip = ? AND created_at > ?'
        )
          .bind(ip, dayAgo)
          .first();

        const grantBonus =
          Number(recentIpCount?.cnt || 0) < 2 ? Math.max(0, Number(settings.welcomeBonusCredits ?? 6)) : 0;

        const now = Date.now();
        const userId = `usr_${now.toString(36)}_${randomHex(6)}`;
        const pwdHash = await hashPassword(password);

        await env.DB.prepare(
          `INSERT INTO users (id, email, password_hash, display_name, credits, signup_ip, created_at, last_login_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
        )
          .bind(userId, email, pwdHash, displayName, grantBonus, ip, now, now)
          .run();

        if (grantBonus > 0) {
          await env.DB.prepare(
            `INSERT INTO credit_ledger (id, user_id, delta, balance_after, reason, ref_id, meta_json, created_at)
             VALUES (?, ?, ?, ?, 'welcome_trial_bonus', 'signup', '{}', ?)`
          )
            .bind(`ldg_${now.toString(36)}_${randomHex(4)}`, userId, grantBonus, grantBonus, now)
            .run();
        }

        const rawToken = randomHex(24);
        const tokenHash = await sha256Hex(rawToken);
        const expiresAt = now + 30 * 86400000;
        await env.DB.prepare(
          'INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)'
        )
          .bind(tokenHash, userId, expiresAt, now)
          .run();

        return jsonRes(
          201,
          {
            ok: true,
            token: rawToken,
            bonusGranted: grantBonus,
            user: {
              id: userId,
              email,
              display_name: displayName,
              credits: grantBonus,
              total_minutes_streamed: 0,
            },
          },
          {
            'Set-Cookie': `uno_live_token=${rawToken}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax`,
          }
        );
      }

      if (pathname === '/api/auth/login' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const email = String(body.email || '').trim().toLowerCase();
        const password = String(body.password || '');

        const user = await env.DB.prepare('SELECT * FROM users WHERE email = ?').bind(email).first();
        if (!user || !(await verifyPassword(password, user.password_hash))) {
          return jsonRes(401, { ok: false, error: 'อีเมลหรือรหัสผ่านไม่ถูกต้องครับ' });
        }

        const now = Date.now();
        await env.DB.prepare('UPDATE users SET last_login_at = ? WHERE id = ?').bind(now, user.id).run();

        const rawToken = randomHex(24);
        const tokenHash = await sha256Hex(rawToken);
        await env.DB.prepare(
          'INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)'
        )
          .bind(tokenHash, user.id, now + 30 * 86400000, now)
          .run();

        return jsonRes(
          200,
          {
            ok: true,
            token: rawToken,
            user: {
              id: user.id,
              email: user.email,
              display_name: user.display_name,
              credits: user.credits,
              total_minutes_streamed: user.total_minutes_streamed,
            },
          },
          {
            'Set-Cookie': `uno_live_token=${rawToken}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax`,
          }
        );
      }

      if (pathname === '/api/auth/logout' && request.method === 'POST') {
        const cookies = parseCookies(request.headers.get('Cookie') || '');
        const rawToken =
          (request.headers.get('Authorization') || '').replace(/^Bearer\s+/i, '').trim() ||
          cookies.uno_live_token ||
          '';
        if (rawToken) {
          const th = await sha256Hex(rawToken);
          await env.DB.prepare('DELETE FROM auth_sessions WHERE token_hash = ?').bind(th).run();
        }
        return jsonRes(
          200,
          { ok: true },
          { 'Set-Cookie': 'uno_live_token=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax' }
        );
      }

      if (pathname === '/api/me' && request.method === 'GET') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(200, { ok: true, authenticated: false, user: null });

        const customAssets = await env.DB.prepare(
          'SELECT id, kind, name, mode, data_url, created_at FROM custom_assets WHERE user_id = ? ORDER BY created_at DESC LIMIT 20'
        )
          .bind(user.id)
          .all();

        const recentLedger = await env.DB.prepare(
          'SELECT id, delta, balance_after, reason, ref_id, created_at FROM credit_ledger WHERE user_id = ? ORDER BY created_at DESC LIMIT 15'
        )
          .bind(user.id)
          .all();

        const activeSession = await env.DB.prepare(
          `SELECT id, engine_mode, character_id, bg_scene_id, rvc_enabled, rate_per_min, obs_token, status, billed_minutes, credits_charged
           FROM live_sessions WHERE user_id = ? AND status IN ('provisioning', 'ready', 'live')
           ORDER BY started_at DESC LIMIT 1`
        )
          .bind(user.id)
          .first();

        return jsonRes(200, {
          ok: true,
          authenticated: true,
          user,
          customAssets: customAssets.results || [],
          ledger: recentLedger.results || [],
          activeSession: activeSession || null,
        });
      }

      // ----------------------------------------------------------------------
      // 4. Custom Character Portrait / Studio Room Upload
      // ----------------------------------------------------------------------
      if (pathname === '/api/assets/upload' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบก่อนอัปโหลดรูปภาพครับ' });

        const body = await request.json().catch(() => ({}));
        const kind = body.kind === 'scene' ? 'scene' : 'character';
        const mode = body.mode === 'liveportrait' ? 'liveportrait' : 'faceswap';
        const name = String(body.name || (kind === 'scene' ? 'ฉากสตูดิโอของฉัน' : 'นางแบบของฉัน'))
          .trim()
          .slice(0, 48);
        const dataUrl = String(body.dataUrl || '');

        if (!/^data:image\/(jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(dataUrl)) {
          return jsonRes(400, { ok: false, error: 'รองรับเฉพาะไฟล์รูปภาพ JPG, PNG หรือ WebP เท่านั้นครับ' });
        }
        if (dataUrl.length > 4_800_000) {
          return jsonRes(413, { ok: false, error: 'ขนาดไฟล์รูปต้องไม่เกิน 3.5 MB ครับ' });
        }

        const cntRow = await env.DB.prepare('SELECT COUNT(*) AS cnt FROM custom_assets WHERE user_id = ?')
          .bind(user.id)
          .first();
        if (Number(cntRow?.cnt || 0) >= 20) {
          return jsonRes(400, { ok: false, error: 'บันทึกตัวละคร/ฉากส่วนตัวได้สูงสุด 20 รายการ กรุณาลบรายการเก่าออกก่อนครับ' });
        }

        const assetId = `cust_${Date.now().toString(36)}_${randomHex(4)}`;
        await env.DB.prepare(
          'INSERT INTO custom_assets (id, user_id, kind, name, mode, data_url, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)'
        )
          .bind(assetId, user.id, kind, name, mode, dataUrl, Date.now())
          .run();

        return jsonRes(201, {
          ok: true,
          asset: { id: assetId, kind, name, mode, data_url: dataUrl },
        });
      }

      if (pathname === '/api/assets/delete' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });
        const body = await request.json().catch(() => ({}));
        await env.DB.prepare('DELETE FROM custom_assets WHERE id = ? AND user_id = ?')
          .bind(String(body.assetId || ''), user.id)
          .run();
        return jsonRes(200, { ok: true });
      }

      // ----------------------------------------------------------------------
      // 5. Instant PromptPay QR Credit Top-Up (/api/topup/*)
      // ----------------------------------------------------------------------
      if (pathname === '/api/topup/create-promptpay' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบก่อนเติมเครดิตครับ' });

        const body = await request.json().catch(() => ({}));
        const pkg = CREDIT_PACKAGES.find((p) => p.id === body.packageId);
        if (!pkg) return jsonRes(400, { ok: false, error: 'ไม่พบแพ็กเกจเครดิตที่เลือก' });

        const settings = await getSettings(env.DB, env);
        if (!settings.stripeSecretKey) {
          return jsonRes(400, {
            ok: false,
            error: 'ระบบชำระเงิน PromptPay กำลังตั้งค่า กรุณาติดต่อผู้ดูแลระบบเพื่อเติมเครดิตครับ',
          });
        }

        const orderId = `top_${Date.now().toString(36)}_${randomHex(4)}`;
        const stripeRes = await createStripePromptPayIntent(settings.stripeSecretKey, {
          amountThb: pkg.amount_thb,
          email: user.email,
          orderId,
          userId: user.id,
        });

        await env.DB.prepare(
          `INSERT INTO topup_orders (id, user_id, package_id, credits, amount_thb, stripe_pi_id, status, qr_image_url, created_at)
           VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)`
        )
          .bind(
            orderId,
            user.id,
            pkg.id,
            pkg.total_credits,
            pkg.amount_thb,
            stripeRes.paymentIntentId,
            stripeRes.qrPngUrl,
            Date.now()
          )
          .run();

        return jsonRes(200, {
          ok: true,
          orderId,
          package: pkg,
          qrImageUrl: stripeRes.qrPngUrl,
          expiresAt: stripeRes.expiresAt,
        });
      }

      if (pathname === '/api/topup/status' && request.method === 'GET') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const orderId = String(url.searchParams.get('orderId') || '');
        const order = await env.DB.prepare('SELECT * FROM topup_orders WHERE id = ? AND user_id = ?')
          .bind(orderId, user.id)
          .first();
        if (!order) return jsonRes(404, { ok: false, error: 'ไม่พบรายการเติมเครดิต' });

        if (order.status === 'paid') {
          const freshUser = await env.DB.prepare('SELECT credits FROM users WHERE id = ?').bind(user.id).first();
          return jsonRes(200, { ok: true, status: 'paid', credits: Number(freshUser?.credits || 0) });
        }

        const settings = await getSettings(env.DB, env);
        if (settings.stripeSecretKey && order.stripe_pi_id) {
          const pi = await fetchStripePaymentIntent(settings.stripeSecretKey, order.stripe_pi_id);
          if (pi?.status === 'succeeded') {
            const lock = await env.DB.prepare(
              `UPDATE topup_orders SET status = 'paid', paid_at = ? WHERE id = ? AND status = 'pending'`
            )
              .bind(Date.now(), order.id)
              .run();
            if (lock.meta?.changes) {
              const adj = await adjustUserCreditsAtomic(env.DB, {
                userId: user.id,
                delta: Number(order.credits),
                reason: 'stripe_promptpay_topup',
                refId: order.id,
                meta: { amount_thb: order.amount_thb, pi: order.stripe_pi_id },
              });
              return jsonRes(200, {
                ok: true,
                status: 'paid',
                creditsAdded: order.credits,
                credits: adj.credits,
              });
            }
          }
        }

        return jsonRes(200, { ok: true, status: order.status });
      }

      // ----------------------------------------------------------------------
      // 6. Real-Time Live Avatar Session Lifecycle (/api/live/*)
      // ----------------------------------------------------------------------
      if (pathname === '/api/live/start' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบก่อนเปิดห้องไลฟ์สดครับ' });

        const body = await request.json().catch(() => ({}));
        const settings = await getSettings(env.DB, env);

        const engineMode = body.engineMode === 'liveportrait' ? 'liveportrait' : 'faceswap';
        const rvcEnabled = Boolean(body.rvcEnabled);
        const rateBase = Number(settings.rateBasePerMin || 2);
        const rateRvc = Number(settings.rateRvcPerMin || 3);
        const ratePerMin = rvcEnabled ? rateRvc : rateBase;
        const minRequiredCredits = ratePerMin * 2;

        if (Number(user.credits) < minRequiredCredits) {
          return jsonRes(402, {
            ok: false,
            code: 'INSUFFICIENT_CREDITS',
            requiredCredits: minRequiredCredits,
            currentCredits: user.credits,
            error: `ต้องมีเครดิตอย่างน้อย ${minRequiredCredits} เครดิต (สำหรับไลฟ์ 2 นาทีแรก) กรุณาเติมเครดิตก่อนเริ่มไลฟ์สดครับ`,
          });
        }

        // End any stale session belonging to this user first
        const prev = await env.DB.prepare(
          `SELECT id FROM live_sessions WHERE user_id = ? AND status IN ('provisioning', 'ready', 'live')`
        )
          .bind(user.id)
          .all();
        for (const oldRow of prev.results || []) {
          const oldStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(oldRow.id));
          await oldStub.fetch('https://do/stop', {
            method: 'POST',
            body: JSON.stringify({ reason: 'superseded_by_new_session' }),
          });
        }

        const now = Date.now();
        const sessionId = `liv_${now.toString(36)}_${randomHex(5)}`;
        const obsToken = randomHex(18);
        const workerSecret = settings.workerSharedSecret;
        const characterId = String(body.characterId || 'preset_praew');
        const bgSceneId = String(body.bgSceneId || 'modern_shelf');
        const beautyLevel = Math.min(100, Math.max(0, Number(body.beautyLevel ?? 75)));
        const rvcVoiceId = String(body.rvcVoiceId || 'thai_sweet_host');
        const rtmpTargets = Array.isArray(body.rtmpTargets) ? body.rtmpTargets.slice(0, 3) : [];

        const sessionRecord = {
          id: sessionId,
          user_id: user.id,
          worker_secret: workerSecret,
        };

        const podRes = await provisionOrAttachGpuPod({
          db: env.DB,
          settings,
          env,
          session: sessionRecord,
          callbackOrigin: url.origin,
        });

        if (!podRes.ok) {
          return jsonRes(503, {
            ok: false,
            code: podRes.code || 'GPU_PROVISION_FAILED',
            error: podRes.error,
          });
        }

        const initStatus = podRes.ready ? 'ready' : 'provisioning';

        await env.DB.prepare(
          `INSERT INTO live_sessions (
            id, user_id, engine_mode, character_id, bg_scene_id, beauty_level,
            rvc_enabled, rvc_voice_id, rate_per_min, rtmp_targets_json,
            pod_id, pod_endpoint, obs_token, worker_secret, status, started_at, last_heartbeat_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
          .bind(
            sessionId,
            user.id,
            engineMode,
            characterId,
            bgSceneId,
            beautyLevel,
            rvcEnabled ? 1 : 0,
            rvcVoiceId,
            ratePerMin,
            JSON.stringify(rtmpTargets),
            podRes.podId,
            podRes.podEndpoint,
            obsToken,
            workerSecret,
            initStatus,
            now,
            now
          )
          .run();

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        await doStub.fetch('https://do/init', {
          method: 'POST',
          body: JSON.stringify({
            sessionId,
            userId: user.id,
            rvcEnabled,
            ratePerMin,
            rateBase,
            rateRvc,
            estCostPerMin: podRes.estCostPerMin,
            podId: podRes.podId,
            podEndpoint: podRes.podEndpoint,
            workerSecret,
          }),
        });

        const iceServers = await generateIceServers(settings, env);
        const obsUrl = `${url.origin}/obs?sid=${encodeURIComponent(sessionId)}&token=${encodeURIComponent(obsToken)}`;

        return jsonRes(200, {
          ok: true,
          session: {
            id: sessionId,
            status: initStatus,
            podMode: podRes.mode,
            ready: podRes.ready,
            engineMode,
            characterId,
            bgSceneId,
            beautyLevel,
            rvcEnabled,
            rvcVoiceId,
            ratePerMin,
            obsUrl,
          },
          iceServers,
        });
      }

      if (pathname === '/api/live/status' && request.method === 'GET') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const sessionId = String(url.searchParams.get('sessionId') || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess) return jsonRes(404, { ok: false, error: 'ไม่พบห้องไลฟ์สดนี้' });

        let gpuReady = sess.status === 'ready' || sess.status === 'live';
        if (!gpuReady && sess.status === 'provisioning' && sess.pod_endpoint) {
          const health = await checkGpuWorkerHealth(sess.pod_endpoint, sess.worker_secret);
          if (health.ok) {
            gpuReady = true;
            await env.DB.prepare(`UPDATE live_sessions SET status = 'ready' WHERE id = ? AND status = 'provisioning'`)
              .bind(sessionId)
              .run();
          }
        }

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const doRes = await doStub.fetch('https://do/touch', { method: 'POST', body: '{}' });
        const doJson = await doRes.json().catch(() => ({}));

        return jsonRes(200, {
          ok: true,
          gpuReady,
          session: {
            id: sess.id,
            status: doJson.state?.status === 'ended' ? 'ended' : (gpuReady && sess.status === 'provisioning' ? 'ready' : sess.status),
            billedMinutes: doJson.state?.billedMinutes || sess.billed_minutes,
            creditsCharged: doJson.state?.creditsCharged || sess.credits_charged,
            ratePerMin: doJson.state?.ratePerMin || sess.rate_per_min,
            rvcEnabled: Boolean(doJson.state?.rvcEnabled ?? sess.rvc_enabled),
            rtmpActive: Boolean(doJson.state?.rtmpActive),
            endReason: doJson.state?.endReason || sess.end_reason || '',
          },
          remainingCredits: user.credits,
        });
      }

      if (pathname === '/api/live/ws' && request.method === 'GET') {
        if ((request.headers.get('Upgrade') || '').toLowerCase() !== 'websocket') {
          return jsonRes(426, { ok: false, error: 'Expected WebSocket Upgrade' });
        }
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const sessionId = String(url.searchParams.get('sessionId') || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || sess.status === 'ended' || !sess.pod_endpoint) {
          return jsonRes(404, { ok: false, error: 'ห้องไลฟ์สดไม่อยู่ในสถานะพร้อมเชื่อมต่อ' });
        }

        const customCharData = await resolveCharacterImageData(env.DB, user.id, sess.character_id);
        const customSceneData = await resolveSceneImageData(env.DB, user.id, sess.bg_scene_id);

        const upstreamHttpUrl = `${sess.pod_endpoint.replace(/\/+$/, '')}/ws/live?sessionId=${encodeURIComponent(
          sess.id
        )}&secret=${encodeURIComponent(sess.worker_secret)}`;

        const upstreamResp = await fetch(upstreamHttpUrl, {
          headers: {
            Upgrade: 'websocket',
            'User-Agent': 'Mozilla/5.0 (compatible; UNO-Live-Avatar/1.0)',
          },
        });

        const upstreamWs = upstreamResp.webSocket;
        if (!upstreamWs) {
          return jsonRes(502, { ok: false, error: 'ไม่สามารถเปิดท่อสตรีมสดกับเครื่อง GPU ได้ กรุณาลองอีกครั้งครับ' });
        }
        upstreamWs.accept();

        // Start atomic per-minute billing upon verified GPU stream open
        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const markRes = await doStub.fetch('https://do/mark-live', { method: 'POST', body: '{}' });
        const markData = await markRes.json().catch(() => ({}));
        if (!markRes.ok) {
          try {
            upstreamWs.close(1008, 'insufficient_credits');
          } catch {}
          return jsonRes(markRes.status, { ok: false, error: markData.error || 'เครดิตไม่เพียงพอ' });
        }

        // Push initial room configuration (character, studio scene, beauty, RVC, RTMP) immediately
        try {
          upstreamWs.send(
            JSON.stringify({
              type: 'config',
              config: {
                engineMode: sess.engine_mode,
                characterId: sess.character_id,
                characterDataUrl: customCharData,
                bgSceneId: sess.bg_scene_id,
                bgSceneDataUrl: customSceneData,
                beautyLevel: sess.beauty_level,
                rvcEnabled: Boolean(sess.rvc_enabled),
                rvcVoiceId: sess.rvc_voice_id,
                rtmpTargets: JSON.parse(sess.rtmp_targets_json || '[]'),
              },
            })
          );
        } catch {}

        const pair = new WebSocketPair();
        const [clientWs, serverWs] = Object.values(pair);
        serverWs.accept();

        try {
          serverWs.send(
            JSON.stringify({
              type: 'live_ready',
              billing: markData.state,
              remainingCredits: markData.remainingCredits,
            })
          );
        } catch {}

        serverWs.addEventListener('message', (ev) => {
          try {
            upstreamWs.send(ev.data);
          } catch {}
        });
        upstreamWs.addEventListener('message', (ev) => {
          try {
            serverWs.send(ev.data);
          } catch {}
        });
        serverWs.addEventListener('close', () => {
          try {
            upstreamWs.close();
          } catch {}
        });
        upstreamWs.addEventListener('close', () => {
          try {
            serverWs.close();
          } catch {}
        });

        return new Response(null, { status: 101, webSocket: clientWs });
      }

      if (pathname === '/api/live/signal' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || sess.status === 'ended') {
          return jsonRes(404, { ok: false, error: 'ห้องไลฟ์สดไม่อยู่ในสถานะพร้อมเชื่อมต่อ' });
        }

        const customCharData = await resolveCharacterImageData(env.DB, user.id, sess.character_id);
        const customSceneData = await resolveSceneImageData(env.DB, user.id, sess.bg_scene_id);

        const upstreamResp = await fetch(`${sess.pod_endpoint.replace(/\/+$/, '')}/webrtc/offer`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Worker-Secret': sess.worker_secret,
          },
          body: JSON.stringify({
            sessionId: sess.id,
            role: 'publisher',
            sdp: body.sdp,
            type: body.type,
            config: {
              engineMode: sess.engine_mode,
              characterId: sess.character_id,
              characterDataUrl: customCharData,
              bgSceneId: sess.bg_scene_id,
              bgSceneDataUrl: customSceneData,
              beautyLevel: sess.beauty_level,
              rvcEnabled: Boolean(sess.rvc_enabled),
              rvcVoiceId: sess.rvc_voice_id,
              rtmpTargets: JSON.parse(sess.rtmp_targets_json || '[]'),
            },
          }),
        });

        const answerJson = await upstreamResp.json().catch(() => null);
        if (!upstreamResp.ok || !answerJson?.sdp) {
          return jsonRes(502, {
            ok: false,
            error: answerJson?.error || 'เครื่อง GPU กำลังเตรียมโมเดล กรุณารอสักครู่แล้วลองอีกครั้งครับ',
          });
        }

        // Start per-minute credit metering now that WebRTC media pipeline is negotiated!
        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const markRes = await doStub.fetch('https://do/mark-live', { method: 'POST', body: '{}' });
        const markData = await markRes.json().catch(() => ({}));
        if (!markRes.ok) {
          return jsonRes(markRes.status, { ok: false, error: markData.error || 'ไม่สามารถเริ่มตัดเครดิตได้' });
        }

        return jsonRes(200, {
          ok: true,
          sdp: answerJson.sdp,
          type: answerJson.type,
          billing: markData.state,
          remainingCredits: markData.remainingCredits,
        });
      }

      if (pathname === '/api/live/heartbeat' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT id FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess) return jsonRes(404, { ok: false, error: 'ไม่พบห้องไลฟ์สด' });

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const hbRes = await doStub.fetch('https://do/heartbeat', { method: 'POST', body: '{}' });
        const hbData = await hbRes.json();
        return jsonRes(200, hbData);
      }

      if (pathname === '/api/live/update' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || sess.status === 'ended') {
          return jsonRes(404, { ok: false, error: 'ห้องไลฟ์สดสิ้นสุดแล้ว' });
        }

        const engineMode = body.engineMode || sess.engine_mode;
        const characterId = body.characterId || sess.character_id;
        const bgSceneId = body.bgSceneId || sess.bg_scene_id;
        const beautyLevel = body.beautyLevel !== undefined ? Number(body.beautyLevel) : sess.beauty_level;
        const rvcEnabled = body.rvcEnabled !== undefined ? Boolean(body.rvcEnabled) : Boolean(sess.rvc_enabled);
        const rvcVoiceId = body.rvcVoiceId || sess.rvc_voice_id;
        const rtmpTargets = Array.isArray(body.rtmpTargets)
          ? body.rtmpTargets.slice(0, 3)
          : JSON.parse(sess.rtmp_targets_json || '[]');
        const rtmpActive = Boolean(body.rtmpActive);

        await env.DB.prepare(
          `UPDATE live_sessions
           SET engine_mode = ?, character_id = ?, bg_scene_id = ?, beauty_level = ?,
               rvc_enabled = ?, rvc_voice_id = ?, rtmp_targets_json = ?
           WHERE id = ?`
        )
          .bind(
            engineMode,
            characterId,
            bgSceneId,
            beautyLevel,
            rvcEnabled ? 1 : 0,
            rvcVoiceId,
            JSON.stringify(rtmpTargets),
            sessionId
          )
          .run();

        const customCharData = await resolveCharacterImageData(env.DB, user.id, characterId);
        const customSceneData = await resolveSceneImageData(env.DB, user.id, bgSceneId);

        const gpuPush = await pushGpuSessionUpdate(sess.pod_endpoint, sess.worker_secret, sessionId, '/config', {
          engineMode,
          characterId,
          characterDataUrl: customCharData,
          bgSceneId,
          bgSceneDataUrl: customSceneData,
          beautyLevel,
          rvcEnabled,
          rvcVoiceId,
          rtmpTargets,
          rtmpActive,
        });

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const doRes = await doStub.fetch('https://do/update-config', {
          method: 'POST',
          body: JSON.stringify({ rvcEnabled, rtmpActive }),
        });
        const doData = await doRes.json();

        return jsonRes(200, {
          ok: true,
          gpuUpdated: gpuPush.ok,
          state: doData.state,
        });
      }

      if (pathname === '/api/live/stop' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT id FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess) return jsonRes(404, { ok: false, error: 'ไม่พบห้องไลฟ์สด' });

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const stopRes = await doStub.fetch('https://do/stop', {
          method: 'POST',
          body: JSON.stringify({ reason: 'user_stopped' }),
        });
        const stopData = await stopRes.json();
        return jsonRes(200, stopData);
      }

      // ----------------------------------------------------------------------
      // 7. OBS Studio / TikTok Live Studio Clean Browser Source Viewer API
      // ----------------------------------------------------------------------
      if (pathname === '/api/obs/ws' && request.method === 'GET') {
        if ((request.headers.get('Upgrade') || '').toLowerCase() !== 'websocket') {
          return jsonRes(426, { ok: false, error: 'Expected WebSocket Upgrade' });
        }
        const sessionId = String(url.searchParams.get('sid') || '');
        const obsToken = String(url.searchParams.get('token') || '');
        const sess = await env.DB.prepare(
          'SELECT id, pod_endpoint, obs_token, worker_secret, status FROM live_sessions WHERE id = ?'
        )
          .bind(sessionId)
          .first();
        if (!sess || sess.obs_token !== obsToken || sess.status === 'ended' || !sess.pod_endpoint) {
          return jsonRes(403, { ok: false, error: 'ลิงก์ OBS ไม่ถูกต้องหรือห้องไลฟ์ปิดแล้ว' });
        }

        const upstreamHttpUrl = `${sess.pod_endpoint.replace(/\/+$/, '')}/ws/viewer?sessionId=${encodeURIComponent(
          sess.id
        )}&secret=${encodeURIComponent(sess.worker_secret)}`;

        const upstreamResp = await fetch(upstreamHttpUrl, {
          headers: {
            Upgrade: 'websocket',
            'User-Agent': 'Mozilla/5.0 (compatible; UNO-Live-Avatar/1.0)',
          },
        });
        const upstreamWs = upstreamResp.webSocket;
        if (!upstreamWs) {
          return jsonRes(502, { ok: false, error: 'รอผู้ไลฟ์สดเริ่มส่งภาพ...' });
        }
        upstreamWs.accept();

        const pair = new WebSocketPair();
        const [clientWs, serverWs] = Object.values(pair);
        serverWs.accept();

        upstreamWs.addEventListener('message', (ev) => {
          try {
            serverWs.send(ev.data);
          } catch {}
        });
        serverWs.addEventListener('close', () => {
          try {
            upstreamWs.close();
          } catch {}
        });
        upstreamWs.addEventListener('close', () => {
          try {
            serverWs.close();
          } catch {}
        });

        return new Response(null, { status: 101, webSocket: clientWs });
      }

      if (pathname === '/api/obs/signal' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const obsToken = String(body.obsToken || '');

        const sess = await env.DB.prepare(
          'SELECT id, pod_endpoint, obs_token, worker_secret, status FROM live_sessions WHERE id = ?'
        )
          .bind(sessionId)
          .first();

        if (!sess || sess.obs_token !== obsToken || sess.status === 'ended') {
          return jsonRes(403, { ok: false, error: 'ลิงก์ OBS Browser Source ไม่ถูกต้องหรือห้องไลฟ์ปิดแล้ว' });
        }

        const settings = await getSettings(env.DB, env);
        const iceServers = await generateIceServers(settings, env);

        if (body.action === 'ice') {
          return jsonRes(200, { ok: true, status: sess.status, iceServers });
        }

        const upstream = await fetch(`${sess.pod_endpoint.replace(/\/+$/, '')}/webrtc/viewer`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Worker-Secret': sess.worker_secret,
          },
          body: JSON.stringify({
            sessionId: sess.id,
            sdp: body.sdp,
            type: body.type,
          }),
        });
        const ans = await upstream.json().catch(() => null);
        if (!upstream.ok || !ans?.sdp) {
          return jsonRes(502, { ok: false, error: ans?.error || 'ยังไม่มีสัญญาณภาพจากผู้ไลฟ์หลัก' });
        }
        return jsonRes(200, { ok: true, sdp: ans.sdp, type: ans.type });
      }

      // ----------------------------------------------------------------------
      // 8. Owner Admin Console API (/api/admin/*)
      // ----------------------------------------------------------------------
      if (pathname.startsWith('/api/admin/')) {
        const auth = await verifyAdminAccess(request, env.DB, env);
        if (!auth.ok) return jsonRes(auth.status, { ok: false, error: auth.error });
        const { settings } = auth;

        if (pathname === '/api/admin/overview' && request.method === 'GET') {
          const statsUsers = await env.DB.prepare(
            'SELECT COUNT(*) AS totalUsers, COALESCE(SUM(credits), 0) AS circulatingCredits, COALESCE(SUM(total_minutes_streamed), 0) AS totalMinutes FROM users'
          ).first();
          const statsTopup = await env.DB.prepare(
            `SELECT COALESCE(SUM(amount_thb), 0) AS totalRevenueThb, COUNT(*) AS paidOrders FROM topup_orders WHERE status = 'paid'`
          ).first();
          const statsSessions = await env.DB.prepare(
            `SELECT COALESCE(SUM(credits_charged), 0) AS totalCreditsBurned, COALESCE(SUM(est_cost_thb), 0) AS totalEstGpuCostThb FROM live_sessions`
          ).first();
          const activeSessions = await env.DB.prepare(
            `SELECT s.*, u.email, u.display_name
             FROM live_sessions s
             LEFT JOIN users u ON u.id = s.user_id
             WHERE s.status IN ('provisioning', 'ready', 'live')
             ORDER BY s.started_at DESC`
          ).all();
          const recentUsers = await env.DB.prepare(
            `SELECT id, email, display_name, credits, total_topped_up, total_minutes_streamed, created_at
             FROM users ORDER BY created_at DESC LIMIT 30`
          ).all();

          const burnedThb = Number(statsSessions?.totalCreditsBurned || 0);
          const estCostThb = Number(statsSessions?.totalEstGpuCostThb || 0);
          const grossMarginPct =
            burnedThb > 0 ? Number((((burnedThb - estCostThb) / burnedThb) * 100).toFixed(1)) : 76.0;

          return jsonRes(200, {
            ok: true,
            bootstrapped: Boolean(auth.bootstrapped),
            metrics: {
              totalUsers: Number(statsUsers?.totalUsers || 0),
              circulatingCredits: Number(statsUsers?.circulatingCredits || 0),
              totalMinutesStreamed: Number(statsUsers?.totalMinutes || 0),
              totalRevenueThb: Number(statsTopup?.totalRevenueThb || 0),
              paidOrders: Number(statsTopup?.paidOrders || 0),
              totalCreditsBurned: burnedThb,
              totalEstGpuCostThb: Number(estCostThb.toFixed(2)),
              estNetProfitThb: Number((burnedThb - estCostThb).toFixed(2)),
              grossMarginPct,
              currentEstCostPerMinThb: estimateGpuCostPerMin(settings.gpuTypeId, settings.cloudType, 1),
            },
            settings: {
              welcomeBonusCredits: settings.welcomeBonusCredits,
              rateBasePerMin: settings.rateBasePerMin,
              rateRvcPerMin: settings.rateRvcPerMin,
              gpuTypeId: settings.gpuTypeId,
              cloudType: settings.cloudType,
              gpuWorkerPort: settings.gpuWorkerPort,
              maxSessionsPerPod: settings.maxSessionsPerPod,
              idleGraceSeconds: settings.idleGraceSeconds,
              dockerImage: settings.dockerImage,
              volumeInGb: settings.volumeInGb,
              containerDiskInGb: settings.containerDiskInGb,
              networkVolumeId: settings.networkVolumeId,
              warmPodUrl: settings.warmPodUrl,
              reusablePodId: settings.reusablePodId,
              cfTurnKeyId: settings.cfTurnKeyId,
              customTurnUrl: settings.customTurnUrl,
              customTurnUsername: settings.customTurnUsername,
              runpodApiKeyMasked: maskSecret(settings.runpodApiKey),
              stripeSecretKeyMasked: maskSecret(settings.stripeSecretKey),
              cfTurnApiTokenMasked: maskSecret(settings.cfTurnApiToken),
              hasRunpodKey: Boolean(settings.runpodApiKey),
              hasStripeKey: Boolean(settings.stripeSecretKey),
              hasTurnToken: Boolean(settings.cfTurnApiToken || settings.customTurnCredential),
            },
            activeSessions: activeSessions.results || [],
            recentUsers: recentUsers.results || [],
          });
        }

        if (pathname === '/api/admin/settings' && request.method === 'POST') {
          const body = await request.json().catch(() => ({}));
          const updatableFields = [
            'welcomeBonusCredits',
            'rateBasePerMin',
            'rateRvcPerMin',
            'gpuTypeId',
            'cloudType',
            'gpuWorkerPort',
            'maxSessionsPerPod',
            'idleGraceSeconds',
            'dockerImage',
            'volumeInGb',
            'containerDiskInGb',
            'networkVolumeId',
            'warmPodUrl',
            'reusablePodId',
            'cfTurnKeyId',
            'customTurnUrl',
            'customTurnUsername',
          ];
          for (const key of updatableFields) {
            if (body[key] !== undefined) settings[key] = body[key];
          }
          if (typeof body.runpodApiKey === 'string' && body.runpodApiKey.trim()) {
            settings.runpodApiKey = body.runpodApiKey.trim();
          }
          if (typeof body.stripeSecretKey === 'string' && body.stripeSecretKey.trim()) {
            settings.stripeSecretKey = body.stripeSecretKey.trim();
          }
          if (typeof body.cfTurnApiToken === 'string' && body.cfTurnApiToken.trim()) {
            settings.cfTurnApiToken = body.cfTurnApiToken.trim();
          }
          if (typeof body.customTurnCredential === 'string' && body.customTurnCredential.trim()) {
            settings.customTurnCredential = body.customTurnCredential.trim();
          }
          if (typeof body.newAdminKey === 'string' && body.newAdminKey.trim().length >= 8) {
            settings.adminPasswordHash = await sha256Hex(body.newAdminKey.trim());
          }
          await saveSettings(env.DB, settings);
          return jsonRes(200, { ok: true, message: 'บันทึกการตั้งค่าระบบเรียบร้อยแล้วครับ' });
        }

        if (pathname === '/api/admin/grant-credits' && request.method === 'POST') {
          const body = await request.json().catch(() => ({}));
          const email = String(body.email || '').trim().toLowerCase();
          const delta = Math.trunc(Number(body.credits || 0));
          const note = String(body.note || 'admin_adjustment').slice(0, 80);

          if (!email || !delta) {
            return jsonRes(400, { ok: false, error: 'กรุณาระบุอีเมลผู้ใช้และจำนวนเครดิตที่ต้องการเพิ่ม/ลด' });
          }

          const target = await env.DB.prepare('SELECT id, email FROM users WHERE email = ?').bind(email).first();
          if (!target) return jsonRes(404, { ok: false, error: `ไม่พบบัญชีอีเมล ${email}` });

          const adj = await adjustUserCreditsAtomic(env.DB, {
            userId: target.id,
            delta,
            reason: 'admin_manual_grant',
            refId: 'admin',
            meta: { note },
          });
          if (!adj.ok) return jsonRes(400, { ok: false, error: 'เครดิตคงเหลือของผู้ใช้ไม่พอสำหรับการหักลบ' });

          return jsonRes(200, { ok: true, email: target.email, newBalance: adj.credits });
        }

        if (pathname === '/api/admin/force-stop' && request.method === 'POST') {
          const body = await request.json().catch(() => ({}));
          const sessionId = String(body.sessionId || '');
          const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
          await doStub.fetch('https://do/stop', {
            method: 'POST',
            body: JSON.stringify({ reason: 'admin_force_stopped' }),
          });
          return jsonRes(200, { ok: true });
        }
      }

      // ----------------------------------------------------------------------
      // 9. Static Assets Serving (Cloudflare [assets] serves /admin & /obs natively)
      // ----------------------------------------------------------------------
      return env.ASSETS.fetch(request);
    } catch (err) {
      return jsonRes(500, {
        ok: false,
        error: String(err?.message || 'เกิดข้อผิดพลาดภายในระบบ กรุณาลองใหม่อีกครั้ง'),
      });
    }
  },
};
