import {
  ENGINE_TIERS,
  PERSONA_TEMPLATES,
  CREDIT_PACKAGES,
  CHARACTER_PRESETS,
  STUDIO_SCENES,
  RVC_VOICES,
  ROOM_ACOUSTIC_PRESETS,
  BGM_PRESET_TRACKS,
  RTMP_PLATFORM_PRESETS,
} from './presets.mjs';
import {
  generateIceServers,
  provisionOrAttachGpuPod,
  releaseGpuPodIfIdle,
  checkGpuWorkerHealth,
  pushGpuSessionUpdate,
  renderGpuPreviewMp4,
  estimateGpuCostPerMin,
  controlReusablePod,
  resolvePodTier,
} from './runpod-turn.mjs';
import {
  GPU_BOOTSTRAP_SH,
  GPU_DOWNLOAD_MODELS_PY,
  GPU_HYPERREAL_ENGINE_PY,
  GPU_MUSETALK_RUNNER_PY,
  GPU_AUTONOMOUS_DIRECTOR_PY,
  GPU_PERSONALIVE_RUNNER_PY,
  GPU_EDITALIVE_RUNNER_PY,
  GPU_SERVER_PY,
  LOCAL_STUDIO_BAT,
} from './gpu-bundle.mjs';

const OFFICIAL_ORIGIN = 'https://live.unoaistudio.com';

const DEFAULT_SETTINGS = {
  welcomeBonusCredits: 6,
  rateBasePerMin: 2,
  ratePersonaPerMin: 3,
  rateVipPerMin: 6,
  rateRvcAddonPerMin: 1,
  rateRvcPerMin: 3,
  gpuTypeId: 'NVIDIA GeForce RTX 4090',
  cloudType: 'SECURE',
  gpuWorkerPort: 8765,
  maxSessionsPerPod: 8,
  idleGraceSeconds: 180,
  // Pre-baked MuseTalk 1.5 FP16 + ONNXRuntime-GPU All-in-One Image (zero pip/apt/model download on RunPod boot!)
  dockerImage: 'ghcr.io/suprombb3131-code/uno-live-avatar:musetalk-v6.0',
  vipDockerImage: 'ghcr.io/suprombb3131-code/uno-live-avatar:musetalk-v6.0',
  volumeInGb: 0,
  containerDiskInGb: 50,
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

function normalizeEngineMode(raw) {
  const m = String(raw || 'autonomous_twin').trim().toLowerCase();
  if (m === 'wan_vip' || m === 'editalive' || m === 'vip' || m === 'wan_animate') return 'wan_vip';
  return 'autonomous_twin';
}

function computeSessionRatePerMin(engineMode, _rvcEnabled, settings) {
  const mode = normalizeEngineMode(engineMode);
  const base =
    mode === 'wan_vip'
      ? Number(settings.rateVipPerMin || 6)
      : Number(settings.rateBasePerMin || 2);
  return Math.max(1, base);
}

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
  if (!merged.unoDefaultApiKey && env.UNO_DEFAULT_API_KEY) merged.unoDefaultApiKey = env.UNO_DEFAULT_API_KEY;
  if (!merged.geminiApiKey && env.GEMINI_API_KEY) merged.geminiApiKey = env.GEMINI_API_KEY;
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
    const reqUrl = new URL(request.url);
    const qTok = (reqUrl.searchParams.get('token') || '').trim();
    if (qTok && qTok.length >= 24) {
      rawToken = qTok;
    } else {
      const cookies = parseCookies(request.headers.get('Cookie') || '');
      rawToken = cookies.uno_live_token || '';
    }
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
  const settings = await getSettings(db, env);
  const headerKey = (request.headers.get('X-Admin-Key') || '').trim();
  if (!headerKey) {
    const authedUser = await getAuthenticatedUser(request, db);
    if (authedUser && isOwnerAccountEmail(authedUser.email)) {
      return { ok: true, settings };
    }
    return { ok: false, status: 401, error: 'กรุณาระบุรหัสผ่านผู้ดูแลระบบ (Admin Key)' };
  }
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
        engineMode: normalizeEngineMode(body.engineMode),
        rvcEnabled: Boolean(body.rvcEnabled),
        ratePerMin: Number(body.ratePerMin || 3),
        rateFaceswap: Number(body.rateFaceswap || 2),
        ratePersona: Number(body.ratePersona || 3),
        rateVip: Number(body.rateVip || 6),
        rateRvcAddon: Number(body.rateRvcAddon || 1),
        estCostPerMin: Number(body.estCostPerMin || 0.48),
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
      if (body.engineMode) {
        state.engineMode = normalizeEngineMode(body.engineMode);
      }
      if (typeof body.rvcEnabled === 'boolean') {
        state.rvcEnabled = body.rvcEnabled;
      }
      const modeBase =
        state.engineMode === 'wan_vip'
          ? Number(state.rateVip || 6)
          : state.engineMode === 'personalive'
            ? Number(state.ratePersona || 3)
            : Number(state.rateFaceswap || 2);
      state.ratePerMin = modeBase + (state.rvcEnabled ? Number(state.rateRvcAddon || 1) : 0);
      if (typeof body.rtmpActive === 'boolean') {
        state.rtmpActive = body.rtmpActive;
      }
      state.lastHeartbeatAt = now;
      await this.saveState(state);
      await this.env.DB.prepare(
        'UPDATE live_sessions SET engine_mode = ?, rvc_enabled = ?, rate_per_min = ?, last_heartbeat_at = ? WHERE id = ?'
      )
        .bind(state.engineMode || 'personalive', state.rvcEnabled ? 1 : 0, state.ratePerMin, now, state.sessionId)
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

    // 1. Provisioning safety timeout (12 minutes max if cold 14B VIP pod is downloading weights)
    if (state.status !== 'live' && now - state.startedAt > 720000) {
      await this.terminateRoom(state, 'provision_timeout');
      return;
    }

    // 2. Heartbeat disconnect timeout (45s when live, 540s while waiting in lobby)
    const maxSilenceMs = state.status === 'live' ? 45000 : 540000;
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
// 24/7 Non-Repeating Smart Thai Live-Commerce Brain (Gemini 2.5 Flash + Google Gemma 3 12B Edge AI)
// ============================================================================
async function generateSmartThaiLiveScript(env, settings, payload = {}) {
  const task = payload.task === 'chat_reply' ? 'chat_reply' : 'autopitch';
  const personaMode = String(payload.personaMode || 'seller');
  const hostName = String(payload.hostName || 'น้องลูกพีช').slice(0, 32);
  const channelTopic = String(payload.channelTopic || 'เซรั่มบำรุงผิวฉ่ำโกลว์ โปรส่งฟรีเฉพาะในไลฟ์นี้').slice(0, 260);
  const gender = payload.gender === 'male' ? 'male' : 'female';
  const emoStyle = String(payload.voiceEmotionStyle || (gender === 'male' ? 'male_hype' : 'sweet_plead'));
  const pipVisible = Boolean(payload.pipVisible);
  const angleIndex = Number(payload.angleIndex || 0);
  const timePrefix = String(payload.timePrefix || '').trim();
  const viewerUser = String(payload.viewerUser || 'ลูกค้า').slice(0, 28);
  const viewerQuestion = String(payload.viewerQuestion || '').slice(0, 200);
  const prod = payload.product && typeof payload.product === 'object' ? payload.product : null;
  const recentHistory = Array.isArray(payload.recentHistory) ? payload.recentHistory.slice(-10) : [];

  const emoPrompts = {
    sweet_plead: 'โทนแม่ค้าสาวไทยเสียงหวาน ออดอ้อนน่าเอ็นดู มีหางเสียงละมุน เช่น นะคะทุกคนขา, เลยน้า, อ้อนเลยนะคะ, นะคะคนดี',
    flash_urgent: 'โทนแม่ค้าไลฟ์สดเร่งโปรนาทีทอง ตื่นเต้น ไฟลุก กระฉับกระเฉง กระตุ้นให้รีบคว้าสิทธิ์ทันที มีคำว่า นาทีทอง!, ด่วนเลยค่า!, คุ้มไม่ไหว!',
    beauty_viral: 'โทนบิวตี้บล็อกเกอร์ป้ายยาอินเนอร์ฉ่ำ เล่าความฟินของเนื้อสัมผัสเหมือนเพื่อนสาวป้ายยาของดีที่ใช้เองแล้วชอบมาก',
    queen_confident: 'โทนแม่ค้าตัวแม่มั่นใจ เสียงพุ่งคมชัด เชียร์สนุก ปิดการขายเฉียบขาด',
    sassy_diva: 'โทนสายเอนเตอร์เทนจริตตัวแม่ สนุกสนาน ขี้เล่น มีมุกน่ารักหยุดนิ้วคนเลื่อนฟีด เช่น จึ้งมากแม่!, ของมันต้องมีค่าซิส!',
    male_hype: 'โทนหนุ่มนักขายสายแฟลชเซลล์ พลังล้น ตื่นเต้น จริงใจ ลงท้าย ครับ/นะครับทุกคน!',
  };
  const angles = [
    'เปิดหัว 3 วินาทีแรกดึงคนเลื่อนฟีดให้หยุดฟังด้วยคำถามจี้ใจ',
    'ขยี้ปัญหาที่ลูกค้าเจอบ่อย แล้วเชื่อมเข้าจุดเด่นสินค้าแบบเห็นภาพชัด',
    'บรรยายความฟินและสัมผัสตอนใช้จริงแบบอินเนอร์จัดเต็ม',
    'จัดโปรนาทีทองเร่งตัดสินใจ คุ้มเหมือนแจกฟรีเฉพาะคนดูไลฟ์นี้',
    'อ้อนลูกค้าขอกดหัวใจเคาะจอ และชวนพิมพ์ทักทายพูดคุยในแชตสด',
    'เล่าความประทับใจของลูกค้าที่กลับมาซื้อซ้ำด้วยน้ำเสียงตื่นเต้น',
    'เทียบความคุ้มค่า หารเฉลี่ยต่อวันแค่หลักสิบบาทแต่ดูแลตัวเองได้เต็มที่',
    'คลายความกังวลเรื่องความอ่อนโยน ใช้ง่าย มือใหม่ก็ประทับใจ',
    'ปล่อยมุกขายของน่ารักเป็นกันเอง สไตล์ไลฟ์สดไทยที่ไม่น่าเบื่อ',
    'สรุปสิทธิ์ส่งฟรีและของแถมมัดใจคนที่เพิ่งเลื่อนเข้ามาใหม่',
    'ชวนเช็กสภาพผิว/ความต้องการของคนดูในแชต เดี๋ยวช่วยแนะนำให้รายคน',
    'ย้ำความพิเศษของล็อตหน้าไลฟ์วันนี้ หมดรอบนี้ไม่ได้ราคานี้แล้ว',
  ];
  const chosenAngle = angles[Math.abs(angleIndex) % angles.length];
  const ctaInstruction = pipVisible && prod
    ? `ชวนกดสั่งที่ตะกร้าเบอร์ ${prod.slotNum || 1} ได้เลย`
    : 'ห้ามพูดคำว่า "ป้ายตะกร้าซ้ายมือ" หรืออ้างอิงกรอบป้ายบนจอ ให้ชวนลูกค้าพิมพ์ CF ในแชตหรือกดรับสิทธิ์โปรหน้าไลฟ์ได้เลย';
  const histStr = recentHistory.length ? recentHistory.map((x) => `- ${String(x).slice(0, 120)}`).join('\n') : '(ยังไม่มี)';
  const prodInfo = prod
    ? `สินค้า: ${prod.name || ''} | ราคาโปร: ${prod.salePrice || ''} บาท (ปกติ ${prod.normalPrice || ''} บาท) | โปรเสริม: ${prod.promoBadge || ''} | จุดเด่น: ${(prod.sellingPoints || []).join(', ')}`
    : `หัวข้อหลักของไลฟ์: ${channelTopic}`;

  const sysPrompt =
    `คุณคือ "${hostName}" นักไลฟ์สดมืออาชีพ (${gender === 'male' ? 'ชาย' : 'หญิง'}) โหมด ${personaMode}\n` +
    `อินเนอร์และจังหวะการพูด: ${emoPrompts[emoStyle] || emoPrompts.sweet_plead}\n` +
    `กฎเหล็ก: แต่งเฉพาะบทพูดภาษาไทยธรรมชาติสำหรับออกเสียงจริง ความยาว 2 ประโยคกระชับ (ประมาณ 150-230 ตัวอักษร) ` +
    `ห้ามใส่อีโมจิ ห้ามใส่เครื่องหมายดอกจัน ห้ามใส่วงเล็บกำกับท่าทาง ${ctaInstruction} ` +
    `ห้ามใช้คำต้องห้าม (รักษาหายขาด, ขาวถาวร, เห็นผล100%, แอดไลน์) และห้ามซ้ำมุกหรือรูปประโยคเดิมในประวัติต่อไปนี้:\n${histStr}`;

  const userPrompt =
    task === 'chat_reply'
      ? `ผู้ชมในไลฟ์ชื่อ "@${viewerUser}" พิมพ์ถามสดว่า: "${viewerQuestion}"\n${prodInfo}\nจงเรียกชื่อคุณ${viewerUser} ตอบคำถามเฉพาะรายอย่างฉลาด ตรงประเด็น อบอุ่นมีอินเนอร์ และปิดการขายอย่างเป็นธรรมชาติ!`
      : `${timePrefix ? `คำทักทายเวลาสด: "${timePrefix}"\n` : ''}โจทย์มุมขายรอบนี้: ${chosenAngle}\n${prodInfo}\nจงพูดดำเนินรายการไลฟ์สดรอบถัดไปให้สดใหม่ มีชีวิตชีวา ไม่ซ้ำประโยคเดิม!`;

  const cleanOutput = (raw) => {
    let s = String(raw || '')
      .replace(/[\*#_`~<>[\]()]/g, ' ')
      .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, '')
      .replace(/^(บทพูด|คำตอบ|ข้อความ)\s*:\s*/iu, '')
      .replace(/^["'“”]+|["'“”]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    if (s.length > 260) {
      s = s.slice(0, 255).replace(/\s+\S*$/, '').trim();
    }
    return s;
  };

  // 1. Direct Google Gemini 3.5 Flash-Lite Interactions API when key is configured
  const geminiKey = String(payload.geminiApiKey || settings?.geminiApiKey || env?.GEMINI_API_KEY || '').trim();
  if (geminiKey) {
    try {
      const gResp = await fetch('https://generativelanguage.googleapis.com/v1/interactions', {
        method: 'POST',
        headers: {
          'x-goog-api-key': geminiKey,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: 'gemini-3.5-flash-lite',
          store: false,
          system_instruction: sysPrompt,
          input: userPrompt,
          generation_config: { thinking_level: 'minimal' },
        }),
      });
      if (gResp.ok) {
        const gj = await gResp.json();
        let combined = '';
        for (const stp of gj?.steps || []) {
          if (stp?.type === 'model_output') {
            for (const c of stp?.content || []) {
              if (c?.type === 'text' && c?.text) combined += c.text;
            }
          }
        }
        const txt = cleanOutput(combined || gj?.output_text || '');
        if (txt.length >= 24) {
          return { ok: true, engine: 'gemini-3.5-flash-lite', script: txt };
        }
      }
    } catch {}
  }

  // 2. Built-In Zero-Key Google Gemma 3 12B Instruct (`@cf/google/gemma-3-12b-it`) on Cloudflare Edge GPU!
  if (env?.AI) {
    for (const cfModel of ['@cf/google/gemma-3-12b-it', '@cf/meta/llama-3.3-70b-instruct-fp8-fast']) {
      try {
        const msgs = cfModel.includes('gemma')
          ? [{ role: 'user', content: `${sysPrompt}\n\n---\n${userPrompt}` }]
          : [
              { role: 'system', content: sysPrompt },
              { role: 'user', content: userPrompt },
            ];
        const aiRes = await env.AI.run(cfModel, {
          messages: msgs,
          max_tokens: 180,
          temperature: 0.92,
        });
        const rawTxt = aiRes?.response || aiRes?.choices?.[0]?.message?.content || '';
        const txt = cleanOutput(rawTxt);
        if (txt.length >= 24) {
          return { ok: true, engine: cfModel.includes('gemma') ? 'google-gemma-3-12b-flash' : 'edge-llama-3.3-70b', script: txt };
        }
      } catch {}
    }
  }

  return { ok: false, error: 'llm_unavailable' };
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
      if (pathname === '/api/gpu-musetalk-runner.py' && request.method === 'GET') {
        return new Response(GPU_MUSETALK_RUNNER_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/gpu-autonomous-director.py' && request.method === 'GET') {
        return new Response(GPU_AUTONOMOUS_DIRECTOR_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/local-worker-kit.bat' && request.method === 'GET') {
        return new Response(LOCAL_STUDIO_BAT, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Disposition': 'attachment; filename="start-local-studio.bat"',
            'Cache-Control': 'no-store',
          },
        });
      }
      if (pathname === '/api/gpu-personalive-runner.py' && request.method === 'GET') {
        return new Response(GPU_PERSONALIVE_RUNNER_PY, {
          status: 200,
          headers: { 'Content-Type': 'text/x-python; charset=utf-8', 'Cache-Control': 'no-store' },
        });
      }
      if (pathname === '/api/gpu-editalive-runner.py' && request.method === 'GET') {
        return new Response(GPU_EDITALIVE_RUNNER_PY, {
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
          engineMode: String(body.engineMode || 'personalive'),
        });
        return jsonRes(200, res);
      }

      if (pathname === '/api/internal/llm-script' && request.method === 'POST') {
        const settings = await getSettings(env.DB, env);
        const secret = (request.headers.get('X-Worker-Secret') || '').trim();
        if (!secret || secret !== settings.workerSharedSecret) {
          return jsonRes(403, { ok: false, error: 'forbidden' });
        }
        const body = await request.json().catch(() => ({}));
        const llmRes = await generateSmartThaiLiveScript(env, settings, body);
        return jsonRes(llmRes.ok ? 200 : 502, llmRes);
      }

      if (pathname === '/api/live/generate-script' && request.method === 'POST') {
        const settings = await getSettings(env.DB, env);
        const body = await request.json().catch(() => ({}));
        const chosenVoice = RVC_VOICES.find((v) => v.id === body.voiceId);
        const llmRes = await generateSmartThaiLiveScript(env, settings, {
          ...body,
          gender: chosenVoice?.gender || body.gender || 'female',
          voiceEmotionStyle: chosenVoice?.emotion_style || body.voiceEmotionStyle || 'sweet_plead',
        });
        return jsonRes(llmRes.ok ? 200 : 502, llmRes);
      }

      // ----------------------------------------------------------------------
      // 2. Public Health & Studio Catalog
      // ----------------------------------------------------------------------
      if (pathname === '/api/health') {
        const settings = await getSettings(env.DB, env);
        return jsonRes(200, {
          ok: true,
          service: 'uno-live-avatar-studio',
          version: '3.0.0',
          domain: OFFICIAL_ORIGIN,
          rates: {
            faceswapCreditsPerMin: Number(settings.rateBasePerMin || 2),
            personaliveCreditsPerMin: Number(settings.ratePersonaPerMin || 3),
            wanVipCreditsPerMin: Number(settings.rateVipPerMin || 6),
            rvcAddonPerMin: Number(settings.rateRvcAddonPerMin || 1),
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
            personaPerMin: Number(settings.ratePersonaPerMin || 3),
            vipPerMin: Number(settings.rateVipPerMin || 6),
            rvcAddonPerMin: Number(settings.rateRvcAddonPerMin || 1),
            rvcPerMin: Number(settings.rateRvcPerMin || 3),
            welcomeBonusCredits: Number(settings.welcomeBonusCredits ?? 6),
          },
          gpuReady: Boolean(settings.warmPodUrl || settings.runpodApiKey),
          stripeReady: Boolean(settings.stripeSecretKey),
          engineTiers: ENGINE_TIERS,
          personaTemplates: PERSONA_TEMPLATES,
          packages: CREDIT_PACKAGES,
          characters: CHARACTER_PRESETS,
          scenes: STUDIO_SCENES,
          voices: RVC_VOICES,
          roomAcoustics: ROOM_ACOUSTIC_PRESETS,
          bgmTracks: BGM_PRESET_TRACKS,
          hasSystemGeminiKey: Boolean(settings.geminiApiKey || env.GEMINI_API_KEY),
          rtmpPlatforms: RTMP_PLATFORM_PRESETS,
        });
      }

      if (pathname === '/api/voices/sync' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const unoKey = String(body.unoApiKey || '').trim();
        if (!/^uno_sk_[a-f0-9]{48}$/i.test(unoKey)) {
          return jsonRes(400, {
            ok: false,
            error: 'รูปแบบคีย์ U-NO ไม่ถูกต้อง (ต้องขึ้นต้นด้วย uno_sk_ จากหน้า unoaidubbing.com/developers ครับ)',
          });
        }
        const callUnoDubbing = (targetUrl, init = {}) =>
          env.UNO_DUBBING && String(targetUrl).startsWith('https://unoaidubbing.com')
            ? env.UNO_DUBBING.fetch(targetUrl, init)
            : fetch(targetUrl, init);

        const mcpResp = await callUnoDubbing('https://unoaidubbing.com/mcp', {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${unoKey.toLowerCase()}`,
            'Content-Type': 'application/json',
            Accept: 'application/json',
            'User-Agent': 'UNO-Live-Studio/6.0',
          },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'tools/call',
            params: { name: 'uno_list_catalog_and_voices', arguments: {} },
          }),
        });
        const mcpJson = await mcpResp.json().catch(() => ({}));
        let sc = mcpJson?.result?.structuredContent;
        if (!sc && Array.isArray(mcpJson?.result?.content)) {
          const txtItem = mcpJson.result.content.find((c) => c?.type === 'text' && c?.text);
          if (txtItem) {
            try { sc = JSON.parse(txtItem.text); } catch {}
          }
        }
        const priv = sc?.private_voices || [];
        const synced = priv.slice(0, 500).map((pv) => ({
          id: pv.narrator_voice_id || pv.voice_id,
          group: 'uno_private',
          name_th: `👑 เสียงสร้างเอง U-NO · ${pv.name || pv.voice_name || 'Custom Voice'}`,
        }));
        return jsonRes(200, { ok: true, count: synced.length, privateVoices: synced });
      }

      if (pathname === '/api/voices/preview' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const settings = await getSettings(env.DB, env);
        const unoKey = String(body.unoApiKey || settings.unoDefaultApiKey || env.UNO_DEFAULT_API_KEY || '').trim();
        const geminiKey = String(body.geminiApiKey || settings.geminiApiKey || env.GEMINI_API_KEY || '').trim();
        const voiceId = String(body.voiceId || 'seller_sweet_plead').trim();
        const chosenPreset = RVC_VOICES.find((v) => v.id === voiceId);

        const emoSamples = {
          sweet_plead: 'ทุกคนขาา วันนี้มีโปรพิเศษเฉพาะในไลฟ์นี้มาอ้อนกันสดๆ เลยน้า คุ้มมากจริงๆ รีบกดรับสิทธิ์กันนะคะคนดี',
          flash_urgent: 'ทุกคนขา นาทีทองไฟลุกมาแล้วค่า! โปรลดพิเศษพร้อมส่งฟรีเฉพาะในไลฟ์นี้ รีบคว้าด่วนก่อนหมดรอบเลยนะคะ!',
          beauty_viral: 'บอกเลยว่าตัวนี้ใช้เองแล้วเลิฟมากทุกคน เนื้อฉ่ำซึมไวไม่เหนียวผิวเลย ใครอยากผิวโกลว์สวยต้องลองจริงๆ ค่า',
          queen_confident: 'ใครเลื่อนมาเจอไลฟ์นี้ถือว่าโชคดีมากค่ะ คัดตัวท็อปคุณภาพพรีเมียมมาให้ในราคาสุดคุ้ม รีบจัดด่วนเลยค่ะ!',
          sassy_diva: 'จึ้งมากแม่! โปรรอบนี้ลดแรงแบบไม่เกรงใจใคร ของมันต้องมีติดบ้านไว้เลยค่าซิส รีบตำด่วนๆ เลยค่า!',
          male_hype: 'สวัสดีครับทุกคน! โปรแฟลชเซลล์รอบพิเศษมาแล้วครับ คุ้มกว่านี้ไม่มีอีกแล้ว รีบกดรับสิทธิ์หน้าไลฟ์ด่วนเลยครับ!',
        };
        const defaultSample =
          (chosenPreset?.emotion_style && emoSamples[chosenPreset.emotion_style]) ||
          'สวัสดีค่ะทุกคน ทดสอบเสียงพากย์อินเนอร์แม่ค้าไลฟ์สดจากคลัง U-NO ชัดแจ๋วพร้อมปิดการขายแล้วค่ะ';
        const text = String(body.text || defaultSample).slice(0, 220);

        // 0A. Google Gemini 3.8 Flash TTS Studio Voices (Native 24kHz WAV via Interactions API!)
        if (chosenPreset?.group === 'gemini_flash_tts' || voiceId.startsWith('gemini_')) {
          if (geminiKey) {
            for (const gemModel of ['gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts']) {
              try {
                const gemResp = await fetch('https://generativelanguage.googleapis.com/v1beta/interactions', {
                  method: 'POST',
                  headers: {
                    'x-goog-api-key': geminiKey,
                    'Content-Type': 'application/json',
                  },
                  body: JSON.stringify({
                    model: gemModel,
                    store: false,
                    input: [
                      {
                        type: 'user_input',
                        content: [
                          {
                            type: 'text',
                            text,
                            annotations: chosenPreset?.gemini_style
                              ? [{ type: 'speech_metadata', style: chosenPreset.gemini_style }]
                              : [],
                          },
                        ],
                      },
                    ],
                    response_format: { type: 'audio' },
                    generation_config: {
                      speech_config: [{ voice: chosenPreset?.gemini_voice || 'Leda' }],
                    },
                  }),
                });
                if (gemResp.ok) {
                  const gemJson = await gemResp.json();
                  let audioB64 = '';
                  let mimeT = 'audio/wav';
                  for (const stp of gemJson?.steps || []) {
                    if (stp?.type === 'model_output') {
                      for (const c of stp?.content || []) {
                        if (c?.type === 'audio' && c?.data) {
                          audioB64 = c.data;
                          if (c.mime_type) mimeT = c.mime_type;
                        }
                      }
                    }
                  }
                  if (audioB64) {
                    return jsonRes(200, {
                      ok: true,
                      voiceId,
                      voiceEngineUsed: gemModel.replace(/[.-]/g, '_'),
                      audioDataUrl: `data:${mimeT};base64,${audioB64}`,
                    });
                  }
                }
              } catch {}
            }
          }
          // Instant zero-fail preview fallback if user hasn't pasted a Gemini API key yet
          const pairedSample = chosenPreset?.paired_seller_sample || 'seller_sweet_plead';
          return jsonRes(200, {
            ok: true,
            voiceId,
            voiceEngineUsed: 'paired_seller_preview',
            needsGeminiKeyHint: !geminiKey,
            audioDataUrl: `/voices/${encodeURIComponent(pairedSample)}.mp3`,
          });
        }

        // 0B. Instant <50ms pre-baked real U-NO Studio sample playback for all 6 built-in Expressive Live-Seller voices!
        if (chosenPreset?.group === 'uno_expressive_seller' && !body.forceDynamicText) {
          return jsonRes(200, {
            ok: true,
            voiceId,
            voiceEngineUsed: 'uno_expressive_seller',
            audioDataUrl: `/voices/${encodeURIComponent(voiceId)}.mp3`,
          });
        }

        // If a warm Cloud GPU pod is currently active/ready, synthesize preview audio directly on Cloud GPU!
        try {
          const graceCut = Date.now() - Math.max(30, Number(settings.idleGraceSeconds ?? 180)) * 1000;
          const warmRow = await env.DB.prepare(
            `SELECT pod_endpoint, worker_secret FROM live_sessions
             WHERE pod_endpoint != '' AND (status IN ('ready', 'live') OR ended_at > ?)
             ORDER BY started_at DESC LIMIT 1`
          )
            .bind(graceCut)
            .first();
          const ep = (settings.warmPodUrl || warmRow?.pod_endpoint || '').trim().replace(/\/+$/, '');
          const sec = warmRow?.worker_secret || settings.workerSharedSecret || '';
          if (ep && voiceId.startsWith('uno_live_')) {
            const wResp = await fetch(`${ep}/voices/preview`, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                ...(sec ? { 'X-Worker-Secret': sec } : {}),
              },
              body: JSON.stringify({ voiceId, text, unoApiKey: unoKey, preferUnoCloudClone: true }),
            });
            const wJson = await wResp.json().catch(() => null);
            if (wResp.ok && wJson?.audioDataUrl) {
              return jsonRes(200, wJson);
            }
          }
        } catch {}

        // For ultra-fast instant neural voices (`uno_live_*`) OR when no U-NO key is configured
        if (voiceId.startsWith('uno_live_') || !/^uno_sk_[a-f0-9]{48}$/i.test(unoKey)) {
          if (!voiceId.startsWith('private:')) {
            try {
              const gUrl = `https://translate.googleapis.com/translate_tts?ie=UTF-8&client=gtx&tl=th&q=${encodeURIComponent(text.slice(0, 180))}`;
              const gResp = await fetch(gUrl, {
                headers: { 'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0 Safari/537.36' },
              });
              if (gResp.ok) {
                const ab = await gResp.arrayBuffer();
                if (ab.byteLength > 256) {
                  const u8 = new Uint8Array(ab);
                  let bin = '';
                  for (let k = 0; k < u8.length; k += 8192) {
                    bin += String.fromCharCode(...u8.subarray(k, k + 8192));
                  }
                  return jsonRes(200, {
                    ok: true,
                    voiceId,
                    voiceEngineUsed: 'google_neural_cloud_tts',
                    audioDataUrl: `data:audio/mpeg;base64,${btoa(bin)}`,
                  });
                }
              }
            } catch {}
          }
          return jsonRes(400, {
            ok: false,
            error: 'สำหรับเสียงโคลนส่วนตัว U-NO กรุณาวางคีย์ uno_sk_... ด้านล่างครับ',
          });
        }

        const targetUnoVoiceId = chosenPreset?.uno_voice_id || voiceId;
        const fallbackUnoVoiceId = chosenPreset?.fallback_uno_voice_id || '';
        const targetUnoStyle = chosenPreset?.uno_style || 'commercial';
        const headers = {
          Authorization: `Bearer ${unoKey.toLowerCase()}`,
          'Content-Type': 'application/json',
          Accept: 'application/json',
          'User-Agent': 'UNO-Live-Studio/6.0',
        };
        const callUnoDubbing = (targetUrl, init = {}) =>
          env.UNO_DUBBING && String(targetUrl).startsWith('https://unoaidubbing.com')
            ? env.UNO_DUBBING.fetch(targetUrl, init)
            : fetch(targetUrl, init);

        const runMcpVoiceJob = async (vidToUse) => {
          const startResp = await callUnoDubbing('https://unoaidubbing.com/mcp', {
            method: 'POST',
            headers,
            body: JSON.stringify({
              jsonrpc: '2.0',
              id: 10,
              method: 'tools/call',
              params: {
                name: 'uno_narrate_text_audio',
                arguments: {
                  text_script_mode: 'verbatim',
                  source_text: text,
                  target_language: 'th',
                  narrator_style: targetUnoStyle,
                  voice_id: vidToUse,
                  bgm_enabled: false,
                },
              },
            }),
          });
          const startJson = await startResp.json().catch(() => ({}));
          let startSc = startJson?.result?.structuredContent;
          if (!startSc && Array.isArray(startJson?.result?.content)) {
            const ti = startJson.result.content.find((c) => c?.type === 'text' && c?.text);
            if (ti) { try { startSc = JSON.parse(ti.text); } catch {} }
          }
          const jobId = startSc?.job_id;
          if (!jobId) return null;
          for (let i = 0; i < 4; i++) {
            const pollResp = await callUnoDubbing('https://unoaidubbing.com/mcp', {
              method: 'POST',
              headers,
              body: JSON.stringify({
                jsonrpc: '2.0',
                id: 11,
                method: 'tools/call',
                params: {
                  name: 'uno_get_job_status_and_downloads',
                  arguments: { job_id: jobId, engine: 'narrator', wait_seconds: 16 },
                },
              }),
            });
            const pollJson = await pollResp.json().catch(() => ({}));
            let pollSc = pollJson?.result?.structuredContent;
            if (!pollSc && Array.isArray(pollJson?.result?.content)) {
              const ti = pollJson.result.content.find((c) => c?.type === 'text' && c?.text);
              if (ti) { try { pollSc = JSON.parse(ti.text); } catch {} }
            }
            if (pollSc?.state === 'succeeded' && pollSc?.downloads?.audio_mp3_url) {
              const audioResp = await callUnoDubbing(pollSc.downloads.audio_mp3_url, {
                headers: { 'User-Agent': 'UNO-Live-Studio/6.0' },
              });
              const ab = await audioResp.arrayBuffer();
              const u8 = new Uint8Array(ab);
              let bin = '';
              for (let k = 0; k < u8.length; k += 8192) {
                bin += String.fromCharCode(...u8.subarray(k, k + 8192));
              }
              return `data:audio/mpeg;base64,${btoa(bin)}`;
            }
            if (pollSc?.state === 'failed' || pollSc?.state === 'cancelled') break;
          }
          return null;
        };

        let audioDataUrl = await runMcpVoiceJob(targetUnoVoiceId);
        if (!audioDataUrl && fallbackUnoVoiceId && fallbackUnoVoiceId !== targetUnoVoiceId) {
          audioDataUrl = await runMcpVoiceJob(fallbackUnoVoiceId);
        }
        if (audioDataUrl) {
          return jsonRes(200, {
            ok: true,
            voiceId,
            voiceEngineUsed: chosenPreset?.group === 'uno_expressive_seller' ? 'uno_expressive_seller' : 'uno_studio_clone',
            audioDataUrl,
          });
        }
        return jsonRes(504, { ok: false, error: 'U-NO Studio ใช้เวลาสังเคราะห์เสียงนานเกินกำหนด ลองกดฟังอีกครั้งครับ' });
      }

      // ----------------------------------------------------------------------
      // 3. Authentication & Profile (/api/auth/*, /api/me)
      // ----------------------------------------------------------------------
      const OWNER_EMAIL = 'arunsuprom4@gmail.com';
      const issuePasswordlessOwnerLogin = async () => {
        const now = Date.now();
        const ip = (request.headers.get('cf-connecting-ip') || 'owner').trim();
        let ownerUser = await env.DB.prepare('SELECT * FROM users WHERE email = ?').bind(OWNER_EMAIL).first();
        if (!ownerUser) {
          const ownerId = `usr_owner_${now.toString(36)}`;
          const pwdHash = await hashPassword(randomHex(16));
          await env.DB.prepare(
            `INSERT INTO users (id, email, password_hash, display_name, credits, signup_ip, created_at, last_login_at)
             VALUES (?, ?, ?, 'UNO AI Admin', 500, ?, ?, ?)`
          )
            .bind(ownerId, OWNER_EMAIL, pwdHash, ip, now, now)
            .run();
          ownerUser = await env.DB.prepare('SELECT * FROM users WHERE id = ?').bind(ownerId).first();
        } else {
          const nextCredits = Math.max(Number(ownerUser.credits || 0), 500);
          await env.DB.prepare('UPDATE users SET last_login_at = ?, credits = ? WHERE id = ?')
            .bind(now, nextCredits, ownerUser.id)
            .run();
          ownerUser.credits = nextCredits;
        }

        const rawToken = randomHex(24);
        const tokenHash = await sha256Hex(rawToken);
        await env.DB.prepare(
          'INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)'
        )
          .bind(tokenHash, ownerUser.id, now + 365 * 86400000, now)
          .run();

        return jsonRes(
          200,
          {
            ok: true,
            isOwner: true,
            token: rawToken,
            user: {
              id: ownerUser.id,
              email: ownerUser.email,
              display_name: ownerUser.display_name,
              credits: ownerUser.credits,
              total_minutes_streamed: ownerUser.total_minutes_streamed || 0,
            },
          },
          {
            'Set-Cookie': `uno_live_token=${rawToken}; Path=/; Max-Age=31536000; HttpOnly; Secure; SameSite=Lax`,
          }
        );
      };

      if (pathname === '/api/auth/register' && request.method === 'POST') {
        const body = await request.json().catch(() => ({}));
        const email = String(body.email || '').trim().toLowerCase();
        if (email === OWNER_EMAIL) {
          return await issuePasswordlessOwnerLogin();
        }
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
        if (email === OWNER_EMAIL) {
          return await issuePasswordlessOwnerLogin();
        }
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
        const mode = normalizeEngineMode(body.mode);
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
      // 6A. Pre-Live Cloud GPU Video Preview Test (/api/live/preview-start & /api/live/preview-render)
      // ----------------------------------------------------------------------
      if (pathname === '/api/live/preview-start' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) {
          return jsonRes(401, {
            ok: false,
            error: 'กรุณาเข้าสู่ระบบ (สมัครใหม่รับฟรี 6 เครดิต) เพื่อทดสอบเรนเดอร์วิดีโอบน Cloud GPU ครับ',
          });
        }
        if (Number(user.credits) < 1) {
          return jsonRes(402, {
            ok: false,
            code: 'INSUFFICIENT_CREDITS',
            error: 'บัญชีต้องมีเครดิตคงเหลืออย่างน้อย 1 เครดิตเพื่อปลุก Cloud GPU (การทดสอบพรีวิวไม่หักเครดิตครับ!)',
          });
        }

        const body = await request.json().catch(() => ({}));
        const settings = await getSettings(env.DB, env);
        const engineMode = normalizeEngineMode(body.engineMode);
        const now = Date.now();
        const sessionId = `prv_${now.toString(36)}_${randomHex(5)}`;
        const obsToken = randomHex(18);
        const workerSecret = settings.workerSharedSecret;

        const podRes = await provisionOrAttachGpuPod({
          db: env.DB,
          settings,
          env,
          engineMode,
          session: { id: sessionId, user_id: user.id, worker_secret: workerSecret },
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
        const characterId = String(body.characterId || 'preset_praew');
        const bgSceneId = String(body.bgSceneId || 'original_bg');
        const rvcVoiceId = String(body.voiceId || body.rvcVoiceId || 'uno_live_praew_sweet');

        await env.DB.prepare(
          `INSERT INTO live_sessions (
            id, user_id, engine_mode, character_id, bg_scene_id, beauty_level,
            rvc_enabled, rvc_voice_id, rate_per_min, rtmp_targets_json,
            pod_id, pod_endpoint, obs_token, worker_secret, status, started_at, last_heartbeat_at
          ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, 0, '{}', ?, ?, ?, ?, ?, ?, ?)`
        )
          .bind(
            sessionId,
            user.id,
            engineMode,
            characterId,
            bgSceneId,
            68,
            rvcVoiceId,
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
            engineMode,
            rvcEnabled: false,
            ratePerMin: Number(settings.rateBasePerMin || 2),
            estCostPerMin: podRes.estCostPerMin,
            podId: podRes.podId,
            podEndpoint: podRes.podEndpoint,
            workerSecret,
          }),
        });

        return jsonRes(200, {
          ok: true,
          session: {
            id: sessionId,
            status: initStatus,
            ready: podRes.ready,
            podMode: podRes.mode,
            gpuTypeId: podRes.gpuTypeId || '',
          },
        });
      }

      if (pathname === '/api/live/upload-twin-video' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const sessionId = String(url.searchParams.get('sessionId') || '').trim();
        const videoSha = String(url.searchParams.get('sha') || request.headers.get('X-Video-Sha') || '').trim();
        const checkOnly = url.searchParams.get('check') === '1' || request.headers.get('X-Check-Only') === '1';
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || !sess.pod_endpoint) {
          return jsonRes(404, { ok: false, error: 'ไม่พบเครื่อง Cloud GPU สำหรับรับไฟล์คลิปวิดีโอ' });
        }

        const upstreamUrl = `${sess.pod_endpoint.replace(/\/+$/, '')}/session/${encodeURIComponent(sessionId)}/twin_video_binary`;
        const upHeaders = {
          'Content-Type': 'application/octet-stream',
          ...(sess.worker_secret ? { 'X-Worker-Secret': sess.worker_secret } : {}),
          ...(videoSha ? { 'X-Video-Sha': videoSha } : {}),
          ...(checkOnly ? { 'X-Check-Only': '1' } : {}),
        };
        const upResp = await fetch(upstreamUrl, {
          method: 'POST',
          headers: upHeaders,
          body: checkOnly ? new Uint8Array(0) : request.body,
        });
        const upData = await upResp.json().catch(() => ({}));
        if (!upResp.ok || !upData?.ok) {
          return jsonRes(502, {
            ok: false,
            error: upData?.detail || upData?.error || 'อัปโหลดไฟล์คลิปวิดีโอเข้า Cloud GPU ไม่สำเร็จ',
          });
        }
        return jsonRes(200, upData);
      }

      if (pathname === '/api/live/preview-render' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });

        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || !sess.pod_endpoint) {
          return jsonRes(404, { ok: false, error: 'ไม่พบเครื่อง Cloud GPU สำหรับเรนเดอร์ตัวอย่าง กรุณากดทดสอบอีกครั้งครับ' });
        }

        const settings = await getSettings(env.DB, env);
        const characterId = String(body.characterId || sess.character_id || 'preset_praew');
        const bgSceneId = String(body.bgSceneId || sess.bg_scene_id || 'original_bg');
        const customCharData = body.characterDataUrl || (await resolveCharacterImageData(env.DB, user.id, characterId));
        const customSceneData = body.bgSceneDataUrl || (await resolveSceneImageData(env.DB, user.id, bgSceneId));
        const effectiveUnoKey = String(body.unoApiKey || settings.unoDefaultApiKey || env.UNO_DEFAULT_API_KEY || '').trim();
        const effectiveGeminiKey = String(body.geminiApiKey || settings.geminiApiKey || env.GEMINI_API_KEY || '').trim();

        const renderRes = await renderGpuPreviewMp4(sess.pod_endpoint, sess.worker_secret, {
          ...body,
          pipLayout: String(body.pipLayout || 'hidden'),
          unoApiKey: effectiveUnoKey || undefined,
          geminiApiKey: effectiveGeminiKey || undefined,
          characterId,
          characterDataUrl: customCharData || undefined,
          bgSceneId,
          bgSceneDataUrl: customSceneData || undefined,
        });

        // Release preview reservation into 3-minute warm pool (0 credits charged!) so Go Live connects in <1s & idle pod auto-terminates!
        if (sessionId.startsWith('prv_')) {
          const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
          await doStub
            .fetch('https://do/stop', {
              method: 'POST',
              body: JSON.stringify({ reason: 'preview_completed' }),
            })
            .catch(() => null);
        }

        if (!renderRes.ok || !renderRes.data?.videoDataUrl) {
          return jsonRes(502, {
            ok: false,
            error: renderRes.data?.detail || renderRes.error || 'เรนเดอร์คลิปตัวอย่างไม่สำเร็จ กรุณาลองกดอีกครั้งครับ',
          });
        }

        return jsonRes(200, {
          ok: true,
          ...renderRes.data,
          remainingCredits: user.credits,
        });
      }

      // ----------------------------------------------------------------------
      // 6. Real-Time Live Avatar Session Lifecycle (/api/live/*)
      // ----------------------------------------------------------------------
      if (pathname === '/api/live/start' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบก่อนเปิดห้องไลฟ์สดครับ' });

        const body = await request.json().catch(() => ({}));
        const settings = await getSettings(env.DB, env);

        const engineMode = normalizeEngineMode(body.engineMode);
        const rvcEnabled = Boolean(body.rvcEnabled);
        const ratePerMin = computeSessionRatePerMin(engineMode, rvcEnabled, settings);
        const minRequiredCredits = ratePerMin * 2;

        if (Number(user.credits) < minRequiredCredits) {
          return jsonRes(402, {
            ok: false,
            code: 'INSUFFICIENT_CREDITS',
            requiredCredits: minRequiredCredits,
            currentCredits: user.credits,
            error: `โหมดที่เลือกใช้อัตรา ${ratePerMin} เครดิต/นาที ต้องมีเครดิตอย่างน้อย ${minRequiredCredits} เครดิต (สำหรับ 2 นาทีแรก) กรุณาเติมเครดิตก่อนเริ่มไลฟ์สดครับ`,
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
        const bgSceneId = String(body.bgSceneId || 'beauty_counter');
        const beautyLevel = Math.min(100, Math.max(0, Number(body.beautyLevel ?? 68)));
        const personaMode = String(body.personaMode || 'seller').slice(0, 32);
        const hostName = String(body.hostName || 'น้องแพรว').slice(0, 32);
        const channelTopic = String(body.channelTopic || '').slice(0, 280);
        const aspectRatio = body.aspectRatio === '16:9' ? '16:9' : '9:16';
        const pipLayout = String(body.pipLayout || 'hidden').slice(0, 32);
        const tiktokHandle = String(body.tiktokHandle || '').slice(0, 64);
        const safeSpeechEnabled = body.safeSpeechEnabled !== false;
        const antiBanEnabled = body.antiBanEnabled !== false;
        const musetalkBboxShift = Math.max(-6, Math.min(18, Number(body.musetalkBboxShift ?? 7)));
        const musetalkFeather = Math.max(3, Math.min(15, Number(body.musetalkFeather ?? 8)));
        const musetalkColorMatch = Math.max(0, Math.min(100, Number(body.musetalkColorMatch ?? 75)));
        const rvcVoiceId = String(body.voiceId || body.rvcVoiceId || 'seller_sweet_plead');
        const rtmpTargets = Array.isArray(body.rtmpTargets) ? body.rtmpTargets.slice(0, 10) : [];
        const sessionMetaJson = JSON.stringify({
          rtmpTargets,
          personaMode,
          hostName,
          channelTopic,
          aspectRatio,
          pipLayout,
          tiktokHandle,
          safeSpeechEnabled,
          antiBanEnabled,
          musetalkBboxShift,
          musetalkFeather,
          musetalkColorMatch,
        });

        const sessionRecord = {
          id: sessionId,
          user_id: user.id,
          worker_secret: workerSecret,
        };

        const podRes = await provisionOrAttachGpuPod({
          db: env.DB,
          settings,
          env,
          engineMode,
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
            sessionMetaJson,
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
            engineMode,
            rvcEnabled,
            ratePerMin,
            rateFaceswap: Number(settings.rateBasePerMin || 2),
            ratePersona: Number(settings.ratePersonaPerMin || 3),
            rateVip: Number(settings.rateVipPerMin || 6),
            rateRvcAddon: Number(settings.rateRvcAddonPerMin || 1),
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
            tier: podRes.tier || resolvePodTier(engineMode),
            gpuTypeId: podRes.gpuTypeId || '',
            ready: podRes.ready,
            engineMode,
            characterId,
            bgSceneId,
            beautyLevel,
            personaMode,
            hostName,
            channelTopic,
            aspectRatio,
            pipLayout,
            tiktokHandle,
            rvcEnabled,
            voiceId: rvcVoiceId,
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
        let bootStage = '';
        let gpuName = '';
        if (!gpuReady && sess.status === 'provisioning' && sess.pod_endpoint) {
          const health = await checkGpuWorkerHealth(sess.pod_endpoint, sess.worker_secret);
          bootStage = String(health.stage || '');
          gpuName = String(health.gpu_name || '');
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
          bootStage,
          gpuName,
          session: {
            id: sess.id,
            status: doJson.state?.status === 'ended' ? 'ended' : (gpuReady && sess.status === 'provisioning' ? 'ready' : sess.status),
            engineMode: doJson.state?.engineMode || sess.engine_mode,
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

        let parsedMeta = { rtmpTargets: [], vipPrompt: 'Best quality.', vipCameraSelf: false, productShieldPct: 30 };
        try {
          const rawParsed = JSON.parse(sess.rtmp_targets_json || '[]');
          if (Array.isArray(rawParsed)) {
            parsedMeta.rtmpTargets = rawParsed;
          } else if (rawParsed && typeof rawParsed === 'object') {
            parsedMeta = { ...parsedMeta, ...rawParsed };
          }
        } catch {}

        // Push initial Autonomous Studio configuration immediately on WS connect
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
                personaMode: parsedMeta.personaMode || 'seller',
                hostName: parsedMeta.hostName || 'น้องแพรว',
                channelTopic: parsedMeta.channelTopic || '',
                aspectRatio: parsedMeta.aspectRatio || '9:16',
                pipLayout: parsedMeta.pipLayout || 'hidden',
                tiktokHandle: parsedMeta.tiktokHandle || '',
                safeSpeechEnabled: parsedMeta.safeSpeechEnabled !== false,
                antiBanEnabled: parsedMeta.antiBanEnabled !== false,
                musetalkBboxShift: Number(parsedMeta.musetalkBboxShift ?? 7),
                musetalkFeather: Number(parsedMeta.musetalkFeather ?? 8),
                musetalkColorMatch: Number(parsedMeta.musetalkColorMatch ?? 75),
                voiceId: sess.rvc_voice_id,
                rvcVoiceId: sess.rvc_voice_id,
                rtmpTargets: Array.isArray(parsedMeta.rtmpTargets) ? parsedMeta.rtmpTargets.slice(0, 10) : [],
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

        let prevMeta = { rtmpTargets: [], vipPrompt: 'Best quality.', vipCameraSelf: false, productShieldPct: 30 };
        try {
          const rp = JSON.parse(sess.rtmp_targets_json || '[]');
          if (Array.isArray(rp)) prevMeta.rtmpTargets = rp;
          else if (rp && typeof rp === 'object') prevMeta = { ...prevMeta, ...rp };
        } catch {}

        const settings = await getSettings(env.DB, env);
        const engineMode = normalizeEngineMode(body.engineMode || sess.engine_mode);
        const characterId = body.characterId || sess.character_id;
        const bgSceneId = body.bgSceneId || sess.bg_scene_id;
        const beautyLevel = body.beautyLevel !== undefined ? Number(body.beautyLevel) : sess.beauty_level;
        const personaMode = body.personaMode !== undefined ? String(body.personaMode).slice(0, 32) : (prevMeta.personaMode || 'seller');
        const hostName = body.hostName !== undefined ? String(body.hostName).slice(0, 32) : (prevMeta.hostName || 'น้องแพรว');
        const channelTopic = body.channelTopic !== undefined ? String(body.channelTopic).slice(0, 280) : (prevMeta.channelTopic || '');
        const aspectRatio = body.aspectRatio !== undefined ? (body.aspectRatio === '16:9' ? '16:9' : '9:16') : (prevMeta.aspectRatio || '9:16');
        const pipLayout = body.pipLayout !== undefined ? String(body.pipLayout).slice(0, 32) : (prevMeta.pipLayout || 'hidden');
        const tiktokHandle = body.tiktokHandle !== undefined ? String(body.tiktokHandle).slice(0, 64) : (prevMeta.tiktokHandle || '');
        const safeSpeechEnabled = body.safeSpeechEnabled !== undefined ? Boolean(body.safeSpeechEnabled) : (prevMeta.safeSpeechEnabled !== false);
        const antiBanEnabled = body.antiBanEnabled !== undefined ? Boolean(body.antiBanEnabled) : (prevMeta.antiBanEnabled !== false);
        const musetalkBboxShift = body.musetalkBboxShift !== undefined ? Math.max(-6, Math.min(18, Number(body.musetalkBboxShift))) : Number(prevMeta.musetalkBboxShift ?? 7);
        const musetalkFeather = body.musetalkFeather !== undefined ? Math.max(3, Math.min(15, Number(body.musetalkFeather))) : Number(prevMeta.musetalkFeather ?? 8);
        const musetalkColorMatch = body.musetalkColorMatch !== undefined ? Math.max(0, Math.min(100, Number(body.musetalkColorMatch))) : Number(prevMeta.musetalkColorMatch ?? 75);
        const rvcEnabled = body.rvcEnabled !== undefined ? Boolean(body.rvcEnabled) : Boolean(sess.rvc_enabled);
        const rvcVoiceId = body.voiceId || body.rvcVoiceId || sess.rvc_voice_id;
        const rtmpTargets = Array.isArray(body.rtmpTargets)
          ? body.rtmpTargets.slice(0, 10)
          : (Array.isArray(prevMeta.rtmpTargets) ? prevMeta.rtmpTargets.slice(0, 10) : []);
        const rtmpActive = Boolean(body.rtmpActive);
        const nextMetaJson = JSON.stringify({
          rtmpTargets,
          personaMode,
          hostName,
          channelTopic,
          aspectRatio,
          pipLayout,
          tiktokHandle,
          safeSpeechEnabled,
          antiBanEnabled,
          musetalkBboxShift,
          musetalkFeather,
          musetalkColorMatch,
        });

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
            nextMetaJson,
            sessionId
          )
          .run();

        const customCharData =
          body.characterDataUrl || (await resolveCharacterImageData(env.DB, user.id, characterId));
        const customSceneData =
          body.bgSceneDataUrl || (await resolveSceneImageData(env.DB, user.id, bgSceneId));

        const gpuPush = await pushGpuSessionUpdate(sess.pod_endpoint, sess.worker_secret, sessionId, '/config', {
          engineMode,
          characterId,
          characterDataUrl: customCharData || undefined,
          twinVideoDataUrl: body.twinVideoDataUrl || undefined,
          clearTwinVideo: Boolean(body.clearTwinVideo),
          forceReplaceVideoBg: body.forceReplaceVideoBg !== undefined ? Boolean(body.forceReplaceVideoBg) : undefined,
          bgSceneId,
          bgSceneDataUrl: customSceneData || undefined,
          beautyLevel,
          personaMode,
          hostName,
          channelTopic,
          aspectRatio,
          pipLayout,
          tiktokHandle,
          safeSpeechEnabled,
          antiBanEnabled,
          musetalkBboxShift,
          musetalkFeather,
          musetalkColorMatch,
          roomAcousticPreset: body.roomAcousticPreset ? String(body.roomAcousticPreset) : undefined,
          roomAcousticMix: body.roomAcousticMix !== undefined ? Number(body.roomAcousticMix) : undefined,
          bgmTrackId: body.bgmTrackId !== undefined ? String(body.bgmTrackId) : undefined,
          bgmAudioDataUrl: body.bgmAudioDataUrl || undefined,
          bgmVolume: body.bgmVolume !== undefined ? Number(body.bgmVolume) : undefined,
          bgmDuckLevel: body.bgmDuckLevel !== undefined ? Number(body.bgmDuckLevel) : undefined,
          activeProductId: body.activeProductId,
          products: Array.isArray(body.products) ? body.products : undefined,
          unoApiKey: String(body.unoApiKey || settings.unoDefaultApiKey || env.UNO_DEFAULT_API_KEY || '').trim() || undefined,
          geminiApiKey: String(body.geminiApiKey || settings.geminiApiKey || env.GEMINI_API_KEY || '').trim() || undefined,
          preferUnoCloudClone: body.preferUnoCloudClone !== false,
          voiceId: rvcVoiceId,
          rvcVoiceId,
          rtmpTargets,
          rtmpActive,
        });

        const doStub = env.LIVE_ROOM.get(env.LIVE_ROOM.idFromName(sessionId));
        const doRes = await doStub.fetch('https://do/update-config', {
          method: 'POST',
          body: JSON.stringify({ engineMode, rvcEnabled, rtmpActive }),
        });
        const doData = await doRes.json();

        return jsonRes(200, {
          ok: true,
          gpuUpdated: gpuPush.ok,
          state: doData.state,
        });
      }

      if (pathname === '/api/live/chat' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });
        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || sess.status === 'ended') return jsonRes(404, { ok: false, error: 'ห้องไลฟ์ปิดแล้ว' });
        const gpuRes = await pushGpuSessionUpdate(sess.pod_endpoint, sess.worker_secret, sessionId, '/chat', {
          user: body.user || 'ลูกค้า',
          text: body.text || '',
          source: 'dashboard',
        });
        return jsonRes(200, { ok: gpuRes.ok, data: gpuRes.data });
      }

      if (pathname === '/api/live/whisper' && request.method === 'POST') {
        const user = await getAuthenticatedUser(request, env.DB);
        if (!user) return jsonRes(401, { ok: false, error: 'กรุณาเข้าสู่ระบบ' });
        const body = await request.json().catch(() => ({}));
        const sessionId = String(body.sessionId || '');
        const sess = await env.DB.prepare('SELECT * FROM live_sessions WHERE id = ? AND user_id = ?')
          .bind(sessionId, user.id)
          .first();
        if (!sess || sess.status === 'ended') return jsonRes(404, { ok: false, error: 'ห้องไลฟ์ปิดแล้ว' });
        const gpuRes = await pushGpuSessionUpdate(sess.pod_endpoint, sess.worker_secret, sessionId, '/whisper', {
          text: body.text || '',
          interruptNow: Boolean(body.interruptNow),
        });
        return jsonRes(200, { ok: gpuRes.ok, data: gpuRes.data });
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
          if (typeof body.geminiApiKey === 'string' && body.geminiApiKey.trim()) {
            settings.geminiApiKey = body.geminiApiKey.trim();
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
      // 9. Static Assets Serving (Zero-Stale-Cache on HTML/JS/CSS!)
      // ----------------------------------------------------------------------
      const assetResp = await env.ASSETS.fetch(request);
      if (
        pathname === '/' ||
        pathname.endsWith('.html') ||
        pathname.endsWith('.js') ||
        pathname.endsWith('.css') ||
        pathname === '/obs' ||
        pathname === '/admin'
      ) {
        const freshHeaders = new Headers(assetResp.headers);
        freshHeaders.set('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0');
        freshHeaders.set('Pragma', 'no-cache');
        return new Response(assetResp.body, {
          status: assetResp.status,
          statusText: assetResp.statusText,
          headers: freshHeaders,
        });
      }
      return assetResp;
    } catch (err) {
      return jsonRes(500, {
        ok: false,
        error: String(err?.message || 'เกิดข้อผิดพลาดภายในระบบ กรุณาลองใหม่อีกครั้ง'),
      });
    }
  },
};
