// U-NO Live Avatar Studio — Frontend WebRTC + Per-Minute Credit Controller

const state = {
  authenticated: false,
  user: null,
  customAssets: [],
  catalog: {
    rates: { basePerMin: 2, personaPerMin: 3, vipPerMin: 6, rvcAddonPerMin: 1, rvcPerMin: 3, welcomeBonusCredits: 6 },
    packages: [],
    characters: [],
    scenes: [],
    voices: [],
    rtmpPlatforms: [],
  },
  selectedEngine: 'personalive',
  selectedCharacterId: 'preset_nana',
  selectedSceneId: 'modern_shelf',
  beautyLevel: 75,
  vipPrompt: 'Best quality.',
  vipCameraSelf: false,
  rvcEnabled: false,
  selectedVoiceId: 'thai_sweet_host',
  rtmpServer: '',
  rtmpKey: '',
  rtmpActive: false,
  facingMode: 'user',
  aspectLandscape: false,
  localStream: null,
  pc: null,
  ws: null,
  pumpActive: false,
  pumpTimer: null,
  inFlight: 0,
  liveSession: null,
  heartbeatTimer: null,
  clockTimer: null,
  topupPollTimer: null,
  authMode: 'register',
};

const $ = (id) => document.getElementById(id);

function getSavedToken() {
  try {
    return localStorage.getItem('uno_live_token') || '';
  } catch {
    return '';
  }
}

function setSavedToken(tok) {
  try {
    if (tok) localStorage.setItem('uno_live_token', tok);
    else localStorage.removeItem('uno_live_token');
  } catch {}
}

// Intercept native fetch on /api/* to always attach Bearer token for WebView cookie resilience
const _origFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const urlStr = typeof input === 'string' ? input : input?.url || '';
  const tok = getSavedToken();
  if (tok && (urlStr.startsWith('/api/') || urlStr.includes('/api/'))) {
    const headers = new Headers(init.headers || {});
    if (!headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${tok}`);
    }
    return _origFetch(input, { ...init, headers });
  }
  return _origFetch(input, init);
};

function showToast(msg, duration = 3400) {
  const bar = $('toastBar');
  bar.textContent = msg;
  bar.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => bar.classList.remove('show'), duration);
}

window.closeModal = (id) => {
  $(id)?.classList.remove('open');
  if (id === 'walletModal' && state.topupPollTimer) {
    clearInterval(state.topupPollTimer);
    state.topupPollTimer = null;
  }
};

function openModal(id) {
  $(id)?.classList.add('open');
}

function getCurrentRate() {
  const r = state.catalog.rates || {};
  const base =
    state.selectedEngine === 'wan_vip'
      ? Number(r.vipPerMin || 6)
      : state.selectedEngine === 'personalive'
        ? Number(r.personaPerMin || 3)
        : Number(r.basePerMin || 2);
  const addon = state.rvcEnabled ? Number(r.rvcAddonPerMin || 1) : 0;
  return base + addon;
}

function describeBootStage(stage, tier, gpuName) {
  const card = gpuName || (tier === 'vip' ? 'NVIDIA L40S 48GB' : 'NVIDIA RTX 4090');
  const map = {
    starting_supervisor_v3: `กำลังเปิดเครื่องเซิร์ฟเวอร์การ์ดจอ ${card}...`,
    installing_system_tools: 'กำลังเตรียมตัวแปลงวิดีโอความเร็วสูง NVENC...',
    installing_standard_3d_wheels: 'กำลังติดตั้งไลบรารี 3D Diffusion บนการ์ดจอ...',
    installing_vip_wan_wheels: 'กำลังติดตั้งไลบรารี VIP Wan-Animate 14B...',
    fetching_hyperreal_v3_engine: 'กำลังซิงค์สมองกล HyperReal v3.0...',
    verifying_base_onnx_models: 'กำลังตรวจสอบโมเดลตัดฉาก RVM & HyperSwap Pro...',
    downloading_personalive_3d_weights: 'กำลังดึงโมเดลโครงกระดูก 3 มิติ PersonaLive เข้าการ์ดจอ...',
    downloading_wan22_animate_14b_vip: 'กำลังดึงโมเดลเต็มตัว Wan2.2-Animate-14B + ViTPose 133 ข้อต่อ...',
    syncing_presets_and_scenes: 'กำลังซิงค์รูปตัวละครและฉากโบเก้ DSLR...',
    warming_gpu_vram_standard: `กำลังอุ่นโมเดล 3D เข้าหน่วยความจำ ${card}...`,
    warming_gpu_vram_vip: `กำลังอุ่นโมเดล VIP 14B FP8 เข้าหน่วยความจำ ${card}...`,
  };
  return map[stage] || `กำลังอุ่นโมเดล AI บนการ์ดจอ ${card} (ช่วงนี้ฟรี 0 เครดิต)...`;
}

function updateRateUI() {
  const rate = getCurrentRate();
  $('currentRateNum').textContent = String(rate);
  const modeLabel =
    state.selectedEngine === 'wan_vip'
      ? 'ห้อง VIP เต็มตัว 133 ข้อต่อ Wan-Animate 14B'
      : state.selectedEngine === 'personalive'
        ? 'สวมร่าง 3 มิติไร้หน้าเบี้ยว PersonaLive Diffusion'
        : 'สลับหน้าแม่ค้าถือสินค้าจริง HyperSwap 256 Pro';
  const voiceLabel = state.rvcEnabled ? ' + เปลี่ยนเสียง RVC (+1 เครดิต)' : ' (ใช้เสียงจริง)';
  $('activeOptionSummary').textContent = `${modeLabel} + ตัดฉาก DSLR${voiceLabel}`;

  const vipPanel = $('vipConfigPanel');
  if (vipPanel) {
    vipPanel.style.display = state.selectedEngine === 'wan_vip' ? 'flex' : 'none';
  }

  const goBtn = $('btnGoLive');
  if (!state.liveSession) {
    const roomTag = state.selectedEngine === 'wan_vip' ? 'เปิดห้อง VIP เต็มตัว' : 'เริ่มไลฟ์สดผ่าน GPU Cloud';
    goBtn.textContent = `🚀 ${roomTag} (${rate} เครดิต/นาที)`;
    goBtn.classList.remove('is-live');
  } else {
    goBtn.textContent = `⏹️ หยุดไลฟ์สดทันที (กำลังตัด ${rate} เครดิต/นาที)`;
    goBtn.classList.add('is-live');
  }
}

function updateTopbarWallet() {
  if (state.authenticated && state.user) {
    $('walletCreditsText').textContent = `${state.user.credits} เครดิต`;
    $('btnAuth').textContent = state.user.display_name || state.user.email;
    $('logoutWrap').style.display = 'flex';
    $('loggedEmailText').textContent = state.user.email;
  } else {
    const bonus = state.catalog.rates.welcomeBonusCredits ?? 6;
    $('walletCreditsText').textContent = bonus > 0 ? `ทดลองฟรี ${bonus} เครดิต` : 'เติมเครดิต';
    $('btnAuth').textContent = 'เข้าสู่ระบบ / สมัครรับฟรี';
    $('logoutWrap').style.display = 'none';
  }
}

function renderCharacters() {
  const grid = $('characterGrid');
  grid.innerHTML = '';

  const customChars = state.customAssets.filter((a) => a.kind === 'character');
  for (const c of customChars) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedCharacterId === c.id ? 'selected' : ''}`;
    card.innerHTML = `
      <div class="preset-thumb"><img src="${c.data_url}" alt=""></div>
      <div class="preset-title">${c.name}</div>
      <div class="preset-sub">รูปส่วนตัวของคุณ</div>
    `;
    card.onclick = () => {
      state.selectedCharacterId = c.id;
      renderCharacters();
      pushLiveHotUpdate();
    };
    grid.appendChild(card);
  }

  for (const p of state.catalog.characters) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedCharacterId === p.id ? 'selected' : ''}`;
    const thumbHtml = p.image_url
      ? `<div class="preset-thumb" style="background:${p.gradient};height:128px;"><img src="${p.image_url}" alt="${p.name_th}" loading="lazy"></div>`
      : `<div class="preset-thumb" style="background:${p.gradient}">${p.avatar_emoji}</div>`;
    card.innerHTML = `
      ${thumbHtml}
      <div class="preset-title">${p.name_th}</div>
      <div class="preset-sub">${p.tag_th}</div>
    `;
    card.onclick = () => {
      state.selectedCharacterId = p.id;
      renderCharacters();
      pushLiveHotUpdate();
    };
    grid.appendChild(card);
  }
}

function renderScenes() {
  const grid = $('sceneGrid');
  grid.innerHTML = '';

  const customScenes = state.customAssets.filter((a) => a.kind === 'scene');
  for (const s of customScenes) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedSceneId === s.id ? 'selected' : ''}`;
    card.innerHTML = `
      <div class="preset-thumb"><img src="${s.data_url}" alt=""></div>
      <div class="preset-title">${s.name}</div>
      <div class="preset-sub">ฉากส่วนตัว</div>
    `;
    card.onclick = () => {
      state.selectedSceneId = s.id;
      $('stageBgPreview').style.background = `url(${s.data_url}) center/cover`;
      renderScenes();
      pushLiveHotUpdate();
    };
    grid.appendChild(card);
  }

  for (const sc of state.catalog.scenes) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedSceneId === sc.id ? 'selected' : ''}`;
    const thumbHtml = sc.image_url
      ? `<div class="preset-thumb" style="height:108px;"><img src="${sc.image_url}" alt="${sc.name_th}" loading="lazy"></div>`
      : `<div class="preset-thumb" style="background:${sc.style_css};font-size:1.5rem;">🏠</div>`;
    card.innerHTML = `
      ${thumbHtml}
      <div class="preset-title">${sc.name_th}</div>
      <div class="preset-sub">${sc.badge_th}</div>
    `;
    card.onclick = () => {
      state.selectedSceneId = sc.id;
      $('stageBgPreview').style.background = sc.style_css;
      renderScenes();
      pushLiveHotUpdate();
    };
    grid.appendChild(card);
  }
}

function renderVoicesAndRtmp() {
  const sel = $('rvcVoiceSelect');
  sel.innerHTML = '';
  for (const v of state.catalog.voices) {
    const opt = document.createElement('option');
    opt.value = v.id;
    opt.textContent = v.name_th;
    sel.appendChild(opt);
  }
  sel.value = state.selectedVoiceId;

  const rtmpBar = $('rtmpPresetBar');
  rtmpBar.innerHTML = '';
  for (const rp of state.catalog.rtmpPlatforms) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'btn btn-ghost';
    b.style.padding = '6px 12px';
    b.style.fontSize = '0.8rem';
    b.textContent = rp.name;
    b.onclick = () => {
      $('rtmpServerInput').value = rp.default_url;
      showToast(rp.hint_th);
    };
    rtmpBar.appendChild(b);
  }

  const pkgGrid = $('packageGrid');
  pkgGrid.innerHTML = '';
  for (const pkg of state.catalog.packages) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `pkg-card ${pkg.popular ? 'popular' : ''}`;
    card.innerHTML = `
      <div style="font-size:0.74rem;color:#f472b6;font-weight:700;">${pkg.badge_th}</div>
      <div style="font-size:1.15rem;font-weight:800;color:#fff;margin:3px 0;">${pkg.total_credits} เครดิต</div>
      <div style="font-size:0.88rem;color:#a7f3d0;font-weight:700;">ชำระ ${pkg.amount_thb} บาท</div>
      <div style="font-size:0.73rem;color:#94a3b8;margin-top:4px;">ไลฟ์ได้ราว ${pkg.est_minutes_standard} นาที</div>
    `;
    card.onclick = () => startPromptPayTopup(pkg.id);
    pkgGrid.appendChild(card);
  }
}

async function selectEngineMode(mode, triggerUpdate = true) {
  const prevTier = state.selectedEngine === 'wan_vip' ? 'vip' : 'standard';
  const nextTier = mode === 'wan_vip' ? 'vip' : 'standard';
  state.selectedEngine = mode;
  document.querySelectorAll('.mode-card').forEach((el) => {
    el.classList.toggle('selected', el.dataset.engine === mode);
  });
  updateRateUI();

  if (triggerUpdate && state.liveSession) {
    const activePodTier = state.liveSession.tier || prevTier;
    if (nextTier !== activePodTier) {
      showToast(
        nextTier === 'vip'
          ? '👑 กำลังสลับไปยังการ์ดจอใหญ่ห้อง VIP 48–80GB สำหรับโหมดเต็มตัว...'
          : '⚡ กำลังสลับกลับห้องมาตรฐาน RTX 4090...'
      );
      await stopLiveCloudSession(true);
      await startLiveCloudSession();
      return;
    }
    pushLiveHotUpdate();
  }
}

async function openLocalPreviewCamera() {
  try {
    if (state.localStream) {
      state.localStream.getTracks().forEach((t) => t.stop());
    }
    const videoConstraints = {
      facingMode: state.facingMode,
      width: { ideal: state.aspectLandscape ? 1280 : 720 },
      height: { ideal: state.aspectLandscape ? 720 : 1280 },
      frameRate: { ideal: 30, max: 30 },
    };
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
        video: videoConstraints,
      });
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: videoConstraints,
      });
    }
    state.localStream = stream;
    const videoEl = $('stageVideo');
    videoEl.srcObject = stream;
    videoEl.muted = true;
    if (!state.liveSession) {
      videoEl.classList.remove('bg-capture-only');
      videoEl.classList.toggle('mirrored', state.facingMode === 'user');
    }
    await videoEl.play().catch(() => {});
    // Ensure video dimensions are decoded before capturing first GPU frame
    for (let i = 0; i < 20 && !videoEl.videoWidth; i++) {
      await new Promise((r) => setTimeout(r, 80));
    }
    $('stagePlaceholder').classList.add('hidden');
    if (!state.liveSession) {
      $('liveStatusText').textContent = 'พรีวิวกล้องพร้อม (ฟรี 0 เครดิต)';
    }
    return stream;
  } catch (err) {
    showToast('ไม่สามารถเปิดกล้องได้ กรุณากดอนุญาตสิทธิ์กล้องในเบราว์เซอร์ หรือเช็กว่าไม่มีโปรแกรมอื่นแย่งกล้องอยู่ครับ');
    throw err;
  }
}

function setBootOverlay(visible, title = '', sub = '', pct = 15) {
  const box = $('bootOverlay');
  if (!box) return;
  box.style.display = visible ? 'flex' : 'none';
  if (title) $('bootTitleText').textContent = title;
  if (sub) $('bootSubText').textContent = sub;
  if (typeof pct === 'number') {
    $('bootBarFill').style.width = `${Math.max(5, Math.min(100, pct))}%`;
  }
}

function drawCoverToCanvas(videoEl, ctx, outW, outH) {
  const vw = videoEl.videoWidth || outW;
  const vh = videoEl.videoHeight || outH;
  const scale = Math.max(outW / vw, outH / vh);
  const sw = outW / scale;
  const sh = outH / scale;
  const sx = Math.max(0, (vw - sw) * 0.5);
  const sy = Math.max(0, (vh - sh) * 0.5);
  ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, outW, outH);
}

function buildRtmpTargetsList() {
  const srv = $('rtmpServerInput').value.trim();
  const key = $('rtmpKeyInput').value.trim();
  if (!srv) return [];
  if (!key) return [srv];
  return [srv.endsWith('/') ? `${srv}${key}` : `${srv}/${key}`];
}

async function startLiveCloudSession() {
  if (!state.authenticated) {
    openModal('authModal');
    showToast('กรุณาสมัครสมาชิกหรือเข้าสู่ระบบก่อนเริ่มไลฟ์สด (รับฟรีเครดิตทดลองไลฟ์!)');
    return;
  }

  const goBtn = $('btnGoLive');
  const isVip = state.selectedEngine === 'wan_vip';
  const targetCardLabel = isVip ? 'NVIDIA L40S / H100 (VIP)' : 'NVIDIA RTX 4090 / L4';
  goBtn.disabled = true;
  goBtn.textContent = `⏳ กำลังปลุกการ์ดจอ ${targetCardLabel} (ฟรี 0 เครดิต)...`;
  setBootOverlay(true, `📷 กำลังเตรียมกล้องและจองการ์ดจอ ${targetCardLabel}...`, 'ช่วงอุ่นเครื่องยังไม่คิดเครดิตของคุณแม้แต่บาทเดียวครับ', 14);

  try {
    if (!state.localStream) {
      await openLocalPreviewCamera();
    }

    $('liveStatusText').textContent = `กำลังปลุกการ์ดจอ ${targetCardLabel} (ฟรี 0 เครดิต)...`;
    setBootOverlay(
      true,
      `⚡ กำลังเชื่อมต่อการ์ดจอ ${targetCardLabel}...`,
      isVip
        ? 'กำลังเตรียมสมองกลเต็มตัว Wan2.2-Animate-14B + โครงกระดูก 133 ข้อต่อ'
        : 'กำลังเตรียมสมองกล 3D PersonaLive + HyperSwap Pro + ตัดฉาก DSLR',
      24
    );
    const rtmpTargets = buildRtmpTargetsList();

    const startRes = await fetch('/api/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        engineMode: state.selectedEngine,
        characterId: state.selectedCharacterId,
        bgSceneId: state.selectedSceneId,
        beautyLevel: state.beautyLevel,
        vipPrompt: state.vipPrompt,
        vipCameraSelf: state.vipCameraSelf,
        rvcEnabled: state.rvcEnabled,
        rvcVoiceId: state.selectedVoiceId,
        rtmpTargets,
      }),
    });
    const startData = await startRes.json();

    if (startRes.status === 402) {
      setBootOverlay(false);
      openModal('walletModal');
      showToast(startData.error || 'กรุณาเติมเครดิตก่อนเริ่มไลฟ์สดครับ');
      $('liveStatusText').textContent = 'รอเติมเครดิต';
      updateRateUI();
      goBtn.disabled = false;
      return;
    }

    if (!startRes.ok || !startData.ok) {
      setBootOverlay(false);
      showToast(startData.error || 'ไม่สามารถเชื่อมเครื่อง GPU ได้ในขณะนี้');
      $('liveStatusText').textContent = 'พร้อมทดสอบกล้อง (ฟรี)';
      updateRateUI();
      goBtn.disabled = false;
      return;
    }

    state.liveSession = startData.session;
    $('btnCopyObs').style.display = 'inline-block';

    // Wait for RunPod GPU Worker readiness (up to ~4.5 mins on cold 14B/3D weight pull, 0 credits billed!)
    let gpuReady = Boolean(startData.session.ready);
    const bootStart = Date.now();
    const maxPolls = isVip ? 220 : 110;
    for (let attempt = 0; attempt < maxPolls && !gpuReady; attempt++) {
      const elapsedSec = Math.floor((Date.now() - bootStart) / 1000);
      const pct = Math.min(91, 24 + Math.round((attempt / (isVip ? 90 : 50)) * 67));
      await new Promise((r) => setTimeout(r, 2500));
      const stRes = await fetch(`/api/live/status?sessionId=${encodeURIComponent(state.liveSession.id)}`);
      const stJson = await stRes.json();
      if (stJson.gpuReady) {
        gpuReady = true;
        break;
      }
      if (stJson.session?.status === 'ended') {
        throw new Error('การปลุกเครื่อง GPU ถูกยกเลิก กรุณากดเริ่มไลฟ์อีกครั้งครับ');
      }
      const gpuLabel = stJson.gpuName || startData.session.gpuTypeId || targetCardLabel;
      const stageDesc = describeBootStage(stJson.bootStage, startData.session.tier, gpuLabel);
      $('liveStatusText').textContent = `${stageDesc} (${elapsedSec}s — ฟรี)`;
      goBtn.textContent = `⏳ กำลังอุ่นเครื่อง ${gpuLabel} (${elapsedSec}s — ฟรี 0฿)...`;
      setBootOverlay(
        true,
        `⚡ กำลังอุ่นเครื่อง ${gpuLabel} (${elapsedSec}s)`,
        `${stageDesc} · ช่วงอุ่นเครื่องเสีย 0 เครดิตครับ`,
        pct
      );
    }

    if (!gpuReady) {
      await stopLiveCloudSession(true);
      throw new Error('เครื่อง GPU ใช้เวลาเตรียมตัวนานเกินกำหนด (ระบบไม่หักเครดิตของคุณครับ)');
    }

    $('liveStatusText').textContent = 'กำลังเปิดท่อสตรีมภาพสด 30 FPS...';
    setBootOverlay(true, '🚀 การ์ดจอพร้อมแล้ว! กำลังสลับใบหน้า AI...', 'เชื่อมต่อผ่านพอร์ตความเร็วสูง HTTPS/WSS 443', 95);

    const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const tokParam = getSavedToken() ? `&token=${encodeURIComponent(getSavedToken())}` : '';
    const wsUrl = `${wsProto}//${location.host}/api/live/ws?sessionId=${encodeURIComponent(state.liveSession.id)}${tokParam}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    state.ws = ws;

    const liveReadyInfo = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('เชื่อมต่อท่อสตรีมภาพสดเกินเวลา กรุณาลองอีกครั้งครับ')), 12000);
      ws.onerror = () => {
        clearTimeout(timeout);
        reject(new Error('ไม่สามารถเปิดท่อสตรีมภาพสดกับ GPU ได้'));
      };
      ws.onclose = (ev) => {
        clearTimeout(timeout);
        reject(new Error(ev.reason === 'insufficient_credits' ? 'เครดิตไม่เพียงพอสำหรับเริ่มไลฟ์สด' : 'การเชื่อมต่อ GPU ถูกปิด'));
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'live_ready') {
              clearTimeout(timeout);
              resolve(msg);
            }
          } catch {}
        }
      };
    });

    if (typeof liveReadyInfo.remainingCredits === 'number' && state.user) {
      state.user.credits = liveReadyInfo.remainingCredits;
      updateTopbarWallet();
    }

    // Prepare stage canvas + zero-lag GPU frame pump
    const stageCanvas = $('stageCanvas');
    const stageCtx = stageCanvas.getContext('2d');
    const capCanvas = document.createElement('canvas');
    const capCtx = capCanvas.getContext('2d');
    const videoEl = $('stageVideo');

    state.pumpActive = true;
    state.inFlight = 0;
    let firstFrameShown = false;
    let fpsFrames = 0;
    let fpsMarkMs = performance.now();
    let capturingBlob = false;

    const pumpNextFrame = () => {
      if (!state.pumpActive || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
      if (capturingBlob || state.inFlight >= 6 || state.ws.bufferedAmount > 260000) return;
      if (!videoEl.videoWidth) return;

      const outW = state.aspectLandscape ? 960 : 540;
      const outH = state.aspectLandscape ? 540 : 960;
      if (capCanvas.width !== outW || capCanvas.height !== outH) {
        capCanvas.width = outW;
        capCanvas.height = outH;
      }
      drawCoverToCanvas(videoEl, capCtx, outW, outH);
      capturingBlob = true;
      capCanvas.toBlob(
        (blob) => {
          capturingBlob = false;
          if (!blob || !state.pumpActive || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
          state.inFlight++;
          state.ws.send(blob);
        },
        'image/jpeg',
        0.80
      );
    };

    ws.onmessage = async (ev) => {
      if (typeof ev.data === 'string') return;
      state.inFlight = Math.max(0, state.inFlight - 1);
      pumpNextFrame();

      try {
        const bmp = await createImageBitmap(new Blob([ev.data], { type: 'image/jpeg' }));
        if (stageCanvas.width !== bmp.width || stageCanvas.height !== bmp.height) {
          stageCanvas.width = bmp.width;
          stageCanvas.height = bmp.height;
        }
        stageCtx.drawImage(bmp, 0, 0);
        bmp.close();

        if (!firstFrameShown) {
          firstFrameShown = true;
          stageCanvas.style.display = 'block';
          videoEl.classList.add('bg-capture-only');
          setBootOverlay(false);
        }

        fpsFrames++;
        const nowPerf = performance.now();
        if (nowPerf - fpsMarkMs >= 1000) {
          const fps = Math.max(1, Math.round((fpsFrames * 1000) / (nowPerf - fpsMarkMs)));
          $('liveStatusText').textContent = `LIVE · ${fps} FPS`;
          fpsFrames = 0;
          fpsMarkMs = nowPerf;
        }
      } catch {}
    };

    ws.onclose = () => {
      if (state.liveSession) {
        showToast('สัญญาณภาพจาก GPU สิ้นสุดลง');
        stopLiveCloudSession(true);
      }
    };

    state.pumpTimer = setInterval(pumpNextFrame, 34);
    pumpNextFrame();

    // Activate LIVE state UI & heartbeat billing sync!
    $('liveStatusBadge').classList.add('live');
    $('liveStatusText').textContent = 'LIVE · GPU L4';
    $('liveTimerBadge').style.display = 'inline-flex';
    $('liveBurnedText').textContent = String(liveReadyInfo.billing?.creditsCharged || getCurrentRate());
    updateRateUI();

    const liveStartMs = Date.now();
    state.clockTimer = setInterval(() => {
      const sec = Math.floor((Date.now() - liveStartMs) / 1000);
      const mm = String(Math.floor(sec / 60)).padStart(2, '0');
      const ss = String(sec % 60).padStart(2, '0');
      $('liveTimerText').textContent = `${mm}:${ss}`;
    }, 1000);

    state.heartbeatTimer = setInterval(sendLiveHeartbeat, 15000);

    if (rtmpTargets.length > 0 && state.rtmpActive) {
      await pushLiveHotUpdate();
    }
    showToast('🎉 เชื่อมต่อ NVIDIA L4 สำเร็จ! กำลังสลับใบหน้า AI สดๆ');
  } catch (err) {
    setBootOverlay(false);
    showToast(err.message || 'เกิดข้อผิดพลาดในการเชื่อมต่อ');
    await stopLiveCloudSession(true);
  } finally {
    goBtn.disabled = false;
    updateRateUI();
  }
}

async function sendLiveHeartbeat() {
  if (!state.liveSession) return;
  try {
    const res = await fetch('/api/live/heartbeat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId: state.liveSession.id }),
    });
    const data = await res.json();
    if (typeof data.remainingCredits === 'number' && state.user) {
      state.user.credits = data.remainingCredits;
      updateTopbarWallet();
    }
    if (data.state) {
      $('liveBurnedText').textContent = String(data.state.creditsCharged || 0);
      if (data.state.status === 'ended') {
        showToast(
          data.state.endReason === 'insufficient_credits'
            ? '⚠️ เครดิตหมดแล้ว ระบบปิดห้องไลฟ์สดและหยุดคิดค่าบริการอัตโนมัติครับ'
            : 'ห้องไลฟ์สดสิ้นสุดลงแล้วครับ'
        );
        await stopLiveCloudSession(true);
      }
    }
  } catch {
    // Next heartbeat will retry within 45s window
  }
}

async function pushLiveHotUpdate() {
  if (!state.liveSession) return;
  const customChar = state.customAssets.find((a) => a.id === state.selectedCharacterId);
  const customScene = state.customAssets.find((a) => a.id === state.selectedSceneId);
  const cfgPayload = {
    engineMode: state.selectedEngine,
    characterId: state.selectedCharacterId,
    characterDataUrl: customChar?.data_url || null,
    bgSceneId: state.selectedSceneId,
    bgSceneDataUrl: customScene?.data_url || null,
    beautyLevel: state.beautyLevel,
    vipPrompt: state.vipPrompt,
    vipCameraSelf: state.vipCameraSelf,
    rvcEnabled: state.rvcEnabled,
    rvcVoiceId: state.selectedVoiceId,
    rtmpTargets: buildRtmpTargetsList(),
    rtmpActive: state.rtmpActive,
  };

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    try {
      state.ws.send(JSON.stringify({ type: 'config', config: cfgPayload }));
    } catch {}
  }

  try {
    await fetch('/api/live/update', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sessionId: state.liveSession.id,
        ...cfgPayload,
      }),
    });
  } catch {
    // Ignore transient hot-update error
  }
}

async function stopLiveCloudSession(silent = false) {
  state.pumpActive = false;
  clearInterval(state.pumpTimer);
  clearInterval(state.heartbeatTimer);
  clearInterval(state.clockTimer);
  state.pumpTimer = null;
  state.heartbeatTimer = null;
  state.clockTimer = null;
  state.inFlight = 0;

  if (state.ws) {
    const closingWs = state.ws;
    state.ws = null;
    closingWs.onclose = null;
    try {
      closingWs.close();
    } catch {}
  }

  if (state.pc) {
    try {
      state.pc.close();
    } catch {}
    state.pc = null;
  }

  const sid = state.liveSession?.id;
  state.liveSession = null;

  if (sid) {
    try {
      const res = await fetch('/api/live/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: sid }),
      });
      const d = await res.json().catch(() => ({}));
      if (typeof d.remainingCredits === 'number' && state.user) {
        state.user.credits = d.remainingCredits;
        updateTopbarWallet();
      }
    } catch {}
  }

  setBootOverlay(false);
  $('stageCanvas').style.display = 'none';
  $('liveStatusBadge').classList.remove('live');
  $('liveStatusText').textContent = state.localStream ? 'พรีวิวกล้องพร้อม (ฟรี 0 เครดิต)' : 'โหมดเตรียมพร้อม (ฟรี)';
  $('liveTimerBadge').style.display = 'none';
  $('btnCopyObs').style.display = 'none';

  const v = $('stageVideo');
  v.classList.remove('bg-capture-only');
  if (state.localStream) {
    v.srcObject = state.localStream;
    v.muted = true;
    v.classList.toggle('mirrored', state.facingMode === 'user');
    v.play().catch(() => {});
  }
  updateRateUI();
  if (!silent) showToast('⏹️ หยุดไลฟ์สดและคืนการ์ดจอ RunPod เรียบร้อย หยุดตัดเครดิตทันทีครับ');
}

async function resizeAndUploadImage(file, kind) {
  if (!state.authenticated) {
    openModal('authModal');
    showToast('กรุณาเข้าสู่ระบบก่อนอัปโหลดรูปภาพส่วนตัวครับ');
    return;
  }
  const imgUrl = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = reject;
    img.src = imgUrl;
  });
  URL.revokeObjectURL(imgUrl);

  const maxDim = 1024;
  let { width, height } = img;
  if (width > maxDim || height > maxDim) {
    const scale = maxDim / Math.max(width, height);
    width = Math.round(width * scale);
    height = Math.round(height * scale);
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').drawImage(img, 0, 0, width, height);
  const dataUrl = canvas.toDataURL('image/jpeg', 0.88);

  const res = await fetch('/api/assets/upload', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      kind,
      mode: state.selectedEngine,
      name: file.name.replace(/\.[^.]+$/, '').slice(0, 28),
      dataUrl,
    }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    showToast(data.error || 'อัปโหลดรูปไม่สำเร็จ');
    return;
  }
  state.customAssets.unshift(data.asset);
  if (kind === 'character') {
    state.selectedCharacterId = data.asset.id;
    renderCharacters();
  } else {
    state.selectedSceneId = data.asset.id;
    renderScenes();
  }
  pushLiveHotUpdate();
  showToast('✅ อัปโหลดและเลือกใช้งานเรียบร้อยครับ!');
}

async function startPromptPayTopup(packageId) {
  if (!state.authenticated) {
    closeModal('walletModal');
    openModal('authModal');
    return;
  }
  $('qrBox').style.display = 'block';
  $('qrStatusText').textContent = 'กำลังสร้าง QR พร้อมเพย์อัตโนมัติ...';
  try {
    const res = await fetch('/api/topup/create-promptpay', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ packageId }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      $('qrBox').style.display = 'none';
      showToast(data.error || 'ยังไม่สามารถสร้าง QR ได้ในขณะนี้');
      return;
    }
    $('qrImg').src = data.qrImageUrl;
    $('qrTitleText').textContent = `ยอดชำระ ${data.package.amount_thb} บาท (รับ ${data.package.total_credits} เครดิต)`;
    $('qrStatusText').textContent = '⏳ สแกนจ่ายได้เลย ระบบเติมเครดิตเข้ากระเป๋าอัตโนมัติใน 3 วินาที...';

    if (state.topupPollTimer) clearInterval(state.topupPollTimer);
    state.topupPollTimer = setInterval(async () => {
      const stRes = await fetch(`/api/topup/status?orderId=${encodeURIComponent(data.orderId)}`);
      const stData = await stRes.json();
      if (stData.status === 'paid') {
        clearInterval(state.topupPollTimer);
        state.topupPollTimer = null;
        if (state.user) state.user.credits = stData.credits;
        updateTopbarWallet();
        $('qrStatusText').textContent = '✅ ชำระเงินสำเร็จ! เติมเครดิตเข้าบัญชีเรียบร้อยแล้ว';
        showToast(`🎉 เติมเครดิตสำเร็จ! ยอดคงเหลือ ${stData.credits} เครดิต`);
        setTimeout(() => closeModal('walletModal'), 1800);
      }
    }, 3200);
  } catch {
    showToast('เกิดข้อผิดพลาดในการสร้าง QR พร้อมเพย์');
  }
}

async function bootstrapApp() {
  // Bind Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $(btn.dataset.tab)?.classList.add('active');
    };
  });

  // Bind Engine Mode Cards
  document.querySelectorAll('.mode-card').forEach((card) => {
    card.onclick = () => selectEngineMode(card.dataset.engine, true);
  });

  // Bind VIP Controls
  if ($('vipPromptInput')) {
    $('vipPromptInput').onchange = (e) => {
      state.vipPrompt = e.target.value.trim() || 'Best quality.';
      pushLiveHotUpdate();
    };
  }
  if ($('vipSelfToggle')) {
    $('vipSelfToggle').onchange = (e) => {
      state.vipCameraSelf = Boolean(e.target.checked);
      pushLiveHotUpdate();
    };
  }
  document.querySelectorAll('.vip-pill').forEach((pill) => {
    pill.onclick = () => {
      const p = pill.dataset.prompt || 'Best quality.';
      state.vipPrompt = p;
      if ($('vipPromptInput')) $('vipPromptInput').value = p;
      pushLiveHotUpdate();
      showToast(`✨ เลือกสไตล์ VIP: ${pill.textContent}`);
    };
  });

  // Beauty slider
  $('beautySlider').oninput = (e) => {
    state.beautyLevel = Number(e.target.value);
    $('beautyValText').textContent = `${state.beautyLevel}%`;
  };
  $('beautySlider').onchange = () => pushLiveHotUpdate();

  // RVC Toggle
  $('rvcToggle').onchange = (e) => {
    state.rvcEnabled = e.target.checked;
    $('rvcCard').classList.toggle('active', state.rvcEnabled);
    $('voiceListWrap').style.opacity = state.rvcEnabled ? '1' : '0.55';
    $('voiceListWrap').style.pointerEvents = state.rvcEnabled ? 'auto' : 'none';
    updateRateUI();
    pushLiveHotUpdate();
  };
  $('rvcVoiceSelect').onchange = (e) => {
    state.selectedVoiceId = e.target.value;
    pushLiveHotUpdate();
  };

  // RTMP Button
  $('btnToggleRtmp').onclick = () => {
    const targets = buildRtmpTargetsList();
    if (!targets.length) {
      showToast('กรุณากรอก RTMP Server URL และ Stream Key ก่อนครับ');
      return;
    }
    state.rtmpActive = !state.rtmpActive;
    $('btnToggleRtmp').textContent = state.rtmpActive
      ? '🔴 กำลังเปิดส่งสัญญาณ RTMP (กดเพื่อหยุดส่งออก)'
      : '📡 บันทึก & เตรียมยิงออก RTMP ทันทีที่ไลฟ์';
    $('btnToggleRtmp').className = state.rtmpActive ? 'btn btn-danger' : 'btn btn-primary';
    pushLiveHotUpdate();
    showToast(state.rtmpActive ? '✅ เปิดโหมดส่งสัญญาณออก RTMP เรียบร้อย' : 'หยุดส่งออก RTMP แล้ว');
  };

  // Camera & Stage Controls
  $('btnPreviewCam').onclick = () => openLocalPreviewCamera();
  $('btnFlipCam').onclick = async () => {
    state.facingMode = state.facingMode === 'user' ? 'environment' : 'user';
    if (state.localStream) {
      await openLocalPreviewCamera();
    }
  };
  $('btnAspect').onclick = () => {
    state.aspectLandscape = !state.aspectLandscape;
    $('videoStage').classList.toggle('aspect-landscape', state.aspectLandscape);
    $('btnAspect').textContent = state.aspectLandscape ? '📐 16:9' : '📐 9:16';
  };
  $('btnCleanFeed').onclick = () => {
    document.body.classList.add('clean-fullscreen');
    showToast('📱 เข้าสู่โหมดเต็มจอไร้ปุ่ม (แตะหน้าจอ 2 ครั้งติดกันเพื่อกลับหน้าควบคุม)');
  };
  let lastTap = 0;
  $('videoStage').addEventListener('click', () => {
    if (!document.body.classList.contains('clean-fullscreen')) return;
    const now = Date.now();
    if (now - lastTap < 400) {
      document.body.classList.remove('clean-fullscreen');
    }
    lastTap = now;
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') document.body.classList.remove('clean-fullscreen');
  });

  $('btnCopyObs').onclick = async () => {
    if (!state.liveSession?.obsUrl) return;
    await navigator.clipboard.writeText(state.liveSession.obsUrl);
    showToast('🔗 คัดลอกลิงก์ OBS / TikTok Live Studio Browser Source เรียบร้อย!');
  };

  $('btnGoLive').onclick = () => {
    if (state.liveSession) {
      stopLiveCloudSession(false);
    } else {
      startLiveCloudSession();
    }
  };

  // Uploads
  $('charFileInput').onchange = (e) => {
    if (e.target.files?.[0]) resizeAndUploadImage(e.target.files[0], 'character');
  };
  $('sceneFileInput').onchange = (e) => {
    if (e.target.files?.[0]) resizeAndUploadImage(e.target.files[0], 'scene');
  };

  // Auth & Wallet Modals
  $('btnAuth').onclick = () => {
    if (state.authenticated) openModal('walletModal');
    else openModal('authModal');
  };
  $('btnWallet').onclick = () => {
    if (state.authenticated) openModal('walletModal');
    else openModal('authModal');
  };

  const setAuthMode = (mode) => {
    state.authMode = mode;
    const isReg = mode === 'register';
    $('tabRegBtn').className = isReg ? 'btn btn-primary' : 'btn btn-ghost';
    $('tabLoginBtn').className = !isReg ? 'btn btn-primary' : 'btn btn-ghost';
    $('nameFieldWrap').style.display = isReg ? 'flex' : 'none';
    $('authModalTitle').textContent = isReg
      ? `สมัครสมาชิกใหม่ (รับฟรี ${state.catalog.rates.welcomeBonusCredits ?? 6} เครดิต!)`
      : 'เข้าสู่ระบบ U-NO Live Avatar';
    $('authSubmitBtn').textContent = isReg
      ? '🎁 สมัครสมาชิก & รับเครดิตทดลองไลฟ์ฟรี'
      : 'เข้าสู่ระบบ';
  };
  $('tabRegBtn').onclick = () => setAuthMode('register');
  $('tabLoginBtn').onclick = () => setAuthMode('login');

  $('authForm').onsubmit = async (e) => {
    e.preventDefault();
    const endpoint = state.authMode === 'register' ? '/api/auth/register' : '/api/auth/login';
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        displayName: $('authName').value,
        email: $('authEmail').value,
        password: $('authPassword').value,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      showToast(data.error || 'ไม่สามารถเข้าสู่ระบบได้');
      return;
    }
    if (data.token) setSavedToken(data.token);
    state.authenticated = true;
    state.user = data.user;
    updateTopbarWallet();
    closeModal('authModal');
    showToast(
      data.bonusGranted > 0
        ? `🎉 ยินดีต้อนรับ! รับฟรี ${data.bonusGranted} เครดิต ทดลองไลฟ์สดได้ทันที`
        : '✅ เข้าสู่ระบบสำเร็จ!'
    );
  };

  $('btnLogout').onclick = async () => {
    await fetch('/api/auth/logout', { method: 'POST' });
    setSavedToken('');
    state.authenticated = false;
    state.user = null;
    state.customAssets = [];
    updateTopbarWallet();
    renderCharacters();
    renderScenes();
    closeModal('walletModal');
    showToast('ออกจากระบบเรียบร้อยแล้ว');
  };

  // Support 1-click #autologin=<token> hash handoff cleanly
  if (location.hash.startsWith('#autologin=')) {
    const hashTok = decodeURIComponent(location.hash.slice('#autologin='.length)).trim();
    if (hashTok.length >= 24) {
      setSavedToken(hashTok);
      history.replaceState(null, '', location.pathname + location.search);
    }
  }

  // Load Catalog & User Session in Parallel
  const [catRes, meRes] = await Promise.all([fetch('/api/public/catalog'), fetch('/api/me')]);
  const catData = await catRes.json();
  if (catData.ok) {
    state.catalog = catData;
    const defaultSc = catData.scenes.find((s) => s.id === state.selectedSceneId);
    if (defaultSc) $('stageBgPreview').style.background = defaultSc.style_css;
  }
  const meData = await meRes.json();
  if (meData.ok && meData.authenticated) {
    state.authenticated = true;
    state.user = meData.user;
    state.customAssets = meData.customAssets || [];
  }

  renderCharacters();
  renderScenes();
  renderVoicesAndRtmp();
  updateTopbarWallet();
  updateRateUI();
}

bootstrapApp();
