// U-NO Autonomous AI Live Studio v5.0 — 100% Cloud GPU (NVIDIA RTX 4090 · MuseTalk 1.5 FP16) + Pre-Live Video Tester

const state = {
  authenticated: false,
  user: null,
  customAssets: [],
  catalog: {
    rates: { basePerMin: 2, welcomeBonusCredits: 6 },
    personaTemplates: [],
    packages: [],
    characters: [],
    scenes: [],
    voices: [],
    rtmpPlatforms: [],
  },

  selectedCharacterId: 'preset_praew',
  customCharDataUrl: '',
  twinVideoDataUrl: '',
  twinVideoFile: null,
  twinVideoSha: '',
  twinVideoName: '',
  forceReplaceVideoBg: false,
  selectedSceneId: 'beauty_counter',
  customSceneDataUrl: '',
  aspectLandscape: false,

  // Pre-Live Cloud GPU Rendered Test Video
  renderedPreviewDataUrl: '',
  renderedPreviewText: '',
  previewBusy: false,

  personaMode: 'seller',
  hostName: 'น้องลูกพีช',
  channelTopic: 'เซรั่มไฮยาโกลว์ ผิวอิ่มฟูฉ่ำน้ำ อ่อนโยน ส่งฟรีเฉพาะในไลฟ์นี้',
  selectedVoiceId: 'seller_sweet_plead',
  voiceEngineFilter: 'all',
  unoApiKey: '',
  geminiApiKey: '',
  hasSystemGeminiKey: false,
  roomAcousticPreset: 'natural_bedroom',
  roomAcousticMix: 55,
  bgmTrackId: 'none',
  bgmAudioDataUrl: '',
  bgmFileName: '',
  bgmVolume: 28,
  bgmDuckLevel: 24,
  bgmPreviewStopFn: null,
  pipLayout: 'hidden',
  recentAiDrafts: [],
  aiDraftAngleIdx: 0,
  tiktokHandle: '',
  safeSpeechEnabled: true,
  antiBanEnabled: true,
  musetalkBboxShift: 7,
  musetalkFeather: 8,
  musetalkColorMatch: 75,

  products: [
    {
      id: 'prod_1',
      slotNum: 1,
      name: 'เซรั่มไฮยาโกลว์ Hya Glow',
      normalPrice: '590',
      salePrice: '299',
      promoBadge: 'ซื้อ 1 แถม 1 · ส่งฟรี',
      sellingPoints: ['เติมความชุ่มชื้นให้ผิวดูอิ่มฟูฉ่ำน้ำ', 'เนื้อบางเบาซึมไว ไม่เหนียวเหนอะหนะ', 'อ่อนโยนเหมาะกับทุกสภาพผิว'],
      imageDataUrl: '',
      demoVideoDataUrl: '',
      actionVideoDataUrl: '',
    },
  ],
  activeProductId: 'prod_1',
  pendingProdImgDataUrl: '',
  pendingProdDemoDataUrl: '',
  pendingProdActionDataUrl: '',

  rtmpList: [],
  rtmpActive: false,

  monitorMuted: false,
  audioCtx: null,
  nextAudioTime: 0,
  previewAudio: null,

  ws: null,
  liveSession: null,
  heartbeatTimer: null,
  clockTimer: null,
  topupPollTimer: null,
  authMode: 'register',
};

const $ = (id) => document.getElementById(id);
const OWNER_EMAIL = 'arunsuprom4@gmail.com';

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

const _origFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const urlStr = typeof input === 'string' ? input : input?.url || '';
  const tok = getSavedToken();
  const isSameOriginApi = urlStr.startsWith('/api/') || urlStr.startsWith(`${location.origin}/api/`);
  if (tok && isSameOriginApi) {
    const headers = new Headers(init.headers || {});
    if (!headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${tok}`);
    }
    return _origFetch(input, { ...init, headers });
  }
  return _origFetch(input, init);
};

function showToast(msg, duration = 3800) {
  const bar = $('toastBar');
  if (!bar) return;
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

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

// ============================================================================
// 1. WebAudio 24,000 Hz Frame-Locked Speech Monitor
// ============================================================================
function ensureAudioContext() {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return null;
  if (!state.audioCtx) {
    state.audioCtx = new AC({ sampleRate: 24000 });
  }
  if (state.audioCtx.state === 'suspended') {
    state.audioCtx.resume().catch(() => {});
  }
  return state.audioCtx;
}

function playPcm24kPacket(u8) {
  if (state.monitorMuted) return;
  const ac = ensureAudioContext();
  if (!ac || ac.state !== 'running') return;
  const nSamples = Math.floor(u8.byteLength / 2);
  if (nSamples <= 0) return;

  const i16 =
    u8.byteOffset % 2 === 0
      ? new Int16Array(u8.buffer, u8.byteOffset, nSamples)
      : new Int16Array(u8.slice().buffer);

  const buf = ac.createBuffer(1, nSamples, 24000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < nSamples; i++) {
    ch[i] = i16[i] / 32768.0;
  }
  const src = ac.createBufferSource();
  src.buffer = buf;
  src.connect(ac.destination);
  const now = ac.currentTime;
  if (state.nextAudioTime < now + 0.02) {
    state.nextAudioTime = now + 0.065;
  }
  src.start(state.nextAudioTime);
  state.nextAudioTime += buf.duration;
}

function updateLiveButtonsUI() {
  const goBtn = $('btnGoLive');
  const prevBox = $('previewTestBox');
  if (!goBtn) return;

  const rate = Number(state.catalog.rates?.basePerMin || 2);
  if (!state.liveSession) {
    goBtn.textContent = `🚀 เริ่มให้ AI ไลฟ์สดจริงบน Cloud GPU (${rate} เครดิต/นาที)`;
    goBtn.classList.remove('is-live');
    if (prevBox) prevBox.style.display = 'flex';
  } else {
    goBtn.textContent = `⏹️ หยุด AI ไลฟ์สด (Cloud ${state.liveSession.ratePerMin || rate} เครดิต/นาที)`;
    goBtn.classList.add('is-live');
    if (prevBox) prevBox.style.display = 'none';
  }
}

function updateTopbarWallet() {
  if (state.authenticated && state.user) {
    $('walletCreditsText').textContent = `${state.user.credits} เครดิต`;
    $('btnAuth').textContent = state.user.display_name || state.user.email;
    $('logoutWrap').style.display = 'flex';
    $('loggedEmailText').textContent = state.user.email;
  } else {
    const bonus = state.catalog.rates?.welcomeBonusCredits ?? 6;
    $('walletCreditsText').textContent = `สมัครรับฟรี ${bonus} เครดิต`;
    $('btnAuth').textContent = 'เข้าสู่ระบบ';
    $('logoutWrap').style.display = 'none';
  }
}

// ============================================================================
// 2. Stage Pre-Live Preview, Rendered Test Player, Characters, Scenes & Products
// ============================================================================
function clearRenderedTestVideo(silent = true) {
  state.renderedPreviewDataUrl = '';
  state.renderedPreviewText = '';
  $('videoStage')?.classList.remove('playing-rendered-preview');
  if ($('renderedPreviewBar')) $('renderedPreviewBar').style.display = 'none';
  if ($('stageSpeechCaption') && !state.liveSession) {
    $('stageSpeechCaption').style.display = 'none';
    $('stageSpeechCaption').textContent = '';
  }
  if ($('liveStatusText') && !state.liveSession) {
    $('liveStatusText').textContent = '☁️ พร้อมทดสอบ & ไลฟ์บน Cloud GPU';
  }
  const vidEl = $('stagePreviewVideo');
  if (vidEl) {
    vidEl.controls = false;
    vidEl.muted = true;
  }
  if (!silent) {
    updateStageStaticPreview();
  }
}

function updateStageStaticPreview() {
  if (state.liveSession) return;
  const imgEl = $('stageAvatarImg');
  const vidEl = $('stagePreviewVideo');
  const mockPip = $('stagePipMock');

  // Priority 1: Real Cloud-GPU Rendered Test Video (with Audio + MuseTalk Lip-Sync + Baked PiP Card!)
  if (state.renderedPreviewDataUrl && vidEl) {
    $('videoStage')?.classList.add('playing-rendered-preview');
    if (imgEl) imgEl.style.display = 'none';
    if (mockPip) mockPip.style.display = 'none';
    vidEl.style.display = 'block';
    vidEl.muted = false;
    vidEl.loop = true;
    vidEl.controls = true;
    if (vidEl.src !== state.renderedPreviewDataUrl) {
      vidEl.src = state.renderedPreviewDataUrl;
      vidEl.play().catch(() => {});
    }
    return;
  }

  // Priority 2: Uploaded Raw Source Twin Video (muted static loop before clicking Test / Go Live)
  if (state.twinVideoDataUrl && vidEl) {
    if (imgEl) imgEl.style.display = 'none';
    vidEl.controls = false;
    vidEl.muted = true;
    vidEl.loop = true;
    vidEl.style.display = 'block';
    if (vidEl.src !== state.twinVideoDataUrl) {
      vidEl.src = state.twinVideoDataUrl;
      vidEl.play().catch(() => {});
    }
  } else {
    if (vidEl) {
      vidEl.pause();
      vidEl.removeAttribute('src');
      vidEl.controls = false;
      vidEl.style.display = 'none';
    }
    if (imgEl) {
      imgEl.style.display = 'block';
      if (state.customCharDataUrl && state.selectedCharacterId.startsWith('cust_')) {
        imgEl.src = state.customCharDataUrl;
      } else {
        const preset = state.catalog.characters.find((c) => c.id === state.selectedCharacterId);
        if (preset?.image_url) imgEl.src = preset.image_url;
      }
    }
  }

  const activeProd = state.products.find((p) => p.id === state.activeProductId) || state.products[0];
  if (mockPip) {
    if (!activeProd || state.pipLayout === 'hidden') {
      mockPip.style.display = 'none';
    } else {
      mockPip.style.display = 'block';
      $('mockSlotNum').textContent = String(activeProd.slotNum || 1);
      $('mockProdName').textContent = activeProd.name || 'สินค้าแนะนำ';
      $('mockSalePrice').textContent = activeProd.salePrice ? `฿${activeProd.salePrice}` : 'โปรพิเศษ';
      $('mockNormPrice').textContent = activeProd.normalPrice ? `฿${activeProd.normalPrice}` : '';
      $('mockPromoBadge').textContent = activeProd.promoBadge || 'ส่งฟรี';
    }
  }
}

function renderCharacters() {
  const grid = $('characterGrid');
  if (!grid) return;
  grid.innerHTML = '';

  const customChars = state.customAssets.filter((a) => a.kind === 'character');
  for (const c of customChars) {
    const card = document.createElement('div');
    card.className = `preset-card ${!state.twinVideoDataUrl && state.selectedCharacterId === c.id ? 'selected' : ''}`;
    card.innerHTML = `
      <div class="preset-thumb" style="height:124px;"><img src="${c.data_url}" alt=""></div>
      <div class="preset-title">${c.name}</div>
      <div class="preset-sub">รูปต้นแบบของคุณ</div>
    `;
    card.onclick = () => {
      clearRenderedTestVideo(true);
      const hadVideo = Boolean(state.twinVideoDataUrl);
      state.twinVideoDataUrl = '';
      state.twinVideoFile = null;
      state.twinVideoSha = '';
      state.twinVideoName = '';
      state.forceReplaceVideoBg = false;
      if ($('enrolledTwinBanner')) $('enrolledTwinBanner').style.display = 'none';
      if (hadVideo && state.selectedSceneId === 'original_bg') {
        state.selectedSceneId = 'beauty_counter';
        renderScenes();
      }
      state.selectedCharacterId = c.id;
      state.customCharDataUrl = c.data_url;
      renderCharacters();
      updateStageStaticPreview();
      pushLiveConfigUpdate(true, true);
    };
    grid.appendChild(card);
  }

  for (const p of state.catalog.characters) {
    const card = document.createElement('div');
    card.className = `preset-card ${!state.twinVideoDataUrl && state.selectedCharacterId === p.id ? 'selected' : ''}`;
    card.innerHTML = `
      <div class="preset-thumb" style="background:${p.gradient};height:124px;">
        <img src="${p.image_url}" alt="${p.name_th}" loading="lazy">
      </div>
      <div class="preset-title">${p.name_th}</div>
      <div class="preset-sub">${p.tag_th}</div>
    `;
    card.onclick = () => {
      clearRenderedTestVideo(true);
      const hadVideo = Boolean(state.twinVideoDataUrl);
      state.twinVideoDataUrl = '';
      state.twinVideoFile = null;
      state.twinVideoSha = '';
      state.twinVideoName = '';
      state.forceReplaceVideoBg = false;
      if ($('enrolledTwinBanner')) $('enrolledTwinBanner').style.display = 'none';
      if (hadVideo && state.selectedSceneId === 'original_bg') {
        state.selectedSceneId = 'beauty_counter';
        renderScenes();
      }
      state.selectedCharacterId = p.id;
      state.customCharDataUrl = '';
      if (p.default_voice && state.catalog.voices.some((v) => v.id === p.default_voice)) {
        state.selectedVoiceId = p.default_voice;
        if ($('voiceSelect')) $('voiceSelect').value = state.selectedVoiceId;
      }
      const shortName = p.name_th.split('—')[0].trim();
      if (shortName && $('hostNameInput')) {
        state.hostName = shortName;
        $('hostNameInput').value = shortName;
      }
      renderCharacters();
      updateStageStaticPreview();
      pushLiveConfigUpdate(false, true);
    };
    grid.appendChild(card);
  }
}

function renderScenes() {
  const grid = $('sceneGrid');
  if (!grid) return;
  grid.innerHTML = '';

  const customScenes = state.customAssets.filter((a) => a.kind === 'scene');
  for (const s of customScenes) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedSceneId === s.id ? 'selected' : ''}`;
    card.innerHTML = `
      <div class="preset-thumb" style="height:92px;"><img src="${s.data_url}" alt=""></div>
      <div class="preset-title">${s.name}</div>
      <div class="preset-sub">ฉากร้านของคุณ</div>
    `;
    card.onclick = () => {
      clearRenderedTestVideo(true);
      state.selectedSceneId = s.id;
      state.customSceneDataUrl = s.data_url;
      if (state.twinVideoDataUrl) state.forceReplaceVideoBg = true;
      $('stageBgPreview').style.background = `url(${s.data_url}) center/cover`;
      renderScenes();
      updateStageStaticPreview();
      pushLiveConfigUpdate(true);
    };
    grid.appendChild(card);
  }

  // Put "original_bg" first when a custom video is active so user sees their native room/table locked clearly!
  const orderedScenes = [...state.catalog.scenes].sort((a, b) => {
    if (state.twinVideoDataUrl) {
      if (a.id === 'original_bg') return -1;
      if (b.id === 'original_bg') return 1;
    }
    return 0;
  });

  for (const sc of orderedScenes) {
    const card = document.createElement('div');
    card.className = `preset-card ${state.selectedSceneId === sc.id ? 'selected' : ''}`;
    const thumbHtml = sc.image_url
      ? `<div class="preset-thumb" style="height:92px;"><img src="${sc.image_url}" alt="${sc.name_th}" loading="lazy"></div>`
      : `<div class="preset-thumb" style="height:92px;background:${sc.style_css};font-size:1.7rem;">🏠</div>`;
    card.innerHTML = `
      ${thumbHtml}
      <div class="preset-title">${sc.name_th}</div>
      <div class="preset-sub">${sc.badge_th}</div>
    `;
    card.onclick = () => {
      clearRenderedTestVideo(true);
      state.selectedSceneId = sc.id;
      state.customSceneDataUrl = '';
      if (state.twinVideoDataUrl) {
        state.forceReplaceVideoBg = sc.id !== 'original_bg';
        if (state.forceReplaceVideoBg) {
          showToast('🏠 เปิดโหมดตัดฉากหลังคลิป (หากคลิปมีโต๊ะหรือสินค้าบนโต๊ะ แนะนำเลือก "ใช้ฉากจริงจากคลิป" ครับ)', 4500);
        }
      } else {
        state.forceReplaceVideoBg = false;
      }
      $('stageBgPreview').style.background = sc.style_css;
      renderScenes();
      updateStageStaticPreview();
      pushLiveConfigUpdate(false);
    };
    grid.appendChild(card);
  }
}

function mergeExtraVoices(newVoices) {
  const map = new Map();
  for (const nv of newVoices) {
    if (nv?.id) map.set(nv.id, nv);
  }
  for (const ev of state.catalog.voices) {
    if (ev?.id && !map.has(ev.id)) map.set(ev.id, ev);
  }
  state.catalog.voices = Array.from(map.values());
  renderVoicesAndPackages();
}

function updateGeminiKeyBarVisibility() {
  const row = $('geminiKeyRow');
  if (!row) return;
  const chosen = state.catalog.voices.find((v) => v.id === state.selectedVoiceId);
  const isGem =
    state.voiceEngineFilter === 'gemini_flash_tts' ||
    String(state.selectedVoiceId || '').startsWith('gemini_') ||
    chosen?.group === 'gemini_flash_tts';
  row.style.display = isGem ? 'flex' : 'none';
  const badge = $('geminiKeyStatusBadge');
  if (badge) {
    const keyVal = ($('geminiApiKeyInput')?.value || state.geminiApiKey || '').trim();
    if (keyVal.length >= 24) {
      badge.style.color = '#6ee7b7';
      badge.textContent = '✅ เชื่อมคีย์ Gemini 3.8 Flash TTS พร้อมใช้งานแล้ว (จำคีย์อัตโนมัติ)';
    } else if (state.hasSystemGeminiKey) {
      badge.style.color = '#6ee7b7';
      badge.textContent = '✅ เชื่อมคีย์ระบบ Gemini 3.8 Flash TTS อัตโนมัติพร้อมใช้ทันที';
    } else {
      badge.style.color = '#fde047';
      badge.textContent = 'ใส่คีย์ AIza... ครั้งเดียวจำอัตโนมัติ (หากเว้นว่างระบบใช้เสียงแม่ค้าในตัวแทนอัตโนมัติ)';
    }
  }
}

function renderVoicesAndPackages() {
  const sel = $('voiceSelect');
  if (sel) {
    sel.innerHTML = '';
    const filter = state.voiceEngineFilter || 'all';
    const geminiVoices = state.catalog.voices.filter(
      (v) => v.group === 'gemini_flash_tts' || String(v.id || '').startsWith('gemini_')
    );
    const expressiveSellerVoices = state.catalog.voices.filter((v) => v.group === 'uno_expressive_seller');
    const privVoices = state.catalog.voices.filter(
      (v) =>
        !geminiVoices.includes(v) &&
        !expressiveSellerVoices.includes(v) &&
        (v.group === 'uno_private' || String(v.id || '').startsWith('private:'))
    );
    const studioVoices = state.catalog.voices.filter(
      (v) =>
        !geminiVoices.includes(v) &&
        !expressiveSellerVoices.includes(v) &&
        !privVoices.includes(v) &&
        (v.group === 'uno_seed15' || v.group === 'uno_elevenlabs' || v.group === 'uno_standard')
    );
    const instantVoices = state.catalog.voices.filter(
      (v) =>
        !geminiVoices.includes(v) &&
        !expressiveSellerVoices.includes(v) &&
        !privVoices.includes(v) &&
        !studioVoices.includes(v)
    );

    const appendGroup = (label, list) => {
      if (!list.length) return;
      const grp = document.createElement('optgroup');
      grp.label = label;
      for (const v of list) {
        const opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.name_th || v.id;
        grp.appendChild(opt);
      }
      sel.appendChild(grp);
    };

    if (filter === 'gemini_flash_tts') {
      appendGroup('✨ Gemini 3.8 Flash Studio (ประหยัดต้นทุน 10x · อินเนอร์ธรรมชาติ 24kHz)', geminiVoices);
    } else if (filter === 'uno_expressive_seller') {
      appendGroup('💖 เสียงอินเนอร์แม่ค้าไลฟ์สดแท้ (เร่งโปรฯ · เสียงอ้อน · ตื่นเต้น — ไม่ต้องต่อคีย์!)', expressiveSellerVoices);
      appendGroup(`👑 เสียงที่คุณสร้างไว้ใน U-NO AI Dubbing (${privVoices.length} เสียงโคลนจริง)`, privVoices);
      appendGroup('◆ เสียงพากย์สตูดิโอ U-NO ElevenLabs & Seed 1.5', studioVoices);
    } else if (filter === 'instant_live') {
      appendGroup('⚡ เสียงไลฟ์สดความเร็วสูง ฟรี 0฿ (ตอบไว <0.5 วิ)', instantVoices);
    } else {
      appendGroup('💖 เสียงอินเนอร์แม่ค้าไลฟ์สดแท้ (เร่งโปรฯ · เสียงอ้อน · ตื่นเต้น — ไม่ต้องต่อคีย์!)', expressiveSellerVoices);
      appendGroup('✨ Gemini 3.8 Flash Studio (ประหยัดต้นทุน 10x · อินเนอร์ธรรมชาติ 24kHz)', geminiVoices);
      appendGroup(`👑 เสียงที่คุณสร้างไว้ใน U-NO AI Dubbing (${privVoices.length} เสียงโคลนจริง)`, privVoices);
      appendGroup('◆ เสียงพากย์สตูดิโอ U-NO ElevenLabs & Seed 1.5 (พร้อมใช้ทันที)', studioVoices);
      appendGroup('⚡ เสียงไลฟ์สดความเร็วสูง ฟรี 0฿ (ตอบไว <0.5 วิ)', instantVoices);
    }

    const visibleOptions = Array.from(sel.querySelectorAll('option')).map((o) => o.value);
    if (visibleOptions.includes(state.selectedVoiceId)) {
      sel.value = state.selectedVoiceId;
    } else if (visibleOptions.length > 0) {
      state.selectedVoiceId = visibleOptions[0];
      sel.value = state.selectedVoiceId;
    }
    updateGeminiKeyBarVisibility();

    const syncBadge = $('unoVoiceSyncBadge');
    if (syncBadge) {
      if (privVoices.length > 0) {
        syncBadge.style.display = 'block';
        syncBadge.textContent = `✅ ซิงก์คลังเสียง U-NO ส่วนตัวของคุณสำเร็จครบ ${privVoices.length} เสียง (สังเคราะห์เสียงโคลนต้นฉบับจริง 100%)`;
      } else {
        syncBadge.style.display = 'none';
      }
    }
  }

  const pGrid = $('personaGrid');
  if (pGrid && state.catalog.personaTemplates?.length) {
    pGrid.innerHTML = '';
    for (const pt of state.catalog.personaTemplates) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `persona-btn ${state.personaMode === pt.id ? 'selected' : ''}`;
      btn.innerHTML = `
        <div style="font-size:0.84rem;font-weight:800;color:#fff;">${pt.name_th}</div>
        <div style="font-size:0.73rem;color:#94a3b8;margin-top:2px;">${pt.desc_th}</div>
      `;
      btn.onclick = () => {
        state.personaMode = pt.id;
        if (pt.default_topic && $('channelTopicInput')) {
          state.channelTopic = pt.default_topic;
          $('channelTopicInput').value = pt.default_topic;
        }
        if (pt.id === 'fortune_horoscope' || pt.id === 'creator_coach') {
          state.pipLayout = 'hidden';
        }
        if ($('pipLayoutSelect')) $('pipLayoutSelect').value = state.pipLayout;
        renderVoicesAndPackages();
        updateStageStaticPreview();
        pushLiveConfigUpdate();
      };
      pGrid.appendChild(btn);
    }
  }

  const rtmpBar = $('rtmpPresetBar');
  if (rtmpBar) {
    rtmpBar.innerHTML = '';
    for (const rp of state.catalog.rtmpPlatforms) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'btn btn-ghost';
      b.style.padding = '6px 12px';
      b.style.fontSize = '0.78rem';
      b.textContent = rp.name;
      b.onclick = () => {
        $('rtmpServerInput').value = rp.default_url;
        showToast(rp.hint_th);
      };
      rtmpBar.appendChild(b);
    }
  }

  const pkgGrid = $('packageGrid');
  if (pkgGrid) {
    pkgGrid.innerHTML = '';
    for (const pkg of state.catalog.packages) {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `pkg-card ${pkg.popular ? 'popular' : ''}`;
      card.innerHTML = `
        <div style="font-size:0.74rem;color:#f472b6;font-weight:700;">${pkg.badge_th}</div>
        <div style="font-size:1.15rem;font-weight:800;color:#fff;margin:3px 0;">${pkg.total_credits} เครดิต</div>
        <div style="font-size:0.88rem;color:#a7f3d0;font-weight:700;">ชำระ ${pkg.amount_thb} บาท</div>
        <div style="font-size:0.73rem;color:#94a3b8;margin-top:4px;">ไลฟ์ Cloud GPU ได้ราว ${pkg.est_minutes_standard} นาที</div>
      `;
      card.onclick = () => startPromptPayTopup(pkg.id);
      pkgGrid.appendChild(card);
    }
  }
}

function renderProducts() {
  const box = $('productListBox');
  if (!box) return;
  box.innerHTML = '';

  state.products.forEach((p, idx) => {
    p.slotNum = idx + 1;
    const row = document.createElement('div');
    row.className = `product-item-card ${state.activeProductId === p.id ? 'active' : ''}`;
    const hasAct = p.actionVideoDataUrl ? ' · 🤚 มีคลิปหยิบโชว์' : '';
    row.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;min-width:0;">
        ${
          p.imageDataUrl
            ? `<img src="${p.imageDataUrl}" alt="" style="width:46px;height:46px;border-radius:10px;object-fit:cover;border:1px solid rgba(255,255,255,0.2);">`
            : `<div style="width:46px;height:46px;border-radius:10px;background:#311042;display:grid;place-items:center;font-weight:800;color:#fda4af;">#${p.slotNum}</div>`
        }
        <div style="min-width:0;">
          <strong style="font-size:0.84rem;color:#fff;display:block;">ตะกร้า #${p.slotNum}: ${p.name}</strong>
          <span style="font-size:0.75rem;color:#fde047;font-weight:700;">฿${p.salePrice || '-'}</span>
          <span style="font-size:0.73rem;color:#94a3b8;margin-left:6px;">${p.promoBadge || ''}${hasAct}</span>
        </div>
      </div>
      <div style="display:flex;gap:6px;">
        <button type="button" class="btn btn-ghost btn-pin-prod" style="padding:5px 10px;font-size:0.75rem;color:#5eead4;">
          ${state.activeProductId === p.id ? '📌 กำลังโชว์บนจอ' : 'ขึ้นป้ายโชว์'}
        </button>
        <button type="button" class="btn btn-ghost btn-del-prod" style="padding:5px 9px;font-size:0.75rem;color:#fca5a5;">✕</button>
      </div>
    `;
    row.querySelector('.btn-pin-prod').onclick = () => {
      state.activeProductId = p.id;
      renderProducts();
      updateStageStaticPreview();
      pushLiveConfigUpdate();
      showToast(`📌 สลับป้าย PiP โชว์ตะกร้า #${p.slotNum}: ${p.name}`);
    };
    row.querySelector('.btn-del-prod').onclick = () => {
      state.products.splice(idx, 1);
      if (state.activeProductId === p.id) {
        state.activeProductId = state.products[0]?.id || '';
      }
      renderProducts();
      updateStageStaticPreview();
      pushLiveConfigUpdate(true);
    };
    box.appendChild(row);
  });
}

// ============================================================================
// 3. Video Upload Handler (Auto-Locks Native Room/Table Background!)
// ============================================================================
async function computeFastFileSha(file) {
  try {
    const ab = await file.arrayBuffer();
    const hashBuf = await crypto.subtle.digest('SHA-256', ab);
    return Array.from(new Uint8Array(hashBuf))
      .slice(0, 16)
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  } catch {
    return `f_${file.size}_${file.lastModified || Date.now()}`;
  }
}

async function stageBinaryTwinVideoToPod(sessionId) {
  if (!sessionId || !state.twinVideoFile) return;
  const sha = state.twinVideoSha || (await computeFastFileSha(state.twinVideoFile));
  state.twinVideoSha = sha;

  // 1. Check if warm GPU pod already has this exact video cached in RAM (0-byte instant reuse!)
  const chkResp = await fetch(
    `/api/live/upload-twin-video?sessionId=${encodeURIComponent(sessionId)}&sha=${encodeURIComponent(sha)}&check=1`,
    { method: 'POST' }
  ).catch(() => null);
  const chkData = chkResp ? await chkResp.json().catch(() => null) : null;
  if (chkResp?.ok && chkData?.cached) {
    return;
  }

  // 2. Stream raw binary bytes directly (zero 1.33x Base64 bloat, zero 128 MB Worker RAM crash up to 80 MB!)
  const upResp = await fetch(
    `/api/live/upload-twin-video?sessionId=${encodeURIComponent(sessionId)}&sha=${encodeURIComponent(sha)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: state.twinVideoFile,
    }
  );
  if (!upResp.ok) {
    const errObj = await upResp.json().catch(() => ({}));
    throw new Error(errObj.error || 'อัปโหลดคลิปวิดีโอเข้า Cloud GPU ไม่สำเร็จ กรุณาลองกดอีกครั้งครับ');
  }
}

async function handleTwinVideoFile(file) {
  if (!file) return;
  if (file.size > 80 * 1024 * 1024) {
    showToast('รองรับคลิปวิดีโอความยาวสูงสุด 60 วินาที ขนาดไฟล์ไม่เกิน 80 MB ครับ');
    return;
  }
  showToast('📹 กำลังโหลดคลิปวิดีโอต้นแบบ (รองรับสูงสุด 60 วินาที) เข้าสตูดิโอ...');
  clearRenderedTestVideo(true);
  if (state.twinVideoDataUrl && state.twinVideoDataUrl.startsWith('blob:')) {
    try { URL.revokeObjectURL(state.twinVideoDataUrl); } catch {}
  }
  state.twinVideoFile = file;
  state.twinVideoSha = await computeFastFileSha(file);
  state.twinVideoDataUrl = URL.createObjectURL(file);
  state.twinVideoName = file.name;
  // Auto-lock original_bg so RVM never cuts away the presenter's real wooden table or skincare products!
  state.selectedSceneId = 'original_bg';
  state.forceReplaceVideoBg = false;

  $('enrolledTwinBanner').style.display = 'flex';
  $('enrolledTwinText').textContent = `✅ โหลดคลิปพร้อมใช้งาน: ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB · รองรับเต็มสูงสุด 60 วินาที · ล็อกฉากจริง 100%)`;
  renderCharacters();
  renderScenes();
  updateStageStaticPreview();
  showToast('🎬 อัปโหลดคลิปสำเร็จ! กดปุ่ม "🎬 ทดสอบเรนเดอร์วิดีโอพูดจริงก่อนขึ้นไลฟ์" ด้านซ้ายเพื่อดูผลลัพธ์จริงได้เลยครับ', 4800);
  pushLiveConfigUpdate(true);
}

// ============================================================================
// 4. Pre-Live Cloud GPU Video Preview Tester & Autonomous Live Lifecycle
// ============================================================================
function buildFullAutonomousConfig(includeHeavyMedia = false, clearTwinVideo = false) {
  const lightProducts = state.products.map((p) => ({
    ...p,
    imageDataUrl: includeHeavyMedia ? p.imageDataUrl : undefined,
    demoVideoDataUrl: includeHeavyMedia ? p.demoVideoDataUrl : undefined,
    actionVideoDataUrl: includeHeavyMedia ? p.actionVideoDataUrl : undefined,
  }));

  return {
    engineMode: 'autonomous_twin',
    characterId: state.selectedCharacterId,
    characterDataUrl: includeHeavyMedia ? state.customCharDataUrl || undefined : undefined,
    twinVideoDataUrl:
      includeHeavyMedia && state.twinVideoDataUrl && !state.twinVideoFile && state.twinVideoDataUrl.startsWith('data:')
        ? state.twinVideoDataUrl
        : undefined,
    twinVideoSha: state.twinVideoFile && state.twinVideoSha ? state.twinVideoSha : undefined,
    clearTwinVideo: Boolean(clearTwinVideo || (!state.twinVideoDataUrl && !state.twinVideoFile)),
    forceReplaceVideoBg: Boolean(state.forceReplaceVideoBg),
    bgSceneId: state.selectedSceneId,
    bgSceneDataUrl: includeHeavyMedia ? state.customSceneDataUrl || undefined : undefined,
    aspectRatio: state.aspectLandscape ? '16:9' : '9:16',
    personaMode: state.personaMode,
    hostName: ($('hostNameInput')?.value || state.hostName || 'น้องแพรว').trim(),
    channelTopic: ($('channelTopicInput')?.value || state.channelTopic || '').trim(),
    voiceId: state.selectedVoiceId,
    rvcVoiceId: state.selectedVoiceId,
    preferUnoCloudClone: true,
    unoApiKey: ($('unoApiKeyInput')?.value || state.unoApiKey || '').trim(),
    geminiApiKey: ($('geminiApiKeyInput')?.value || state.geminiApiKey || '').trim(),
    roomAcousticPreset: $('roomAcousticSelect')?.value || state.roomAcousticPreset || 'natural_bedroom',
    roomAcousticMix: Number($('roomAcousticMixSlider')?.value ?? state.roomAcousticMix ?? 55),
    bgmTrackId: $('bgmTrackSelect')?.value || state.bgmTrackId || 'none',
    bgmAudioDataUrl:
      includeHeavyMedia && (($('bgmTrackSelect')?.value || state.bgmTrackId) === 'custom') && state.bgmAudioDataUrl
        ? state.bgmAudioDataUrl
        : undefined,
    bgmVolume: Number($('bgmVolSlider')?.value ?? state.bgmVolume ?? 28),
    bgmDuckLevel: Number($('bgmDuckSlider')?.value ?? state.bgmDuckLevel ?? 24),
    pipLayout: state.pipLayout,
    tiktokHandle: ($('tiktokHandleInput')?.value || state.tiktokHandle || '').trim(),
    safeSpeechEnabled: Boolean($('safeSpeechToggle')?.checked ?? true),
    antiBanEnabled: Boolean($('antiBanToggle')?.checked ?? true),
    musetalkBboxShift: Number($('mtShiftSlider')?.value ?? state.musetalkBboxShift ?? 7),
    musetalkFeather: Number($('mtFeatherSlider')?.value ?? state.musetalkFeather ?? 8),
    musetalkColorMatch: Number($('mtColorSlider')?.value ?? state.musetalkColorMatch ?? 75),
    activeProductId: state.activeProductId,
    products: lightProducts,
    rtmpTargets: state.rtmpList.map((x) => x.url),
    rtmpActive: state.rtmpActive,
  };
}

function appendChatFeedLine(kind, speaker, text) {
  const box = $('chatFeedBox');
  if (!box) return;
  const div = document.createElement('div');
  div.className = `chat-feed-line ${kind}`;
  div.innerHTML = `<strong>${speaker}:</strong> `;
  const span = document.createElement('span');
  span.textContent = text;
  div.appendChild(span);
  box.appendChild(div);
  while (box.children.length > 35) {
    box.removeChild(box.firstChild);
  }
  box.scrollTop = box.scrollHeight;
}

function setBootOverlay(visible, title = '', sub = '', pct = 20) {
  const box = $('bootOverlay');
  if (!box) return;
  box.style.display = visible ? 'flex' : 'none';
  if (title) $('bootTitleText').textContent = title;
  if (sub) $('bootSubText').textContent = sub;
  if (typeof pct === 'number') {
    $('bootBarFill').style.width = `${Math.max(8, Math.min(100, pct))}%`;
  }
}

function describeBootStage(stage, gpuName) {
  const card = gpuName || 'NVIDIA RTX 4090';
  const map = {
    starting_autonomous_v4: `กำลังเปิดสตูดิโอการ์ดจอ ${card}...`,
    installing_system_tools: 'กำลังเตรียมท่อสตรีมวิดีโอ+เสียง NVENC...',
    installing_autonomous_musetalk_wheels: 'กำลังเตรียมไลบรารีวาดปาก MuseTalk 1.5 FP16 + เสียง U-NO...',
    fetching_autonomous_v4_engine: 'กำลังซิงก์สมองนักรีวิวอัตโนมัติ v5.0...',
    verifying_base_onnx_models: 'กำลังโหลดโมเดลตัดฉาก RVM & โครงหน้า LivePortrait...',
    downloading_musetalk_v15_fp16_weights: 'กำลังโหลดโมเดลวาดปากความคมชัดสูง MuseTalk 1.5 FP16...',
    syncing_presets_and_scenes: 'กำลังซิงก์ตัวละครและฉากห้องสตูดิโอ...',
    warming_musetalk_gpu_vram: `กำลังอุ่นโมเดลเข้าหน่วยความจำ ${card} (พร้อมใช้งานในไม่กี่วินาที)...`,
  };
  return map[stage] || `กำลังเตรียมร่างแยก AI บน ${card} (ฟรี 0 เครดิต)...`;
}

async function waitUntilCloudSessionGpuReady(sessionId, alreadyReady = false) {
  if (alreadyReady) return { ready: true, gpuName: 'NVIDIA RTX 4090' };
  for (let attempt = 0; attempt < 95; attempt++) {
    const pct = Math.min(88, 22 + attempt * 1.4);
    await new Promise((r) => setTimeout(r, 2500));
    const stResp = await fetch(`/api/live/status?sessionId=${encodeURIComponent(sessionId)}`);
    const stData = await stResp.json().catch(() => ({}));
    if (stData.gpuReady) {
      return { ready: true, gpuName: stData.gpuName || 'NVIDIA RTX 4090' };
    }
    setBootOverlay(
      true,
      '⚡ กำลังปลุก Cloud GPU + MuseTalk 1.5 FP16 (ฟรี 0 เครดิต)...',
      describeBootStage(stData.bootStage, stData.gpuName),
      pct
    );
  }
  throw new Error('เครื่อง Cloud GPU ใช้เวลาเตรียมนานเกินกำหนด ระบบยกเลิกโดยไม่หักเครดิตครับ');
}

async function runCloudPreviewTest() {
  if (state.previewBusy || state.liveSession) return;
  if (!state.authenticated) {
    openModal('authModal');
    showToast('กรุณาเข้าสู่ระบบ (สมัครใหม่รับฟรี 6 เครดิต) เพื่อทดสอบเรนเดอร์วิดีโอบน Cloud GPU ฟรีครับ');
    return;
  }

  ensureAudioContext();
  if (state.previewAudio) {
    try { state.previewAudio.pause(); } catch {}
    state.previewAudio = null;
  }

  const btn = $('btnPreviewRender');
  state.previewBusy = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = '⏳ กำลังเรนเดอร์คลิปทดสอบบน Cloud GPU (ฟรี 0 เครดิต)...';
  }

  setBootOverlay(
    true,
    '🎬 กำลังเตรียม Cloud GPU (RTX 4090) สำหรับเรนเดอร์คลิปทดสอบ...',
    'ไม่หักเครดิต! ระบบกำลังปลุก MuseTalk 1.5 FP16 เพื่อวาดปากตามเสียง U-NO จริง',
    20
  );

  try {
    const startResp = await fetch('/api/live/preview-start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildFullAutonomousConfig(false)),
    });
    const startData = await startResp.json().catch(() => ({}));
    if (!startResp.ok || !startData.ok) {
      setBootOverlay(false);
      if (startData.code === 'INSUFFICIENT_CREDITS') openModal('walletModal');
      showToast(startData.error || 'ไม่สามารถเชื่อม Cloud GPU สำหรับพรีวิวได้', 4800);
      return;
    }

    const previewSess = startData.session;
    const readyInfo = await waitUntilCloudSessionGpuReady(previewSess.id, Boolean(previewSess.ready));

    setBootOverlay(
      true,
      `🎙️ กำลังสังเคราะห์เสียง AI + วาดปาก MuseTalk 1.5 บน ${readyInfo.gpuName}...`,
      state.twinVideoFile
        ? 'กำลังส่งคลิปวิดีโอต้นแบบความละเอียดสูง (สูงสุด 60 วิ) และเรนเดอร์ปากซิงก์เสียงจริง...'
        : 'กำลังสร้างคลิปลูปพูดและผสมเสียงห้องสตูดิโอ...',
      93
    );

    if (state.twinVideoFile) {
      await stageBinaryTwinVideoToPod(previewSess.id);
    }

    const customScript = ($('previewScriptInput')?.value || '').trim();
    const renderResp = await fetch('/api/live/preview-render', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sessionId: previewSess.id,
        ...buildFullAutonomousConfig(true),
        previewText: customScript,
      }),
    });
    const renderData = await renderResp.json().catch(() => ({}));
    if (!renderResp.ok || !renderData.ok || !renderData.videoDataUrl) {
      throw new Error(renderData.error || 'เรนเดอร์คลิปตัวอย่างไม่สำเร็จ กรุณาลองกดอีกครั้งครับ');
    }

    state.renderedPreviewDataUrl = renderData.videoDataUrl;
    state.renderedPreviewText = renderData.spokenText || '';
    setBootOverlay(false);

    updateStageStaticPreview();
    const vidEl = $('stagePreviewVideo');
    if (vidEl) {
      vidEl.currentTime = 0;
      vidEl.muted = false;
      await vidEl.play().catch(() => {});
    }

    if ($('stageSpeechCaption') && state.renderedPreviewText) {
      $('stageSpeechCaption').style.display = 'block';
      $('stageSpeechCaption').textContent = `🎙️ คลิปทดสอบ (${renderData.durationSec || 8} วิ): "${state.renderedPreviewText}"`;
    }
    if ($('renderedPreviewBar')) {
      $('renderedPreviewBar').style.display = 'flex';
      const mtTag = renderData.musetalkLoaded ? 'MuseTalk 1.5 FP16' : 'Cloud Studio';
      const vTag =
        renderData.voiceEngineUsed === 'uno_expressive_seller'
          ? 'เสียงอินเนอร์แม่ค้า U-NO'
          : renderData.voiceEngineUsed === 'uno_studio_clone'
            ? 'เสียงสตูดิโอ U-NO'
            : 'เสียงพูด Neural ไทยแท้';
      const scriptNote = state.renderedPreviewText ? ` · "${state.renderedPreviewText}"` : '';
      $('renderedPreviewMeta').textContent = `✅ เรนเดอร์จริงสำเร็จบน ${renderData.gpuName || 'Cloud GPU'} (${mtTag} · ${vTag} · ${renderData.durationSec || 8} วินาที · ฟรี 0 เครดิต)${scriptNote}`;
    }
    if ($('btnDownloadPreview')) {
      $('btnDownloadPreview').href = renderData.videoDataUrl;
    }
    if ($('liveStatusText')) {
      $('liveStatusText').textContent = '🎬 ตัวอย่างเรนเดอร์จริง (GPU อุ่นพร้อมขึ้นไลฟ์ใน 1 วิ!)';
    }
    showToast('🎉 เรนเดอร์วิดีโอทดสอบพร้อมเสียงพูดจริงสำเร็จ! ฟังเสียงและดูความเนียนบนจอซ้ายได้เลยครับ', 5200);
  } catch (err) {
    setBootOverlay(false);
    showToast(err?.message || 'เกิดข้อผิดพลาดในการเรนเดอร์คลิปตัวอย่าง', 4800);
  } finally {
    state.previewBusy = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = '🎬 ทดสอบเรนเดอร์วิดีโอพูดจริงก่อนขึ้นไลฟ์ (ฟรี 0 เครดิต)';
    }
  }
}

function attachAutonomousStreamWs(wsUrl, sessionMeta) {
  return new Promise((resolve, reject) => {
    ensureAudioContext();
    const canvasEl = $('stageCanvas');
    const ctx = canvasEl.getContext('2d');
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    state.ws = ws;
    let firstFrameResolved = false;

    ws.onopen = () => {
      // Heavy media (>1 MB video) was already pre-staged via HTTPS POST /api/live/update!
      // Send lightweight (<4 KB) control metadata over WS so Cloudflare's 1 MiB WS limit is NEVER exceeded!
      ws.send(
        JSON.stringify({
          type: 'config',
          config: buildFullAutonomousConfig(false),
        })
      );
    };

    ws.onmessage = async (ev) => {
      if (typeof ev.data === 'string') {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'live_ready' && typeof msg.remainingCredits === 'number' && state.user) {
            state.user.credits = msg.remainingCredits;
            updateTopbarWallet();
          } else if (msg.type === 'ack_config' && msg.radarStatus) {
            $('radarStatusBadge').textContent = msg.radarStatus;
          } else if (msg.type === 'chat_received') {
            appendChatFeedLine('viewer', `💬 @${msg.user}`, msg.text);
          } else if (msg.type === 'voice_synthesizing') {
            if ($('stageSpeechCaption')) {
              $('stageSpeechCaption').style.display = 'block';
              $('stageSpeechCaption').textContent = `⏳ กำลังสังเคราะห์เสียงโคลนต้นฉบับจริงจาก U-NO (${msg.voiceName || 'U-NO Studio'})...`;
            }
          } else if (msg.type === 'ai_speech_start') {
            if ($('stageSpeechCaption')) {
              $('stageSpeechCaption').style.display = 'block';
              $('stageSpeechCaption').textContent = `🎙️ ${state.hostName}: "${msg.text}"`;
            }
            appendChatFeedLine('ai', `🎙️ ${state.hostName}`, msg.text);
          }
        } catch {}
        return;
      }

      if (!(ev.data instanceof ArrayBuffer)) return;
      const u8 = new Uint8Array(ev.data);
      if (u8.length < 2) return;

      if (u8[0] === 2) {
        playPcm24kPacket(u8.subarray(1));
        return;
      }

      const jpgBytes = u8[0] === 1 ? u8.subarray(1) : u8;
      try {
        const bmp = await createImageBitmap(new Blob([jpgBytes], { type: 'image/jpeg' }));
        if (canvasEl.width !== bmp.width || canvasEl.height !== bmp.height) {
          canvasEl.width = bmp.width;
          canvasEl.height = bmp.height;
        }
        ctx.drawImage(bmp, 0, 0);
        bmp.close();

        if (!firstFrameResolved) {
          firstFrameResolved = true;
          $('videoStage')?.classList.remove('playing-rendered-preview');
          $('stageAvatarImg').style.display = 'none';
          if ($('stagePreviewVideo')) {
            $('stagePreviewVideo').pause();
            $('stagePreviewVideo').controls = false;
            $('stagePreviewVideo').style.display = 'none';
          }
          $('stagePipMock').style.display = 'none';
          canvasEl.style.display = 'block';
          setBootOverlay(false);
          resolve(sessionMeta);
        }
      } catch {}
    };

    ws.onerror = () => {
      if (!firstFrameResolved) reject(new Error('ไม่สามารถเปิดท่อสตรีมภาพและเสียง AI บน Cloud GPU ได้'));
    };

    ws.onclose = () => {
      if (state.liveSession) {
        stopAutonomousLive(true);
      }
    };
  });
}

async function startAutonomousLive() {
  if (state.previewBusy) return;
  ensureAudioContext();

  if (!state.authenticated) {
    openModal('authModal');
    showToast('กรุณาเข้าสู่ระบบหรือสมัครรับฟรี 6 เครดิตสำหรับโหมด Cloud GPU ครับ');
    return;
  }

  // Stop any playing pre-live preview video cleanly before going live
  if ($('stagePreviewVideo')) {
    $('stagePreviewVideo').pause();
    $('stagePreviewVideo').controls = false;
  }

  setBootOverlay(
    true,
    '☁️ กำลังจองการ์ดจอ Cloud GPU (NVIDIA RTX 4090)...',
    'ช่วงอุ่นเครื่องและอัปโหลดคลิปฟรี 0 เครดิต เริ่มนับนาทีเมื่อภาพและเสียงขึ้นจอจริงเท่านั้น',
    20
  );
  try {
    const startResp = await fetch('/api/live/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildFullAutonomousConfig(false)),
    });
    const startData = await startResp.json();
    if (!startResp.ok || !startData.ok) {
      setBootOverlay(false);
      if (startData.code === 'INSUFFICIENT_CREDITS') openModal('walletModal');
      showToast(startData.error || 'ไม่สามารถเปิดห้อง Cloud GPU ได้');
      return;
    }

    const session = startData.session;
    state.liveSession = {
      ...session,
      startedAtMs: Date.now(),
      creditsCharged: 0,
    };
    $('obsUrlInput').value = session.obsUrl;

    const readyInfo = await waitUntilCloudSessionGpuReady(session.id, Boolean(session.ready));

    // Pre-stage heavy media (>1 MB twinVideoDataUrl + custom images + product clips) via HTTPS POST BEFORE billing/WS starts!
    setBootOverlay(
      true,
      `📹 กำลังซิงก์คลิปร่างแยก (สูงสุด 60 วิ) & ตู้สินค้าเข้า ${readyInfo.gpuName}...`,
      'กำลังเตรียมเฟรม MuseTalk 1.5 FP16 และเสียงพูด AI (ฟรี 0 เครดิต)...',
      92
    );
    if (state.twinVideoFile) {
      await stageBinaryTwinVideoToPod(session.id);
    }
    const stageResp = await fetch('/api/live/update', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sessionId: session.id,
        ...buildFullAutonomousConfig(true),
      }),
    });
    if (!stageResp.ok) {
      const stageErr = await stageResp.json().catch(() => ({}));
      throw new Error(stageErr.error || 'ซิงก์คลิปวิดีโอเข้าเครื่อง Cloud GPU ไม่สำเร็จ');
    }

    setBootOverlay(true, '🎬 กำลังเริ่มส่งสัญญาณภาพ 30 FPS + เสียงพูด U-NO...', 'เชื่อมต่อท่อสตรีมสดความหน่วงต่ำ', 97);
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const tok = getSavedToken();
    const wsUrl = `${proto}//${location.host}/api/live/ws?sessionId=${encodeURIComponent(session.id)}${
      tok ? `&token=${encodeURIComponent(tok)}` : ''
    }`;
    await attachAutonomousStreamWs(wsUrl, state.liveSession);

    $('liveStatusBadge').classList.add('live');
    $('liveStatusText').textContent = 'LIVE · ร่างแยก AI บน Cloud GPU';
    $('liveTimerBadge').style.display = 'inline-flex';
    updateLiveButtonsUI();
    startCloudHeartbeatLoop();
    showToast('🎉 ร่างแยก AI เริ่มไลฟ์สด 30 FPS + พูดขายอัตโนมัติบน Cloud GPU แล้ว!');
  } catch (err) {
    setBootOverlay(false);
    await stopAutonomousLive(true);
    showToast(err.message || 'เกิดข้อผิดพลาดในการเชื่อมต่อ Cloud GPU');
  }
}

function startLiveClockOnly() {
  clearInterval(state.clockTimer);
  state.clockTimer = setInterval(() => {
    if (!state.liveSession) return;
    const sec = Math.max(0, Math.floor((Date.now() - state.liveSession.startedAtMs) / 1000));
    const mm = String(Math.floor(sec / 60)).padStart(2, '0');
    const ss = String(sec % 60).padStart(2, '0');
    $('liveTimerText').textContent = `${mm}:${ss}`;
    $('liveBurnedText').textContent = String(state.liveSession.creditsCharged || 0);
  }, 1000);
}

function startCloudHeartbeatLoop() {
  startLiveClockOnly();
  clearInterval(state.heartbeatTimer);
  state.heartbeatTimer = setInterval(async () => {
    if (!state.liveSession) return;
    try {
      const resp = await fetch('/api/live/heartbeat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sessionId: state.liveSession.id }),
      });
      const data = await resp.json();
      if (data.state) {
        state.liveSession.creditsCharged = data.state.creditsCharged || 0;
        if (typeof data.remainingCredits === 'number' && state.user) {
          state.user.credits = data.remainingCredits;
          updateTopbarWallet();
        }
        if (data.ended || data.state.status === 'ended') {
          showToast('เครดิตหมด ระบบปิดห้อง Cloud GPU ให้อัตโนมัติแล้วครับ');
          await stopAutonomousLive(true);
        }
      }
    } catch {}
  }, 15000);
}

async function stopAutonomousLive(silent = false) {
  clearInterval(state.heartbeatTimer);
  clearInterval(state.clockTimer);
  state.heartbeatTimer = null;
  state.clockTimer = null;

  const prev = state.liveSession;
  state.liveSession = null;

  if (state.ws) {
    try { state.ws.close(); } catch {}
    state.ws = null;
  }

  $('stageCanvas').style.display = 'none';
  $('stageSpeechCaption').style.display = 'none';
  $('liveStatusBadge').classList.remove('live');
  $('liveStatusText').textContent = '☁️ พร้อมทดสอบ & ไลฟ์บน Cloud GPU';
  $('liveTimerBadge').style.display = 'none';
  setBootOverlay(false);
  updateStageStaticPreview();
  updateLiveButtonsUI();

  if (prev) {
    await fetch('/api/live/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId: prev.id }),
    }).catch(() => {});
    await loadMe();
  }
  if (!silent) {
    showToast('⏹️ หยุดไลฟ์สด AI เรียบร้อย ระบบหยุดนับเครดิตทันทีครับ');
  }
}

async function pushLiveConfigUpdate(includeHeavy = false, clearTwinVideo = false) {
  if (!state.liveSession) return;
  if (includeHeavy && !clearTwinVideo && state.twinVideoFile) {
    await stageBinaryTwinVideoToPod(state.liveSession.id).catch(() => {});
  }
  // Always send lightweight payload over WebSocket (<4 KB)
  if (state.ws && state.ws.readyState === WebSocket.OPEN && !includeHeavy) {
    state.ws.send(JSON.stringify({ type: 'config', config: buildFullAutonomousConfig(false, clearTwinVideo) }));
  }
  // Send full payload (including >1 MB twinVideoDataUrl when includeHeavy=true) over HTTPS POST!
  await fetch('/api/live/update', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      sessionId: state.liveSession.id,
      ...buildFullAutonomousConfig(includeHeavy, clearTwinVideo),
    }),
  }).catch(() => {});
}

function sendViewerChatToAi(user, text) {
  const cleanText = String(text || '').trim();
  if (!cleanText) return;
  if (!state.liveSession || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
    showToast('กดปุ่ม "🚀 เริ่มให้ AI ไลฟ์สดจริงบน Cloud GPU" ด้านซ้ายก่อน แล้วส่งคำถามดู AI พยักหน้าและพูดตอบสดได้เลยครับ!');
    return;
  }
  state.ws.send(JSON.stringify({ type: 'chat', user: user || 'ลูกค้า', text: cleanText }));
  showToast(`💬 ส่งคำถามของ @${user} เข้าสมอง AI แล้ว!`);
}

function sendDirectorWhisperToAi(text) {
  const cleanText = String(text || '').trim();
  if (!cleanText) return;
  if (!state.liveSession || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
    showToast('กดเริ่มให้ AI ไลฟ์สดก่อน จึงจะกระซิบสั่งประกาศกลางไลฟ์ได้ครับ');
    return;
  }
  state.ws.send(JSON.stringify({ type: 'whisper', text: cleanText, interruptNow: false }));
  appendChatFeedLine('viewer', '📢 หลังบ้านสั่งประกาศสด', cleanText);
  $('whisperInput').value = '';
  showToast('⚡ ส่งคำสั่งประกาศด่วนเข้าปาก AI เรียบร้อย!');
}

function openCleanBroadcastPopup() {
  const url = $('obsUrlInput')?.value || '';
  if (!state.liveSession || !url.startsWith('http')) {
    showToast('กดเริ่มให้ AI ไลฟ์สดก่อน แล้วระบบจะเปิดหน้าต่างคลีนพร้อมภาพ+เสียงให้ทันทีครับ!');
    return;
  }
  state.monitorMuted = true;
  $('btnMuteMonitor').textContent = '🔇 เสียงมอนิเตอร์: ปิด (กันเสียงซ้อนหน้าต่างคลีน)';
  window.open(url, 'uno_clean_broadcast', 'width=540,height=960,menubar=no,toolbar=no,location=no,status=no');
  showToast('🪟 เปิดหน้าต่างออกอากาศคลีนแล้ว! นำไปจับหน้าต่างใน TikTok Live Studio / OBS ได้ทั้งภาพและเสียงทันทีครับ');
}

// ============================================================================
// 5. Auth, Catalog & PromptPay Wallet
// ============================================================================
async function loadCatalog() {
  const resp = await fetch('/api/public/catalog');
  const data = await resp.json();
  if (data.ok) {
    state.catalog = data;
    state.hasSystemGeminiKey = Boolean(data.hasSystemGeminiKey);
    renderCharacters();
    renderScenes();
    renderVoicesAndPackages();
    renderProducts();
    updateStageStaticPreview();
    updateLiveButtonsUI();
    updateTopbarWallet();
    const firstScene = data.scenes.find((s) => s.id === state.selectedSceneId) || data.scenes[0];
    if (firstScene) $('stageBgPreview').style.background = firstScene.style_css;
  }
}

async function loadMe() {
  const resp = await fetch('/api/me');
  const data = await resp.json();
  state.authenticated = Boolean(data.authenticated);
  state.user = data.user || null;
  state.customAssets = data.customAssets || [];
  updateTopbarWallet();
  renderCharacters();
  renderScenes();
}

async function startPromptPayTopup(packageId) {
  if (!state.authenticated) {
    closeModal('walletModal');
    openModal('authModal');
    return;
  }
  const resp = await fetch('/api/topup/create-promptpay', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ packageId }),
  });
  const data = await resp.json();
  if (!resp.ok || !data.ok) {
    showToast(data.error || 'ไม่สามารถสร้าง QR พร้อมเพย์ได้');
    return;
  }
  $('qrBox').style.display = 'block';
  $('qrImg').src = data.qrImageUrl;
  $('qrTitleText').textContent = `สแกนชำระ ${data.package.amount_thb} บาท (รับ ${data.package.total_credits} เครดิต)`;
  clearInterval(state.topupPollTimer);
  state.topupPollTimer = setInterval(async () => {
    const st = await fetch(`/api/topup/status?orderId=${encodeURIComponent(data.orderId)}`).then((r) => r.json());
    if (st.status === 'paid') {
      clearInterval(state.topupPollTimer);
      if (state.user) state.user.credits = st.credits;
      updateTopbarWallet();
      $('qrBox').style.display = 'none';
      closeModal('walletModal');
      showToast(`🎉 เติมเครดิตสำเร็จ! ยอดคงเหลือ ${st.credits} เครดิต`);
    }
  }, 3200);
}

function loadRtmpListLocal() {
  try {
    const raw = JSON.parse(localStorage.getItem('uno_live_rtmp_list') || '[]');
    if (Array.isArray(raw)) {
      state.rtmpList = raw.filter((x) => x && typeof x.url === 'string' && x.url.startsWith('rtmp')).slice(0, 10);
    }
  } catch {}
}

function saveRtmpListLocal() {
  try {
    localStorage.setItem('uno_live_rtmp_list', JSON.stringify(state.rtmpList));
  } catch {}
}

function renderRtmpTargetList() {
  const box = $('rtmpTargetList');
  if (!box) return;
  box.innerHTML = '';
  state.rtmpList.forEach((item, idx) => {
    const row = document.createElement('div');
    row.className = 'rtmp-target-row';
    row.innerHTML = `
      <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
        <strong style="color:#7dd3fc;">ช่องที่ ${idx + 1}: ${item.label || 'RTMP'}</strong>
        <span style="color:#94a3b8;margin-left:8px;font-size:0.75rem;">${item.url.slice(0, 28)}••••</span>
      </div>
      <button type="button" class="btn btn-ghost" style="padding:4px 9px;font-size:0.74rem;color:#fca5a5;">✕ ลบ</button>
    `;
    row.querySelector('button').onclick = () => {
      state.rtmpList.splice(idx, 1);
      saveRtmpListLocal();
      renderRtmpTargetList();
      pushLiveConfigUpdate();
    };
    box.appendChild(row);
  });
}

// ============================================================================
// 6. Wire UI Events
// ============================================================================
function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $(btn.dataset.tab)?.classList.add('active');
    };
  });

  if ($('btnPreviewRender')) {
    $('btnPreviewRender').onclick = runCloudPreviewTest;
  }
  if ($('btnAiDraftScript')) {
    $('btnAiDraftScript').onclick = async () => {
      const btn = $('btnAiDraftScript');
      const orig = '✨ ให้ AI คิดมุกขายใหม่ไม่ซ้ำ';
      btn.disabled = true;
      btn.textContent = '⏳ สมอง AI กำลังคิดมุกสด...';
      try {
        const activeProd = state.products.find((p) => p.id === state.activeProductId) || state.products[0] || null;
        const resp = await fetch('/api/live/generate-script', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            task: 'autopitch',
            personaMode: state.personaMode,
            hostName: ($('hostNameInput')?.value || state.hostName || 'น้องลูกพีช').trim(),
            channelTopic: ($('channelTopicInput')?.value || state.channelTopic || '').trim(),
            voiceId: $('voiceSelect')?.value || state.selectedVoiceId,
            geminiApiKey: ($('geminiApiKeyInput')?.value || state.geminiApiKey || '').trim(),
            pipVisible: state.pipLayout !== 'hidden',
            angleIndex: state.aiDraftAngleIdx++,
            product: activeProd
              ? {
                  slotNum: activeProd.slotNum,
                  name: activeProd.name,
                  salePrice: activeProd.salePrice,
                  normalPrice: activeProd.normalPrice,
                  promoBadge: activeProd.promoBadge,
                  sellingPoints: activeProd.sellingPoints,
                }
              : null,
            recentHistory: state.recentAiDrafts.slice(-10),
          }),
        });
        const data = await resp.json().catch(() => ({}));
        if (resp.ok && data.ok && data.script) {
          if ($('previewScriptInput')) $('previewScriptInput').value = data.script;
          state.recentAiDrafts.push(data.script);
          showToast(`✨ สมอง AI (${data.engine || 'Gemini/Gemma'}) แต่งมุกขายใหม่ตามอินเนอร์เสียงที่เลือกแล้ว!`);
        } else {
          showToast('ไม่สามารถสร้างบทพูดได้ในขณะนี้ ลองกดอีกครั้งครับ');
        }
      } catch {
        showToast('เชื่อมต่อสมอง AI ไม่สำเร็จ ลองกดอีกครั้งครับ');
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    };
  }
  if ($('previewScriptInput')) {
    $('previewScriptInput').onkeydown = (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        runCloudPreviewTest();
      }
    };
  }
  if ($('btnReplayPreview')) {
    $('btnReplayPreview').onclick = () => {
      const vidEl = $('stagePreviewVideo');
      if (vidEl && state.renderedPreviewDataUrl) {
        vidEl.currentTime = 0;
        vidEl.muted = false;
        vidEl.play().catch(() => {});
      }
    };
  }
  if ($('btnClosePreview')) {
    $('btnClosePreview').onclick = () => clearRenderedTestVideo(false);
  }

  // MuseTalk 1.5 Mouth & Jaw Fine-Tuning Sliders
  const updateMuseTalkLabels = () => {
    const sh = Number($('mtShiftSlider')?.value ?? state.musetalkBboxShift ?? 7);
    const ft = Number($('mtFeatherSlider')?.value ?? state.musetalkFeather ?? 8);
    const cm = Number($('mtColorSlider')?.value ?? state.musetalkColorMatch ?? 75);
    state.musetalkBboxShift = sh;
    state.musetalkFeather = ft;
    state.musetalkColorMatch = cm;
    if ($('mtShiftVal')) {
      const shDesc = sh >= 12 ? 'อ้าปากกว้างพิเศษ' : sh >= 5 ? 'อ้าปากชัดธรรมชาติ' : sh >= 0 ? 'ขยับพอดี' : 'กระชับมุมปาก';
      $('mtShiftVal').textContent = `${sh > 0 ? `+${sh}` : sh} (${shDesc})`;
    }
    if ($('mtFeatherVal')) {
      const ftDesc = ft >= 11 ? 'ฟุ้งนุ่มพิเศษ' : ft >= 6 ? 'เนียนไร้รอยต่อ' : 'คมชัดขอบปาก';
      $('mtFeatherVal').textContent = `${ft} (${ftDesc})`;
    }
    if ($('mtColorVal')) {
      $('mtColorVal').textContent = `${cm}%`;
    }
  };

  let mtPushTimer = null;
  const onMuseTalkTuneChange = () => {
    updateMuseTalkLabels();
    clearTimeout(mtPushTimer);
    mtPushTimer = setTimeout(() => pushLiveConfigUpdate(false), 260);
  };
  if ($('mtShiftSlider')) $('mtShiftSlider').oninput = onMuseTalkTuneChange;
  if ($('mtFeatherSlider')) $('mtFeatherSlider').oninput = onMuseTalkTuneChange;
  if ($('mtColorSlider')) $('mtColorSlider').oninput = onMuseTalkTuneChange;
  if ($('btnResetMuseTalk')) {
    $('btnResetMuseTalk').onclick = () => {
      if ($('mtShiftSlider')) $('mtShiftSlider').value = '7';
      if ($('mtFeatherSlider')) $('mtFeatherSlider').value = '8';
      if ($('mtColorSlider')) $('mtColorSlider').value = '75';
      updateMuseTalkLabels();
      pushLiveConfigUpdate(false);
      showToast('↺ รีเซ็ตค่าการขยับปาก MuseTalk 1.5 เป็นค่าแนะนำ (+7 / 8 / 75%) แล้วครับ');
    };
  }
  updateMuseTalkLabels();

  $('btnGoLive').onclick = () => {
    if (state.liveSession) stopAutonomousLive(false);
    else startAutonomousLive();
  };

  $('btnAspect').onclick = () => {
    state.aspectLandscape = !state.aspectLandscape;
    $('videoStage').classList.toggle('aspect-landscape', state.aspectLandscape);
    $('btnAspect').textContent = state.aspectLandscape ? '📐 16:9 แนวนอน' : '📐 9:16 แนวตั้ง';
    pushLiveConfigUpdate(false);
  };

  $('btnMuteMonitor').onclick = () => {
    ensureAudioContext();
    state.monitorMuted = !state.monitorMuted;
    $('btnMuteMonitor').textContent = state.monitorMuted ? '🔇 เสียงมอนิเตอร์: ปิด' : '🔊 เสียงมอนิเตอร์: เปิด';
    const vidEl = $('stagePreviewVideo');
    if (vidEl && state.renderedPreviewDataUrl) {
      vidEl.muted = state.monitorMuted;
    }
  };

  $('btnOpenCleanWin').onclick = openCleanBroadcastPopup;
  $('btnPopCleanWindow').onclick = openCleanBroadcastPopup;

  $('btnCopyObsMain').onclick = async () => {
    const val = $('obsUrlInput').value;
    if (!val.startsWith('http')) {
      showToast('กดเริ่มไลฟ์สดก่อนเพื่อรับลิงก์หน้าต่างคลีนครับ');
      return;
    }
    await navigator.clipboard.writeText(val);
    showToast('📋 คัดลอกลิงก์หน้าต่างคลีน (ภาพ+เสียง AI) เรียบร้อย!');
  };

  $('btnCleanFeed').onclick = () => {
    document.body.classList.add('clean-feed-active');
    showToast('แตะหน้าจอ 2 ครั้งติดกันเพื่อออกจากโหมดเต็มจอ');
  };
  $('videoStage').ondblclick = () => document.body.classList.remove('clean-feed-active');

  // Voice Engine Filter Pills, Gemini Key, Room Acoustic Harmonizer & DJ Auto-Ducking BGM
  document.querySelectorAll('.voice-eng-pill').forEach((pill) => {
    pill.onclick = () => {
      state.voiceEngineFilter = pill.dataset.engine || 'all';
      document.querySelectorAll('.voice-eng-pill').forEach((p) => {
        const on = p === pill;
        p.classList.toggle('active', on);
        p.style.background = on ? 'rgba(236,72,153,0.22)' : '';
        p.style.borderColor = on ? 'rgba(244,114,182,0.75)' : '';
      });
      renderVoicesAndPackages();
      pushLiveConfigUpdate();
    };
  });

  if ($('geminiApiKeyInput')) {
    try {
      const savedGem = localStorage.getItem('uno_gemini_api_key') || '';
      if (savedGem) {
        state.geminiApiKey = savedGem;
        $('geminiApiKeyInput').value = savedGem;
      }
    } catch {}
    const onGemInput = () => {
      state.geminiApiKey = $('geminiApiKeyInput').value.trim();
      try {
        if (state.geminiApiKey) localStorage.setItem('uno_gemini_api_key', state.geminiApiKey);
        else localStorage.removeItem('uno_gemini_api_key');
      } catch {}
      updateGeminiKeyBarVisibility();
      pushLiveConfigUpdate();
    };
    $('geminiApiKeyInput').oninput = onGemInput;
    $('geminiApiKeyInput').onchange = onGemInput;
  }

  if ($('roomAcousticSelect')) {
    $('roomAcousticSelect').onchange = (e) => {
      state.roomAcousticPreset = e.target.value;
      const isDry = state.roomAcousticPreset === 'dry_direct';
      if ($('roomAcousticMixVal')) {
        $('roomAcousticMixVal').textContent = isDry
          ? '0% (เสียงตรงห้องอัด)'
          : `${state.roomAcousticMix}% (กลมกลืนห้องจริง)`;
      }
      pushLiveConfigUpdate();
      showToast('🏠 ปรับโทนอคูสติกเสียงพูดให้เข้ากับบรรยากาศห้องแล้ว');
    };
  }
  if ($('roomAcousticMixSlider')) {
    $('roomAcousticMixSlider').oninput = (e) => {
      state.roomAcousticMix = Number(e.target.value);
      if ($('roomAcousticMixVal')) {
        $('roomAcousticMixVal').textContent =
          state.roomAcousticMix === 0 ? '0% (เสียงตรง)' : `${state.roomAcousticMix}% (กลมกลืนห้องจริง)`;
      }
    };
    $('roomAcousticMixSlider').onchange = () => pushLiveConfigUpdate();
  }

  const stopBgmBrowserPreview = () => {
    if (state.bgmPreviewStopFn) {
      try { state.bgmPreviewStopFn(); } catch {}
      state.bgmPreviewStopFn = null;
    }
    if ($('btnPreviewBgm')) $('btnPreviewBgm').textContent = '🎧 ทดลองฟังเพลง';
  };

  if ($('bgmTrackSelect')) {
    $('bgmTrackSelect').onchange = (e) => {
      stopBgmBrowserPreview();
      state.bgmTrackId = e.target.value;
      if (state.bgmTrackId === 'custom' && !state.bgmAudioDataUrl) {
        $('bgmFileInput')?.click();
      }
      pushLiveConfigUpdate(state.bgmTrackId === 'custom');
      showToast(
        state.bgmTrackId === 'none'
          ? '🔇 ปิดเพลงพื้นหลังแล้ว'
          : '🎧 เปิดเพลงพื้นหลัง + ระบบดีเจเบาเพลงอัตโนมัติเวลาพูดแล้ว!'
      );
    };
  }

  if ($('bgmFileInput')) {
    $('bgmFileInput').onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      if (f.size > 15 * 1024 * 1024) {
        showToast('แนะนำไฟล์เพลงขนาดไม่เกิน 15 MB (.MP3 / .WAV / .M4A) เพื่อซิงก์เข้า Cloud GPU ได้ไวที่สุดครับ');
        return;
      }
      stopBgmBrowserPreview();
      state.bgmAudioDataUrl = await readFileAsDataUrl(f);
      state.bgmFileName = f.name;
      state.bgmTrackId = 'custom';
      if ($('bgmTrackSelect')) $('bgmTrackSelect').value = 'custom';
      if ($('bgmUploadedBanner')) $('bgmUploadedBanner').style.display = 'flex';
      if ($('bgmUploadedText')) $('bgmUploadedText').textContent = `🎵 เพลงของคุณ: ${f.name} (ดีเจเบาเสียงออโต้เมื่อ AI พูด)`;
      pushLiveConfigUpdate(true);
      showToast(`🎵 โหลดเพลง "${f.name}" สำเร็จ! เวลา AI พูดระบบจะเบาเพลงลงอัตโนมัติครับ`);
    };
  }

  if ($('btnClearBgmFile')) {
    $('btnClearBgmFile').onclick = () => {
      stopBgmBrowserPreview();
      state.bgmAudioDataUrl = '';
      state.bgmFileName = '';
      state.bgmTrackId = 'none';
      if ($('bgmTrackSelect')) $('bgmTrackSelect').value = 'none';
      if ($('bgmUploadedBanner')) $('bgmUploadedBanner').style.display = 'none';
      pushLiveConfigUpdate();
    };
  }

  if ($('bgmVolSlider')) {
    $('bgmVolSlider').oninput = (e) => {
      state.bgmVolume = Number(e.target.value);
      if ($('bgmVolVal')) $('bgmVolVal').textContent = `${state.bgmVolume}%`;
    };
    $('bgmVolSlider').onchange = () => pushLiveConfigUpdate();
  }
  if ($('bgmDuckSlider')) {
    $('bgmDuckSlider').oninput = (e) => {
      state.bgmDuckLevel = Number(e.target.value);
      if ($('bgmDuckVal')) $('bgmDuckVal').textContent = `${state.bgmDuckLevel}% (ดีเจออโต้)`;
    };
    $('bgmDuckSlider').onchange = () => pushLiveConfigUpdate();
  }

  if ($('btnPreviewBgm')) {
    $('btnPreviewBgm').onclick = async () => {
      if (state.bgmPreviewStopFn) {
        stopBgmBrowserPreview();
        return;
      }
      let tid = $('bgmTrackSelect')?.value || state.bgmTrackId || 'none';
      if (tid === 'none') {
        tid = 'bgm_lofi_chill';
        state.bgmTrackId = tid;
        if ($('bgmTrackSelect')) $('bgmTrackSelect').value = tid;
      }
      const vol = Math.max(0.05, (Number($('bgmVolSlider')?.value ?? 28) / 100) * 0.55);
      if (tid === 'custom' && state.bgmAudioDataUrl) {
        const aud = new Audio(state.bgmAudioDataUrl);
        aud.volume = Math.min(1, vol);
        state.bgmPreviewStopFn = () => {
          aud.pause();
          aud.currentTime = 0;
        };
        $('btnPreviewBgm').textContent = '⏹️ หยุดฟังเพลง';
        aud.onended = stopBgmBrowserPreview;
        await aud.play().catch(() => stopBgmBrowserPreview());
        return;
      }
      const ctx = ensureAudioContext();
      if (!ctx) return;
      const chordSets =
        tid === 'bgm_pop_upbeat'
          ? [[261.63, 329.63, 392.0, 493.88], [246.94, 293.66, 392.0, 440.0], [220.0, 261.63, 329.63, 392.0]]
          : tid === 'bgm_luxury_lounge'
          ? [[293.66, 369.99, 440.0, 554.37], [246.94, 293.66, 369.99, 440.0], [196.0, 246.94, 293.66, 369.99]]
          : [[174.61, 220.0, 261.63, 329.63], [164.81, 196.0, 246.94, 293.66], [146.83, 174.61, 220.0, 261.63]];
      const nodes = [];
      const now = ctx.currentTime;
      const barDur = tid === 'bgm_pop_upbeat' ? 1.8 : 2.2;
      chordSets.forEach((notes, bIdx) => {
        notes.forEach((freq, nIdx) => {
          const osc = ctx.createOscillator();
          const g = ctx.createGain();
          osc.type = tid === 'bgm_luxury_lounge' ? 'sine' : 'triangle';
          osc.frequency.value = freq;
          const tStart = now + bIdx * barDur + nIdx * 0.03;
          g.gain.setValueAtTime(0.0001, tStart);
          g.gain.linearRampToValueAtTime(vol * 0.22, tStart + 0.08);
          g.gain.exponentialRampToValueAtTime(0.001, tStart + barDur * 0.96);
          osc.connect(g).connect(ctx.destination);
          osc.start(tStart);
          osc.stop(tStart + barDur);
          nodes.push(osc);
        });
      });
      const timer = setTimeout(stopBgmBrowserPreview, chordSets.length * barDur * 1000 + 150);
      state.bgmPreviewStopFn = () => {
        clearTimeout(timer);
        nodes.forEach((n) => {
          try { n.stop(); } catch {}
        });
      };
      $('btnPreviewBgm').textContent = '⏹️ หยุดฟังเพลง';
    };
  }

  // Voice selection, preview & U-NO private voice sync
  $('voiceSelect').onchange = (e) => {
    state.selectedVoiceId = e.target.value;
    updateGeminiKeyBarVisibility();
    const chosen = state.catalog.voices.find((v) => v.id === state.selectedVoiceId);
    if (chosen) {
      const cleanVoiceTitle = String(chosen.name_th || '')
        .replace(/^✨\s*Gemini\s*3\.8\s*Flash\s*·\s*/u, '')
        .replace(/^💖\s*|^🔥\s*|^✨\s*|^👑\s*|^🎀\s*/u, '')
        .replace(/^เสียงสร้างเอง\s*U-NO\s*·\s*/u, '')
        .replace(/^◆\s*U-NO\s*Studio\s*·\s*/u, '')
        .replace(/^⚡\s*/u, '')
        .split('—')[0]
        .split('(')[0]
        .trim();
      if (cleanVoiceTitle && $('hostNameInput')) {
        state.hostName = cleanVoiceTitle.slice(0, 28);
        $('hostNameInput').value = state.hostName;
      }
      showToast(`🎙️ เปลี่ยนเป็นเสียง: ${chosen.name_th}`);
    }
    pushLiveConfigUpdate();
  };

  $('btnPreviewVoice').onclick = async () => {
    const btn = $('btnPreviewVoice');
    const vid = $('voiceSelect').value || state.selectedVoiceId;
    const chosen = state.catalog.voices.find((v) => v.id === vid);
    const isUnoClone = vid.startsWith('private:') || (chosen && chosen.group !== 'instant_live');
    const hostLabel = ($('hostNameInput')?.value || state.hostName || 'สตูดิโอ U-NO').trim();
    const sampleText = `สวัสดีค่ะทุกคน วันนี้อยู่กับ ${hostLabel} ทดสอบเสียงพากย์จากคลัง U-NO ชัดแจ๋วพร้อมไลฟ์สดแล้วค่ะ`;

    if (state.previewAudio) {
      try {
        state.previewAudio.pause();
        state.previewAudio = null;
      } catch {}
    }

    const origLabel = '🔊 ฟังตัวอย่างเสียงนี้';
    btn.disabled = true;
    let secElapsed = 0;
    btn.textContent = isUnoClone ? '⏳ ดึงเสียงโคลน U-NO (0 วิ)...' : '⏳ กำลังเตรียมเสียง...';
    const tickTimer = isUnoClone
      ? setInterval(() => {
          secElapsed += 1;
          if (btn.disabled) {
            btn.textContent = `⏳ ดึงเสียงโคลน U-NO (${secElapsed} วิ)...`;
          }
        }, 1000)
      : null;

    try {
      const r = await fetch('/api/voices/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          voiceId: vid,
          text: sampleText,
          unoApiKey: $('unoApiKeyInput').value.trim(),
          geminiApiKey: ($('geminiApiKeyInput')?.value || state.geminiApiKey || '').trim(),
        }),
      });
      const respJson = await r.json().catch(() => null);

      if (r.ok && respJson?.audioDataUrl) {
        const aud = new Audio(respJson.audioDataUrl);
        state.previewAudio = aud;
        btn.textContent = '🔊 กำลังเล่นเสียงตัวอย่าง...';
        aud.onended = () => {
          btn.textContent = origLabel;
        };
        aud.onerror = () => {
          btn.textContent = origLabel;
        };
        await aud.play();
        if (respJson.needsGeminiKeyHint) {
          showToast('💡 กำลังเล่นโทนเสียงตัวอย่าง! (วางคีย์ Gemini AIza... ในช่องสีฟ้าเพื่อเปิดใช้ Gemini 3.8 Flash TTS ต้นทุน ~0.40฿/นาที)', 5200);
        } else {
          showToast(`🎙️ กำลังเล่นตัวอย่างเสียง: ${chosen?.name_th || vid}`);
        }
        return;
      }

      if (isUnoClone && respJson?.error) {
        showToast(respJson.error, 4800);
        return;
      }

      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(sampleText);
        u.lang = 'th-TH';
        window.speechSynthesis.speak(u);
        showToast('💡 กดปุ่ม "🎬 ทดสอบเรนเดอร์วิดีโอพูดจริงก่อนขึ้นไลฟ์" ด้านซ้าย เพื่อฟังเสียง Neural เต็มรูปแบบพร้อมดูปากขยับจริงบน Cloud GPU ได้ฟรีครับ!', 5000);
      }
    } catch (err) {
      showToast(`ไม่สามารถเล่นตัวอย่างเสียงได้: ${err?.message || 'ลองกดอีกครั้งครับ'}`);
    } finally {
      if (tickTimer) clearInterval(tickTimer);
      btn.disabled = false;
      if (!state.previewAudio || state.previewAudio.paused) {
        btn.textContent = origLabel;
      }
    }
  };

  $('btnSyncUnoVoices').onclick = async () => {
    const key = $('unoApiKeyInput').value.trim();
    if (!key) {
      showToast('กรุณาวางคีย์ uno_sk_... จากหน้า unoaidubbing.com/developers ก่อนครับ');
      return;
    }
    state.unoApiKey = key;
    const resp = await fetch('/api/voices/sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ unoApiKey: key }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showToast(data.error || 'ดึงคลังเสียงไม่สำเร็จ');
      return;
    }
    if (data.privateVoices?.length) {
      mergeExtraVoices(data.privateVoices);
      state.selectedVoiceId = data.privateVoices[0].id;
      $('voiceSelect').value = state.selectedVoiceId;
      showToast(`🎉 ดึงเสียงที่คุณสร้างไว้ใน U-NO สำเร็จ ${data.count} เสียง!`);
      pushLiveConfigUpdate();
    } else {
      showToast('เชื่อมต่อสำเร็จ แต่ยังไม่มีเสียงที่บันทึกไว้ใน Private Library ของบัญชีนี้ครับ');
    }
  };

  // Video Upload (Click + Drag & Drop) & 1-Photo Upload
  $('twinVideoInput').onchange = async (e) => {
    await handleTwinVideoFile(e.target.files?.[0]);
  };

  const dz = $('twinDropzone');
  if (dz) {
    dz.addEventListener('dragover', (e) => {
      e.preventDefault();
      dz.classList.add('dragover');
    });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', async (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      const file = e.dataTransfer?.files?.[0];
      if (file) await handleTwinVideoFile(file);
    });
  }

  $('btnClearTwinVideo').onclick = () => {
    clearRenderedTestVideo(true);
    if (state.twinVideoDataUrl && state.twinVideoDataUrl.startsWith('blob:')) {
      try { URL.revokeObjectURL(state.twinVideoDataUrl); } catch {}
    }
    state.twinVideoDataUrl = '';
    state.twinVideoFile = null;
    state.twinVideoSha = '';
    state.twinVideoName = '';
    state.forceReplaceVideoBg = false;
    if (state.selectedSceneId === 'original_bg') {
      state.selectedSceneId = 'beauty_counter';
      renderScenes();
    }
    $('enrolledTwinBanner').style.display = 'none';
    renderCharacters();
    updateStageStaticPreview();
    pushLiveConfigUpdate(false, true);
  };

  $('charFileInput').onchange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    clearRenderedTestVideo(true);
    state.twinVideoDataUrl = '';
    state.twinVideoFile = null;
    state.twinVideoSha = '';
    state.twinVideoName = '';
    state.forceReplaceVideoBg = false;
    $('enrolledTwinBanner').style.display = 'none';

    const durl = await readFileAsDataUrl(file);
    if (state.authenticated) {
      const r = await fetch('/api/assets/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind: 'character', name: file.name.slice(0, 28), dataUrl: durl }),
      }).then((x) => x.json());
      if (r.ok && r.asset) {
        state.customAssets.unshift(r.asset);
        state.selectedCharacterId = r.asset.id;
        state.customCharDataUrl = durl;
      }
    } else {
      const localAsset = { id: `cust_local_${Date.now()}`, kind: 'character', name: file.name.slice(0, 28), data_url: durl };
      state.customAssets.unshift(localAsset);
      state.selectedCharacterId = localAsset.id;
      state.customCharDataUrl = durl;
    }
    renderCharacters();
    updateStageStaticPreview();
    pushLiveConfigUpdate(true, true);
    showToast('✨ อัปโหลดรูปหน้าตัวละครเรียบร้อย กดปุ่มทดสอบเรนเดอร์วิดีโอด้านซ้ายเพื่อดูขยับจริงได้เลยครับ!');
  };

  $('sceneFileInput').onchange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    clearRenderedTestVideo(true);
    const durl = await readFileAsDataUrl(file);
    const localScene = { id: `cust_sc_${Date.now()}`, kind: 'scene', name: file.name.slice(0, 24), data_url: durl };
    state.customAssets.unshift(localScene);
    state.selectedSceneId = localScene.id;
    state.customSceneDataUrl = durl;
    if (state.twinVideoDataUrl) state.forceReplaceVideoBg = true;
    $('stageBgPreview').style.background = `url(${durl}) center/cover`;
    renderScenes();
    updateStageStaticPreview();
    pushLiveConfigUpdate(true);
  };

  // Persona, Host Name, Topic & Products
  $('hostNameInput').onchange = () => {
    state.hostName = $('hostNameInput').value.trim() || 'น้องแพรว';
    pushLiveConfigUpdate();
  };
  $('channelTopicInput').onchange = () => {
    state.channelTopic = $('channelTopicInput').value.trim();
    pushLiveConfigUpdate();
  };
  $('pipLayoutSelect').onchange = (e) => {
    state.pipLayout = e.target.value;
    updateStageStaticPreview();
    pushLiveConfigUpdate();
  };

  $('prodImgInput').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    state.pendingProdImgDataUrl = await readFileAsDataUrl(f);
    $('prodPendingMediaHint').textContent = `แนบรูป: ${f.name}`;
  };

  if ($('prodDemoVidInput')) {
    $('prodDemoVidInput').onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      state.pendingProdDemoDataUrl = await readFileAsDataUrl(f);
      $('prodPendingMediaHint').textContent = `แนบคลิป PiP: ${f.name}`;
    };
  }

  $('prodActionVidInput').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    state.pendingProdActionDataUrl = await readFileAsDataUrl(f);
    $('prodPendingMediaHint').textContent = `แนบคลิปหยิบของ: ${f.name}`;
  };

  $('btnAddProduct').onclick = () => {
    const name = $('prodNameInput').value.trim();
    if (!name) {
      showToast('กรุณาใส่ชื่อสินค้าก่อนกดเพิ่มเข้าตู้ครับ');
      return;
    }
    const pid = `prod_${Date.now().toString(36)}`;
    const pts = $('prodPointsInput')
      .value.split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    state.products.push({
      id: pid,
      slotNum: state.products.length + 1,
      name,
      salePrice: $('prodSaleInput').value.trim() || '299',
      normalPrice: $('prodNormInput').value.trim() || '',
      promoBadge: $('prodPromoInput').value.trim() || 'ส่งฟรี · โปรเฉพาะไลฟ์นี้',
      sellingPoints: pts.length ? pts : ['คุณภาพพรีเมียม คุ้มค่าสุดๆ เฉพาะในไลฟ์นี้'],
      imageDataUrl: state.pendingProdImgDataUrl,
      demoVideoDataUrl: state.pendingProdDemoDataUrl,
      actionVideoDataUrl: state.pendingProdActionDataUrl,
    });
    state.activeProductId = pid;
    state.pendingProdImgDataUrl = '';
    state.pendingProdDemoDataUrl = '';
    state.pendingProdActionDataUrl = '';
    $('prodNameInput').value = '';
    $('prodSaleInput').value = '';
    $('prodNormInput').value = '';
    $('prodPointsInput').value = '';
    $('prodPendingMediaHint').textContent = '';
    renderProducts();
    updateStageStaticPreview();
    pushLiveConfigUpdate(true);
    showToast(`🛒 เพิ่ม "${name}" เข้าตู้โชว์ PiP เรียบร้อย!`);
  };

  // Radar, Whisper, Simulated Q&A & Anti-Ban
  $('btnConnectRadar').onclick = () => {
    const h = $('tiktokHandleInput').value.trim();
    state.tiktokHandle = h;
    $('radarStatusBadge').textContent = h ? `กำลังเกาะแชต ${h}` : 'พร้อมรับคำถามสด';
    pushLiveConfigUpdate();
    showToast(h ? `📡 เชื่อมเรดาร์ดักอ่านแชตสดช่อง ${h} แล้ว!` : 'ปิดการผูกชื่อช่อง TikTok');
  };

  $('btnSendWhisper').onclick = () => sendDirectorWhisperToAi($('whisperInput').value);
  $('whisperInput').onkeydown = (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      sendDirectorWhisperToAi($('whisperInput').value);
    }
  };

  document.querySelectorAll('.quick-qa-btn').forEach((b) => {
    b.onclick = () => sendViewerChatToAi(b.dataset.user, b.dataset.q);
  });

  $('btnSendSimChat').onclick = () => {
    sendViewerChatToAi($('simUserInput').value || 'ลูกค้า', $('simChatInput').value);
    $('simChatInput').value = '';
  };
  $('simChatInput').onkeydown = (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      $('btnSendSimChat').click();
    }
  };

  $('safeSpeechToggle').onchange = () => pushLiveConfigUpdate();
  $('antiBanToggle').onchange = () => pushLiveConfigUpdate();

  // RTMP Multi-Channel
  $('btnAddRtmpTarget').onclick = () => {
    if (state.rtmpList.length >= 10) {
      showToast('เพิ่มได้สูงสุด 10 ช่องพร้อมกันครับ');
      return;
    }
    const srv = $('rtmpServerInput').value.trim();
    const key = $('rtmpKeyInput').value.trim();
    if (!srv.startsWith('rtmp')) {
      showToast('กรุณาวาง RTMP / RTMPS Server URL ให้ถูกต้องครับ');
      return;
    }
    const full = srv.endsWith('/') ? `${srv}${key}` : key ? `${srv}/${key}` : srv;
    state.rtmpList.push({ label: $('rtmpLabelInput').value.trim() || `ช่องที่ ${state.rtmpList.length + 1}`, url: full });
    $('rtmpKeyInput').value = '';
    saveRtmpListLocal();
    renderRtmpTargetList();
    pushLiveConfigUpdate();
  };

  $('btnToggleRtmp').onclick = () => {
    if (!state.rtmpList.length) {
      showToast('กรุณากด ➕ เพิ่มช่อง RTMP อย่างน้อย 1 ช่องก่อนครับ');
      return;
    }
    state.rtmpActive = !state.rtmpActive;
    $('btnToggleRtmp').textContent = state.rtmpActive
      ? `⏹️ หยุดยิง RTMP (${state.rtmpList.length} ช่องกำลังออกอากาศพร้อมเสียง AI)`
      : '📡 บันทึก & เริ่มยิงภาพ+เสียง AI ออกทุกช่อง RTMP พร้อมกันทันที';
    pushLiveConfigUpdate();
    showToast(state.rtmpActive ? `📡 เริ่มยิงภาพ+เสียง AI ออก ${state.rtmpList.length} ช่องพร้อมกันแล้ว!` : 'หยุดยิง RTMP แล้ว');
  };

  // Auth & Wallet modals
  const syncOwnerPasswordlessUI = () => {
    const em = ($('authEmail')?.value || '').trim().toLowerCase();
    const isOwner = em === OWNER_EMAIL;
    const pwdWrap = $('pwdFieldWrap');
    const pwdInput = $('authPassword');
    if (isOwner) {
      if (pwdWrap) pwdWrap.style.display = 'none';
      if ($('nameFieldWrap')) $('nameFieldWrap').style.display = 'none';
      if (pwdInput) {
        pwdInput.required = false;
        pwdInput.removeAttribute('minlength');
      }
      if ($('authSubmitBtn')) {
        $('authSubmitBtn').textContent = '👑 เชื่อมเข้าบัญชีเจ้าของทันที (ไม่ต้องใช้รหัส)';
      }
    } else {
      if (pwdWrap) pwdWrap.style.display = 'flex';
      if ($('nameFieldWrap')) $('nameFieldWrap').style.display = state.authMode === 'register' ? 'flex' : 'none';
      if (pwdInput) {
        pwdInput.required = true;
        pwdInput.setAttribute('minlength', '6');
      }
      if ($('authSubmitBtn')) {
        $('authSubmitBtn').textContent =
          state.authMode === 'register' ? '🎁 สมัครสมาชิก & รับเครดิต Cloud GPU ฟรี' : 'เข้าสู่ระบบ';
      }
    }
  };

  $('btnAuth').onclick = () => {
    if (state.authenticated) openModal('walletModal');
    else {
      openModal('authModal');
      syncOwnerPasswordlessUI();
    }
  };
  $('btnWallet').onclick = () => openModal('walletModal');

  if ($('authEmail')) {
    $('authEmail').oninput = syncOwnerPasswordlessUI;
    $('authEmail').onchange = syncOwnerPasswordlessUI;
  }

  $('tabRegBtn').onclick = () => {
    state.authMode = 'register';
    syncOwnerPasswordlessUI();
  };
  $('tabLoginBtn').onclick = () => {
    state.authMode = 'login';
    syncOwnerPasswordlessUI();
  };

  $('authForm').onsubmit = async (e) => {
    e.preventDefault();
    const emailVal = $('authEmail').value.trim();
    const isOwner = emailVal.toLowerCase() === OWNER_EMAIL;
    const endpoint = isOwner || state.authMode === 'login' ? '/api/auth/login' : '/api/auth/register';
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        displayName: $('authName').value.trim(),
        email: emailVal,
        password: isOwner ? '' : $('authPassword').value,
      }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showToast(data.error || 'เข้าสู่ระบบไม่สำเร็จ');
      return;
    }
    if (data.token) setSavedToken(data.token);
    if (isOwner || data.isOwner) {
      try { localStorage.setItem('uno_owner_auto', '1'); } catch {}
    }
    closeModal('authModal');
    await loadMe();
    showToast(isOwner ? '👑 เชื่อมเข้าบัญชีเจ้าของระบบเรียบร้อย!' : '🎉 เข้าสู่ระบบเรียบร้อย!');
  };

  $('btnLogout').onclick = async () => {
    try { localStorage.removeItem('uno_owner_auto'); } catch {}
    await fetch('/api/auth/logout', { method: 'POST' });
    setSavedToken('');
    state.authenticated = false;
    state.user = null;
    closeModal('walletModal');
    updateTopbarWallet();
    showToast('ออกจากระบบแล้ว');
  };
}

// Boot Cloud-Only Autonomous Studio
(async function initAutonomousStudio() {
  loadRtmpListLocal();
  renderRtmpTargetList();
  bindEvents();
  await loadCatalog();
  await loadMe();
  if (!state.authenticated) {
    let wantOwnerAuto = false;
    try {
      wantOwnerAuto = localStorage.getItem('uno_owner_auto') === '1';
    } catch {}
    if (wantOwnerAuto) {
      const r = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: OWNER_EMAIL, password: '' }),
      }).catch(() => null);
      const d = r ? await r.json().catch(() => null) : null;
      if (d?.ok && d?.token) {
        setSavedToken(d.token);
        await loadMe();
      }
    }
  }
})();
