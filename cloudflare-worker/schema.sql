-- U-NO Live Avatar Studio (live.unoaistudio.com) — Phase 1 Production Schema

CREATE TABLE IF NOT EXISTS kv_settings (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  email TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL,
  display_name TEXT NOT NULL,
  credits INTEGER NOT NULL DEFAULT 0,
  total_topped_up INTEGER NOT NULL DEFAULT 0,
  total_minutes_streamed INTEGER NOT NULL DEFAULT 0,
  role TEXT NOT NULL DEFAULT 'user',
  signup_ip TEXT DEFAULT '',
  created_at INTEGER NOT NULL,
  last_login_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_users_signup_ip ON users(signup_ip);

CREATE TABLE IF NOT EXISTS auth_sessions (
  token_hash TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_auth_sessions_user ON auth_sessions(user_id);

CREATE TABLE IF NOT EXISTS credit_ledger (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  delta INTEGER NOT NULL,
  balance_after INTEGER NOT NULL,
  reason TEXT NOT NULL,
  ref_id TEXT DEFAULT '',
  meta_json TEXT DEFAULT '{}',
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_user_time ON credit_ledger(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS topup_orders (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  package_id TEXT NOT NULL,
  credits INTEGER NOT NULL,
  amount_thb INTEGER NOT NULL,
  stripe_pi_id TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'pending',
  qr_image_url TEXT DEFAULT '',
  created_at INTEGER NOT NULL,
  paid_at INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_topup_orders_user ON topup_orders(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_topup_orders_pi ON topup_orders(stripe_pi_id);

CREATE TABLE IF NOT EXISTS custom_assets (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'character',
  name TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT 'faceswap',
  data_url TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_custom_assets_user ON custom_assets(user_id, kind, created_at DESC);

CREATE TABLE IF NOT EXISTS live_sessions (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  engine_mode TEXT NOT NULL DEFAULT 'faceswap',
  character_id TEXT DEFAULT 'preset_nana',
  bg_scene_id TEXT DEFAULT 'studio_minimal',
  beauty_level INTEGER NOT NULL DEFAULT 75,
  rvc_enabled INTEGER NOT NULL DEFAULT 0,
  rvc_voice_id TEXT DEFAULT 'thai_sweet_host',
  rate_per_min INTEGER NOT NULL DEFAULT 2,
  rtmp_targets_json TEXT DEFAULT '[]',
  pod_id TEXT DEFAULT '',
  pod_endpoint TEXT DEFAULT '',
  obs_token TEXT NOT NULL,
  worker_secret TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'provisioning',
  billed_minutes INTEGER NOT NULL DEFAULT 0,
  credits_charged INTEGER NOT NULL DEFAULT 0,
  est_cost_thb REAL NOT NULL DEFAULT 0,
  started_at INTEGER NOT NULL,
  live_at INTEGER DEFAULT 0,
  last_heartbeat_at INTEGER DEFAULT 0,
  ended_at INTEGER DEFAULT 0,
  end_reason TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_live_sessions_user ON live_sessions(user_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_sessions_status ON live_sessions(status);
