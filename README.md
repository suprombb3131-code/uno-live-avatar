# U-NO Live Avatar Studio — Phase 1 (`https://live.unoaistudio.com`)

แพลตฟอร์มคลาวด์ไลฟ์สดเปลี่ยนใบหน้าและตัวละคร AI เรียลไทม์ **30 FPS** บน **RunPod GPU (`NVIDIA L4` / `RTX 4090`)** พร้อมระบบตัดเครดิตรายนาทีอัตโนมัติ

## โครงสร้างโฟลเดอร์
- `cloudflare-worker/` — Cloudflare Worker + Durable Object (`LiveSessionCoordinator`) + D1 (`uno-live-avatar-db`) + หน้าเว็บ PWA (`public/`)
- `gpu-worker/` — เอนจินประมวลผลสดบน RunPod (`FastAPI` + `aiortc` + `InsightFace FP16 TensorRT` + `FasterLivePortrait` + `RobustVideoMatting RVM` + `RVC` + `FFmpeg h264_nvenc RTMP`)
- `sync-gpu-bundle.mjs` — ซิงก์ไฟล์ `gpu-worker/` เข้าเป็นสคริปต์ติดตั้งอัตโนมัติ `/api/gpu-bootstrap.sh`
- `deploy.mjs` — สคริปต์อัปเดตฐานข้อมูลและ Deploy ขึ้น `https://live.unoaistudio.com` ในคำสั่งเดียว

## วิธีตั้งค่าใช้งานจริงครั้งแรกสำหรับเจ้าของระบบ
1. เปิดหน้าแอดมิน `https://live.unoaistudio.com/admin`
2. ตั้งรหัสผ่านแอดมินหลักครั้งแรก (อย่างน้อย 8 ตัวอักษร)
3. วาง `RUNPOD_API_KEY` (และ `STRIPE_SECRET_KEY` สำหรับสร้าง QR พร้อมเพย์อัตโนมัติ) แล้วกดบันทึก
4. พร้อมเปิดรับผู้ใช้ไลฟ์สดตัดเครดิตรายนาที (`2 เครดิต/นาที` และ `3 เครดิต/นาที` เมื่อเปิด RVC) ทันที!
