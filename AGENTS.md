# AGENTS.md — Hlidac v2 (`hlidac_a9`)

## Project Overview
Pure-Python surveillance pipeline and mobile-friendly web dashboard for A9 / YsxLite Wi-Fi cameras using the reverse-engineered **PPPP UDP protocol** (no cloud / no Node.js dependency). Runs on **Python 3.9+** on **Linux** (`python3 main.py`, e.g. Linux Mint XFCE) and **Windows** (`start_watcher.bat` / `python main.py`).

## How to Run & Verify
- Run (Linux): `python3 main.py` (`Ctrl+C` for graceful shutdown).
- Run (Windows): `start_watcher.bat` or `python main.py`.
- Safe offline syntax check (without starting cameras/Discord/FTP):
  ```bash
  python3 -m py_compile main.py config.py pppp_protocol.py worker.py detector.py dashboard.py notifications.py
  ```
- Dependencies (`requirements.txt`): Python 3.9+ stdlib + `opencv-python` (`python3-opencv`), `numpy`, optional `ffmpeg` CLI on `PATH` (for H.264 `.mp4` transcoding and Discord subclip trimming), and optional `psutil`.
- Web dashboard: defaults to `http://127.0.0.1:5050` (`DASHBOARD_HOST=127.0.0.1`). Set `DASHBOARD_HOST=0.0.0.0` and a non-empty `DASHBOARD_PASSWORD` in `.env` for LAN/phone access.
- **Do NOT** trigger real Discord spam, live LAN discovery sweeps, or wipe live FTP directories during automated checks unless explicitly requested.
- **Do NOT** read, log, or commit secrets/credentials or untracked runtime data: `.env`, `config.dat`, `keys.local.json`, `configs/`, `*.old`, `.logs/`, camera recording directories, or `__pycache__/` (all subdirectories are ignored via `*/` in `.gitignore`).

## Architecture & File Map
- `main.py` — Entry point. Loads `config.dat`, runs one-time startup backup pruning (`prune_config_backups()`), installs the POSIX `fd 2` `libjpeg` stderr filter, spawns `CameraWorker` threads, starts UDP discovery (`udp_discovery_broadcaster`), launches the HTTP dashboard, runs the console command loop, prints 15s verbose status summaries, and executes bounded graceful shutdown (`SHUTDOWN_TIMEOUT_SEC = 10.0`: stops HTTP server, joins discovery & camera workers, closes active recordings, flushes `AsyncVideoRecorder` finalize/transcode threads, and waits for pending notification deliveries).
- `config.py` — Loads `.env` (`load_dotenv_file()`, preserving existing OS env vars), defines PPPP protocol opcodes, thresholds, optional Discord/FTP settings, shared thread-safe state (`GLOBAL_WORKERS`, `WORKERS_BY_CAM_ID`, `WORKERS_BY_IP`, `RUNTIME_CONFIG`, `RECENT_LOGS`), locks (`workers_lock`, `config_lock`, `ftp_lock`, `print_lock`, `_file_log_lock`), rotating `.logs/hlidac.log` file logging (10 MB × 10 backups), camera name validation (`normalize_camera_name()`), and atomic `config.dat` load/save with backups in `configs/` (`CONFIG_BACKUP_DIR`) and startup pruning (keeps newest 50 regular `config_*.old`, never deletes `config_corrupt_*.old`).
- `pppp_protocol.py` — Native PPPP UDP discovery (port `32108`) and `PPPPCameraClient` (background RX thread, Windows `SIO_UDP_CONNRESET` handling, control ACKs/retransmits, 96-packet sliding-window reordering, JPEG reassembly, and audio decoding on both muxed `stream1` and dedicated `stream2` for G.711 A-law, G.711 µ-law, IMA-ADPCM, and PCM16). Also `DirectMJPEGStream` for legacy HTTP MJPEG cameras.
- `worker.py` — `CameraWorker` thread per camera: connection lifecycle, stall/reboot watchdog, rotation, preview JPEG generation, audio pre-record ring buffer + live browser audio fan-out, motion/light detection orchestration, smart snapshot selection windows, recording lifecycle, and per-camera config persistence.
- `detector.py` — `SmartMotionDetector` (pre-record ring buffer, brightness-normalized background subtraction, light-jump & contour motion detection), `compute_frame_clarity()`, `enforce_dir_quota()` (default 200 MB per-camera quota across `.mp4` and `.wav` files while protecting active/in-flight paths), and `AsyncVideoRecorder` (background writer queue writing `.mp4` + 8 kHz mono 16-bit `.wav` audio sidecars → H.264 `-an` transcode → quota pruning → `deliver_finished_video`).
- `dashboard.py` — Zero-build `ThreadingHTTPServer` serving single-file inline HTML/CSS/JS (`LOGIN_HTML`, `DASHBOARD_HTML`), REST API (`/api/*`), snapshot endpoint (`/snap/<cam>`), live 8 kHz PCM16 WAV audio stream (`/audio/<cam>`), session-cookie authentication (`POST /api/login` with `hmac.compare_digest` + per-IP backoff, opaque `HttpOnly; SameSite=Lax` cookie, `POST /api/logout`), LAN HTTP request hardening (64 KB JSON cap, `Content-Type` + `Origin`/`Host` validation on `POST /api/*`, `timeout = 15`), and CLI/web console command executor.
- `notifications.py` — Optional Discord webhook text/image/video posting, optional FTP upload with opt-in quota clearing (`FTP_CLEAR_ON_FIRST_UPLOAD`) and diagnostic `test_ftp_upload()`, H.264 transcoding (`transcode_to_h264`, `-an` silent MP4), oversized Discord preview subclip trimming (`create_fitting_subclip`), and tracked delivery threads (`wait_for_pending_deliveries()`).
- `.env.example` / `config.example.dat` / `requirements.txt` — Clean starter templates and Python dependencies for new installs.
- `start_watcher.bat` — Windows launcher.
- `NOTES.md` — Empirical A9 / YsxLite hardware and firmware notes (quality/FPS quirk, audio packet headers/codecs/sidecars, POSIX `libjpeg` stderr filtering & `.logs/`).

## Critical Invariants (Do Not Break)
1. **PPPP UDP RX loop (`pppp_protocol.py`)**:
   - Keep the bounded drain loop (`for _ in range(32)`) so heartbeats (`CMD_P2P_ALIVE`), control retransmits, and reorder gap-skips never starve during frame bursts.
   - Non-JPEG packets (`FRAME_HEADER_MAGIC` with stream type != `3`, or `stream_id == 2`) MUST NOT abort or reset an in-progress JPEG frame (`self.in_jpeg_frame` / `self.cur_image`).
   - Release `PPPPCameraClient.lock` before sleeping or joining `rx_thread` in `close()` to avoid deadlocks.
   - Respect `quiet` vs `auto_detect` discovery mode (no broadcast/subnet sweeps in `quiet` mode).
2. **Thread safety & locks**:
   - Always acquire `workers_lock` (`RLock`) when mutating/iterating `GLOBAL_WORKERS`, `WORKERS_BY_CAM_ID`, `WORKERS_BY_IP`.
   - Always acquire `config_lock` (`RLock`) when mutating `RUNTIME_CONFIG` or saving `config.dat`.
   - Respect component locks: `ftp_lock`, `print_lock`, `_file_log_lock`, `_sessions_lock`, `_login_rate_lock`, `PPPPCameraClient.lock`, `CameraWorker.disc_lock` / `audio_lock`, and `AsyncVideoRecorder._state_lock` / `_paths_lock` / `_threads_lock`.
   - Never block `CameraWorker.run()` on slow network/disk/ffmpeg I/O; keep transcode, quota pruning, Discord, and FTP on background threads.
3. **Cross-platform paths & camera names**:
   - `config.dat` may contain legacy OS-specific paths in `cam["dir"]`. Always resolve recording directories dynamically via `get_camera_dir(cam_name)` (`os.path.join(RECORDINGS_DIR, cam_name)`).
   - Always validate camera names through `normalize_camera_name()` (`[A-Za-z0-9_-]`, no path traversal, no Windows reserved device names).
4. **Config persistence & backups**:
   - Persist runtime changes via `save_config_dat()` / `persist_camera_settings()`.
   - Write all regular `config_*.old` and `config_corrupt_*.old` backups inside `CONFIG_BACKUP_DIR` (`configs/`).
   - Prune regular backups only at startup (`prune_config_backups()`, keeping newest 50); never prune `config_corrupt_*.old`.
5. **Web UI & HTTP security (`dashboard.py`)**:
   - Keep `dashboard.py` zero-build (plain inline HTML/CSS/JS, no npm/bundlers) and responsive on **Android Chrome (mobile)** and desktop browsers.
   - Never store raw passwords in `localStorage`, URL query parameters (`?auth=`), or non-`HttpOnly` cookies. Authenticate via opaque `HttpOnly; SameSite=Lax` session cookies issued by `POST /api/login` (empty `DASHBOARD_PASSWORD` is only permitted on loopback `127.0.0.1` with a startup warning; non-loopback bind refuses to start without a password).
   - Keep `DashboardHandler.timeout = 15`, 64 KB JSON body cap, `Content-Type: application/json` + `Origin`/`Host` validation on `POST /api/*`, and safe DOM construction (no raw string interpolation into HTML IDs or `onclick="..."` attributes).
6. **Recordings & quota safety**:
   - Keep `.wav` audio sidecars alongside silent (`-an`) H.264 `.mp4` recordings, and only prune `.mp4`/`.wav` files in `enforce_dir_quota()` while protecting all active/in-flight paths.
