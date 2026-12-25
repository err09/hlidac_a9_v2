# Hlidac v2 (`hlidac_a9`)

A lightweight, **pure-Python surveillance pipeline and mobile-friendly web dashboard** for inexpensive **A9 / YsxLite Wi-Fi cameras** using the reverse-engineered **PPPP UDP protocol**—completely local with **zero cloud dependency** and **no Node.js**. By now you must have realized this is pure AI slop by a non programmer, amirite?

---

## First-Time Install & Quick Start

### 1. Prerequisites
- **Python 3.9+**
- **Python packages** (`requirements.txt`: `opencv-python`, `numpy`, optional `psutil`)
- **`ffmpeg`** *(optional, recommended)* — used to transcode recorded `.mp4` clips to browser/Discord-friendly H.264 and trim oversized Discord preview clips. If `ffmpeg` is not installed, recordings still save normally in `mp4v`.

#### Linux (Debian / Ubuntu / Linux Mint)
```bash
git clone <repo-url> hlidac_a9
cd hlidac_a9

# Option A: System packages (fastest on Debian/Ubuntu/Mint)
sudo apt update && sudo apt install -y python3-opencv python3-numpy ffmpeg

# Option B: Virtual environment + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Windows
```bat
git clone <repo-url> hlidac_a9
cd hlidac_a9

py -m pip install -r requirements.txt
```
*(Optional)* Install `ffmpeg` and ensure it is on your `PATH` (for example via `winget install Gyan.FFmpeg`).

---

### 2. Create Your `.env` File
Copy the template file to `.env`:

- **Linux:** `cp .env.example .env`
- **Windows:** `copy .env.example .env`

Edit `.env` based on how you want to access the dashboard:

- **Local-only on this PC (default, quickest way to start):**
  ```env
  DASHBOARD_HOST=127.0.0.1
  DASHBOARD_PORT=5050
  DASHBOARD_PASSWORD=
  ```
  When `DASHBOARD_HOST=127.0.0.1` and `DASHBOARD_PASSWORD` is blank, Hlidac logs a startup reminder and lets you open `http://127.0.0.1:5050` directly from the same machine without a login prompt.

- **Access from your phone or another device on your LAN:**
  ```env
  DASHBOARD_HOST=0.0.0.0
  DASHBOARD_PORT=5050
  DASHBOARD_PASSWORD=choose-a-strong-password
  ```
  > **Note:** For safety, Hlidac refuses to bind to `0.0.0.0` (or any non-loopback address) while `DASHBOARD_PASSWORD` is empty and falls back to `127.0.0.1` until you set a password.

- **Discord & FTP are completely optional:** Leave `DISCORD_WEBHOOK_URL` and `FTP_*` blank in `.env` if you only want local recordings and the web dashboard—Discord alerts and FTP uploads are cleanly skipped when unconfigured.

---

### 3. Start & Add Your Cameras

Run the watcher:
- **Linux:** `python3 main.py`
- **Windows:** `python main.py` (or double-click `start_watcher.bat`)

You have two ways to add cameras:

- **Option A — Automatic LAN discovery (easiest):**
  1. Start `main.py` and make sure your A9/YsxLite cameras are powered on and connected to the same Wi-Fi/LAN subnet.
  2. Type `mode auto` in the terminal (or open the dashboard at `http://127.0.0.1:5050` → **Config / Console** → **Auto-Detect**).
  3. Discovered cameras appear automatically and are saved to `config.dat`. Click a camera to rename it, rotate it, or click **Save IP**.
  4. Switch back to `mode quiet` once your cameras are saved so Hlidac only talks directly to your known cameras with no broadcast sweeps.

- **Option B — Manual starter config:**
  Copy `config.example.dat` to `config.dat`, update the camera `name` and `ip` (leave `cam_id` as `"AUTO"` to auto-match on first connect), and run `main.py`.

Press **`Ctrl+C`** at any time for a graceful shutdown (closes active recordings, finishes H.264 transcoding and pending uploads within a 10-second shutdown budget).

---

## Key Features

- **Native PPPP UDP Client & Discovery (`pppp_protocol.py`)**: Direct LAN UDP communication (port `32108`) with sliding-window packet reordering, JPEG reassembly, automatic stall/reboot watchdogs, Windows UDP reset handling, and legacy HTTP MJPEG (`DirectMJPEGStream`) support.
- **Live Audio & `.wav` Sidecars (`pppp_protocol.py`, `detector.py`)**: Decodes 8 kHz mono audio on both muxed `stream1` and dedicated `stream2` (G.711 A-law, G.711 µ-law, IMA-ADPCM, and PCM16). Streams live audio in the browser via Web Audio API (`/audio/<cam>`) and saves companion **8 kHz `.wav` sidecars** alongside silent (`-an`) H.264 **`.mp4`** recordings.
- **Smart Motion & Light-Jump Detection (`detector.py`, `worker.py`)**: Brightness-normalized background subtraction with per-camera `motion_pixels_threshold` and `light_jump_threshold`, a pre-record ring buffer (video + audio), and smart snapshot selection windows (peak motion / post-auto-exposure clarity).
- **Automatic Per-Camera Disk Quota (`detector.py`)**: Keeps each camera folder under its configured cap (default **200 MB** across `.mp4` and `.wav` files) by pruning the oldest media files while protecting active recordings and in-flight uploads.
- **Optional Discord & FTP Delivery (`notifications.py`)**: Non-blocking instant alert snapshots, finished clip delivery, `ffmpeg` H.264 transcoding & Discord preview subclip trimming, and optional FTP archival with opt-in quota clearing.
- **Zero-Build Hardened Web Dashboard (`dashboard.py`)**: Single-file mobile & desktop UI on port `5050` with `POST /api/login` (`hmac.compare_digest` + per-IP failure backoff), opaque `HttpOnly; SameSite=Lax` session cookies, `POST /api/logout`, 64 KB JSON body cap, `Content-Type` + `Origin`/`Host` checks on `POST /api/*`, 15s idle request timeout, fullscreen view, and an interactive web console.
- **Safe Config Backups & Rotating Logs (`config.py`, `main.py`)**: Atomic `config.dat` writes with timestamped backups saved in `configs/` (startup pruning keeps the newest 50 regular `config_*.old` backups and never deletes `config_corrupt_*.old`) plus unfiltered rotating logs in `.logs/hlidac.log` (10 MB × 10 backups).
- **Graceful Shutdown (`main.py`)**: `Ctrl+C` cleanly stops the HTTP dashboard, discovery thread, camera workers, and flushes active `.mp4`/`.wav` writers and pending deliveries before exiting.

---

## Console Command Reference

Type commands directly in the terminal running `main.py`, or run them from the dashboard's **Config / Console** modal:

| Command | Action |
| --- | --- |
| `status` or `list` | Show discovery mode, default quality, and each camera's state, IPs, mode, quality, audio codec, and FPS |
| `mode quiet` | Disable LAN broadcast/subnet sweeps; connect only to known saved cameras |
| `mode auto` | Enable automatic UDP discovery on the local `/24` subnet for new cameras or changed DHCP IPs |
| `res 0\|1\|2` | Set the global default quality/stream parameter (`0` = SD/Low, `1` = HD/Medium, `2` = FHD/High) |
| `log essential\|verbose` | Switch console logging between `essential` (filtered) and `verbose` (shows all messages; `.logs/hlidac.log` always captures everything) |
| `ignore <ip/name>` | Ignore a camera by name, IP, or ID and close its UDP session so the manufacturer phone app can use it |
| `unignore <ip/id/name>` | Remove a camera/IP/ID from the ignore list and resume monitoring |
| `test_ftp` | Upload a small diagnostic file (`hlidac_ftp_test.txt`) to verify FTP settings without clearing directories |
| `<1..N>` (e.g. `1`) | Queue a UDP reset/reboot for camera `[1]` from the startup/status list |

---

## Hardware Quirks & Troubleshooting

- **Cameras not found on LAN**: Ensure the host PC and A9 cameras are on the same local subnet, allow **UDP port `32108`** (and ephemeral UDP replies) through your OS firewall, and enable `mode auto` while onboarding.
- **A9 quality (`0 / 1 / 2`) & FPS quirk**: On tested A9 firmware, `res 0 / 1 / 2` does not change pixel dimensions; `res 1` can lower framerate while `res 0` or `res 2` restores normal FPS. See [NOTES.md](NOTES.md) for live hardware notes.
- **`Corrupt JPEG data` warnings in console**: Minor UDP packet loss causes C-level `libjpeg` to write warnings to OS `stderr`. On Linux/POSIX, Hlidac intercepts `fd 2` automatically and hides this noise in `essential` mode (configurable in **Config / Console** → gear icon) while still saving full logs to `.logs/hlidac.log`.
- **Using the camera with the manufacturer phone app**: A9 cameras typically accept only one active PPPP session at a time. Click **Ignore (Free for App)** in the dashboard (or run `ignore <name>`) to release the camera immediately, then **Unignore** when done.
- **Safe offline syntax verification** (starts no cameras, network, Discord, or FTP):
  ```bash
  python3 -m py_compile main.py config.py pppp_protocol.py worker.py detector.py dashboard.py notifications.py
  ```
