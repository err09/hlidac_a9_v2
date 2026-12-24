import hmac
import ipaddress
import json
import math
import queue
import secrets
import struct
import threading
import time
import urllib.parse
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import (
    DASHBOARD_HOST,
    DASHBOARD_PORT,
    DASHBOARD_PASSWORD,
    GLOBAL_WORKERS,
    RUNTIME_CONFIG,
    RECENT_LOGS,
    workers_lock,
    config_lock,
    print_lock,
    safe_print,
    get_active_lan_ip,
    get_discovery_mode,
    set_discovery_mode,
    get_video_resolution,
    set_video_resolution,
    get_log_mode,
    set_log_mode,
    get_suppress_jpeg_stderr,
    set_suppress_jpeg_stderr,
    get_suppress_routine_chatter,
    set_suppress_routine_chatter,
    add_ignored_entries,
    remove_ignored_entries,
)
from notifications import test_ftp_upload

SESSION_COOKIE_NAME = "hlidac_session"
SESSION_TTL_SEC = 30 * 24 * 3600
MAX_ACTIVE_SESSIONS = 128
MAX_JSON_BODY_BYTES = 64 * 1024

LOGIN_BACKOFF_THRESHOLD = 3
LOGIN_BACKOFF_BASE_SEC = 2.0
LOGIN_BACKOFF_MAX_SEC = 300.0
LOGIN_FAILURE_TTL_SEC = 3600.0
MAX_TRACKED_LOGIN_IPS = 1024

_sessions_lock = threading.Lock()
_active_sessions = {}  # token -> expires_at_monotonic

_login_rate_lock = threading.Lock()
_login_failures = {}  # ip -> {"fails": int, "blocked_until": float, "last_seen": float}


class _RequestError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _is_loopback_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address((ip_str or "").strip())
        if addr.is_loopback:
            return True
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped.is_loopback
        return False
    except ValueError:
        return False


def _parse_host_port(netloc: str, default_port: int):
    raw = (netloc or "").strip()
    if not raw or "/" in raw or "\\" in raw or "@" in raw or any(ch.isspace() for ch in raw):
        return None
    try:
        parsed = urllib.parse.urlsplit(f"//{raw}")
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host or parsed.path or parsed.query or parsed.fragment:
        return None
    return (host.lower(), port if port is not None else default_port)


def _prune_sessions_locked(now: float):
    expired = [tok for tok, exp in _active_sessions.items() if exp <= now]
    for tok in expired:
        _active_sessions.pop(tok, None)
    if len(_active_sessions) > MAX_ACTIVE_SESSIONS:
        overflow = len(_active_sessions) - MAX_ACTIVE_SESSIONS
        oldest = sorted(_active_sessions.items(), key=lambda kv: kv[1])[:overflow]
        for tok, _ in oldest:
            _active_sessions.pop(tok, None)


def _create_session() -> str:
    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _sessions_lock:
        _prune_sessions_locked(now)
        _active_sessions[token] = now + SESSION_TTL_SEC
        _prune_sessions_locked(now)
    return token


def _validate_session(token: str) -> bool:
    if not token:
        return False
    now = time.monotonic()
    with _sessions_lock:
        exp = _active_sessions.get(token)
        if exp is None:
            return False
        if exp <= now:
            _active_sessions.pop(token, None)
            return False
        _active_sessions[token] = now + SESSION_TTL_SEC
        return True


def _revoke_session(token: str):
    if not token:
        return
    with _sessions_lock:
        _active_sessions.pop(token, None)


def _prune_login_failures_locked(now: float):
    stale = [
        ip for ip, rec in _login_failures.items()
        if (now - rec["last_seen"] > LOGIN_FAILURE_TTL_SEC) and (now >= rec["blocked_until"])
    ]
    for ip in stale:
        _login_failures.pop(ip, None)
    if len(_login_failures) > MAX_TRACKED_LOGIN_IPS:
        overflow = len(_login_failures) - MAX_TRACKED_LOGIN_IPS
        oldest = sorted(_login_failures.items(), key=lambda kv: kv[1]["last_seen"])[:overflow]
        for ip, _ in oldest:
            _login_failures.pop(ip, None)


def _check_login_rate_limit(client_ip: str) -> float:
    now = time.monotonic()
    with _login_rate_lock:
        _prune_login_failures_locked(now)
        rec = _login_failures.get(client_ip)
        if rec and now < rec["blocked_until"]:
            return rec["blocked_until"] - now
        return 0.0


def _record_login_failure(client_ip: str) -> float:
    now = time.monotonic()
    with _login_rate_lock:
        _prune_login_failures_locked(now)
        rec = _login_failures.get(client_ip)
        if rec is None or (now - rec["last_seen"] > LOGIN_FAILURE_TTL_SEC):
            rec = {"fails": 0, "blocked_until": 0.0, "last_seen": now}
        rec["fails"] += 1
        rec["last_seen"] = now
        backoff = 0.0
        if rec["fails"] >= LOGIN_BACKOFF_THRESHOLD:
            exponent = rec["fails"] - LOGIN_BACKOFF_THRESHOLD
            backoff = min(LOGIN_BACKOFF_MAX_SEC, LOGIN_BACKOFF_BASE_SEC * (2 ** exponent))
            rec["blocked_until"] = now + backoff
        _login_failures[client_ip] = rec
        return backoff


def _clear_login_failures(client_ip: str):
    with _login_rate_lock:
        _login_failures.pop(client_ip, None)


def _build_streaming_wav_header(sample_rate: int = 8000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Build a standard 44-byte RIFF/WAVE header for live PCM streaming."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    data_size = 0x7FFFF000
    riff_size = data_size + 36
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )


def _is_ip_address(value: str) -> bool:
    try:
        ipaddress.ip_address((value or "").strip())
        return True
    except ValueError:
        return False


def _find_matching_workers(cam_name: str = "", ip: str = "", cam_id: str = "") -> list:
    cam_name = (cam_name or "").strip()
    ip = (ip or "").strip()
    cam_id = (cam_id or "").strip()
    matched = []
    seen = set()
    with workers_lock:
        for w in GLOBAL_WORKERS.values():
            hit = False
            if cam_name and w.name == cam_name:
                hit = True
            if ip and ip in w.get_all_known_ips():
                hit = True
            if cam_id and w.cam_id == cam_id:
                hit = True
            if hit and id(w) not in seen:
                seen.add(id(w))
                matched.append(w)
    return matched


def _ignore_target(cam_name: str = "", ip: str = "", cam_id: str = ""):
    workers = _find_matching_workers(cam_name=cam_name, ip=ip, cam_id=cam_id)
    if workers:
        for w in workers:
            w.ignore_camera(add_to_lists=True)
    # Also ensure explicit ip/cam_id not attached to a known worker are added
    if ip or cam_id:
        add_ignored_entries([ip] if ip else [], [cam_id] if cam_id else [])


def _unignore_target(cam_name: str = "", ip: str = "", cam_id: str = ""):
    # Always remove the explicitly passed ip / cam_id first
    if ip or cam_id:
        remove_ignored_entries([ip] if ip else [], [cam_id] if cam_id else [])
    # Restore every matching worker (clears BOTH saved & detected IPs + cam_id + restores mode)
    workers = _find_matching_workers(cam_name=cam_name, ip=ip, cam_id=cam_id)
    for w in workers:
        w.unignore_camera()


def execute_console_command(cmd_line: str) -> str:
    cmd = (cmd_line or "").strip()
    if not cmd:
        return "Empty command."
    low = cmd.lower()
    parts = cmd.split()

    with workers_lock:
        workers = list(GLOBAL_WORKERS.values())

    if low.isdigit():
        idx = int(low) - 1
        if 0 <= idx < len(workers):
            w = workers[idx]
            w.manual_reboot_event.set()
            msg = f"🎮 Queued UDP reset/reboot for [{idx+1}] {w.name} ({w.cam_id})"
            safe_print(msg)
            return msg
        return f"⚠️ Invalid camera index (1..{len(workers)})."

    if low in ("list", "status"):
        lines = [f"Mode: {get_discovery_mode().upper()} | Default Res: {get_video_resolution()}"]
        for i, w in enumerate(workers):
            aud = f"Audio:{w.audio_codec or 'yes'}" if w.audio_available else "Audio:no"
            lines.append(
                f"[{i+1}] {w.name} ({w.cam_id}) | {w.current_state} | "
                f"SavedIP:{w.saved_ip} DetIP:{w.detected_ip} | Mode:{w.mode} | "
                f"Res:{w.get_video_resolution()} | {aud} | {w.processed_fps:.1f}fps"
            )
        out = "\n".join(lines)
        safe_print("📊 Status requested:\n" + out)
        return out

    if low in ("mode quiet", "quiet"):
        set_discovery_mode("quiet")
        return "Discovery mode set to QUIET."

    if low in ("mode auto", "mode auto_detect", "auto"):
        set_discovery_mode("auto_detect")
        return "Discovery mode set to AUTO_DETECT."

    if len(parts) == 2 and parts[0].lower() == "res" and parts[1].isdigit():
        set_video_resolution(int(parts[1]))
        return f"Global default video resolution set to {get_video_resolution()}."

    if len(parts) == 2 and parts[0].lower() == "ignore":
        target = parts[1].strip()
        with workers_lock:
            is_known_worker = target in GLOBAL_WORKERS
        if is_known_worker:
            _ignore_target(cam_name=target)
        elif _is_ip_address(target):
            _ignore_target(ip=target)
        else:
            _ignore_target(cam_id=target)
        return f"Ignored: {target}"

    if len(parts) == 2 and parts[0].lower() == "unignore":
        target = parts[1].strip()
        with workers_lock:
            is_known_worker = target in GLOBAL_WORKERS
        if is_known_worker:
            _unignore_target(cam_name=target)
        elif _is_ip_address(target):
            _unignore_target(ip=target)
        else:
            _unignore_target(ip=target, cam_id=target)
        return f"Unignored: {target}"

    if low == "test_ftp":
        res = test_ftp_upload()
        return res.get("message", "FTP test complete.")

    if len(parts) == 2 and parts[0].lower() == "log" and parts[1].lower() in ("essential", "verbose"):
        set_log_mode(parts[1].lower())
        return f"Logging mode set to {get_log_mode().upper()}."

    return "Commands: status | mode quiet | mode auto | res 0|1|2 | log essential|verbose | ignore <ip/name> | unignore <ip/id/name> | test_ftp | <1..N> (reboot cam)"


def console_command_listener(stop_event):
    while not stop_event.is_set():
        try:
            line = input()
            if line:
                execute_console_command(line)
        except Exception:
            break


LOGIN_HTML = """<!DOCTYPE html><html><head><title>Hlidac Login</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { background:#111; color:#eee; font-family:sans-serif; display:flex; height:100vh; margin:0; align-items:center; justify-content:center; }
.box { background:#1e1e1e; border:1px solid #383838; padding:24px; border-radius:10px; width:90%; max-width:320px; text-align:center; }
input { width:100%; box-sizing:border-box; padding:10px; margin:12px 0; border-radius:6px; border:1px solid #555; background:#111; color:#fff; font-size:16px; }
button { width:100%; padding:10px; border:none; border-radius:6px; background:#2ecc71; color:#111; font-weight:bold; font-size:15px; cursor:pointer; }
button:disabled { opacity:0.6; cursor:not-allowed; }
</style></head><body>
<div class="box">
  <h3>🔒 Hlidac Access</h3>
  <form id="loginForm" onsubmit="doLogin(event)">
    <input type="password" id="pw" placeholder="Password" autocomplete="current-password" autofocus />
    <button id="loginBtn" type="submit">Sign In</button>
  </form>
  <div id="err" style="color:#e74c3c; margin-top:10px; font-size:13px; min-height:18px;"></div>
</div>
<script>
async function doLogin(e) {
  e.preventDefault();
  const pwInput = document.getElementById('pw');
  const btn = document.getElementById('loginBtn');
  const errEl = document.getElementById('err');
  const pw = pwInput.value;
  errEl.textContent = '';
  if (!pw) {
    errEl.textContent = 'Please enter a password.';
    pwInput.focus();
    return;
  }
  btn.disabled = true;
  try {
    const resp = await fetch('/api/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({password: pw})
    });
    const data = await resp.json().catch(() => ({}));
    if (resp.ok && data.ok) {
      window.location.replace('/');
      return;
    }
    errEl.textContent = data.error || (resp.status === 429 ? 'Too many failed attempts. Please wait.' : 'Invalid password.');
    pwInput.select();
    pwInput.focus();
  } catch (err) {
    errEl.textContent = 'Connection failed. Please try again.';
  } finally {
    btn.disabled = false;
  }
}
</script></body></html>"""


DASHBOARD_HTML = """<!DOCTYPE html><html><head><title>Hlidac v2</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { background:#111; color:#eee; font-family:sans-serif; margin:10px; }
.topbar { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; background:#1b1b1b; padding:8px 12px; border-radius:8px; border:1px solid #333; }
.badge { padding:4px 8px; border-radius:5px; font-size:12px; font-weight:bold; background:#272727; }
.btn { padding:8px 12px; border:none; border-radius:6px; background:#383838; color:#fff; font-weight:bold; cursor:pointer; font-size:13px; }
.btn:hover:not(:disabled) { background:#505050; }
.btn:disabled { opacity:0.42; cursor:not-allowed; }
.btn.primary { background:#2980b9; }
.btn.green { background:#27ae60; }
.btn.orange { background:#d35400; }
.btn.red { background:#8f2424; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); gap:12px; }
.cam { background:#1e1e1e; border:1px solid #383838; border-radius:8px; overflow:hidden; display:flex; flex-direction:column; cursor:pointer; position:relative; }
.cam.hidden { display:none !important; }
.bar { display:flex; justify-content:space-between; padding:7px 10px; background:#272727; font-size:13px; border-bottom:1px solid #333; }
.imgwrap { position:relative; width:100%; aspect-ratio:4/3; background:#000; }
.imgwrap img { width:100%; height:100%; object-fit:contain; display:block; }
.imgwrap.pseudo-fullscreen { position:fixed !important; inset:0 !important; width:100vw !important; height:100dvh !important; max-height:none !important; aspect-ratio:auto !important; z-index:9999 !important; background:#000 !important; display:flex !important; align-items:center !important; justify-content:center !important; }
.imgwrap.pseudo-fullscreen img { width:100% !important; height:100% !important; object-fit:contain !important; }
.freeze-sq { position:absolute; top:6px; left:6px; width:22px; height:22px; background:#0055ff; border:2px solid #fff; border-radius:2px; display:none; z-index:5; box-shadow:0 0 6px #000; }
.audio-badge { position:absolute; bottom:8px; right:8px; z-index:6; background:rgba(0,0,0,0.74); color:#aaa; border:1px solid rgba(255,255,255,0.25); padding:3px 7px; border-radius:5px; font-family:monospace; font-size:13px; font-weight:bold; pointer-events:none; user-select:none; }
.audio-badge.avail { color:#f1c40f; border-color:rgba(241,196,15,0.55); }
.audio-badge.playing { color:#2ecc71; border-color:rgba(46,204,113,0.75); }
.fs-exit-btn { display:none; position:absolute; top:14px; right:14px; z-index:10001; padding:10px 14px; border:1px solid rgba(255,255,255,0.45); border-radius:8px; background:rgba(20,20,20,0.82); color:#fff; font-weight:bold; font-size:14px; cursor:pointer; }
.imgwrap.pseudo-fullscreen .fs-exit-btn, .imgwrap:fullscreen .fs-exit-btn { display:block; }
.modal-bg { position:fixed; inset:0; background:rgba(0,0,0,0.82); display:none; align-items:center; justify-content:center; z-index:100; padding:10px; }
.modal { background:#1e1e1e; border:1px solid #444; border-radius:10px; width:100%; max-width:780px; max-height:92vh; overflow-y:auto; padding:14px; box-sizing:border-box; }
.modal-hdr { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #333; padding-bottom:8px; margin-bottom:10px; gap:8px; }
.row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:8px 0; }
input[type=text] { padding:7px 9px; border-radius:5px; border:1px solid #555; background:#111; color:#fff; font-size:13px; flex:1; min-width:130px; }
pre { background:#0c0c0c; color:#0f0; padding:8px; border-radius:6px; font-size:11px; max-height:200px; overflow-y:auto; white-space:pre-wrap; margin:6px 0; border:1px solid #2a2a2a; }
table { width:100%; border-collapse:collapse; font-size:12px; margin-top:6px; }
th, td { border-bottom:1px solid #2e2e2e; padding:6px 4px; text-align:left; }
</style></head><body>

<div class="topbar">
  <div>
    <b>Hlidac v2</b>
    <span id="modeBadge" class="badge">MODE: ...</span>
    <span id="hiddenBadge" class="badge" style="color:#aaa;"></span>
  </div>
  <div style="display:flex; gap:6px;">
    <button class="btn primary" onclick="openConfigModal()">⚙️ Config / Console</button>
    <button id="btnLogout" class="btn" style="display:none;" onclick="doLogout()">🚪 Logout</button>
  </div>
</div>

<div id="grid" class="grid"></div>

<!-- Focused Camera Modal -->
<div id="focusBg" class="modal-bg" onclick="if(event.target===this)closeFocusModal()">
  <div class="modal">
    <div class="modal-hdr">
      <b id="focTitle" style="font-size:16px;">Camera</b>
      <div style="display:flex; gap:6px;">
        <button id="btnFocusFullscreen" class="btn" onclick="toggleFocusFullscreen()">⛶ Fullscreen</button>
        <button class="btn" onclick="closeFocusModal()">✕ Close</button>
      </div>
    </div>
    <div id="focVideoWrap" class="imgwrap" style="max-height:52vh;">
      <div id="focFreezeSq" class="freeze-sq"></div>
      <img id="focImg" src="" alt="Camera stream" />
      <div id="focAudioBadge" class="audio-badge">(M)</div>
      <button id="focFsExitBtn" class="fs-exit-btn" onclick="exitFocusFullscreen()">✕ Exit Fullscreen</button>
    </div>
    <div id="focMeta" style="font-size:12px; color:#bbb; margin-top:6px;"></div>

    <div class="row">
      <span style="font-size:13px; font-weight:bold;">Alert State:</span>
      <button id="btnModeAlert" class="btn" onclick="setCamMode(focusedCam, 'alert')">🚨 Alerting</button>
      <button id="btnModeSilent" class="btn" onclick="setCamMode(focusedCam, 'silent')">🔇 Silent</button>
    </div>

    <div class="row">
      <span style="font-size:13px; font-weight:bold;">Quality:</span>
      <div id="focResBtns" style="display:flex; gap:6px; flex-wrap:wrap;"></div>
    </div>

    <div class="row">
      <button id="btnFocusSound" class="btn" disabled onclick="toggleFocusAudio()">🔇 Sound Off</button>
      <button class="btn green" onclick="saveCamIp(focusedCam)">💾 Save IP (<span id="focDetIp">-</span>)</button>
      <button class="btn" onclick="rotateCam(focusedCam)">⟳ Rotate 90°</button>
      <button class="btn red" onclick="rebootCam(focusedCam)">⚡ Reset / Reboot</button>
      <button id="btnFocusIgnoreToggle" class="btn orange" onclick="toggleFocusIgnore(focusedCam)">🚫 Ignore (Free for App)</button>
    </div>

    <div class="row">
      <input type="text" id="renameInput" placeholder="New camera name (e.g. GARAZ)" />
      <button class="btn primary" onclick="renameCam()">✏️ Rename & Save</button>
    </div>
  </div>
</div>

<!-- Config / Console Modal -->
<div id="cfgBg" class="modal-bg" onclick="if(event.target===this)closeConfigModal()">
  <div class="modal">
    <div class="modal-hdr">
      <b>⚙️ Global Config & Phone Console</b>
      <button class="btn" onclick="closeConfigModal()">✕ Close</button>
    </div>

    <div class="row">
      <b>Discovery Mode:</b>
      <button id="cfgBtnQuiet" class="btn" onclick="setDiscoveryMode('quiet')">🛡️ Standard (Quiet - Hide Offline)</button>
      <button id="cfgBtnAuto" class="btn" onclick="setDiscoveryMode('auto_detect')">📡 Auto-Detect (Find New Cams)</button>
    </div>

    <div class="row">
      <b>Default Resolution:</b>
      <button id="cfgRes0" class="btn" onclick="sendConsoleCmd('res 0')">0 (SD / Low)</button>
      <button id="cfgRes1" class="btn" onclick="sendConsoleCmd('res 1')">1 (HD / Medium)</button>
      <button id="cfgRes2" class="btn" onclick="sendConsoleCmd('res 2')">2 (FHD / High)</button>
    </div>

    <div class="row">
      <b>Logging:</b>
      <button id="cfgLogEssential" class="btn" onclick="setLogMode('essential')">Essential</button>
      <button id="cfgLogVerbose" class="btn" onclick="setLogMode('verbose')">Verbose</button>
      <button id="btnLogGear" class="btn" title="Essential mode display filters" onclick="toggleLogSettingsPanel()">⚙️</button>
    </div>
    <div id="logSettingsPanel" style="display:none; background:#151515; border:1px solid #333; border-radius:6px; padding:8px 10px; margin:4px 0 8px 0; font-size:13px;">
      <div id="logFilterNote" style="color:#aaa; font-size:11px; margin-bottom:6px;">
        Display filters below apply in <b>Essential</b> mode (<b>Verbose</b> shows all messages). Complete unfiltered logs are always saved to <code>.logs/</code>.
      </div>
      <label style="display:flex; align-items:center; gap:8px; cursor:pointer; user-select:none; margin:4px 0;">
        <input type="checkbox" id="chkSuppressJpeg" onchange="setSuppressJpegStderr(this.checked)" />
        <span>Suppress extraneous bytes reporting <small style="color:#888;">(hide libjpeg stderr noise on console)</small></span>
      </label>
      <label style="display:flex; align-items:center; gap:8px; cursor:pointer; user-select:none; margin:4px 0;">
        <input type="checkbox" id="chkSuppressRoutine" onchange="setSuppressRoutineChatter(this.checked)" />
        <span>Suppress routine status / chatter <small style="color:#888;">(hide 15s status summaries &amp; verbose diagnostics)</small></span>
      </label>
    </div>

    <hr style="border-color:#333;">
    <b>📱 Phone Console & Diagnostics:</b>
    <div class="row">
      <input type="text" id="cmdInput" placeholder="status, mode quiet, mode auto, test_ftp, 1..9" onkeydown="if(event.key==='Enter')runInputCmd()" />
      <button class="btn primary" onclick="runInputCmd()">Send</button>
      <button class="btn" onclick="sendConsoleCmd('status')">📊 Status</button>
      <button id="btnTestFtp" class="btn orange" onclick="runTestFtp()">🧪 Test FTP Upload</button>
    </div>
    <pre id="logBox">Loading logs...</pre>

    <hr style="border-color:#333;">
    <b>🚫 Ignored IPs / IDs (Released for Manufacturer App):</b>
    <div id="ignoredList" class="row" style="font-size:12px;"></div>
    <div class="row">
      <input type="text" id="ignoreIpInput" placeholder="IP to ignore (e.g. 192.168.1.50)" />
      <button class="btn orange" onclick="addIgnoreIpManual()">Ignore IP</button>
    </div>

    <hr style="border-color:#333;">
    <b>📹 All Cameras (including hidden/offline):</b>
    <div style="overflow-x:auto;">
      <table id="allCamsTable">
        <thead><tr><th>Name</th><th>State</th><th>Saved / Det IP</th><th>Mode</th><th>Actions</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let latestStatus = {};
let focusedCam = null;
let pollBusy = false;
let pollTimer = null;
let authRedirecting = false;
let lastRenderedResKey = '';
const camCards = new Map();

// --- Live Audio Playback State (Web Audio API streaming 8kHz mono PCM16 over /audio/<cam>) ---
let audioPlaying = false;
let audioCam = null;
let audioAbortCtrl = null;
let audioCtx = null;
let audioNextPlayTime = 0;

function escHtml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function handleUnauthorized() {
  if (authRedirecting) return;
  authRedirecting = true;
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  stopFocusAudio();
  window.location.replace('/');
}

async function apiPost(url, bodyObj={}) {
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(bodyObj)
  });
  if (r.status === 401) {
    handleUnauthorized();
    return {ok: false, error: 'Unauthorized'};
  }
  return r.json().catch(() => ({}));
}

async function doLogout() {
  try {
    await fetch('/api/logout', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}'
    });
  } catch (e) {}
  handleUnauthorized();
}

function stopFocusAudio() {
  audioPlaying = false;
  audioCam = null;
  if (audioAbortCtrl) {
    try { audioAbortCtrl.abort(); } catch (e) {}
    audioAbortCtrl = null;
  }
  if (audioCtx) {
    try { audioCtx.close(); } catch (e) {}
    audioCtx = null;
  }
  audioNextPlayTime = 0;
  refreshFocusAudioUI();
}

async function startFocusAudio(camName) {
  stopFocusAudio();
  const info = (latestStatus.cameras || {})[camName];
  if (!info || !info.audio_available) return;

  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    alert('Web Audio API is not supported in this browser.');
    return;
  }

  audioPlaying = true;
  audioCam = camName;
  audioAbortCtrl = new AbortController();
  audioCtx = new AudioCtx();
  if (audioCtx.state === 'suspended') {
    try { await audioCtx.resume(); } catch (e) {}
  }
  audioNextPlayTime = audioCtx.currentTime + 0.18;
  refreshFocusAudioUI();

  try {
    const resp = await fetch('/audio/' + encodeURIComponent(camName) + '?t=' + Date.now(), {
      signal: audioAbortCtrl.signal,
      cache: 'no-store'
    });
    if (resp.status === 401) {
      handleUnauthorized();
      return;
    }
    if (!resp.ok || !resp.body) {
      stopFocusAudio();
      return;
    }
    const reader = resp.body.getReader();
    let headerRemaining = 44;
    let leftover = new Uint8Array(0);

    while (audioPlaying && audioCam === camName) {
      const {done, value} = await reader.read();
      if (done) break;
      if (!value || value.length === 0) continue;

      let chunk = value;
      if (headerRemaining > 0) {
        if (chunk.length <= headerRemaining) {
          headerRemaining -= chunk.length;
          continue;
        }
        chunk = chunk.subarray(headerRemaining);
        headerRemaining = 0;
      }

      // Combine with any 1-byte odd leftover from previous TCP chunk to preserve Int16LE alignment
      let combined;
      if (leftover.length > 0) {
        combined = new Uint8Array(leftover.length + chunk.length);
        combined.set(leftover, 0);
        combined.set(chunk, leftover.length);
        leftover = new Uint8Array(0);
      } else {
        combined = chunk;
      }

      const usableLen = combined.length - (combined.length % 2);
      if (combined.length % 2 === 1) {
        leftover = new Uint8Array([combined[usableLen]]);
      }
      if (usableLen < 2 || !audioCtx) continue;

      const sampleCount = usableLen / 2;
      const view = new DataView(combined.buffer, combined.byteOffset, usableLen);
      const buf = audioCtx.createBuffer(1, sampleCount, 8000);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < sampleCount; i++) {
        ch[i] = view.getInt16(i * 2, true) / 32768.0;
      }

      const now = audioCtx.currentTime;
      let recoveredUnderrun = false;
      if (audioNextPlayTime < now + 0.01) {
        audioNextPlayTime = now + 0.10;
        recoveredUnderrun = true;
      } else if (audioNextPlayTime - now > 0.75) {
        audioNextPlayTime = now + 0.18;
        recoveredUnderrun = true;
      }
      if (recoveredUnderrun) {
        const ramp = Math.min(16, sampleCount);
        for (let i = 0; i < ramp; i++) {
          ch[i] *= (i / ramp);
        }
      }

      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(audioCtx.destination);
      src.start(audioNextPlayTime);
      audioNextPlayTime += buf.duration;
    }
  } catch (e) {
    // Expected on AbortError when user toggles sound off or closes modal
  } finally {
    if (audioCam === camName) {
      stopFocusAudio();
    }
  }
}

function toggleFocusAudio() {
  if (!focusedCam) return;
  if (audioPlaying) {
    stopFocusAudio();
  } else {
    startFocusAudio(focusedCam);
  }
}

function refreshFocusAudioUI() {
  const badge = document.getElementById('focAudioBadge');
  const btn = document.getElementById('btnFocusSound');
  if (!badge || !btn) return;

  const info = focusedCam && latestStatus.cameras ? latestStatus.cameras[focusedCam] : null;
  const avail = Boolean(info && info.audio_available);

  if (!avail && audioPlaying) {
    stopFocusAudio();
    return;
  }

  btn.disabled = !avail;
  if (!avail) {
    badge.textContent = '(M)';
    badge.className = 'audio-badge';
    btn.textContent = '🔇 No Audio';
    btn.className = 'btn';
  } else if (audioPlaying) {
    badge.textContent = '(S)';
    badge.className = 'audio-badge playing';
    btn.textContent = '🔊 Sound On';
    btn.className = 'btn green';
  } else {
    badge.textContent = '(s)';
    badge.className = 'audio-badge avail';
    btn.textContent = '🔇 Sound Off';
    btn.className = 'btn';
  }
}

// --- Fullscreen (Native API + Rock-Solid CSS Pseudo-Fullscreen Fallback) ---
function isFocusFullscreen() {
  const wrap = document.getElementById('focVideoWrap');
  return Boolean(
    (wrap && wrap.classList.contains('pseudo-fullscreen')) ||
    document.fullscreenElement === wrap ||
    document.webkitFullscreenElement === wrap
  );
}

function enterFocusFullscreen() {
  const wrap = document.getElementById('focVideoWrap');
  if (!wrap) return;
  wrap.classList.add('pseudo-fullscreen');
  document.body.style.overflow = 'hidden';
  try {
    const fn = wrap.requestFullscreen || wrap.webkitRequestFullscreen;
    if (fn) {
      const p = fn.call(wrap);
      if (p && typeof p.catch === 'function') p.catch(() => {});
    }
  } catch (e) {}
  updateFullscreenButtonLabel();
}

function exitFocusFullscreen() {
  const wrap = document.getElementById('focVideoWrap');
  if (wrap) wrap.classList.remove('pseudo-fullscreen');
  document.body.style.overflow = '';
  try {
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      const ex = document.exitFullscreen || document.webkitExitFullscreen;
      if (ex) {
        const p = ex.call(document);
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    }
  } catch (e) {}
  updateFullscreenButtonLabel();
}

function toggleFocusFullscreen() {
  if (isFocusFullscreen()) {
    exitFocusFullscreen();
  } else {
    enterFocusFullscreen();
  }
}

function updateFullscreenButtonLabel() {
  const btn = document.getElementById('btnFocusFullscreen');
  if (btn) {
    btn.textContent = isFocusFullscreen() ? '✕ Exit FS' : '⛶ Fullscreen';
  }
}

function _onNativeFsChange() {
  const wrap = document.getElementById('focVideoWrap');
  if (!document.fullscreenElement && !document.webkitFullscreenElement) {
    if (wrap && wrap.classList.contains('pseudo-fullscreen')) {
      wrap.classList.remove('pseudo-fullscreen');
      document.body.style.overflow = '';
    }
  }
  updateFullscreenButtonLabel();
}
document.addEventListener('fullscreenchange', _onNativeFsChange);
document.addEventListener('webkitfullscreenchange', _onNativeFsChange);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && isFocusFullscreen()) {
    exitFocusFullscreen();
  }
});

// --- Dashboard Grid & Polling ---
function ensureCard(name) {
  let refs = camCards.get(name);
  if (refs) return refs;
  const grid = document.getElementById('grid');
  const card = document.createElement('div');
  card.className = 'cam';
  card.addEventListener('click', () => openFocusModal(name));

  const bar = document.createElement('div');
  bar.className = 'bar';
  const leftSpan = document.createElement('span');
  const titleEl = document.createElement('b');
  titleEl.textContent = name;
  const subEl = document.createElement('small');
  subEl.style.color = '#aaa';
  leftSpan.appendChild(titleEl);
  leftSpan.appendChild(document.createTextNode(' '));
  leftSpan.appendChild(subEl);

  const stEl = document.createElement('span');
  stEl.style.fontWeight = 'bold';
  stEl.textContent = '...';
  bar.appendChild(leftSpan);
  bar.appendChild(stEl);

  const imgwrap = document.createElement('div');
  imgwrap.className = 'imgwrap';
  const sqEl = document.createElement('div');
  sqEl.className = 'freeze-sq';
  sqEl.title = 'Stream Frozen';
  const imgEl = document.createElement('img');
  imgEl.src = '/snap/' + encodeURIComponent(name);
  imgEl.alt = 'Waiting for stream...';
  imgwrap.appendChild(sqEl);
  imgwrap.appendChild(imgEl);

  card.appendChild(bar);
  card.appendChild(imgwrap);
  grid.appendChild(card);

  refs = {card, titleEl, subEl, stEl, sqEl, imgEl};
  camCards.set(name, refs);
  return refs;
}

async function pollLoop() {
  if (pollBusy || authRedirecting) return;
  pollBusy = true;
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    if (r.status === 401) {
      handleUnauthorized();
      return;
    }
    if (!r.ok) return;
    const data = await r.json();
    latestStatus = data;

    const logoutBtn = document.getElementById('btnLogout');
    if (logoutBtn) {
      logoutBtn.style.display = data.auth_required ? '' : 'none';
    }

    const mode = data.discovery_mode || 'quiet';
    const mb = document.getElementById('modeBadge');
    mb.textContent = mode === 'quiet' ? '🛡️ QUIET MODE' : '📡 AUTO-DETECT';
    mb.style.color = mode === 'quiet' ? '#2ecc71' : '#f39c12';

    const cams = data.cameras || {};
    for (const [cname, refs] of camCards.entries()) {
      if (!(cname in cams)) {
        refs.card.remove();
        camCards.delete(cname);
      }
    }

    let hiddenCount = 0;
    const nowTs = Date.now();

    for (const [name, info] of Object.entries(cams)) {
      const refs = ensureCard(name);
      const hideInQuiet = (mode === 'quiet') && (!info.has_frame || info.ignored);
      if (hideInQuiet) {
        refs.card.classList.add('hidden');
        hiddenCount++;
        continue;
      }
      refs.card.classList.remove('hidden');

      refs.subEl.textContent = `(${info.detected_ip || info.saved_ip || '-'} | ${info.mode})`;
      refs.stEl.textContent = info.state + (info.connected ? ` (${info.fps}fps)` : '');
      refs.stEl.style.color = info.frozen ? '#3498db' : (info.connected ? '#2ecc71' : '#e67e22');

      refs.sqEl.style.display = (info.frozen && info.has_frame) ? 'block' : 'none';

      if (info.has_frame) {
        refs.imgEl.src = '/snap/' + encodeURIComponent(name) + '?t=' + nowTs;
      }
    }

    document.getElementById('hiddenBadge').textContent = hiddenCount > 0 ? `(${hiddenCount} offline/ignored hidden)` : '';

    if (focusedCam && cams[focusedCam]) {
      updateFocusModalUI(focusedCam, cams[focusedCam], nowTs);
    }
    if (document.getElementById('cfgBg').style.display === 'flex') {
      renderConfigModalUI(data);
    }
  } catch (e) {
  } finally {
    pollBusy = false;
  }
}

pollTimer = setInterval(pollLoop, 550);
pollLoop();

function openFocusModal(name) {
  if (focusedCam !== name) {
    stopFocusAudio();
  }
  focusedCam = name;
  lastRenderedResKey = '';
  document.getElementById('renameInput').value = name;
  document.getElementById('focusBg').style.display = 'flex';
  if (latestStatus.cameras && latestStatus.cameras[name]) {
    updateFocusModalUI(name, latestStatus.cameras[name], Date.now());
  }
}

function closeFocusModal() {
  exitFocusFullscreen();
  stopFocusAudio();
  focusedCam = null;
  document.getElementById('focusBg').style.display = 'none';
}

function updateFocusModalUI(name, info, nowTs) {
  document.getElementById('focTitle').textContent = `${name} (${info.cam_id}) — ${info.state} ${info.fps}fps`;
  const audioTxt = info.audio_available ? `Audio: ${info.audio_codec || 'Active'}` : 'Audio: None';
  document.getElementById('focMeta').textContent =
    `Saved IP: ${info.saved_ip || 'none'} | Detected IP: ${info.detected_ip || 'none'} | Rotation: ${info.rotation}° | Quota: ${info.max_dir_size_mb || 200}MB | ${audioTxt}`;
  document.getElementById('focDetIp').textContent = info.detected_ip || info.saved_ip || '-';
  document.getElementById('focFreezeSq').style.display = (info.frozen && info.has_frame) ? 'block' : 'none';
  if (info.has_frame) {
    document.getElementById('focImg').src = '/snap/' + encodeURIComponent(name) + '?t=' + nowTs;
  }

  document.getElementById('btnModeAlert').className = 'btn ' + (info.mode === 'alert' && !info.ignored ? 'green' : '');
  document.getElementById('btnModeSilent').className = 'btn ' + (info.mode === 'silent' && !info.ignored ? 'primary' : '');

  // Single unified Ignore (Free for App) <-> Unignore toggle button
  const igBtn = document.getElementById('btnFocusIgnoreToggle');
  if (info.ignored) {
    igBtn.textContent = '✅ Unignore';
    igBtn.className = 'btn green';
  } else {
    igBtn.textContent = '🚫 Ignore (Free for App)';
    igBtn.className = 'btn orange';
  }

  // Per-camera resolution buttons (only re-render when options or active value changes)
  const opts = info.resolution_options || [
    {value: 0, label: '0 (SD / Low)'},
    {value: 1, label: '1 (HD / Medium)'},
    {value: 2, label: '2 (FHD / High)'}
  ];
  const resKey = name + '|' + info.video_resolution + '|' + JSON.stringify(opts);
  if (resKey !== lastRenderedResKey) {
    lastRenderedResKey = resKey;
    const container = document.getElementById('focResBtns');
    container.innerHTML = '';
    opts.forEach(opt => {
      const b = document.createElement('button');
      b.className = 'btn ' + (Number(info.video_resolution) === Number(opt.value) ? 'primary' : '');
      b.textContent = opt.label;
      b.onclick = () => setCamResolution(name, opt.value);
      container.appendChild(b);
    });
  }

  refreshFocusAudioUI();
}

async function setCamMode(name, mode) {
  await apiPost('/api/cam/mode', {name, mode});
  pollLoop();
}

async function setCamResolution(name, resolution) {
  await apiPost('/api/cam/resolution', {name, resolution: Number(resolution)});
  pollLoop();
}

async function saveCamIp(name) {
  await apiPost('/api/cam/save_ip', {name});
  pollLoop();
}

async function rotateCam(name) {
  await apiPost('/api/rotate/' + encodeURIComponent(name));
  pollLoop();
}

async function rebootCam(name) {
  await apiPost('/api/reboot/' + encodeURIComponent(name));
  pollLoop();
}

async function ignoreCam(name) {
  await apiPost('/api/cam/ignore', {name});
  pollLoop();
}

async function unignoreCam(name) {
  await apiPost('/api/cam/unignore', {name});
  pollLoop();
}

async function toggleFocusIgnore(name) {
  const info = (latestStatus.cameras || {})[name];
  if (!info) return;
  if (info.ignored) {
    await unignoreCam(name);
  } else {
    await ignoreCam(name);
  }
}

async function renameCam() {
  const newName = document.getElementById('renameInput').value.trim();
  if (!focusedCam || !newName || newName === focusedCam) return;
  const res = await apiPost('/api/cam/rename', {old_name: focusedCam, new_name: newName});
  if (res.ok) {
    focusedCam = res.new_name;
    pollLoop();
  } else {
    alert(res.error || 'Rename failed');
  }
}

function openConfigModal() {
  document.getElementById('cfgBg').style.display = 'flex';
  renderConfigModalUI(latestStatus);
}

function closeConfigModal() {
  document.getElementById('cfgBg').style.display = 'none';
}

function renderConfigModalUI(data) {
  if (!data) return;
  const mode = data.discovery_mode || 'quiet';
  document.getElementById('cfgBtnQuiet').className = 'btn ' + (mode === 'quiet' ? 'green' : '');
  document.getElementById('cfgBtnAuto').className = 'btn ' + (mode === 'auto_detect' ? 'orange' : '');

  const defRes = Number(data.video_resolution || 0);
  [0, 1, 2].forEach(r => {
    const el = document.getElementById('cfgRes' + r);
    if (el) el.className = 'btn ' + (defRes === r ? 'primary' : '');
  });

  const logMode = data.log_mode || 'essential';
  const elEss = document.getElementById('cfgLogEssential');
  const elVerb = document.getElementById('cfgLogVerbose');
  if (elEss) elEss.className = 'btn ' + (logMode === 'essential' ? 'green' : '');
  if (elVerb) elVerb.className = 'btn ' + (logMode === 'verbose' ? 'orange' : '');
  const chkJpeg = document.getElementById('chkSuppressJpeg');
  if (chkJpeg && document.activeElement !== chkJpeg) {
    chkJpeg.checked = (data.suppress_jpeg_stderr !== false);
  }
  const chkRoutine = document.getElementById('chkSuppressRoutine');
  if (chkRoutine && document.activeElement !== chkRoutine) {
    chkRoutine.checked = (data.suppress_routine_chatter !== false);
  }
  const noteEl = document.getElementById('logFilterNote');
  if (noteEl) {
    noteEl.innerHTML = logMode === 'verbose'
      ? '<span style="color:#f39c12;">Currently in <b>Verbose</b> mode — all filters below are bypassed (showing everything).</span> Complete logs are always saved to <code>.logs/</code>.'
      : 'Display filters below apply in <b>Essential</b> mode (<b>Verbose</b> shows all messages). Complete unfiltered logs are always saved to <code>.logs/</code>.';
  }

  if (data.logs) {
    const lb = document.getElementById('logBox');
    const atBottom = (lb.scrollHeight - lb.scrollTop - lb.clientHeight) < 30;
    lb.textContent = data.logs.join('\\n');
    if (atBottom) lb.scrollTop = lb.scrollHeight;
  }

  const igDiv = document.getElementById('ignoredList');
  const igIps = data.ignored_ips || [];
  const igIds = data.ignored_cam_ids || [];
  igDiv.textContent = '';
  const makeActionBtn = (label, extraCls, padding, onClick) => {
    const b = document.createElement('button');
    b.className = extraCls ? ('btn ' + extraCls) : 'btn';
    b.style.padding = padding;
    b.textContent = label;
    b.addEventListener('click', onClick);
    return b;
  };
  if (igIps.length === 0 && igIds.length === 0) {
    const noneSpan = document.createElement('span');
    noneSpan.style.color = '#777';
    noneSpan.textContent = 'None';
    igDiv.appendChild(noneSpan);
  } else {
    igIps.forEach(ip => {
      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.appendChild(document.createTextNode(String(ip) + ' '));
      badge.appendChild(makeActionBtn('Unignore', 'green', '2px 6px', () => unignoreItem(ip, '')));
      igDiv.appendChild(badge);
    });
    igIds.forEach(cid => {
      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.appendChild(document.createTextNode(String(cid) + ' '));
      badge.appendChild(makeActionBtn('Unignore', 'green', '2px 6px', () => unignoreItem('', cid)));
      igDiv.appendChild(badge);
    });
  }

  const tbody = document.querySelector('#allCamsTable tbody');
  tbody.textContent = '';
  for (const [name, info] of Object.entries(data.cameras || {})) {
    const tr = document.createElement('tr');

    const tdName = document.createElement('td');
    const bName = document.createElement('b');
    bName.textContent = name;
    const brName = document.createElement('br');
    const smId = document.createElement('small');
    smId.style.color = '#888';
    smId.textContent = info.cam_id || '';
    tdName.appendChild(bName);
    tdName.appendChild(brName);
    tdName.appendChild(smId);

    const tdState = document.createElement('td');
    tdState.style.color = info.connected ? '#2ecc71' : '#e67e22';
    tdState.textContent = `${info.state} (${info.fps}fps)`;

    const tdIp = document.createElement('td');
    tdIp.appendChild(document.createTextNode(`S: ${info.saved_ip || '-'}`));
    tdIp.appendChild(document.createElement('br'));
    tdIp.appendChild(document.createTextNode(`D: ${info.detected_ip || '-'}`));

    const tdMode = document.createElement('td');
    const modeUpper = String(info.mode || '').toUpperCase();
    tdMode.textContent = `${modeUpper}${info.ignored && info.mode !== 'ignore' ? ' (IGN)' : ''}`;

    const tdActions = document.createElement('td');
    tdActions.style.display = 'flex';
    tdActions.style.gap = '4px';
    tdActions.style.flexWrap = 'wrap';
    tdActions.appendChild(makeActionBtn('Focus', '', '4px 7px', () => { closeConfigModal(); openFocusModal(name); }));
    tdActions.appendChild(makeActionBtn('Alert', 'green', '4px 7px', () => setCamMode(name, 'alert')));
    tdActions.appendChild(makeActionBtn('Silent', 'primary', '4px 7px', () => setCamMode(name, 'silent')));
    if (info.ignored) {
      tdActions.appendChild(makeActionBtn('Unignore', 'green', '4px 7px', () => unignoreCam(name)));
    } else {
      tdActions.appendChild(makeActionBtn('Ignore', 'orange', '4px 7px', () => ignoreCam(name)));
    }
    tdActions.appendChild(makeActionBtn('Save IP', '', '4px 7px', () => saveCamIp(name)));

    tr.appendChild(tdName);
    tr.appendChild(tdState);
    tr.appendChild(tdIp);
    tr.appendChild(tdMode);
    tr.appendChild(tdActions);
    tbody.appendChild(tr);
  }
}

async function setDiscoveryMode(mode) {
  await apiPost('/api/discovery_mode', {mode});
  pollLoop();
}

function toggleLogSettingsPanel() {
  const p = document.getElementById('logSettingsPanel');
  if (!p) return;
  p.style.display = (p.style.display === 'none' || !p.style.display) ? 'block' : 'none';
}

async function setLogMode(log_mode) {
  await apiPost('/api/logging', {log_mode});
  pollLoop();
}

async function setSuppressJpegStderr(enabled) {
  await apiPost('/api/logging', {suppress_jpeg_stderr: Boolean(enabled)});
  pollLoop();
}

async function setSuppressRoutineChatter(enabled) {
  await apiPost('/api/logging', {suppress_routine_chatter: Boolean(enabled)});
  pollLoop();
}

async function sendConsoleCmd(cmd) {
  const res = await apiPost('/api/console', {cmd});
  if (res.output) {
    const lb = document.getElementById('logBox');
    lb.textContent += '\\n> ' + cmd + '\\n' + res.output;
    lb.scrollTop = lb.scrollHeight;
  }
  pollLoop();
}

async function runTestFtp() {
  const btn = document.getElementById('btnTestFtp');
  if (!btn) return;
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = '⏳ Testing FTP...';
  try {
    const res = await apiPost('/api/test_ftp', {});
    await pollLoop();
    const lb = document.getElementById('logBox');
    if (lb) lb.scrollTop = lb.scrollHeight;
    if (!res.ok && res.message) {
      btn.textContent = '❌ FTP Failed';
      setTimeout(() => { btn.textContent = orig; }, 2200);
    } else {
      btn.textContent = '✅ FTP OK';
      setTimeout(() => { btn.textContent = orig; }, 2200);
    }
  } catch (e) {
    btn.textContent = orig;
  } finally {
    btn.disabled = false;
  }
}

function runInputCmd() {
  const inp = document.getElementById('cmdInput');
  const cmd = inp.value.trim();
  if (!cmd) return;
  inp.value = '';
  sendConsoleCmd(cmd);
}

async function addIgnoreIpManual() {
  const inp = document.getElementById('ignoreIpInput');
  const ip = inp.value.trim();
  if (!ip) return;
  inp.value = '';
  await apiPost('/api/ignore_ip', {ip, action: 'add'});
  pollLoop();
}

async function unignoreItem(ip, cam_id) {
  await apiPost('/api/ignore_ip', {ip, cam_id, action: 'remove'});
  pollLoop();
}
</script></body></html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, format, *args):
        return

    def _client_ip(self) -> str:
        if self.client_address and len(self.client_address) >= 1:
            return str(self.client_address[0] or "")
        return ""

    def _get_session_token(self) -> str:
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return ""
        cookie = SimpleCookie()
        try:
            cookie.load(raw_cookie)
            if SESSION_COOKIE_NAME in cookie:
                return cookie[SESSION_COOKIE_NAME].value or ""
        except Exception:
            pass
        return ""

    def _is_loopback_no_auth_allowed(self) -> bool:
        if DASHBOARD_PASSWORD:
            return False
        if not _is_loopback_ip(self._client_ip()):
            return False
        server = getattr(self, "server", None)
        server_addr = getattr(server, "server_address", None)
        server_host = str(server_addr[0]) if server_addr and len(server_addr) >= 1 else ""
        return _is_loopback_ip(server_host)

    def _is_authenticated(self) -> bool:
        if self._is_loopback_no_auth_allowed():
            return True
        if not DASHBOARD_PASSWORD:
            return False
        return _validate_session(self._get_session_token())

    def _send_json(self, obj, status=200, extra_headers=None):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _validate_api_post_headers(self):
        origin = self.headers.get("Origin")
        if origin is not None:
            o = urllib.parse.urlparse(origin.strip())
            if o.scheme not in ("http", "https") or not o.netloc or o.path or o.params or o.query or o.fragment:
                raise _RequestError(403, "Invalid Origin header.")
            default_port = 443 if o.scheme == "https" else 80
            origin_hp = _parse_host_port(o.netloc, default_port)
            host_hp = _parse_host_port(self.headers.get("Host", ""), default_port)
            if origin_hp is None or host_hp is None or origin_hp != host_hp:
                raise _RequestError(403, "Origin header does not match Host.")

        ctype = (self.headers.get("Content-Type") or "").strip().lower()
        if not (ctype == "application/json" or ctype.startswith("application/json;")):
            raise _RequestError(415, "Content-Type must be application/json.")

    def _parse_content_length(self) -> int:
        if "transfer-encoding" in self.headers:
            raise _RequestError(400, "Transfer-Encoding is not supported.")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or not raw_len.strip():
            return 0
        try:
            length = int(raw_len.strip())
        except ValueError:
            raise _RequestError(400, "Invalid Content-Length header.")
        if length < 0:
            raise _RequestError(400, "Negative Content-Length header.")
        if length > MAX_JSON_BODY_BYTES:
            raise _RequestError(413, "Request body exceeds 64 KB limit.")
        return length

    def _read_json_body(self) -> dict:
        length = self._parse_content_length()
        if length == 0:
            return {}
        try:
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            raise _RequestError(400, "Invalid JSON request body.")
        if not isinstance(data, dict):
            raise _RequestError(400, "JSON body must be an object.")
        return data

    def _stream_camera_audio(self, cam_name: str):
        with workers_lock:
            worker = GLOBAL_WORKERS.get(cam_name)
        if not worker or not worker.audio_available:
            self.send_response(404)
            self.end_headers()
            return

        sub_q = worker.subscribe_audio()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(_build_streaming_wav_header(8000, 1, 16))
            self.wfile.flush()

            while worker.is_alive() and not worker.stop_event.is_set() and not worker.is_ignored_or_disabled():
                try:
                    chunk = sub_q.get(timeout=0.5)
                except queue.Empty:
                    if not worker.audio_available:
                        break
                    continue
                if chunk:
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            worker.unsubscribe_audio(sub_q)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if not self._is_authenticated():
            if path == "/":
                raw = LOGIN_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"error": "unauthorized"}, status=401)
            return

        if path == "/":
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        elif path == "/api/status":
            with workers_lock:
                workers_snapshot = list(GLOBAL_WORKERS.items())
            cams_dict = {}
            for name, w in workers_snapshot:
                cams_dict[name] = {
                    "cam_id": w.cam_id,
                    "state": w.current_state,
                    "connected": w.is_connected,
                    "frozen": bool(w.is_frozen),
                    "has_frame": w.latest_jpeg is not None,
                    "ignored": w.is_ignored_or_disabled(),
                    "mode": w.mode,
                    "rotation": w.rotation,
                    "video_resolution": w.get_video_resolution(),
                    "resolution_options": w.get_resolution_options(),
                    "max_dir_size_mb": w.max_dir_size_mb,
                    "audio_available": w.audio_available,
                    "audio_active": w.audio_active,
                    "audio_playing": w.audio_playing,
                    "audio_codec": w.audio_codec,
                    "saved_ip": w.saved_ip,
                    "detected_ip": w.detected_ip,
                    "fps": round(w.processed_fps, 1),
                }
            with config_lock:
                ig_ips = list(RUNTIME_CONFIG.get("ignored_ips", []))
                ig_ids = list(RUNTIME_CONFIG.get("ignored_cam_ids", []))
            with print_lock:
                recent_logs = list(RECENT_LOGS)[-60:]
            self._send_json({
                "auth_required": bool(DASHBOARD_PASSWORD),
                "discovery_mode": get_discovery_mode(),
                "video_resolution": get_video_resolution(),
                "log_mode": get_log_mode(),
                "suppress_jpeg_stderr": get_suppress_jpeg_stderr(),
                "suppress_routine_chatter": get_suppress_routine_chatter(),
                "ignored_ips": ig_ips,
                "ignored_cam_ids": ig_ids,
                "logs": recent_logs,
                "cameras": cams_dict,
            })

        elif path.startswith("/snap/"):
            cam_name = urllib.parse.unquote(path.split("/snap/", 1)[1])
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            if worker and worker.latest_jpeg:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(worker.latest_jpeg)
            else:
                self.send_response(204)
                self.end_headers()

        elif path.startswith("/audio/"):
            cam_name = urllib.parse.unquote(path.split("/audio/", 1)[1])
            self._stream_camera_audio(cam_name)

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            if path.startswith("/api/"):
                self._validate_api_post_headers()
                self._parse_content_length()
        except _RequestError as err:
            self._send_json({"ok": False, "error": err.message}, status=err.status)
            return

        if path == "/api/login":
            client_ip = self._client_ip()
            wait_sec = _check_login_rate_limit(client_ip)
            if wait_sec > 0:
                retry_sec = max(1, int(math.ceil(wait_sec)))
                self._send_json(
                    {
                        "ok": False,
                        "error": f"Too many failed attempts. Try again in {retry_sec}s.",
                        "retry_after": retry_sec,
                    },
                    status=429,
                    extra_headers=[("Retry-After", str(retry_sec))],
                )
                return

            try:
                body = self._read_json_body()
            except _RequestError as err:
                self._send_json({"ok": False, "error": err.message}, status=err.status)
                return

            if not DASHBOARD_PASSWORD:
                if self._is_loopback_no_auth_allowed():
                    self._send_json({"ok": True, "auth_required": False})
                else:
                    self._send_json({"ok": False, "error": "Dashboard password is not configured."}, status=403)
                return

            pw = body.get("password", "")
            if isinstance(pw, str) and hmac.compare_digest(
                pw.encode("utf-8"), DASHBOARD_PASSWORD.encode("utf-8")
            ):
                _clear_login_failures(client_ip)
                token = _create_session()
                cookie_val = (
                    f"{SESSION_COOKIE_NAME}={token}; Path=/; Max-Age={SESSION_TTL_SEC}; "
                    "HttpOnly; SameSite=Lax"
                )
                self._send_json({"ok": True}, status=200, extra_headers=[("Set-Cookie", cookie_val)])
                return

            _record_login_failure(client_ip)
            self._send_json({"ok": False, "error": "Invalid password."}, status=401)
            return

        if not self._is_authenticated():
            self._send_json({"error": "unauthorized"}, status=401)
            return

        try:
            body = self._read_json_body()
        except _RequestError as err:
            self._send_json({"ok": False, "error": err.message}, status=err.status)
            return

        if path == "/api/logout":
            _revoke_session(self._get_session_token())
            clear_cookie = f"{SESSION_COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"
            self._send_json({"ok": True}, status=200, extra_headers=[("Set-Cookie", clear_cookie)])
            return

        if path.startswith("/api/rotate/"):
            cam_name = urllib.parse.unquote(path.split("/api/rotate/", 1)[1])
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            if worker:
                worker.rotate_90()
            self._send_json({"ok": True})

        elif path.startswith("/api/reboot/"):
            cam_name = urllib.parse.unquote(path.split("/api/reboot/", 1)[1])
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            if worker:
                safe_print(f"🌐 [Dashboard] Manual UDP reset/reboot clicked for [{worker.name}] ({worker.cam_id})")
                worker.manual_reboot_event.set()
            self._send_json({"ok": True})

        elif path == "/api/cam/mode":
            cam_name = body.get("name", "")
            mode = body.get("mode", "")
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            if worker:
                worker.set_mode(mode)
            self._send_json({"ok": True})

        elif path == "/api/cam/ignore":
            cam_name = body.get("name", "")
            _ignore_target(cam_name=cam_name)
            self._send_json({"ok": True})

        elif path == "/api/cam/unignore":
            cam_name = body.get("name", "")
            _unignore_target(cam_name=cam_name)
            self._send_json({"ok": True})

        elif path == "/api/cam/resolution":
            cam_name = body.get("name", "")
            res_val = body.get("resolution", 0)
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            if worker:
                try:
                    worker.set_video_resolution(int(res_val))
                    self._send_json({"ok": True, "video_resolution": worker.get_video_resolution()})
                except Exception as e:
                    self._send_json({"ok": False, "error": str(e)}, status=400)
            else:
                self._send_json({"ok": False, "error": "Camera not found."}, status=404)

        elif path == "/api/cam/save_ip":
            cam_name = body.get("name", "")
            with workers_lock:
                worker = GLOBAL_WORKERS.get(cam_name)
            saved = worker.save_detected_ip() if worker else ""
            self._send_json({"ok": True, "saved_ip": saved})

        elif path == "/api/cam/rename":
            old_name = body.get("old_name", "")
            new_name = body.get("new_name", "")
            with workers_lock:
                worker = GLOBAL_WORKERS.get(old_name)
            if worker and worker.rename_camera(new_name):
                self._send_json({"ok": True, "new_name": worker.name})
            else:
                self._send_json({"ok": False, "error": "Invalid or duplicate camera name."})

        elif path == "/api/discovery_mode":
            set_discovery_mode(body.get("mode", "quiet"))
            self._send_json({"ok": True, "discovery_mode": get_discovery_mode()})

        elif path == "/api/logging":
            if "log_mode" in body:
                set_log_mode(body.get("log_mode", "essential"))
            if "suppress_jpeg_stderr" in body:
                set_suppress_jpeg_stderr(bool(body.get("suppress_jpeg_stderr", True)))
            if "suppress_routine_chatter" in body:
                set_suppress_routine_chatter(bool(body.get("suppress_routine_chatter", True)))
            self._send_json({
                "ok": True,
                "log_mode": get_log_mode(),
                "suppress_jpeg_stderr": get_suppress_jpeg_stderr(),
                "suppress_routine_chatter": get_suppress_routine_chatter(),
            })

        elif path == "/api/ignore_ip":
            cam_name = body.get("name", "")
            ip = body.get("ip", "")
            cam_id = body.get("cam_id", "")
            action = body.get("action", "add")
            if action == "remove":
                _unignore_target(cam_name=cam_name, ip=ip, cam_id=cam_id)
            else:
                _ignore_target(cam_name=cam_name, ip=ip, cam_id=cam_id)
            self._send_json({"ok": True})

        elif path == "/api/test_ftp":
            res = test_ftp_upload()
            self._send_json(res)

        elif path == "/api/console":
            out = execute_console_command(body.get("cmd", ""))
            self._send_json({"ok": True, "output": out})

        else:
            self._send_json({"error": "not found"}, status=404)


def resolve_dashboard_bind_host(host: str = None, password: str = None) -> str:
    bind_host = (DASHBOARD_HOST if host is None else host) or "127.0.0.1"
    bind_host = bind_host.strip() or "127.0.0.1"
    pwd = DASHBOARD_PASSWORD if password is None else password
    if bind_host != "127.0.0.1" and not pwd:
        safe_print(
            f"❌ [Dashboard] Refusing to bind to '{bind_host}' with empty DASHBOARD_PASSWORD; "
            "falling back to 127.0.0.1. Set DASHBOARD_PASSWORD in .env to enable LAN access."
        )
        return "127.0.0.1"
    return bind_host


def start_dashboard_server():
    bind_host = resolve_dashboard_bind_host()
    try:
        server = ThreadingHTTPServer((bind_host, DASHBOARD_PORT), DashboardHandler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="dashboard-http", daemon=True).start()
        if bind_host == "127.0.0.1":
            if not DASHBOARD_PASSWORD:
                safe_print(
                    "⚠️ [Dashboard] DASHBOARD_PASSWORD is empty; allowing unauthenticated local (127.0.0.1) access. "
                    "Set DASHBOARD_PASSWORD in .env to require login."
                )
            safe_print(f"🌐 [Dashboard] Local: http://127.0.0.1:{DASHBOARD_PORT}")
        elif bind_host == "0.0.0.0":
            lan_ip = get_active_lan_ip()
            safe_print(f"🌐 [Dashboard] Local: http://127.0.0.1:{DASHBOARD_PORT} | LAN: http://{lan_ip}:{DASHBOARD_PORT}")
        else:
            safe_print(f"🌐 [Dashboard] Listening on http://{bind_host}:{DASHBOARD_PORT}")
        return server
    except Exception as e:
        safe_print(f"⚠️ [Dashboard] Could not bind {bind_host}:{DASHBOARD_PORT}: {e}")
        return None
