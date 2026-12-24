import os
import re
import sys
import json
import shutil
import socket
import logging
import threading
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler

# Silence OpenCV FFmpeg console spam before cv2 is imported anywhere
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "OFF"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RECORDINGS_DIR = BASE_DIR
CONFIG_DAT_FILE = os.path.join(BASE_DIR, "config.dat")
CONFIG_BACKUP_DIR = os.path.join(BASE_DIR, "configs")
LEGACY_UI_STATE_FILE = os.path.join(BASE_DIR, "cam_ui_state.json")


def load_dotenv_file(dotenv_path: str = None):
    """Load KEY=VALUE pairs from a .env file without overwriting existing os.environ entries."""
    path = dotenv_path or os.path.join(BASE_DIR, ".env")
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                if key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_list(name: str) -> list:
    raw = os.environ.get(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


load_dotenv_file()

DASHBOARD_HOST = os.environ.get("DASHBOARD_HOST", "127.0.0.1").strip() or "127.0.0.1"
DASHBOARD_PORT = _env_int("DASHBOARD_PORT", 5050)
DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")
CAMERA_IP = os.environ.get("CAMERA_IP", "").strip()
AIOPPPP_PORT = 4000

# --- Native PPPP Protocol Constants ---
PPPP_DISCOVERY_PORT = 32108
CMD_LAN_SEARCH    = 0xF130
CMD_PUNCH_PKT     = 0xF141
CMD_P2P_RDY       = 0xF142
CMD_DRW           = 0xF1D0
CMD_DRW_ACK       = 0xF1D1
CMD_P2P_ALIVE     = 0xF1E0
CMD_P2P_ALIVE_ACK = 0xF1E1
CMD_CLOSE         = 0xF1F0

CTRL_CONNECT_USER     = 0x2010
CTRL_CONNECT_USER_ACK = 0x2011
CTRL_DEV_STATUS_REQ   = 0x0810
CTRL_DEV_STATUS_ACK   = 0x0811
CTRL_START_VIDEO      = 0x1030
CTRL_STOP_VIDEO       = 0x1130
CTRL_START_AUDIO      = 0x1230
CTRL_STOP_AUDIO       = 0x1330
CTRL_REBOOT           = 0x1110
CTRL_VIDEO_PARAM_SET  = 0x1830

FRAME_HEADER_MAGIC = b"\x55\xaa\x15\xa8"
JPEG_SOI_MAGIC     = b"\xff\xd8\xff"

DEFAULT_VIDEO_RESOLUTION = 0      # 0=SD/Low, 1=HD/Medium, 2=FHD/High
DEFAULT_MAX_DIR_SIZE_MB  = 200    # Per-camera local disk quota (MB)

# --- Watchdog & Timing ---
SESSION_STALL_SEC = 12.0          # Re-handshake UDP session if no frame for 12s
FROZEN_INDICATOR_SEC = 3.5        # Show blue square in top-left if no new frame for 3.5s
HARDWARE_REBOOT_AFTER_FAILS = 3   # Reboot or cool down after 3 stalled sessions
REBOOT_COOLDOWN_SEC = 22.0        # Cameras need ~20s to reboot & rejoin Wi-Fi

# --- Notifications ---
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
DISCORD_ALERT_USER_ID = os.environ.get("DISCORD_ALERT_USER_ID", "").strip()
SEND_STARTUP_TEST_ALERT = _env_bool("SEND_STARTUP_TEST_ALERT", False)

# --- Video Size & FTP Hosting Settings ---
DISCORD_MAX_MB = 9.5
HUGE_VIDEO_MB = 25.0
TRIM_CLIP_TARGET_MB = 8.8

FTP_HOST = os.environ.get("FTP_HOST", "").strip()
FTP_USER = os.environ.get("FTP_USER", "").strip()
FTP_PASS = os.environ.get("FTP_PASS", "")
FTP_UPLOAD_DIR = os.environ.get("FTP_UPLOAD_DIR", "").strip()
FTP_CLEAR_DIRS = _env_list("FTP_CLEAR_DIRS")
FTP_CLEAR_ON_FIRST_UPLOAD = _env_bool("FTP_CLEAR_ON_FIRST_UPLOAD", False)
FTP_PUBLIC_URL_BASE = os.environ.get("FTP_PUBLIC_URL_BASE", "").strip()
FTP_MAX_QUOTA_MB = _env_float("FTP_MAX_QUOTA_MB", 85.0)

# --- Detection & Pre-Buffer Tuning ---
DEFAULT_BRIGHTNESS_THRESHOLD = 35.0
DEFAULT_LIGHT_JUMP_THRESHOLD = 18.0
DEFAULT_PIXEL_DIFF_THRESHOLD = 22
DEFAULT_MOTION_PIXELS = 400
MIN_CONTOUR_AREA = 120

WARMUP_FRAMES_ON_CONNECT = 5
DETECTION_FRAME_STRIDE = 2        # Check every 2nd frame to cut GIL/CPU load in half
MOTION_CONFIRM_FRAMES = 1
LIGHT_CONFIRM_FRAMES = 2

PRE_RECORD_BUFFER_SEC = 4.0
MOTION_POST_RECORD_SEC = 8.0
LIGHT_POST_RECORD_SEC = 12.0
ALERT_COOLDOWN_SEC = 20.0

DEFAULT_STATIC_CAMERAS = []

# --- Shared Runtime State ---
print_lock = threading.Lock()
ftp_lock = threading.Lock()
config_lock = threading.RLock()
workers_lock = threading.RLock()

GLOBAL_WORKERS = {}       # name -> CameraWorker
WORKERS_BY_CAM_ID = {}    # cam_id -> CameraWorker
WORKERS_BY_IP = {}        # ip -> CameraWorker
RECENT_LOGS = deque(maxlen=100)

RUNTIME_CONFIG = {
    "discovery_mode": "quiet",               # "quiet" or "auto_detect"
    "video_resolution": DEFAULT_VIDEO_RESOLUTION,  # 0=SD/Low, 1=HD/Medium, 2=FHD/High
    "log_mode": "essential",                 # "essential" (uses filters) or "verbose" (shows everything)
    "suppress_jpeg_stderr": True,            # Essential filter: hide libjpeg extraneous-bytes stderr on console
    "suppress_routine_chatter": True,        # Essential filter: hide 15s status & routine verbose chatter
    "ignored_ips": [],
    "ignored_cam_ids": [],
    "cameras": [],
}

LOG_FILE_MAX_BYTES = 10 * 1024 * 1024  # 10 MB per file
LOG_FILE_BACKUP_COUNT = 10             # Up to 10 backups (~100 MB total cap)

_file_log_lock = threading.Lock()
_file_log_handler = None
_file_log_path = None

_stderr_filter_installed = False
_orig_stderr_fd = None
_STDERR_SUPPRESS_PATTERNS = (
    "corrupt jpeg data",
    "extraneous bytes before marker",
)


def get_logs_dir() -> str:
    return os.path.join(BASE_DIR, ".logs")


def _noop_log_handle_error(_record):
    """Prevent RotatingFileHandler errors from writing to fd 2 and looping back into stderr filter."""
    return


def _get_rotating_log_handler():
    global _file_log_handler, _file_log_path
    target_dir = get_logs_dir()
    target_path = os.path.join(target_dir, "hlidac.log")
    if _file_log_handler is not None and _file_log_path == target_path:
        return _file_log_handler
    try:
        if _file_log_handler is not None:
            try:
                _file_log_handler.close()
            except Exception:
                pass
        os.makedirs(target_dir, exist_ok=True)
        handler = RotatingFileHandler(
            target_path,
            maxBytes=LOG_FILE_MAX_BYTES,
            backupCount=LOG_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.handleError = _noop_log_handle_error
        _file_log_handler = handler
        _file_log_path = target_path
        return _file_log_handler
    except Exception:
        return None


def write_to_file_log(line: str):
    """Always append complete, unfiltered log lines to rotating .logs/hlidac.log."""
    with _file_log_lock:
        handler = _get_rotating_log_handler()
        if handler is None:
            return
        try:
            record = logging.LogRecord("hlidac", logging.INFO, "", 0, line, (), None)
            handler.emit(record)
        except Exception:
            pass


def get_camera_dir(cam_name: str) -> str:
    """Always compute a camera's recording directory dynamically under RECORDINGS_DIR."""
    return os.path.join(RECORDINGS_DIR, cam_name)


def get_log_mode() -> str:
    with config_lock:
        m = str(RUNTIME_CONFIG.get("log_mode", "essential")).lower()
        return "verbose" if m == "verbose" else "essential"


def set_log_mode(mode: str):
    norm = "verbose" if str(mode).lower().strip() == "verbose" else "essential"
    with config_lock:
        if RUNTIME_CONFIG.get("log_mode") != norm:
            RUNTIME_CONFIG["log_mode"] = norm
            save_config_dat(create_backup=True)
    safe_print(f"⚙️ [Config] Logging mode set to: {norm.upper()} (saved config.dat)")


def get_suppress_jpeg_stderr() -> bool:
    with config_lock:
        return bool(RUNTIME_CONFIG.get("suppress_jpeg_stderr", True))


def set_suppress_jpeg_stderr(enabled: bool):
    val = bool(enabled)
    with config_lock:
        if bool(RUNTIME_CONFIG.get("suppress_jpeg_stderr", True)) != val:
            RUNTIME_CONFIG["suppress_jpeg_stderr"] = val
            save_config_dat(create_backup=True)
    state = "ON" if val else "OFF"
    safe_print(f"⚙️ [Config] Suppress JPEG extraneous-bytes reporting set to: {state} (saved config.dat)")


def get_suppress_routine_chatter() -> bool:
    with config_lock:
        return bool(RUNTIME_CONFIG.get("suppress_routine_chatter", True))


def set_suppress_routine_chatter(enabled: bool):
    val = bool(enabled)
    with config_lock:
        if bool(RUNTIME_CONFIG.get("suppress_routine_chatter", True)) != val:
            RUNTIME_CONFIG["suppress_routine_chatter"] = val
            save_config_dat(create_backup=True)
    state = "ON" if val else "OFF"
    safe_print(f"⚙️ [Config] Suppress routine status / chatter set to: {state} (saved config.dat)")


def should_suppress_jpeg_stderr_display() -> bool:
    """Verbose mode shows everything; Essential mode respects suppress_jpeg_stderr."""
    return get_log_mode() == "essential" and get_suppress_jpeg_stderr()


def should_suppress_routine_display() -> bool:
    """Verbose mode shows everything; Essential mode respects suppress_routine_chatter."""
    return get_log_mode() == "essential" and get_suppress_routine_chatter()


def install_stderr_filter(log_file_path: str = None):
    """
    Redirect OS file descriptor 2 (stderr) through a pipe on POSIX so C-level libjpeg
    warnings ('Corrupt JPEG data: N extraneous bytes before marker 0xd9') can be filtered
    out of console output in Essential mode while ALWAYS writing every unfiltered stderr
    line to rotating .logs/hlidac.log (and passing all other stderr lines straight through).
    Safe no-op on Windows.
    """
    global _stderr_filter_installed, _orig_stderr_fd
    if _stderr_filter_installed or os.name != "posix":
        return
    try:
        try:
            sys.stderr.flush()
        except Exception:
            pass
        orig_fd = os.dup(2)
        r_fd, w_fd = os.pipe()
        os.dup2(w_fd, 2)
        os.close(w_fd)
        _orig_stderr_fd = orig_fd
        _stderr_filter_installed = True

        def _reader():
            extra_fh = None
            if log_file_path:
                try:
                    extra_fh = open(log_file_path, "ab", buffering=0)
                except Exception:
                    extra_fh = None
            buf = b""

            def _emit_line(raw_line: bytes):
                text = raw_line.decode("utf-8", errors="ignore").rstrip("\r\n")
                if text:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    write_to_file_log(f"[{ts}] [STDERR] {text}")
                low = text.lower()
                if should_suppress_jpeg_stderr_display() and any(p in low for p in _STDERR_SUPPRESS_PATTERNS):
                    return
                try:
                    os.write(orig_fd, raw_line)
                except OSError:
                    pass

            try:
                while True:
                    chunk = os.read(r_fd, 4096)
                    if not chunk:
                        break
                    if extra_fh is not None:
                        try:
                            extra_fh.write(chunk)
                        except Exception:
                            pass
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        _emit_line(line + b"\n")
                if buf:
                    _emit_line(buf)
            except Exception:
                pass
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass
                if extra_fh is not None:
                    try:
                        extra_fh.close()
                    except Exception:
                        pass

        threading.Thread(target=_reader, name="stderr-filter", daemon=True).start()
    except Exception:
        pass


def safe_print(*args, verbose: bool = False, **kwargs):
    now = datetime.now()
    msg = " ".join(str(a) for a in args)
    # Always write complete, unfiltered logs to rotating .logs/hlidac.log
    write_to_file_log(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

    if verbose and should_suppress_routine_display():
        return
    with print_lock:
        line = f"[{now.strftime('%H:%M:%S')}] {msg}"
        RECENT_LOGS.append(line)
        print(line, **kwargs, flush=True)


def get_active_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


_CAMERA_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
MAX_CONFIG_BACKUPS = 50


def normalize_camera_name(name):
    """
    Validate and normalize a camera name to safe [A-Za-z0-9_-] characters.
    Rejects empty strings, path separators/traversal, and Windows reserved device names.
    Returns the normalized string or None if invalid.
    """
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned:
        return None
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return None
    if not _CAMERA_NAME_RE.match(cleaned):
        return None
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        return None
    return cleaned


def _make_backup_filename(prefix: str = "config"):
    # Always use '-' instead of ':' on all OSes (safe for NTFS/FAT/SMB mounts)
    os.makedirs(CONFIG_BACKUP_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    candidate = os.path.join(CONFIG_BACKUP_DIR, f"{prefix}_{ts}.old")
    if not os.path.exists(candidate):
        return candidate
    ts_us = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    return os.path.join(CONFIG_BACKUP_DIR, f"{prefix}_{ts_us}.old")


def prune_config_backups(max_keep: int = MAX_CONFIG_BACKUPS):
    """Keep at most the newest max_keep regular config_*.old backups in CONFIG_BACKUP_DIR; never prune config_corrupt_*.old."""
    if max_keep < 0 or not os.path.isdir(CONFIG_BACKUP_DIR):
        return
    try:
        entries = []
        for fname in os.listdir(CONFIG_BACKUP_DIR):
            if not (fname.startswith("config_") and fname.endswith(".old")):
                continue
            if fname.startswith("config_corrupt_"):
                continue
            full_path = os.path.join(CONFIG_BACKUP_DIR, fname)
            if not os.path.isfile(full_path):
                continue
            try:
                mtime = os.path.getmtime(full_path)
            except OSError:
                continue
            entries.append((mtime, fname, full_path))
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, old_path in entries[max_keep:]:
            try:
                os.remove(old_path)
            except OSError:
                pass
    except OSError:
        pass


_prune_config_backups = prune_config_backups


def load_config_dat():
    with config_lock:
        if os.path.exists(CONFIG_DAT_FILE):
            try:
                with open(CONFIG_DAT_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not (isinstance(data, dict) and isinstance(data.get("cameras"), list)):
                    raise ValueError("Invalid config.dat structure (expected object with 'cameras' list)")
                RUNTIME_CONFIG["discovery_mode"] = data.get("discovery_mode", "quiet")
                RUNTIME_CONFIG["video_resolution"] = int(data.get("video_resolution", DEFAULT_VIDEO_RESOLUTION))
                lm = str(data.get("log_mode", "essential")).lower()
                RUNTIME_CONFIG["log_mode"] = "verbose" if lm == "verbose" else "essential"
                RUNTIME_CONFIG["suppress_jpeg_stderr"] = bool(data.get("suppress_jpeg_stderr", True))
                RUNTIME_CONFIG["suppress_routine_chatter"] = bool(data.get("suppress_routine_chatter", True))
                RUNTIME_CONFIG["ignored_ips"] = list(data.get("ignored_ips", []))
                RUNTIME_CONFIG["ignored_cam_ids"] = list(data.get("ignored_cam_ids", []))
                cams = []
                seen_names = set()
                for cam in data["cameras"]:
                    if isinstance(cam, dict) and cam.get("name"):
                        norm_name = normalize_camera_name(cam["name"])
                        if not norm_name:
                            safe_print(f"⚠️ [Config] Skipping camera with invalid name: {cam.get('name')!r}")
                            continue
                        if norm_name.lower() in seen_names:
                            safe_print(f"⚠️ [Config] Skipping duplicate camera name: {norm_name!r}")
                            continue
                        seen_names.add(norm_name.lower())
                        cam = dict(cam)
                        cam["name"] = norm_name
                        # Never trust legacy Windows paths stored in config.dat
                        cam["dir"] = get_camera_dir(norm_name)
                        cams.append(cam)
                RUNTIME_CONFIG["cameras"] = cams
                return RUNTIME_CONFIG
            except Exception as e:
                corrupt_backup = _make_backup_filename(prefix="config_corrupt")
                try:
                    shutil.copy2(CONFIG_DAT_FILE, corrupt_backup)
                    safe_print(
                        f"⚠️ [Config] Failed reading config.dat ({e}); backed up to "
                        f"{os.path.join(os.path.basename(CONFIG_BACKUP_DIR), os.path.basename(corrupt_backup))} "
                        "before loading defaults."
                    )
                except Exception as copy_err:
                    safe_print(
                        f"⚠️ [Config] Failed reading config.dat ({e}); could not write corrupt backup ({copy_err})."
                    )

        # Initialize from defaults + migrate legacy cam_ui_state.json if present
        legacy = {}
        if os.path.exists(LEGACY_UI_STATE_FILE):
            try:
                with open(LEGACY_UI_STATE_FILE, "r", encoding="utf-8") as f:
                    legacy = json.load(f)
            except Exception:
                pass

        cams = []
        for c in DEFAULT_STATIC_CAMERAS:
            entry = dict(c)
            norm_name = normalize_camera_name(entry.get("name"))
            if not norm_name:
                continue
            entry["name"] = norm_name
            entry["dir"] = get_camera_dir(norm_name)
            leg = legacy.get(entry["name"], {})
            if leg.get("cam_id"):
                entry["cam_id"] = leg["cam_id"]
            if leg.get("ip"):
                entry["ip"] = leg["ip"]
            if "rotation" in leg:
                entry["rotation"] = int(leg["rotation"]) % 360
            cams.append(entry)

        RUNTIME_CONFIG["discovery_mode"] = "quiet"
        RUNTIME_CONFIG["video_resolution"] = DEFAULT_VIDEO_RESOLUTION
        RUNTIME_CONFIG["log_mode"] = "essential"
        RUNTIME_CONFIG["suppress_jpeg_stderr"] = True
        RUNTIME_CONFIG["suppress_routine_chatter"] = True
        RUNTIME_CONFIG["ignored_ips"] = []
        RUNTIME_CONFIG["ignored_cam_ids"] = []
        RUNTIME_CONFIG["cameras"] = cams
        save_config_dat(create_backup=False)
        return RUNTIME_CONFIG


def save_config_dat(create_backup=True):
    with config_lock:
        if create_backup and os.path.exists(CONFIG_DAT_FILE):
            backup_path = _make_backup_filename()
            try:
                shutil.copy2(CONFIG_DAT_FILE, backup_path)
            except Exception as e:
                safe_print(f"⚠️ [Config] Could not write backup {backup_path}: {e}")

        tmp_path = CONFIG_DAT_FILE + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(RUNTIME_CONFIG, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, CONFIG_DAT_FILE)
        except Exception as e:
            safe_print(f"❌ [Config] Failed saving config.dat: {e}")


def get_discovery_mode() -> str:
    with config_lock:
        return RUNTIME_CONFIG.get("discovery_mode", "quiet")


def set_discovery_mode(mode: str):
    mode = "auto_detect" if mode in ("auto", "auto_detect", "detect") else "quiet"
    with config_lock:
        if RUNTIME_CONFIG.get("discovery_mode") != mode:
            RUNTIME_CONFIG["discovery_mode"] = mode
            save_config_dat(create_backup=True)
            safe_print(f"⚙️ [Config] Discovery mode set to: {mode.upper()} (saved config.dat)")


def get_video_resolution() -> int:
    with config_lock:
        return int(RUNTIME_CONFIG.get("video_resolution", DEFAULT_VIDEO_RESOLUTION))


def set_video_resolution(res: int):
    res = max(0, min(2, int(res)))
    with config_lock:
        if RUNTIME_CONFIG.get("video_resolution") != res:
            RUNTIME_CONFIG["video_resolution"] = res
            save_config_dat(create_backup=True)
            safe_print(f"⚙️ [Config] Global default video resolution set to: {res} (saved config.dat)")


def is_ip_or_cam_ignored(ip: str = "", cam_id: str = "") -> bool:
    ip = (ip or "").strip()
    cam_id = (cam_id or "").strip()
    with config_lock:
        if ip and ip in RUNTIME_CONFIG.get("ignored_ips", []):
            return True
        if cam_id and cam_id in RUNTIME_CONFIG.get("ignored_cam_ids", []):
            return True
        return False


def add_ignored_entries(ips=None, cam_ids=None) -> bool:
    norm_ips = [(x or "").strip() for x in (ips or []) if (x or "").strip()]
    norm_ids = [(x or "").strip() for x in (cam_ids or []) if (x or "").strip() and (x or "").strip() != "AUTO"]
    added_ips = []
    added_ids = []
    with config_lock:
        for ip in norm_ips:
            if ip not in RUNTIME_CONFIG["ignored_ips"]:
                RUNTIME_CONFIG["ignored_ips"].append(ip)
                added_ips.append(ip)
        for cid in norm_ids:
            if cid not in RUNTIME_CONFIG["ignored_cam_ids"]:
                RUNTIME_CONFIG["ignored_cam_ids"].append(cid)
                added_ids.append(cid)
        if added_ips or added_ids:
            save_config_dat(create_backup=True)
    if added_ips or added_ids:
        safe_print(
            f"🚫 [Config] Added to ignore list: IP={','.join(added_ips) or '-'} ID={','.join(added_ids) or '-'}"
        )
        return True
    return False


def remove_ignored_entries(ips=None, cam_ids=None) -> bool:
    norm_ips = [(x or "").strip() for x in (ips or []) if (x or "").strip()]
    norm_ids = [(x or "").strip() for x in (cam_ids or []) if (x or "").strip()]
    removed_ips = []
    removed_ids = []
    with config_lock:
        for ip in norm_ips:
            if ip in RUNTIME_CONFIG["ignored_ips"]:
                RUNTIME_CONFIG["ignored_ips"].remove(ip)
                removed_ips.append(ip)
        for cid in norm_ids:
            if cid in RUNTIME_CONFIG["ignored_cam_ids"]:
                RUNTIME_CONFIG["ignored_cam_ids"].remove(cid)
                removed_ids.append(cid)
        if removed_ips or removed_ids:
            save_config_dat(create_backup=True)
    if removed_ips or removed_ids:
        safe_print(
            f"✅ [Config] Removed from ignore list: IP={','.join(removed_ips) or '-'} ID={','.join(removed_ids) or '-'}"
        )
        return True
    return False


def add_ignored_ip(ip: str, cam_id: str = ""):
    add_ignored_entries([ip] if ip else [], [cam_id] if cam_id else [])


def remove_ignored_ip(ip: str = "", cam_id: str = ""):
    remove_ignored_entries([ip] if ip else [], [cam_id] if cam_id else [])


def persist_camera_settings(target_name: str, new_name: str = None, **updates):
    with config_lock:
        found = False
        for cam in RUNTIME_CONFIG["cameras"]:
            if cam["name"] == target_name:
                if new_name and new_name != target_name:
                    cam["name"] = new_name
                for k, v in updates.items():
                    cam[k] = v
                cam["dir"] = get_camera_dir(cam["name"])
                found = True
                break
        if not found and updates.get("cam_id"):
            cam_name = new_name or target_name
            new_entry = {
                "name": cam_name,
                "cam_id": updates.get("cam_id", target_name),
                "ip": updates.get("ip", ""),
                "dir": get_camera_dir(cam_name),
                "is_node": updates.get("is_node", True),
                "mode": updates.get("mode", "alert"),
                "rotation": int(updates.get("rotation", 0)) % 360,
                "video_resolution": int(updates.get("video_resolution", get_video_resolution())),
                "max_dir_size_mb": float(updates.get("max_dir_size_mb", DEFAULT_MAX_DIR_SIZE_MB)),
                "light_jump_threshold": updates.get("light_jump_threshold", DEFAULT_LIGHT_JUMP_THRESHOLD),
                "motion_pixels_threshold": updates.get("motion_pixels_threshold", DEFAULT_MOTION_PIXELS),
            }
            RUNTIME_CONFIG["cameras"].append(new_entry)
        save_config_dat(create_backup=True)
