import os
import time
import json
import uuid
import tempfile
import threading
import subprocess
import urllib.request
from datetime import datetime
from ftplib import FTP
import cv2

from config import (
    DISCORD_WEBHOOK_URL,
    DISCORD_ALERT_USER_ID,
    DISCORD_MAX_MB,
    HUGE_VIDEO_MB,
    TRIM_CLIP_TARGET_MB,
    FTP_HOST,
    FTP_USER,
    FTP_PASS,
    FTP_UPLOAD_DIR,
    FTP_CLEAR_DIRS,
    FTP_CLEAR_ON_FIRST_UPLOAD,
    FTP_PUBLIC_URL_BASE,
    FTP_MAX_QUOTA_MB,
    ftp_lock,
    safe_print,
)

SUM_OF_UPLOADS = 0.0
ftp_directories_cleared = False
_delivery_threads_lock = threading.Lock()
_active_delivery_threads = set()


def post_to_discord(content_text, file_bytes=None, filename=None, content_type="application/octet-stream"):
    if not DISCORD_WEBHOOK_URL or not DISCORD_WEBHOOK_URL.startswith("http"):
        return False
    try:
        if file_bytes is None:
            payload = json.dumps({"content": content_text}).encode("utf-8")
            req = urllib.request.Request(
                DISCORD_WEBHOOK_URL,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
                method="POST",
            )
        else:
            boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
            body = bytearray()
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(b'Content-Disposition: form-data; name="payload_json"\r\n')
            body.extend(b"Content-Type: application/json\r\n\r\n")
            body.extend(json.dumps({"content": content_text}).encode("utf-8"))
            body.extend(b"\r\n")
            body.extend(f"--{boundary}\r\n".encode("utf-8"))
            body.extend(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"))
            body.extend(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
            body.extend(file_bytes)
            body.extend(b"\r\n")
            body.extend(f"--{boundary}--\r\n".encode("utf-8"))

            req = urllib.request.Request(
                DISCORD_WEBHOOK_URL,
                data=bytes(body),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "Mozilla/5.0"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status in (200, 204)
    except Exception as e:
        safe_print(f"❌ [DISCORD ERROR] {e}")
    return False


def send_instant_alert(cam_name, title, message, frame_bgr=None):
    if not DISCORD_WEBHOOK_URL or not DISCORD_WEBHOOK_URL.startswith("http"):
        return
    jpg_bytes = None
    if frame_bgr is not None:
        try:
            ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                jpg_bytes = buf.tobytes()
        except Exception:
            pass

    def _worker():
        mention = ""
        if DISCORD_ALERT_USER_ID:
            if DISCORD_ALERT_USER_ID.startswith("<@") and DISCORD_ALERT_USER_ID.endswith(">"):
                mention = f"{DISCORD_ALERT_USER_ID} "
            else:
                mention = f"<@{DISCORD_ALERT_USER_ID}> "
        text = f"{mention}🚨 **[{cam_name}] {title}** [<t:{int(time.time())}:t>]: {message}"
        post_to_discord(
            text,
            file_bytes=jpg_bytes,
            filename=f"{cam_name}_snap.jpg" if jpg_bytes else None,
            content_type="image/jpeg",
        )

    threading.Thread(target=_worker, daemon=True).start()


def transcode_to_h264(mp4_path: str, cam_name: str = "") -> str:
    """
    Transcode a raw OpenCV mp4v recording into Discord/browser-compatible H.264 MP4
    (yuv420p + faststart). Atomically replaces mp4_path on success, or falls back
    gracefully to the original file if ffmpeg fails.
    """
    if not mp4_path or not os.path.exists(mp4_path):
        return mp4_path
    base, ext = os.path.splitext(mp4_path)
    tmp_out = f"{base}.h264_tmp{ext or '.mp4'}"
    tag = f"[{cam_name}] " if cam_name else ""
    try:
        before_mb = os.path.getsize(mp4_path) / (1024 * 1024)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            mp4_path,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            tmp_out,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if res.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 1024:
            after_mb = os.path.getsize(tmp_out) / (1024 * 1024)
            os.replace(tmp_out, mp4_path)
            safe_print(
                f"🎞️ {tag}H.264 transcode OK: {os.path.basename(mp4_path)} ({before_mb:.2f} MB -> {after_mb:.2f} MB)",
                verbose=True,
            )
            return mp4_path
        err_msg = (res.stderr or b"").decode("utf-8", errors="ignore").strip()
        safe_print(f"⚠️ {tag}H.264 transcode failed (rc={res.returncode}): {err_msg or 'unknown error'}; keeping original.")
    except FileNotFoundError:
        safe_print(f"⚠️ {tag}ffmpeg not found on PATH; keeping original mp4v recording.")
    except Exception as e:
        safe_print(f"⚠️ {tag}H.264 transcode error ({e}); keeping original recording.")
    finally:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except Exception:
                pass
    return mp4_path


def _log_ftp_listing(ftp, path: str, label: str = None) -> list:
    """List a single FTP directory using LIST (with nlst fallback) and log entries."""
    display = label or path
    entries = []
    try:
        ftp.cwd(path)
        pwd_now = ftp.pwd()
        lines = []
        try:
            ftp.retrlines("LIST", lines.append)
        except Exception:
            lines = []
        try:
            entries = [x for x in ftp.nlst() if x not in (".", "..")]
        except Exception:
            entries = []
        if lines:
            safe_print(f"📋 [FTP] LIST '{display}' (PWD: {pwd_now}, {len(lines)} line(s)):")
            for ln in lines[:40]:
                safe_print(f"   {ln}")
            if len(lines) > 40:
                safe_print(f"   ... (+{len(lines) - 40} more)")
        else:
            safe_print(f"📋 [FTP] NLST '{display}' (PWD: {pwd_now}): {entries or '(empty)'}")
    except Exception as e:
        safe_print(f"⚠️ [FTP] Could not list '{display}': {e}")
    return entries


def log_ftp_directory_overview(ftp, init_pwd: str = "/"):
    """
    Log root directory listing ('/') and one level inside common web roots
    ('domains', 'public_html', 'htdocs', 'www') if present, so server paths are visible.
    """
    root_entries = _log_ftp_listing(ftp, "/", label="/")
    if not root_entries and init_pwd and init_pwd != "/":
        root_entries = _log_ftp_listing(ftp, init_pwd, label=init_pwd)

    normalized = {os.path.basename(e.rstrip("/")): e for e in root_entries}
    for sub in ("domains", "public_html", "htdocs", "www"):
        if sub in normalized:
            sub_path = f"/{sub}"
            _log_ftp_listing(ftp, sub_path, label=sub_path)

    if init_pwd:
        try:
            ftp.cwd(init_pwd)
        except Exception:
            pass


def ftp_cwd_flexible(ftp, target_dir: str, init_pwd: str = None, list_on_fail: bool = True):
    """
    Try candidate FTP directory paths with full diagnostic logging.
    Returns (True, current_pwd) on success or (False, error_summary) on failure.
    """
    candidates = [target_dir]
    if "/public_html/" in target_dir:
        after_pub = target_dir.split("/public_html", 1)[1]
        candidates.extend([f"/public_html{after_pub}", after_pub, after_pub.lstrip("/")])

    seen = set()
    unique_candidates = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    errors = []
    for path in unique_candidates:
        if init_pwd and not path.startswith("/"):
            try:
                ftp.cwd(init_pwd)
            except Exception:
                pass
        try:
            ftp.cwd(path)
            cwd_now = ftp.pwd()
            safe_print(f"📂 [FTP] CWD '{path}' -> OK (PWD: {cwd_now})")
            return True, cwd_now
        except Exception as e:
            err = f"{path}: {e}"
            errors.append(err)
            safe_print(f"⚠️ [FTP] CWD '{path}' failed: {e}")

    summary = f"All CWD attempts failed for '{target_dir}' ({'; '.join(errors)})"
    safe_print(f"❌ [FTP] {summary}")
    if list_on_fail:
        log_ftp_directory_overview(ftp, init_pwd=init_pwd or "/")
    return False, summary


def upload_to_ftp(local_file_path: str, skip_quota_clear: bool = False):
    global SUM_OF_UPLOADS, ftp_directories_cleared
    if not FTP_HOST or not FTP_USER or not FTP_UPLOAD_DIR:
        safe_print("ℹ️ [FTP] Upload skipped: FTP is not configured.")
        return None
    with ftp_lock:
        ftp = None
        try:
            if not os.path.exists(local_file_path):
                safe_print(f"❌ [FTP] Local file does not exist: {local_file_path}")
                return None

            file_size_mb = os.path.getsize(local_file_path) / (1024 * 1024)
            basename = os.path.basename(local_file_path)

            safe_print(f"📡 [FTP] Connecting to {FTP_HOST} as '{FTP_USER}'...")
            ftp = FTP(FTP_HOST, timeout=25)
            ftp.login(FTP_USER, FTP_PASS)
            init_pwd = ftp.pwd()
            safe_print(f"📡 [FTP] Connected & logged in. Initial PWD: {init_pwd}")

            if skip_quota_clear:
                log_ftp_directory_overview(ftp, init_pwd=init_pwd)

            should_clear_first = FTP_CLEAR_ON_FIRST_UPLOAD and not ftp_directories_cleared
            should_clear_quota = (SUM_OF_UPLOADS + file_size_mb) > FTP_MAX_QUOTA_MB
            if not skip_quota_clear and FTP_CLEAR_DIRS and (should_clear_first or should_clear_quota):
                safe_print(
                    f"🧹 [FTP] Clearing FTP directories for quota "
                    f"(uploaded={SUM_OF_UPLOADS:.1f} MB + {file_size_mb:.2f} MB > {FTP_MAX_QUOTA_MB} MB or first run)..."
                )
                for directory in FTP_CLEAR_DIRS:
                    ok_cwd, _ = ftp_cwd_flexible(ftp, directory, init_pwd=init_pwd, list_on_fail=False)
                    if ok_cwd:
                        try:
                            entries = ftp.nlst()
                            deleted = 0
                            for fname in entries:
                                if fname not in (".", ".."):
                                    try:
                                        ftp.delete(fname)
                                        deleted += 1
                                    except Exception as del_err:
                                        safe_print(f"⚠️ [FTP] Could not delete '{fname}': {del_err}")
                            safe_print(f"🧹 [FTP] Cleared {deleted}/{len(entries)} entries in {ftp.pwd()}")
                        except Exception as lst_err:
                            safe_print(f"⚠️ [FTP] Directory listing failed in '{directory}': {lst_err}")
                ftp_directories_cleared = True
                SUM_OF_UPLOADS = 0.0

            ok_upload_dir, cwd_or_err = ftp_cwd_flexible(
                ftp, FTP_UPLOAD_DIR, init_pwd=init_pwd, list_on_fail=(not skip_quota_clear)
            )
            if not ok_upload_dir:
                safe_print(f"❌ [FTP] Aborting upload of '{basename}': {cwd_or_err}")
                return None

            if skip_quota_clear:
                try:
                    existing = ftp.nlst()
                    safe_print(f"📋 [FTP] Listing {cwd_or_err}: {len(existing)} item(s)")
                except Exception as lst_err:
                    safe_print(f"⚠️ [FTP] Listing {cwd_or_err} failed: {lst_err}")

            safe_print(f"⬆️ [FTP] Uploading '{basename}' ({file_size_mb:.3f} MB) to {cwd_or_err}...")
            with open(local_file_path, "rb") as f:
                ftp.storbinary(f"STOR {basename}", f)

            if not skip_quota_clear:
                SUM_OF_UPLOADS += file_size_mb

            public_url = f"{FTP_PUBLIC_URL_BASE.rstrip('/')}/{basename}" if FTP_PUBLIC_URL_BASE else basename
            safe_print(f"✅ [FTP] Upload complete -> {public_url}")
            return public_url
        except Exception as e:
            safe_print(f"❌ [FTP ERROR] {type(e).__name__}: {e}")
            return None
        finally:
            if ftp is not None:
                try:
                    ftp.quit()
                except Exception:
                    try:
                        ftp.close()
                    except Exception:
                        pass


def test_ftp_upload() -> dict:
    """
    Upload a small diagnostic text file ('hlidac_ftp_test.txt') via FTP without wiping
    live FTP directories, logging every step to RECENT_LOGS and terminal.
    """
    tmp_dir = tempfile.mkdtemp(prefix="hlidac_ftp_")
    test_path = os.path.join(tmp_dir, "hlidac_ftp_test.txt")
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(f"Hlidac v2 FTP diagnostic test upload\nTimestamp: {ts}\n")
        safe_print("🧪 [FTP TEST] Starting diagnostic upload of hlidac_ftp_test.txt...")
        url = upload_to_ftp(test_path, skip_quota_clear=True)
        if url:
            msg = f"FTP test upload succeeded: {url}"
            safe_print(f"🧪 [FTP TEST] {msg}")
            return {"ok": True, "url": url, "message": msg}
        msg = "FTP test upload failed (see logs above for exact CWD / login / transfer error)."
        safe_print(f"🧪 [FTP TEST] {msg}")
        return {"ok": False, "url": None, "message": msg}
    except Exception as e:
        msg = f"FTP test upload exception: {type(e).__name__}: {e}"
        safe_print(f"❌ [FTP TEST] {msg}")
        return {"ok": False, "url": None, "message": msg}
    finally:
        try:
            if os.path.exists(test_path):
                os.remove(test_path)
            os.rmdir(tmp_dir)
        except Exception:
            pass


def create_fitting_subclip(src_path, max_mb=TRIM_CLIP_TARGET_MB):
    """
    Use ffmpeg to create a clean, Discord-playable H.264 preview subclip strictly under max_mb.
    """
    base, _ = os.path.splitext(src_path)
    clip_path = f"{base}_clip.mp4"
    try:
        # Leave small margin for moov atom overhead when using -fs
        fs_limit = max(256 * 1024, int(max_mb * 1024 * 1024 * 0.94))
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src_path,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            "-fs",
            str(fs_limit),
            clip_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if res.returncode == 0 and os.path.exists(clip_path) and os.path.getsize(clip_path) > 1024:
            return clip_path
        err_msg = (res.stderr or b"").decode("utf-8", errors="ignore").strip()
        safe_print(f"⚠️ [Subclip] ffmpeg trim failed (rc={res.returncode}): {err_msg}")
    except Exception as e:
        safe_print(f"⚠️ [Subclip] ffmpeg trim error: {e}")

    if os.path.exists(clip_path):
        try:
            os.remove(clip_path)
        except Exception:
            pass
    return None


def deliver_finished_video(cam_name, filepath, reason):
    has_discord = bool(DISCORD_WEBHOOK_URL and DISCORD_WEBHOOK_URL.startswith("http"))
    has_ftp = bool(FTP_HOST and FTP_USER and FTP_UPLOAD_DIR)
    if not has_discord and not has_ftp:
        return None

    def _worker():
        try:
            if not os.path.exists(filepath):
                return
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            if size_mb < 0.01:
                return

            basename = os.path.basename(filepath)
            mime = "video/mp4"

            if size_mb <= DISCORD_MAX_MB:
                if not has_discord:
                    return
                with open(filepath, "rb") as f:
                    data = f.read()
                post_to_discord(
                    f"🎬 **[{cam_name}]** Recording finished (`{reason}`, {size_mb:.1f} MB):",
                    file_bytes=data,
                    filename=basename,
                    content_type=mime,
                )
                return

            if size_mb <= HUGE_VIDEO_MB:
                clip_path = create_fitting_subclip(filepath, max_mb=TRIM_CLIP_TARGET_MB) if has_discord else None
                ftp_url = upload_to_ftp(filepath) if has_ftp else None
                link_text = f"\n🔗 **Full Video ({size_mb:.1f} MB):** {ftp_url}" if ftp_url else ""

                if clip_path and os.path.exists(clip_path):
                    with open(clip_path, "rb") as f:
                        clip_data = f.read()
                    clip_mb = len(clip_data) / (1024 * 1024)
                    post_to_discord(
                        f"🎬 **[{cam_name}]** Preview clip ({clip_mb:.1f} MB of {size_mb:.1f} MB `{reason}`):{link_text}",
                        file_bytes=clip_data,
                        filename=os.path.basename(clip_path),
                        content_type=mime,
                    )
                    try:
                        os.remove(clip_path)
                    except Exception:
                        pass
                elif ftp_url and has_discord:
                    post_to_discord(f"☁️ **[{cam_name}]** Video ({size_mb:.1f} MB `{reason}`) uploaded: {ftp_url}")
                return

            ftp_url = upload_to_ftp(filepath) if has_ftp else None
            if ftp_url and has_discord:
                post_to_discord(f"☁️ **[{cam_name}]** Recording (`{reason}`, {size_mb:.1f} MB): {ftp_url}")
        finally:
            with _delivery_threads_lock:
                _active_delivery_threads.discard(threading.current_thread())

    t = threading.Thread(target=_worker, name=f"deliver-{cam_name}", daemon=True)
    with _delivery_threads_lock:
        _active_delivery_threads.add(t)
    try:
        t.start()
    except Exception:
        with _delivery_threads_lock:
            _active_delivery_threads.discard(t)
        raise
    return t


def wait_for_pending_deliveries(timeout: float = 5.0) -> list:
    """Wait up to timeout seconds for active video delivery threads; returns any still-alive threads."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        with _delivery_threads_lock:
            pending = [t for t in _active_delivery_threads if t.is_alive()]
        if not pending:
            return []
        rem = deadline - time.monotonic()
        if rem <= 0:
            return [t for t in pending if t.is_alive()]
        pending[0].join(timeout=min(0.2, rem))
