import os
import time
import queue
import threading
from collections import deque
import cv2

from config import (
    DEFAULT_BRIGHTNESS_THRESHOLD,
    DEFAULT_LIGHT_JUMP_THRESHOLD,
    DEFAULT_MOTION_PIXELS,
    DEFAULT_MAX_DIR_SIZE_MB,
    PRE_RECORD_BUFFER_SEC,
    SESSION_STALL_SEC,
    FROZEN_INDICATOR_SEC,
    HARDWARE_REBOOT_AFTER_FAILS,
    REBOOT_COOLDOWN_SEC,
    MOTION_POST_RECORD_SEC,
    LIGHT_POST_RECORD_SEC,
    ALERT_COOLDOWN_SEC,
    GLOBAL_WORKERS,
    WORKERS_BY_IP,
    RUNTIME_CONFIG,
    workers_lock,
    config_lock,
    get_camera_dir,
    normalize_camera_name,
    get_video_resolution as get_global_video_resolution,
    is_ip_or_cam_ignored,
    add_ignored_entries,
    remove_ignored_entries,
    persist_camera_settings,
    safe_print,
)
from pppp_protocol import PPPPCameraClient, DirectMJPEGStream, DEFAULT_RESOLUTION_OPTIONS
from detector import AsyncVideoRecorder, SmartMotionDetector, compute_frame_clarity
from notifications import send_instant_alert

MOTION_SNAPSHOT_WINDOW_SEC = 1.5
LIGHT_SNAPSHOT_SETTLE_SEC = 1.0
LIGHT_SNAPSHOT_WINDOW_SEC = 1.25


class CameraWorker(threading.Thread):
    def __init__(self, config, stop_event):
        super().__init__(daemon=True)
        self.name = config["name"]
        self.cam_id = config.get("cam_id", self.name)

        self.saved_ip = config.get("ip", "")
        self.detected_ip = config.get("ip", "")
        self.ip = self.saved_ip

        self.is_node = config.get("is_node", True)
        self.url = config.get("url", "")
        # Never trust legacy Windows paths in config.dat's "dir" field
        self.out_dir = get_camera_dir(self.name)
        self.mode = config.get("mode", "alert").lower()
        prev_m = config.get("prev_mode", self.mode if self.mode in ("alert", "silent") else "alert").lower()
        self.prev_mode = prev_m if prev_m in ("alert", "silent") else "alert"
        self.stop_event = stop_event

        self.rotation = int(config.get("rotation", 0)) % 360
        raw_res = config.get("video_resolution", None)
        self.video_resolution = int(raw_res) if raw_res is not None else None
        self.max_dir_size_mb = float(config.get("max_dir_size_mb", DEFAULT_MAX_DIR_SIZE_MB))

        self.manual_reboot_event = threading.Event()
        self.discovered_event = threading.Event()

        self.disc_lock = threading.Lock()
        self.peer_ip = None
        self.peer_port = None
        self.raw_dev_20 = None
        self.cooldown_until = 0.0

        self.brightness_thresh = config.get("brightness_threshold", DEFAULT_BRIGHTNESS_THRESHOLD)
        self.light_jump = config.get("light_jump_threshold", DEFAULT_LIGHT_JUMP_THRESHOLD)
        self.motion_thresh = config.get("motion_pixels_threshold", DEFAULT_MOTION_PIXELS)

        self.is_connected = False
        self.is_frozen = False
        self.current_state = "SEARCHING"
        self.current_brightness = 0.0
        self.last_motion_pixels = 0
        self.processed_fps = 0.0

        self.last_raw_frame = None
        self.last_frame_wall_ts = 0.0
        self.latest_jpeg = None
        self._last_preview_ts = 0.0

        # Audio ring buffer (for pre-recording) and live browser subscribers
        self.audio_lock = threading.Lock()
        self.audio_pre_buffer = deque(maxlen=250)  # (wall_ts, pcm16_bytes)
        self.audio_subscribers = set()

        self.pppp_client = PPPPCameraClient(self) if self.is_node else None
        self.recorder = AsyncVideoRecorder(self.name, self.out_dir, self.mode, self.max_dir_size_mb)
        self.detector = SmartMotionDetector(self.light_jump, self.motion_thresh)
        self.record_until_time = 0.0

    # --- Resolution Helpers ---
    def get_video_resolution(self) -> int:
        if self.video_resolution is not None:
            return int(self.video_resolution)
        return get_global_video_resolution()

    def get_resolution_options(self) -> list:
        if self.pppp_client:
            return self.pppp_client.get_resolution_options()
        return list(DEFAULT_RESOLUTION_OPTIONS)

    def set_video_resolution(self, resol: int):
        valid_vals = [opt["value"] for opt in self.get_resolution_options()]
        res_int = int(resol)
        if valid_vals and res_int not in valid_vals:
            res_int = max(min(valid_vals), min(max(valid_vals), res_int))
        self.video_resolution = res_int
        persist_camera_settings(self.name, video_resolution=res_int)
        applied_live = False
        if self.pppp_client and self.pppp_client.is_open() and self.pppp_client.logged_in:
            applied_live = self.pppp_client.apply_resolution(res_int)
        status = "applied live" if applied_live else "will apply on next connect"
        safe_print(f"🎞️ [{self.name}] Resolution set to {res_int} ({status}, saved to config.dat)")

    # --- Audio Helpers ---
    @property
    def audio_available(self) -> bool:
        return bool(self.pppp_client and self.pppp_client.audio_available)

    @property
    def audio_active(self) -> bool:
        return bool(self.pppp_client and self.pppp_client.audio_active)

    @property
    def audio_playing(self) -> bool:
        with self.audio_lock:
            return len(self.audio_subscribers) > 0

    @property
    def audio_codec(self) -> str:
        return self.pppp_client.audio_codec_name if self.pppp_client else ""

    def on_audio_pcm(self, wall_ts: float, pcm16_bytes: bytes):
        if not pcm16_bytes:
            return
        with self.audio_lock:
            self.audio_pre_buffer.append((wall_ts, pcm16_bytes))
            while len(self.audio_pre_buffer) > 4 and (wall_ts - self.audio_pre_buffer[0][0] > PRE_RECORD_BUFFER_SEC):
                self.audio_pre_buffer.popleft()
            subs = list(self.audio_subscribers)

        if self.recorder.is_recording:
            self.recorder.write_audio(pcm16_bytes)

        for q in subs:
            try:
                q.put_nowait(pcm16_bytes)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(pcm16_bytes)
                except Exception:
                    pass

    def get_pre_buffer_audio(self) -> list:
        with self.audio_lock:
            return list(self.audio_pre_buffer)

    def clear_audio_pre_buffer(self):
        with self.audio_lock:
            self.audio_pre_buffer.clear()

    def subscribe_audio(self) -> queue.Queue:
        q = queue.Queue(maxsize=64)
        with self.audio_lock:
            self.audio_subscribers.add(q)
        return q

    def unsubscribe_audio(self, q: queue.Queue):
        with self.audio_lock:
            self.audio_subscribers.discard(q)

    # --- Ignore / Unignore Helpers ---
    def get_all_known_ips(self) -> list:
        ips = []
        for candidate in (self.saved_ip, self.detected_ip, self.ip):
            c = (candidate or "").strip()
            if c and c not in ips:
                ips.append(c)
        return ips

    def is_ignored_or_disabled(self) -> bool:
        if self.mode == "ignore":
            return True
        if is_ip_or_cam_ignored("", self.cam_id):
            return True
        for ip in self.get_all_known_ips():
            if is_ip_or_cam_ignored(ip, ""):
                return True
        return False

    def ignore_camera(self, add_to_lists: bool = True):
        if self.mode in ("alert", "silent"):
            self.prev_mode = self.mode
        if add_to_lists:
            add_ignored_entries(self.get_all_known_ips(), [self.cam_id] if self.cam_id else [])
        self.mode = "ignore"
        self.recorder.mode = "ignore"
        persist_camera_settings(self.name, mode="ignore", prev_mode=self.prev_mode)
        self.close_recording()
        if self.pppp_client:
            self.pppp_client.close(send_close_pkt=True)
        self.is_connected = False
        self.current_state = "IGNORED (APP FREE)"
        safe_print(f"🚫 [{self.name}] Camera ignored (prev_mode={self.prev_mode.upper()}, saved to config.dat)")

    def unignore_camera(self, restore_mode: str = None):
        remove_ignored_entries(self.get_all_known_ips(), [self.cam_id] if self.cam_id else [])
        if restore_mode in ("alert", "silent"):
            target_mode = restore_mode
        elif self.mode == "ignore":
            target_mode = self.prev_mode if self.prev_mode in ("alert", "silent") else "alert"
        else:
            target_mode = self.mode if self.mode in ("alert", "silent") else "alert"

        self.mode = target_mode
        self.prev_mode = target_mode
        self.recorder.mode = target_mode
        self.cooldown_until = 0.0
        persist_camera_settings(self.name, mode=target_mode, prev_mode=target_mode)
        safe_print(f"✅ [{self.name}] Camera unignored -> resumed in {target_mode.upper()} mode (saved to config.dat)")

    def is_actively_handshaking(self) -> bool:
        if not self.pppp_client or not self.pppp_client.is_open():
            return False
        return (time.monotonic() - self.pppp_client.opened_at) < (SESSION_STALL_SEC - 1.0)

    def on_discovered(self, ip: str, port: int, raw_dev_20: bytes):
        if time.monotonic() < self.cooldown_until or self.is_ignored_or_disabled():
            return
        with self.disc_lock:
            self.detected_ip = ip
            self.ip = ip
            self.peer_ip = ip
            self.peer_port = port
            self.raw_dev_20 = raw_dev_20
            if not self.is_connected:
                self.discovered_event.set()
        if self.pppp_client and self.pppp_client.is_open() and not self.is_connected:
            self.pppp_client.update_peer_endpoint(ip, port, raw_dev_20)

    def rotate_90(self):
        self.rotation = (self.rotation + 90) % 360
        persist_camera_settings(self.name, rotation=self.rotation)
        safe_print(f"🔄 [{self.name}] Rotation set to {self.rotation}° (saved to config.dat)")
        if self.last_raw_frame is not None:
            self.update_dashboard_preview(time.time(), self.last_raw_frame, force=True)

    def set_mode(self, new_mode: str):
        new_mode = new_mode.lower().strip()
        if new_mode not in ("alert", "silent", "ignore"):
            return
        if new_mode == "ignore":
            self.ignore_camera(add_to_lists=False)
            return
        # Switching to alert or silent always clears any ignore list entries for full consistency
        if self.is_ignored_or_disabled():
            self.unignore_camera(restore_mode=new_mode)
            return
        self.mode = new_mode
        self.prev_mode = new_mode
        self.recorder.mode = new_mode
        persist_camera_settings(self.name, mode=new_mode, prev_mode=new_mode)
        safe_print(f"🔔 [{self.name}] Mode changed to: {new_mode.upper()} (saved to config.dat)")

    def save_detected_ip(self) -> str:
        ip_to_save = self.detected_ip or self.ip or self.saved_ip
        if ip_to_save:
            self.saved_ip = ip_to_save
            self.ip = ip_to_save
            with workers_lock:
                for old_ip, mapped_w in list(WORKERS_BY_IP.items()):
                    if mapped_w is self and old_ip != ip_to_save:
                        del WORKERS_BY_IP[old_ip]
                WORKERS_BY_IP[ip_to_save] = self
            persist_camera_settings(self.name, ip=ip_to_save)
            safe_print(f"💾 [{self.name}] Saved IP address {ip_to_save} to config.dat")
        return self.saved_ip

    def rename_camera(self, new_name: str) -> bool:
        new_name = normalize_camera_name(new_name)
        if not new_name or new_name == self.name:
            return False
        with workers_lock:
            new_low = new_name.lower()
            if any(existing.lower() == new_low and existing != self.name for existing in GLOBAL_WORKERS):
                return False
            with config_lock:
                if any(
                    str(cam.get("name", "")).lower() == new_low and cam.get("name") != self.name
                    for cam in RUNTIME_CONFIG.get("cameras", [])
                ):
                    return False
            old_name = self.name
            GLOBAL_WORKERS.pop(old_name, None)
            self.name = new_name
            self.out_dir = get_camera_dir(new_name)
            os.makedirs(self.out_dir, exist_ok=True)
            self.recorder.cam_name = new_name
            self.recorder.out_dir = self.out_dir
            GLOBAL_WORKERS[new_name] = self
            persist_camera_settings(old_name, new_name=new_name)
        safe_print(f"✏️ [{old_name}] Renamed camera to [{new_name}] (saved to config.dat)")
        if self.last_raw_frame is not None:
            self.update_dashboard_preview(time.time(), self.last_raw_frame, force=True)
        return True

    def apply_rotation(self, frame):
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def close_recording(self):
        self.recorder.stop()

    def update_dashboard_preview(self, now: float, frame, force: bool = False):
        if not force and (now - self._last_preview_ts < 0.22):
            return
        self._last_preview_ts = now
        try:
            preview = cv2.resize(frame, (480, 360))
            frozen = (not self.is_connected) or ((now - self.last_frame_wall_ts) > FROZEN_INDICATOR_SEC)
            self.is_frozen = frozen

            color = (0, 0, 255) if self.recorder.is_recording else ((255, 140, 0) if frozen else (0, 255, 0))
            status_txt = (
                f"{self.name} | {self.current_state} | {self.processed_fps:.1f}fps | "
                f"Br:{self.current_brightness:.0f} | Mot:{self.last_motion_pixels}"
            )
            cv2.rectangle(preview, (0, 0), (480, 32), (0, 0, 0), -1)

            text_x = 8
            if frozen:
                cv2.rectangle(preview, (6, 4), (30, 28), (255, 80, 0), -1)
                cv2.rectangle(preview, (6, 4), (30, 28), (255, 255, 255), 1)
                text_x = 38

            cv2.putText(preview, status_txt, (text_x, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok:
                self.latest_jpeg = buf.tobytes()
        except Exception:
            pass

    def _refresh_frozen_overlay_if_needed(self):
        now = time.time()
        if self.last_raw_frame is not None and (now - self.last_frame_wall_ts) > FROZEN_INDICATOR_SEC:
            self.processed_fps = 0.0
            self.update_dashboard_preview(now, self.last_raw_frame)

    def _do_reboot_or_cooldown_cycle(self, reason: str):
        self.is_connected = False
        self.close_recording()
        rebooted = self.pppp_client.send_reboot() if self.pppp_client else False
        if self.pppp_client:
            self.pppp_client.close(send_close_pkt=True)
        self.discovered_event.clear()

        wait_sec = REBOOT_COOLDOWN_SEC if rebooted else 14.0
        action_label = "hardware reboot" if rebooted else "UDP session reset cooldown"
        safe_print(
            f"🔄 [{self.name}] Triggered {action_label} ({reason}) for {self.cam_id} ({self.ip}), waiting {int(wait_sec)}s..."
        )

        self.cooldown_until = time.monotonic() + wait_sec
        for rem in range(int(wait_sec), 0, -1):
            if self.stop_event.is_set() or self.is_ignored_or_disabled():
                break
            self.current_state = f"REBOOTING({rem}s)" if rebooted else f"COOLDOWN({rem}s)"
            self._refresh_frozen_overlay_if_needed()
            if self.stop_event.wait(1.0):
                break
        self.manual_reboot_event.clear()
        self.current_state = "SEARCHING"

    def _flush_pending_snapshot(self, pending: dict):
        if not pending:
            return
        frame = pending.get("best_frame")
        if frame is None:
            return
        send_instant_alert(
            self.name,
            pending["title"],
            pending["message"],
            frame_bgr=frame,
        )

    def run(self):
        last_alert_time = 0.0
        cooldown_logged_for_current_rec = False
        pending_snapshot = None
        http_stream = None

        frames_this_connection = 0
        stalled_handshakes = 0
        frame_count = 0
        fps_start_time = time.time()

        while not self.stop_event.is_set():
            if self.is_ignored_or_disabled():
                pending_snapshot = None
                if self.pppp_client and self.pppp_client.is_open():
                    self.pppp_client.close(send_close_pkt=True)
                if http_stream:
                    http_stream.release()
                    http_stream = None
                self.close_recording()
                self.clear_audio_pre_buffer()
                self.is_connected = False
                self.processed_fps = 0.0
                self.current_state = "IGNORED (APP FREE)"
                self._refresh_frozen_overlay_if_needed()
                if self.stop_event.wait(0.5):
                    break
                continue

            if self.is_node:
                if self.manual_reboot_event.is_set():
                    if pending_snapshot:
                        self._flush_pending_snapshot(pending_snapshot)
                        pending_snapshot = None
                    self._do_reboot_or_cooldown_cycle("manual trigger")
                    stalled_handshakes = 0
                    continue

                if not self.pppp_client.is_open():
                    if pending_snapshot:
                        self._flush_pending_snapshot(pending_snapshot)
                        pending_snapshot = None
                    self.is_connected = False
                    self.close_recording()
                    self.current_state = "SEARCHING"
                    self._refresh_frozen_overlay_if_needed()
                    if not self.discovered_event.wait(timeout=1.0):
                        continue

                    with self.disc_lock:
                        ip, port, raw20 = self.peer_ip, self.peer_port, self.raw_dev_20
                        self.discovered_event.clear()

                    if not ip or not raw20:
                        continue

                    self.current_state = "HANDSHAKING"
                    self._refresh_frozen_overlay_if_needed()
                    self.pppp_client.open(ip, port, raw20)
                    self.detector.reset()
                    self.clear_audio_pre_buffer()
                    frames_this_connection = 0

                raw_frame = self.pppp_client.poll_frame(timeout=0.20)

                if raw_frame is None:
                    now_poll = time.time()
                    if pending_snapshot and now_poll >= pending_snapshot["deadline"]:
                        self._flush_pending_snapshot(pending_snapshot)
                        pending_snapshot = None
                    self._refresh_frozen_overlay_if_needed()
                    if time.monotonic() - self.pppp_client.last_frame_time > SESSION_STALL_SEC:
                        if pending_snapshot:
                            self._flush_pending_snapshot(pending_snapshot)
                            pending_snapshot = None
                        stalled_handshakes += 1
                        if stalled_handshakes >= HARDWARE_REBOOT_AFTER_FAILS:
                            self._do_reboot_or_cooldown_cycle(f"{stalled_handshakes} stalled attempts")
                            stalled_handshakes = 0
                        else:
                            safe_print(
                                f"🔌 [{self.name}] Session stalled ({stalled_handshakes}/{HARDWARE_REBOOT_AFTER_FAILS}), "
                                f"sending CMD_CLOSE & re-handshaking..."
                            )
                            self.pppp_client.close(send_close_pkt=True)
                            self.is_connected = False
                            self.close_recording()
                            self.current_state = "RECONNECTING"
                            self._refresh_frozen_overlay_if_needed()
                            self.stop_event.wait(1.2)
                    continue

                stalled_handshakes = 0

            else:
                if http_stream is None or not http_stream.isOpened():
                    if pending_snapshot:
                        self._flush_pending_snapshot(pending_snapshot)
                        pending_snapshot = None
                    self.is_connected = False
                    self.close_recording()
                    self.current_state = "CONNECTING"
                    self._refresh_frozen_overlay_if_needed()
                    http_stream = DirectMJPEGStream(self.url, timeout=10.0)
                    if not http_stream.isOpened():
                        http_stream = None
                        self.stop_event.wait(4.0)
                        continue
                    self.detector.reset()
                    frames_this_connection = 0

                ret, raw_frame = http_stream.read()
                if not ret or raw_frame is None:
                    if pending_snapshot:
                        self._flush_pending_snapshot(pending_snapshot)
                        pending_snapshot = None
                    http_stream.release()
                    http_stream = None
                    self._refresh_frozen_overlay_if_needed()
                    continue

            frame = self.apply_rotation(raw_frame)
            now = time.time()
            self.last_raw_frame = frame
            self.last_frame_wall_ts = now
            self.is_frozen = False

            if frames_this_connection == 0:
                safe_print(f"✅ [{self.name}] Streaming live ({self.cam_id} @ {self.ip})!")
            frames_this_connection += 1
            self.is_connected = True

            frame_count += 1
            if now - fps_start_time >= 2.0:
                self.processed_fps = frame_count / (now - fps_start_time)
                frame_count = 0
                fps_start_time = now

            h, w = frame.shape[:2]

            # Evaluate every frame while collecting candidate snapshot frames so peak motion isn't missed
            force_eval = pending_snapshot is not None and pending_snapshot["kind"] == "motion"
            is_warmup, light_turned_on, brightness_delta, motion_confirmed = self.detector.feed_frame(
                now, frame, force_eval=force_eval
            )
            self.current_brightness = self.detector.current_brightness
            self.last_motion_pixels = self.detector.last_motion_pixels

            if is_warmup:
                self.current_state = f"WARMUP({self.detector.warmup_counter})"
                self.update_dashboard_preview(now, frame)
                continue

            # Update & dispatch pending smart snapshot selection window
            if pending_snapshot is not None:
                if pending_snapshot["kind"] == "motion":
                    score = self.last_motion_pixels
                    if score > pending_snapshot["best_score"]:
                        pending_snapshot["best_score"] = score
                        pending_snapshot["best_frame"] = frame.copy()
                        pending_snapshot["message"] = f"Coherent object movement (peak {score} area px)"
                elif pending_snapshot["kind"] == "light_on":
                    if now < pending_snapshot["settle_until"]:
                        # Keep latest frame as fallback while auto-exposure settles
                        pending_snapshot["best_frame"] = frame.copy()
                        pending_snapshot["message"] = (
                            f"Brightness jumped by +{pending_snapshot['brightness_delta']:.1f} "
                            f"(settled {self.current_brightness:.1f})"
                        )
                    else:
                        clarity = compute_frame_clarity(frame)
                        if clarity > pending_snapshot["best_clarity"]:
                            pending_snapshot["best_clarity"] = clarity
                            pending_snapshot["best_frame"] = frame.copy()
                            pending_snapshot["message"] = (
                                f"Brightness jumped by +{pending_snapshot['brightness_delta']:.1f} "
                                f"(settled {self.current_brightness:.1f})"
                            )

                if now >= pending_snapshot["deadline"]:
                    self._flush_pending_snapshot(pending_snapshot)
                    pending_snapshot = None

            if self.mode in ("alert", "silent"):
                if light_turned_on:
                    was_recording = self.recorder.is_recording
                    self.record_until_time = max(self.record_until_time, now + LIGHT_POST_RECORD_SEC)
                    if not was_recording:
                        pre_frames = self.detector.get_pre_buffer_frames()
                        pre_audio = self.get_pre_buffer_audio()
                        self.recorder.start(
                            w, h, self.processed_fps, "light_on", pre_frames,
                            pre_audio=pre_audio, has_audio=self.audio_available
                        )
                        cooldown_logged_for_current_rec = False
                    if self.mode == "alert":
                        if now - last_alert_time >= ALERT_COOLDOWN_SEC:
                            # Wait ~1.0s for auto-exposure to settle before picking clearest snapshot
                            pending_snapshot = {
                                "kind": "light_on",
                                "title": "Light Turned ON",
                                "brightness_delta": brightness_delta,
                                "settle_until": now + LIGHT_SNAPSHOT_SETTLE_SEC,
                                "deadline": now + LIGHT_SNAPSHOT_WINDOW_SEC,
                                "best_clarity": -1.0,
                                "best_frame": frame.copy(),
                                "message": f"Brightness jumped by +{brightness_delta:.1f} (now {self.current_brightness:.1f})",
                            }
                            last_alert_time = now
                        elif not cooldown_logged_for_current_rec:
                            safe_print(f"⏳ [{self.name}] Alert skipped (cooldown)", verbose=True)
                            cooldown_logged_for_current_rec = True

                elif motion_confirmed:
                    was_recording = self.recorder.is_recording
                    self.record_until_time = max(self.record_until_time, now + MOTION_POST_RECORD_SEC)
                    if not was_recording:
                        pre_frames = self.detector.get_pre_buffer_frames()
                        pre_audio = self.get_pre_buffer_audio()
                        self.recorder.start(
                            w, h, self.processed_fps, "motion", pre_frames,
                            pre_audio=pre_audio, has_audio=self.audio_available
                        )
                        cooldown_logged_for_current_rec = False
                    if self.mode == "alert":
                        if now - last_alert_time >= ALERT_COOLDOWN_SEC:
                            # Collect post-trigger candidates for 1.5s and send highest-motion-score frame
                            pending_snapshot = {
                                "kind": "motion",
                                "title": "Motion Detected",
                                "deadline": now + MOTION_SNAPSHOT_WINDOW_SEC,
                                "best_score": self.last_motion_pixels,
                                "best_frame": frame.copy(),
                                "message": f"Coherent object movement (peak {self.last_motion_pixels} area px)",
                            }
                            last_alert_time = now
                        elif not cooldown_logged_for_current_rec:
                            safe_print(f"⏳ [{self.name}] Alert skipped (cooldown)", verbose=True)
                            cooldown_logged_for_current_rec = True

            if self.recorder.is_recording:
                if now <= self.record_until_time:
                    self.recorder.write_frame(now, frame)
                else:
                    self.close_recording()
                    cooldown_logged_for_current_rec = False

            is_dark = self.current_brightness <= self.brightness_thresh
            self.current_state = (
                f"REC({self.recorder.recording_reason})"
                if self.recorder.is_recording
                else ("DARK" if is_dark else "WATCHING")
            )
            self.update_dashboard_preview(now, frame)

        if pending_snapshot:
            self._flush_pending_snapshot(pending_snapshot)
        self.close_recording()
        if self.pppp_client:
            self.pppp_client.close(send_close_pkt=True)
        if http_stream:
            http_stream.release()
