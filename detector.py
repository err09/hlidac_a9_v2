import os
import time
import wave
import queue
import threading
from collections import deque
from datetime import datetime
import cv2
import numpy as np

from config import (
    DEFAULT_PIXEL_DIFF_THRESHOLD,
    DEFAULT_MAX_DIR_SIZE_MB,
    MIN_CONTOUR_AREA,
    WARMUP_FRAMES_ON_CONNECT,
    DETECTION_FRAME_STRIDE,
    MOTION_CONFIRM_FRAMES,
    LIGHT_CONFIRM_FRAMES,
    PRE_RECORD_BUFFER_SEC,
    safe_print,
)
from notifications import deliver_finished_video, transcode_to_h264


_QUOTA_MEDIA_EXTENSIONS = (".mp4", ".wav")


def enforce_dir_quota(out_dir: str, max_dir_size_mb: float, cam_name: str, protected_paths=None):
    """
    Enforce a per-camera local disk quota (in MB) over media files (.mp4 and .wav only)
    in out_dir by deleting oldest files by modification time until under limit.
    Never deletes non-media files or any file in protected_paths (open recordings / active deliveries).
    """
    if not out_dir or not os.path.isdir(out_dir) or max_dir_size_mb <= 0:
        return

    protected = {os.path.abspath(p) for p in (protected_paths or ()) if p}
    limit_bytes = int(float(max_dir_size_mb) * 1024 * 1024)

    entries = []
    total_bytes = 0
    try:
        for name in os.listdir(out_dir):
            if os.path.splitext(name)[1].lower() not in _QUOTA_MEDIA_EXTENSIONS:
                continue
            full_path = os.path.abspath(os.path.join(out_dir, name))
            if os.path.islink(full_path) or not os.path.isfile(full_path):
                continue
            try:
                st = os.stat(full_path)
            except OSError:
                continue
            total_bytes += st.st_size
            if full_path not in protected:
                entries.append((st.st_mtime, st.st_size, full_path, name))
    except OSError:
        return

    if total_bytes <= limit_bytes:
        return

    entries.sort(key=lambda item: item[0])  # Oldest mtime first
    pruned_names = []
    freed_bytes = 0

    for _, fsize, full_path, fname in entries:
        if total_bytes <= limit_bytes:
            break
        try:
            os.remove(full_path)
            total_bytes -= fsize
            freed_bytes += fsize
            pruned_names.append(fname)
        except OSError:
            continue

    if pruned_names:
        preview = ", ".join(pruned_names[:5])
        if len(pruned_names) > 5:
            preview += f", +{len(pruned_names) - 5} more"
        safe_print(
            f"🧹 [{cam_name}] Disk quota ({max_dir_size_mb:.0f} MB): pruned {len(pruned_names)} file(s), "
            f"freed {freed_bytes / (1024 * 1024):.2f} MB (now {total_bytes / (1024 * 1024):.2f} MB) [{preview}]"
        )


def compute_frame_clarity(frame) -> float:
    """
    Score frame clarity for snapshot selection after auto-exposure settles:
    prefers sharp frames (high Laplacian variance) and heavily penalizes overexposed whiteout frames.
    """
    try:
        small = cv2.resize(frame, (320, 240))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_br = float(np.mean(gray))
        white_frac = float(np.mean(gray >= 245))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Penalize whiteout / clipped frames strongly
        exposure_factor = max(0.05, 1.0 - white_frac * 2.0)
        if mean_br > 230.0:
            exposure_factor *= 0.2
        return sharpness * exposure_factor
    except Exception:
        return 0.0


class AsyncVideoRecorder:
    def __init__(self, cam_name: str, out_dir: str, mode: str, max_dir_size_mb: float = DEFAULT_MAX_DIR_SIZE_MB):
        self.cam_name = cam_name
        self.out_dir = out_dir
        self.mode = mode
        self.max_dir_size_mb = float(max_dir_size_mb)

        self.write_queue = queue.Queue(maxsize=450)
        self.is_recording = False
        self.current_filepath = None
        self.current_wav_path = None
        self.recording_reason = None
        self.target_fps = 10.0
        self.last_enqueue_ts = 0.0

        self._state_lock = threading.Lock()
        self._shutting_down = False
        self._last_ts_prefix = ""
        self._ts_seq = 0

        self._paths_lock = threading.Lock()
        self._active_paths = set()

        self._threads_lock = threading.Lock()
        self._finalize_threads = set()

        self._thread = threading.Thread(target=self._writer_loop, name=f"recorder-{cam_name}", daemon=True)
        self._thread.start()

    def _protect_path(self, path: str):
        if not path:
            return
        with self._paths_lock:
            self._active_paths.add(os.path.abspath(path))

    def _unprotect_path(self, path: str):
        if not path:
            return
        with self._paths_lock:
            self._active_paths.discard(os.path.abspath(path))

    def get_active_paths(self) -> set:
        with self._paths_lock:
            return set(self._active_paths)

    def _build_unique_recording_paths(self, reason: str):
        now_dt = datetime.now()
        ms = now_dt.microsecond // 1000
        ts_prefix = f"{now_dt.strftime('%Y-%m-%d_%H_%M_%S')}_{ms:03d}"
        if ts_prefix == self._last_ts_prefix:
            self._ts_seq += 1
        else:
            self._last_ts_prefix = ts_prefix
            self._ts_seq = 0

        active = self.get_active_paths()
        while True:
            suffix = f"_{self._ts_seq}" if self._ts_seq > 0 else ""
            base_path = os.path.join(self.out_dir, f"{ts_prefix}{suffix}_{reason}")
            mp4_path = f"{base_path}.mp4"
            wav_path = f"{base_path}.wav"
            if (
                not os.path.exists(mp4_path)
                and not os.path.exists(wav_path)
                and os.path.abspath(mp4_path) not in active
                and os.path.abspath(wav_path) not in active
            ):
                return mp4_path, wav_path
            self._ts_seq += 1

    def start(
        self,
        width: int,
        height: int,
        measured_fps: float,
        reason: str,
        pre_frames: list,
        pre_audio: list = None,
        has_audio: bool = False,
    ):
        with self._state_lock:
            if self.is_recording or self._shutting_down:
                return
            os.makedirs(self.out_dir, exist_ok=True)
            mp4_path, wav_path = self._build_unique_recording_paths(reason)

            self.target_fps = max(6.0, min(15.0, measured_fps if measured_fps >= 1.0 else 8.0))
            self.current_filepath = mp4_path
            self.current_wav_path = wav_path
            self.recording_reason = reason
            self.is_recording = True
            self.last_enqueue_ts = 0.0

            self._protect_path(mp4_path)
            self._protect_path(wav_path)

            pre_audio_chunks = [pcm for _, pcm in (pre_audio or []) if pcm]
            audio_note = f", pre-audio {len(pre_audio_chunks)} chunks" if (has_audio or pre_audio_chunks) else ""
            safe_print(
                f"🎬 [{self.cam_name}] RECORDING STARTED ({reason.upper()}, pre-buffered {len(pre_frames)} frames{audio_note}): {mp4_path}"
            )
            self.write_queue.put(
                ("OPEN", (mp4_path, wav_path, self.target_fps, (width, height), pre_audio_chunks))
            )

            for ts, frm in pre_frames:
                self._enqueue_with_pacing(ts, frm)

    def write_frame(self, ts: float, frame):
        if not self.is_recording:
            return
        self._enqueue_with_pacing(ts, frame)

    def write_audio(self, pcm16_bytes: bytes):
        if not self.is_recording or not pcm16_bytes:
            return
        try:
            self.write_queue.put_nowait(("AUDIO", pcm16_bytes))
        except queue.Full:
            pass

    def _enqueue_with_pacing(self, ts: float, frame):
        repeats = 1
        if self.last_enqueue_ts > 0:
            dt = ts - self.last_enqueue_ts
            if 0.15 < dt < 3.0:
                repeats = max(1, min(6, int(round(dt * self.target_fps))))
        self.last_enqueue_ts = ts
        try:
            self.write_queue.put_nowait(("FRAME", (frame.copy(), repeats)))
        except queue.Full:
            pass

    def stop(self):
        with self._state_lock:
            if not self.is_recording:
                return
            finished_path = self.current_filepath
            finished_wav_path = self.current_wav_path
            finished_reason = self.recording_reason
            mode_snapshot = self.mode
            self.is_recording = False
            self.current_filepath = None
            self.current_wav_path = None
            self.recording_reason = None
            self.write_queue.put(("CLOSE", (finished_path, finished_wav_path, finished_reason, mode_snapshot)))

    def begin_shutdown(self):
        with self._state_lock:
            if self.is_recording:
                finished_path = self.current_filepath
                finished_wav_path = self.current_wav_path
                finished_reason = self.recording_reason
                mode_snapshot = self.mode
                self.is_recording = False
                self.current_filepath = None
                self.current_wav_path = None
                self.recording_reason = None
                try:
                    self.write_queue.put(("CLOSE", (finished_path, finished_wav_path, finished_reason, mode_snapshot)), timeout=2.0)
                except queue.Full:
                    pass
            if not self._shutting_down:
                self._shutting_down = True
                try:
                    self.write_queue.put(("SHUTDOWN", None), timeout=2.0)
                except queue.Full:
                    pass

    def wait_finished(self, timeout: float = 10.0) -> list:
        """Wait up to timeout seconds for writer, finalize, and delivery threads; returns any stuck threads."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        if self._thread.is_alive():
            rem = max(0.0, deadline - time.monotonic())
            self._thread.join(timeout=rem)

        while True:
            with self._threads_lock:
                pending = [t for t in self._finalize_threads if t.is_alive()]
            if not pending:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            pending[0].join(timeout=min(0.2, rem))

        stuck = []
        if self._thread.is_alive():
            stuck.append(self._thread)
        with self._threads_lock:
            stuck.extend(t for t in self._finalize_threads if t.is_alive())
        return stuck

    def _finalize_recording(self, finished_path, finished_wav_path, finished_reason, mode_snapshot, out_dir_snapshot):
        base, ext = os.path.splitext(finished_path) if finished_path else ("", "")
        tmp_h264 = f"{base}.h264_tmp{ext or '.mp4'}" if base else None
        clip_path = f"{base}_clip.mp4" if base else None
        self._protect_path(finished_path)
        self._protect_path(finished_wav_path)
        self._protect_path(clip_path)
        try:
            try:
                if finished_path and os.path.exists(finished_path):
                    self._protect_path(tmp_h264)
                    transcode_to_h264(finished_path, self.cam_name)
            finally:
                self._unprotect_path(tmp_h264)
                self._unprotect_path(finished_wav_path)

            # Enforce per-camera disk quota across both video (.mp4) and audio (.wav) files
            enforce_dir_quota(
                out_dir_snapshot,
                self.max_dir_size_mb,
                self.cam_name,
                protected_paths=self.get_active_paths(),
            )

            if mode_snapshot == "alert" and finished_path and os.path.exists(finished_path):
                delivery_thread = deliver_finished_video(self.cam_name, finished_path, finished_reason)
                if isinstance(delivery_thread, threading.Thread):
                    delivery_thread.join()
        finally:
            self._unprotect_path(clip_path)
            self._unprotect_path(finished_path)
            self._unprotect_path(finished_wav_path)
            self._unprotect_path(tmp_h264)
            with self._threads_lock:
                self._finalize_threads.discard(threading.current_thread())

    def _writer_loop(self):
        writer = None
        wav_writer = None
        active_wav_path = None
        audio_bytes_written = 0

        def _ensure_wav_open():
            nonlocal wav_writer
            if wav_writer is None and active_wav_path:
                try:
                    wf = wave.open(active_wav_path, "wb")
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(8000)
                    wav_writer = wf
                except Exception as e:
                    safe_print(f"⚠️ [{self.cam_name}] WAV open error: {e}")
                    wav_writer = None
            return wav_writer

        while True:
            cmd, payload = self.write_queue.get()
            if cmd == "OPEN":
                mp4_path, wav_path, fps, size, pre_audio_chunks = payload
                active_wav_path = wav_path
                wav_writer = None
                audio_bytes_written = 0
                try:
                    writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                except Exception as e:
                    safe_print(f"❌ [{self.cam_name}] VideoWriter open error: {e}")
                    writer = None
                if pre_audio_chunks:
                    wf = _ensure_wav_open()
                    if wf is not None:
                        try:
                            for chunk in pre_audio_chunks:
                                wf.writeframesraw(chunk)
                                audio_bytes_written += len(chunk)
                        except Exception:
                            pass
            elif cmd == "FRAME":
                frame, repeats = payload
                if writer is not None:
                    try:
                        for _ in range(repeats):
                            writer.write(frame)
                    except Exception:
                        pass
            elif cmd == "AUDIO":
                if writer is not None and active_wav_path:
                    wf = _ensure_wav_open()
                    if wf is not None:
                        try:
                            wf.writeframesraw(payload)
                            audio_bytes_written += len(payload)
                        except Exception:
                            pass
            elif cmd == "CLOSE":
                finished_path, finished_wav_path, finished_reason, mode_snapshot = payload
                if writer is not None:
                    try:
                        writer.release()
                    except Exception:
                        pass
                    writer = None

                saved_wav = None
                if wav_writer is not None:
                    try:
                        wav_writer.close()
                    except Exception:
                        pass
                    wav_writer = None
                    if audio_bytes_written > 0 and finished_wav_path and os.path.exists(finished_wav_path):
                        saved_wav = finished_wav_path
                    elif finished_wav_path and os.path.exists(finished_wav_path):
                        try:
                            os.remove(finished_wav_path)
                        except Exception:
                            pass
                active_wav_path = None
                audio_bytes_written = 0

                wav_msg = f" + audio {os.path.basename(saved_wav)}" if saved_wav else ""
                safe_print(
                    f"⏹️ [{self.cam_name}] Recording saved & closed ({finished_reason}): {finished_path}{wav_msg}"
                )

                out_dir_snapshot = os.path.dirname(finished_path) if finished_path else self.out_dir
                fin_thread = threading.Thread(
                    target=self._finalize_recording,
                    args=(finished_path, finished_wav_path, finished_reason, mode_snapshot, out_dir_snapshot),
                    name=f"finalize-{self.cam_name}",
                    daemon=True,
                )
                with self._threads_lock:
                    self._finalize_threads.add(fin_thread)
                try:
                    fin_thread.start()
                except Exception:
                    with self._threads_lock:
                        self._finalize_threads.discard(fin_thread)
                    self._unprotect_path(finished_path)
                    self._unprotect_path(finished_wav_path)
            elif cmd == "SHUTDOWN":
                if writer is not None:
                    try:
                        writer.release()
                    except Exception:
                        pass
                    writer = None
                if wav_writer is not None:
                    try:
                        wav_writer.close()
                    except Exception:
                        pass
                    wav_writer = None
                return


class SmartMotionDetector:
    def __init__(self, light_jump_thresh: float, motion_pixels_thresh: int):
        self.light_jump = light_jump_thresh
        self.motion_thresh = motion_pixels_thresh
        self.noise_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.pre_buffer = deque(maxlen=60)
        self.reset()

    def reset(self):
        self.avg_norm_bg = None
        self.baseline_brightness = None
        self.warmup_counter = 0
        self.stride_counter = 0
        self.consecutive_motion_hits = 0
        self.consecutive_light_hits = 0
        self.current_brightness = 0.0
        self.last_motion_pixels = 0
        self.pre_buffer.clear()

    def get_pre_buffer_frames(self) -> list:
        return list(self.pre_buffer)

    def feed_frame(self, now: float, frame, force_eval: bool = False):
        self.pre_buffer.append((now, frame))
        while len(self.pre_buffer) > 4 and (now - self.pre_buffer[0][0] > PRE_RECORD_BUFFER_SEC):
            self.pre_buffer.popleft()

        if self.warmup_counter < WARMUP_FRAMES_ON_CONNECT:
            small = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            self.current_brightness = float(np.mean(gray))
            norm_gray = np.clip(blurred.astype(np.float32) - self.current_brightness + 128.0, 0, 255)

            self.warmup_counter += 1
            if self.avg_norm_bg is None:
                self.avg_norm_bg = norm_gray.copy()
                self.baseline_brightness = self.current_brightness
            else:
                cv2.accumulateWeighted(norm_gray, self.avg_norm_bg, 0.35)
                self.baseline_brightness = 0.75 * self.baseline_brightness + 0.25 * self.current_brightness
            return True, False, 0.0, False

        self.stride_counter += 1
        if not force_eval and self.stride_counter < DETECTION_FRAME_STRIDE:
            return False, False, 0.0, False
        self.stride_counter = 0

        small = cv2.resize(frame, (320, 240))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        self.current_brightness = float(np.mean(gray))
        norm_gray = np.clip(blurred.astype(np.float32) - self.current_brightness + 128.0, 0, 255)

        brightness_delta = self.current_brightness - self.baseline_brightness
        light_turned_on = False
        motion_confirmed = False

        if brightness_delta >= self.light_jump:
            self.consecutive_light_hits += 1
            self.consecutive_motion_hits = 0
            self.last_motion_pixels = 0
            if self.consecutive_light_hits >= LIGHT_CONFIRM_FRAMES:
                light_turned_on = True
                self.baseline_brightness = self.current_brightness
                self.avg_norm_bg = norm_gray.copy()
                self.consecutive_light_hits = 0
        else:
            self.consecutive_light_hits = 0
            self.baseline_brightness = 0.88 * self.baseline_brightness + 0.12 * self.current_brightness

            if brightness_delta <= -self.light_jump:
                self.avg_norm_bg = norm_gray.copy()
                self.consecutive_motion_hits = 0
                self.last_motion_pixels = 0
            else:
                diff = cv2.absdiff(norm_gray, self.avg_norm_bg).astype(np.uint8)
                _, thresh = cv2.threshold(diff, DEFAULT_PIXEL_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.noise_kernel, iterations=1)
                thresh = cv2.dilate(thresh, self.dilate_kernel, iterations=2)

                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                significant_pixels = sum(
                    int(cv2.contourArea(c)) for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA
                )

                if significant_pixels > (320 * 240 * 0.65):
                    self.avg_norm_bg = norm_gray.copy()
                    self.last_motion_pixels = 0
                    self.consecutive_motion_hits = 0
                else:
                    self.last_motion_pixels = significant_pixels
                    cv2.accumulateWeighted(norm_gray, self.avg_norm_bg, 0.10)

                    if self.last_motion_pixels >= self.motion_thresh:
                        self.consecutive_motion_hits += 1
                    else:
                        self.consecutive_motion_hits = 0

                    if self.consecutive_motion_hits >= MOTION_CONFIRM_FRAMES:
                        motion_confirmed = True

        return False, light_turned_on, brightness_delta, motion_confirmed
