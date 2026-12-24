import os
import re
import json
import time
import socket
import struct
import threading
import urllib.request
from collections import deque
import numpy as np
import cv2

from config import (
    PPPP_DISCOVERY_PORT,
    CMD_LAN_SEARCH,
    CMD_PUNCH_PKT,
    CMD_P2P_RDY,
    CMD_DRW,
    CMD_DRW_ACK,
    CMD_P2P_ALIVE,
    CMD_P2P_ALIVE_ACK,
    CMD_CLOSE,
    CTRL_CONNECT_USER,
    CTRL_CONNECT_USER_ACK,
    CTRL_DEV_STATUS_REQ,
    CTRL_DEV_STATUS_ACK,
    CTRL_START_VIDEO,
    CTRL_STOP_VIDEO,
    CTRL_START_AUDIO,
    CTRL_REBOOT,
    CTRL_VIDEO_PARAM_SET,
    FRAME_HEADER_MAGIC,
    JPEG_SOI_MAGIC,
    DEFAULT_MAX_DIR_SIZE_MB,
    DEFAULT_LIGHT_JUMP_THRESHOLD,
    DEFAULT_MOTION_PIXELS,
    GLOBAL_WORKERS,
    WORKERS_BY_CAM_ID,
    WORKERS_BY_IP,
    workers_lock,
    safe_print,
    get_active_lan_ip,
    get_camera_dir,
    get_discovery_mode,
    get_video_resolution,
    is_ip_or_cam_ignored,
    normalize_camera_name,
    persist_camera_settings,
)

DEFAULT_RESOLUTION_OPTIONS = [
    {"value": 0, "label": "0 (SD / Low)"},
    {"value": 1, "label": "1 (HD / Medium)"},
    {"value": 2, "label": "2 (FHD / High)"},
]


# ================= Pure-Python / NumPy Audio Decoders (8kHz Mono PCM16) =================
def _build_alaw_lut() -> np.ndarray:
    tbl = []
    for i in range(256):
        val = i ^ 0x55
        t = (val & 0x0F) << 4
        seg = (val & 0x70) >> 4
        if seg == 0:
            t += 8
        elif seg == 1:
            t += 0x108
        else:
            t = (t + 0x108) << (seg - 1)
        tbl.append(t if (val & 0x80) else -t)
    return np.array(tbl, dtype="<i2")


def _build_ulaw_lut() -> np.ndarray:
    tbl = []
    for i in range(256):
        val = (~i) & 0xFF
        t = ((val & 0x0F) << 3) + 0x84
        t <<= (val & 0x70) >> 4
        tbl.append((0x84 - t) if (val & 0x80) else (t - 0x84))
    return np.array(tbl, dtype="<i2")


_ALAW_LUT = _build_alaw_lut()
_ULAW_LUT = _build_ulaw_lut()

_IMA_INDEX_TABLE = (
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
)
_IMA_STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)


def decode_g711_alaw(raw: bytes) -> bytes:
    if not raw:
        return b""
    return _ALAW_LUT[np.frombuffer(raw, dtype=np.uint8)].tobytes()


def decode_g711_ulaw(raw: bytes) -> bytes:
    if not raw:
        return b""
    return _ULAW_LUT[np.frombuffer(raw, dtype=np.uint8)].tobytes()


def decode_ima_adpcm(raw: bytes, predictor: int = 0, step_index: int = 0):
    """Decode IMA/DVI ADPCM bytes into 16-bit signed LE PCM bytes + updated (predictor, step_index)."""
    if not raw:
        return b"", predictor, step_index

    data = raw
    out = []
    # Many A9/iLnkP2P/YsxLite ADPCM packets carry a 4-byte IMA block header: (pred_i16, index_u8, 0x00)
    if (
        len(raw) >= 8
        and (len(raw) - 4) in (80, 128, 160, 240, 256, 320, 480, 512, 640, 1024)
        and raw[2] < 89
        and raw[3] == 0
    ):
        predictor, step_index = struct.unpack_from("<hB", raw, 0)
        data = raw[4:]

    for byte in data:
        for nib in (byte & 0x0F, (byte >> 4) & 0x0F):
            step = _IMA_STEP_TABLE[step_index]
            diff = step >> 3
            if nib & 1:
                diff += step >> 2
            if nib & 2:
                diff += step >> 1
            if nib & 4:
                diff += step
            if nib & 8:
                predictor -= diff
            else:
                predictor += diff
            if predictor > 32767:
                predictor = 32767
            elif predictor < -32768:
                predictor = -32768
            step_index += _IMA_INDEX_TABLE[nib]
            if step_index < 0:
                step_index = 0
            elif step_index > 88:
                step_index = 88
            out.append(predictor)

    return np.array(out, dtype="<i2").tobytes(), predictor, step_index


# ================= PPPP Byte Crypto & Packet Builders =================
def xq_bytes_enc(buf: bytes, rotate: int = 4) -> bytes:
    n = len(buf)
    if n == 0:
        return b""
    flipped = bytes((b - 1 if (b & 1) else b + 1) for b in buf)
    r = rotate % n
    return flipped[r:] + flipped[:r]


def xq_bytes_dec(buf: bytes, rotate: int = 4) -> bytes:
    n = len(buf)
    if n == 0:
        return b""
    flipped = bytes((b - 1 if (b & 1) else b + 1) for b in buf)
    r = rotate % n
    return flipped[n - r:] + flipped[:n - r]


def _disable_udp_connreset(sock: socket.socket):
    """Disable Windows WSAECONNRESET (WinError 10054) on UDP sockets after ICMP Port Unreachable."""
    if hasattr(socket, "SIO_UDP_CONNRESET"):
        try:
            sock.ioctl(socket.SIO_UDP_CONNRESET, False)
        except (AttributeError, OSError, ValueError, TypeError):
            pass


def parse_punch_pkt(data: bytes):
    if len(data) < 24:
        return None
    cmd, _length = struct.unpack(">HH", data[:4])
    if cmd != CMD_PUNCH_PKT:
        return None
    raw_dev_20 = data[4:24]
    prefix = data[4:8].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
    serial_u64 = struct.unpack(">Q", data[8:16])[0]
    suffix_end = min(len(data), 24)
    suffix = data[16:suffix_end].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
    dev_id = f"{prefix}{serial_u64}{suffix}"
    return dev_id, raw_dev_20


def build_auto_camera_name(dev_id: str, sender_ip: str = "", existing_names=()) -> str:
    """Build a safe, unique auto-discovered camera name validated through normalize_camera_name()."""
    clean_id = re.sub(r"[^A-Za-z0-9_-]", "", str(dev_id or ""))
    tail = clean_id[-5:] if clean_id else "NODE"
    base = normalize_camera_name(f"CAM_{tail}") or "CAM_NODE"
    existing_lower = {str(n).lower() for n in (existing_names or ())}
    if base.lower() not in existing_lower:
        return base

    ip_last = re.sub(r"[^0-9]", "", str(sender_ip or "").split(".")[-1])
    if ip_last:
        cand = normalize_camera_name(f"{base}_{ip_last}")
        if cand and cand.lower() not in existing_lower:
            return cand
        stem = cand or base
    else:
        stem = base

    idx = 2
    while True:
        cand = normalize_camera_name(f"{stem}_{idx}") or f"CAM_NODE_{idx}"
        if cand.lower() not in existing_lower:
            return cand
        idx += 1


def build_p2p_rdy(raw_dev_20: bytes) -> bytes:
    return struct.pack(">HH", CMD_P2P_RDY, 20) + raw_dev_20[:20].ljust(20, b"\x00")


def build_p2p_alive() -> bytes:
    return struct.pack(">HH", CMD_P2P_ALIVE, 0)


def build_p2p_alive_ack() -> bytes:
    return struct.pack(">HH", CMD_P2P_ALIVE_ACK, 0)


def build_close() -> bytes:
    return struct.pack(">HH", CMD_CLOSE, 0)


def build_drw_ack(stream_id: int, pkt_id: int) -> bytes:
    hdr = struct.pack(">HHBBHH", CMD_DRW_ACK, 6, 210, stream_id, 1, pkt_id)
    return hdr.ljust(32, b"\x00")


def build_drw_control(seq_id: int, ctrl_cmd: int, ticket: bytes, payload: bytes = b"") -> bytes:
    dest = 0xFF00 if ctrl_cmd == CTRL_CONNECT_USER else 0x0000
    enc_payload = xq_bytes_enc(payload, 4) if len(payload) > 4 else b""
    payload_len = 4 + len(enc_payload)
    pkt_len = 16 + payload_len
    header = (
        struct.pack(">HHBBHHH", CMD_DRW, pkt_len - 4, 209, 0, seq_id & 0xFFFF, 0x110A, ctrl_cmd)
        + struct.pack("<H", payload_len)
        + struct.pack(">H", dest)
    )
    return header + ticket[:4] + enc_payload


def build_usr_chk_payload(username: str = "admin", password: str = "admin") -> bytes:
    buf = bytearray(160)
    u_bytes = username.encode("ascii")[:31]
    p_bytes = password.encode("ascii")[:127]
    buf[0:len(u_bytes)] = u_bytes
    buf[32:32 + len(p_bytes)] = p_bytes
    return bytes(buf)


def build_video_res_payload(resol: int = 1) -> bytes:
    return bytes([1, 0, 0, 0, resol & 0xFF, 0, 0, 0])


def _handle_discovered_device(
    dev_id: str,
    raw_dev_20: bytes,
    sender_ip: str,
    sender_port: int,
    mode: str,
    stop_event,
    worker_cls,
):
    # Completely ignore blocked IPs or camera IDs (frees camera for manufacturer phone app)
    if is_ip_or_cam_ignored(sender_ip, dev_id):
        return

    with workers_lock:
        w = WORKERS_BY_CAM_ID.get(dev_id)
        if w is None:
            ip_worker = WORKERS_BY_IP.get(sender_ip)
            if ip_worker is not None:
                if (ip_worker.cam_id or "") in ("", "AUTO"):
                    w = ip_worker
                else:
                    # Different camera answered on sender_ip (DHCP reuse); drop stale IP mapping
                    del WORKERS_BY_IP[sender_ip]

        if w is not None:
            for old_ip, mapped_w in list(WORKERS_BY_IP.items()):
                if mapped_w is w and old_ip != sender_ip:
                    del WORKERS_BY_IP[old_ip]
            if w.is_ignored_or_disabled():
                return
            if (w.cam_id or "") in ("", "AUTO") and dev_id:
                old_id = w.cam_id
                w.cam_id = dev_id
                WORKERS_BY_CAM_ID[dev_id] = w
                persist_camera_settings(w.name, cam_id=dev_id)
                safe_print(f"🔧 [{w.name}] Auto-matched camera ID at {sender_ip}: {old_id} -> {dev_id}")
            WORKERS_BY_IP[sender_ip] = w
            w.on_discovered(sender_ip, sender_port, raw_dev_20)
        elif mode == "auto_detect":
            auto_name = normalize_camera_name(build_auto_camera_name(dev_id, sender_ip, GLOBAL_WORKERS.keys()))
            if not auto_name:
                return
            safe_print(f"✨ [Auto-Detect] Found new camera {dev_id} at {sender_ip}:{sender_port} -> [{auto_name}]")
            new_conf = {
                "name": auto_name,
                "cam_id": dev_id,
                "ip": sender_ip,
                "dir": get_camera_dir(auto_name),
                "is_node": True,
                "mode": "alert",
                "rotation": 0,
                "video_resolution": get_video_resolution(),
                "max_dir_size_mb": DEFAULT_MAX_DIR_SIZE_MB,
                "light_jump_threshold": DEFAULT_LIGHT_JUMP_THRESHOLD,
                "motion_pixels_threshold": DEFAULT_MOTION_PIXELS,
            }
            persist_camera_settings(auto_name, **new_conf)
            new_w = worker_cls(new_conf, stop_event)
            new_w.on_discovered(sender_ip, sender_port, raw_dev_20)
            GLOBAL_WORKERS[new_w.name] = new_w
            WORKERS_BY_CAM_ID[dev_id] = new_w
            WORKERS_BY_IP[sender_ip] = new_w
            new_w.start()


# ================= Smart UDP Discovery Service (Port 32108) =================
def udp_discovery_broadcaster(stop_event, worker_cls):
    """
    Respects discovery_mode:
    - 'quiet': Zero broadcast storms & zero subnet sweeps. Only sends direct unicast
      pings to known saved IPs of disconnected, non-ignored cameras.
    - 'auto_detect': Broadcasts + sweeps /24 subnet to discover new cameras or changed DHCP IPs.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    _disable_udp_connreset(sock)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.settimeout(0.3)
    sock.bind(("0.0.0.0", 0))

    lan_search_pkt = struct.pack(">HH", CMD_LAN_SEARCH, 0)
    last_search_time = 0.0
    subnet_cursor = 1

    safe_print(f"📡 [PPPP Discovery] Service active (initial mode: {get_discovery_mode().upper()}).")

    while not stop_event.is_set():
        now = time.monotonic()
        mode = get_discovery_mode()

        if now - last_search_time >= 3.0:
            last_search_time = now
            searching_workers = []
            with workers_lock:
                for w in GLOBAL_WORKERS.values():
                    if not w.is_node or w.is_ignored_or_disabled():
                        continue
                    if not w.is_connected and not w.is_actively_handshaking():
                        if now >= w.cooldown_until:
                            searching_workers.append(w)

            targets = set()

            # In both modes, ping known saved/detected IPs of disconnected active cameras
            for w in searching_workers:
                if w.saved_ip and not is_ip_or_cam_ignored(w.saved_ip, w.cam_id):
                    targets.add(w.saved_ip)
                if w.detected_ip and not is_ip_or_cam_ignored(w.detected_ip, w.cam_id):
                    targets.add(w.detected_ip)

            # Only broadcast and sweep /24 subnet when explicitly in 'auto_detect' mode
            if mode == "auto_detect":
                targets.add("255.255.255.255")
                local_ip = get_active_lan_ip()
                if local_ip != "127.0.0.1" and "." in local_ip:
                    subnet_prefix = ".".join(local_ip.split(".")[:3])
                    targets.add(f"{subnet_prefix}.255")
                    for _ in range(32):
                        cand_ip = f"{subnet_prefix}.{subnet_cursor}"
                        subnet_cursor = (subnet_cursor % 254) + 1
                        if not is_ip_or_cam_ignored(cand_ip, ""):
                            targets.add(cand_ip)

            for ip in targets:
                try:
                    sock.sendto(lan_search_pkt, (ip, PPPP_DISCOVERY_PORT))
                except Exception:
                    pass

        try:
            data, addr = sock.recvfrom(2048)
        except socket.timeout:
            continue
        except Exception:
            continue

        parsed = parse_punch_pkt(data)
        if not parsed:
            continue

        dev_id, raw_dev_20 = parsed
        sender_ip, sender_port = addr
        _handle_discovered_device(dev_id, raw_dev_20, sender_ip, sender_port, mode, stop_event, worker_cls)

    sock.close()


# ================= Threaded PPPP Camera Session =================
class PPPPCameraClient:
    """
    Dedicated background UDP receiver thread:
    - Bounded inner drain loop so heartbeats, retransmits, and gap-skips never starve.
    - Ignores muxed single-packet audio frames without aborting in-progress JPEG frames.
    - Decodes the newest complete frame with zero event-wait race conditions.
    """
    def __init__(self, worker):
        self.worker = worker
        self.sock = None
        self.addr = None
        self.raw_dev_20 = None

        self.lock = threading.Lock()
        self.rx_thread = None
        self.running = False

        self.seq_id = 0
        self.ticket = b"\x00\x00\x00\x00"
        self.logged_in = False
        self.unacked = {}  # seq -> (sent_ts, pkt_bytes, retries_left_or_None)

        # Sliding-window packet reorder state
        self.expected_seq = None
        self.reorder_buf = {}  # pkt_id -> (arrival_monotonic, payload_bytes)
        self.cur_image = bytearray()
        self.in_jpeg_frame = False
        self.frame_is_bad = False

        self.frame_queue = deque(maxlen=2)
        self.frame_event = threading.Event()

        # Device capability / resolution metadata
        self.supported_resolutions = list(DEFAULT_RESOLUTION_OPTIONS)
        self._logged_dev_status = False

        # Session audio state
        self.audio_available = False
        self.audio_codec_name = ""
        self.audio_last_rx_time = 0.0
        self._audio_detected_logged = False
        self._logged_non_jpeg_types = set()
        self._adpcm_pred = 0
        self._adpcm_index = 0

        now = time.monotonic()
        self.opened_at = 0.0
        self.last_rx_time = now
        self.last_frame_time = now
        self.last_alive_sent = now
        self.last_rdy_sent = now
        self.last_video_kick = 0.0

    @property
    def audio_active(self) -> bool:
        return self.audio_available and (time.monotonic() - self.audio_last_rx_time < 5.0)

    def get_resolution_options(self) -> list:
        return list(self.supported_resolutions)

    def is_open(self) -> bool:
        return self.running and (self.sock is not None)

    def update_peer_endpoint(self, ip: str, port: int, raw_dev_20: bytes):
        with self.lock:
            self.raw_dev_20 = raw_dev_20
            if not self.logged_in and self.addr != (ip, port):
                self.addr = (ip, port)
                if self.running and self.sock:
                    self._send_raw(build_p2p_rdy(self.raw_dev_20))

    def open(self, ip: str, port: int, raw_dev_20: bytes):
        self.close(send_close_pkt=False)
        with self.lock:
            self.addr = (ip, port)
            self.raw_dev_20 = raw_dev_20
            self.seq_id = 0
            self.ticket = b"\x00\x00\x00\x00"
            self.logged_in = False
            self.unacked.clear()

            self.expected_seq = None
            self.reorder_buf.clear()
            self.cur_image.clear()
            self.in_jpeg_frame = False
            self.frame_is_bad = False
            self.frame_queue.clear()
            self.frame_event.clear()

            self.supported_resolutions = list(DEFAULT_RESOLUTION_OPTIONS)
            self._logged_dev_status = False

            self.audio_available = False
            self.audio_codec_name = ""
            self.audio_last_rx_time = 0.0
            self._audio_detected_logged = False
            self._logged_non_jpeg_types.clear()
            self._adpcm_pred = 0
            self._adpcm_index = 0

            now = time.monotonic()
            self.opened_at = now
            self.last_rx_time = now
            self.last_frame_time = now
            self.last_alive_sent = now
            self.last_rdy_sent = now
            self.last_video_kick = 0.0

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            _disable_udp_connreset(sock)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
            except Exception:
                pass
            sock.settimeout(0.015)
            sock.bind(("0.0.0.0", 0))
            self.sock = sock
            self.running = True

            self._send_raw(build_p2p_rdy(self.raw_dev_20))

            self.rx_thread = threading.Thread(
                target=self._rx_loop,
                args=(sock,),
                name=f"pppp-rx-{self.worker.name}",
                daemon=True,
            )
            self.rx_thread.start()

    def _send_raw(self, pkt: bytes):
        sock = self.sock
        addr = self.addr
        if sock and addr:
            try:
                sock.sendto(pkt, addr)
            except Exception:
                pass

    def send_control(self, ctrl_cmd: int, payload: bytes = b"", max_retries: int = 5):
        with self.lock:
            seq = self.seq_id & 0xFFFF
            self.seq_id = (self.seq_id + 1) & 0xFFFF
            pkt = build_drw_control(seq, ctrl_cmd, self.ticket, payload)
            self.unacked[seq] = (time.monotonic(), pkt, max_retries)
            self._send_raw(pkt)

    def start_video(self):
        res = self.worker.get_video_resolution()
        self.send_control(CTRL_VIDEO_PARAM_SET, build_video_res_payload(res))
        self.send_control(CTRL_START_VIDEO)
        self.last_video_kick = time.monotonic()

    def apply_resolution(self, resol: int) -> bool:
        """Apply a new resolution to ONLY this camera via STOP -> PARAM_SET -> START."""
        if not self.is_open() or not self.logged_in:
            return False

        def _switch():
            try:
                self.send_control(CTRL_STOP_VIDEO)
                time.sleep(0.06)
                self.send_control(CTRL_VIDEO_PARAM_SET, build_video_res_payload(resol))
                time.sleep(0.06)
                self.send_control(CTRL_START_VIDEO)
                self.last_video_kick = time.monotonic()
            except Exception:
                pass

        threading.Thread(target=_switch, daemon=True).start()
        return True

    def send_reboot(self) -> bool:
        with self.lock:
            sock = self.sock
            addr = self.addr
            ticket = self.ticket
            if not sock or not addr:
                return False
            if ticket != b"\x00\x00\x00\x00":
                seq = self.seq_id & 0xFFFF
                self.seq_id = (self.seq_id + 1) & 0xFFFF
                pkt = build_drw_control(seq, CTRL_REBOOT, ticket)
                is_reboot = True
            else:
                pkt = build_close()
                is_reboot = False

        delay = 0.06 if is_reboot else 0.05
        for _ in range(3):
            try:
                sock.sendto(pkt, addr)
            except Exception:
                pass
            time.sleep(delay)
        return is_reboot

    def _retransmit_unacked(self, now: float):
        with self.lock:
            for seq, (sent_ts, pkt, retries_left) in list(self.unacked.items()):
                if now - sent_ts >= 0.6:
                    if retries_left is not None:
                        if retries_left <= 0:
                            del self.unacked[seq]
                            continue
                        retries_left -= 1
                    self.unacked[seq] = (now, pkt, retries_left)
                    self._send_raw(pkt)

    def _rx_loop(self, my_sock=None):
        sock = my_sock if my_sock is not None else self.sock
        try:
            if sock is None:
                return
            while self.running and self.sock is sock:
                now = time.monotonic()

                # 1. Periodic P2pRdy while handshaking
                if not self.logged_in and (now - self.last_rdy_sent >= 0.8):
                    self.last_rdy_sent = now
                    self._send_raw(build_p2p_rdy(self.raw_dev_20))

                # 2. Periodic P2pAlive heartbeat
                if now - self.last_alive_sent >= 1.5:
                    self.last_alive_sent = now
                    self._send_raw(build_p2p_alive())

                # 3. Retransmit unacknowledged control packets (preserving original DRW seq)
                self._retransmit_unacked(now)

                # 4. Re-kick StartVideo if logged in but frames paused
                if self.logged_in and (now - self.last_frame_time >= 4.0) and (now - self.last_video_kick >= 4.0):
                    self.start_video()

                # 5. Flush stuck gaps in reorder buffer after 220ms or >48 packets
                if self.reorder_buf and self.expected_seq is not None:
                    oldest_ts = min(ts for ts, _ in self.reorder_buf.values())
                    if (now - oldest_ts >= 0.22) or (len(self.reorder_buf) > 48):
                        self._skip_missing_gap()

                # 6. Bounded drain (max 32 packets per cycle so steps 1-5 never starve during bursts)
                for _ in range(32):
                    if not self.running or self.sock is not sock:
                        break
                    try:
                        data, raddr = sock.recvfrom(4096)
                    except socket.timeout:
                        break
                    except ConnectionResetError:
                        continue
                    except Exception:
                        return

                    if len(data) < 4 or data[0] != 0xF1:
                        continue

                    cur_addr = self.addr
                    if not cur_addr or raddr[0] != cur_addr[0]:
                        continue
                    if raddr != cur_addr:
                        self.addr = raddr

                    self.last_rx_time = time.monotonic()
                    cmd = struct.unpack(">H", data[:2])[0]

                    if cmd == CMD_P2P_ALIVE:
                        self._send_raw(build_p2p_alive_ack())
                    elif cmd == CMD_P2P_ALIVE_ACK:
                        pass
                    elif cmd == CMD_P2P_RDY:
                        if not self.logged_in:
                            self.send_control(CTRL_CONNECT_USER, build_usr_chk_payload("admin", "admin"))
                    elif cmd == CMD_DRW_ACK:
                        if len(data) >= 8:
                            ack_count = struct.unpack(">H", data[6:8])[0]
                            with self.lock:
                                for i in range(ack_count):
                                    off = 8 + i * 2
                                    if off + 2 <= len(data):
                                        ack_id = struct.unpack(">H", data[off:off + 2])[0]
                                        self.unacked.pop(ack_id, None)
                    elif cmd == CMD_DRW:
                        if len(data) < 8:
                            continue
                        stream_id = data[5]
                        pkt_id = struct.unpack(">H", data[6:8])[0]
                        self._send_raw(build_drw_ack(stream_id, pkt_id))
                        if stream_id == 0:
                            self._handle_control_drw(data)
                        elif stream_id == 1:
                            self._handle_data_drw(data, pkt_id)
                        elif stream_id == 2:
                            self._handle_audio_stream_drw(data)
                    elif cmd == CMD_CLOSE:
                        if len(data) >= 8:
                            self._send_raw(build_drw_ack(data[5], struct.unpack(">H", data[6:8])[0]))
                        return
        finally:
            with self.lock:
                if self.sock is sock or self.sock is None:
                    self.running = False

    def _handle_control_drw(self, data: bytes):
        if len(data) < 20:
            return
        start_type, cmd_id = struct.unpack(">HH", data[8:12])
        payload_len = struct.unpack("<H", data[12:14])[0]
        if start_type != 0x110A:
            return
        if len(data) > 20 and payload_len > len(data):
            payload_len = len(data) - 20

        dec = xq_bytes_dec(data[20:20 + payload_len - 4], 4) if payload_len > 4 else b""

        if cmd_id == CTRL_CONNECT_USER_ACK and len(dec) >= 8:
            self.ticket = dec[4:8]
            if not self.logged_in:
                self.logged_in = True
                self.start_video()
                # Best-effort requests for audio stream and device status/capabilities
                self.send_control(CTRL_START_AUDIO, max_retries=3)
                self.send_control(CTRL_DEV_STATUS_REQ, max_retries=2)
        elif cmd_id == CTRL_DEV_STATUS_ACK:
            try:
                self._handle_dev_status_ack(dec)
            except Exception:
                pass

    def _handle_dev_status_ack(self, dec: bytes):
        if not dec:
            return
        if not self._logged_dev_status:
            self._logged_dev_status = True
            preview_hex = dec[:48].hex()
            ascii_txt = "".join(chr(b) if 32 <= b < 127 else "." for b in dec[:80])
            safe_print(
                f"ℹ️ [{self.worker.name}] DEV_STATUS_ACK ({len(dec)}B): hex={preview_hex} ascii='{ascii_txt}'",
                verbose=True,
            )

        # Attempt to parse JSON or key=value resolution capabilities if firmware reports them
        text = dec.decode("utf-8", errors="ignore").strip("\x00 \r\n\t")
        parsed_opts = None
        if "{" in text and "}" in text:
            try:
                obj = json.loads(text[text.index("{"):text.rindex("}") + 1])
                if isinstance(obj, dict):
                    res_list = obj.get("resolutions") or obj.get("resolution_options") or obj.get("video_resolutions")
                    if isinstance(res_list, list) and res_list:
                        opts = []
                        for idx, item in enumerate(res_list):
                            if isinstance(item, dict) and "value" in item:
                                opts.append({"value": int(item["value"]), "label": str(item.get("label", item["value"]))})
                            else:
                                opts.append({"value": idx, "label": f"{idx} ({item})"})
                        if opts:
                            parsed_opts = opts
                    elif "max_res" in obj:
                        max_r = max(0, min(4, int(obj["max_res"])))
                        labels = {0: "0 (SD / Low)", 1: "1 (HD / Medium)", 2: "2 (FHD / High)", 3: "3 (QHD)", 4: "4 (4K)"}
                        parsed_opts = [{"value": r, "label": labels.get(r, str(r))} for r in range(max_r + 1)]
            except Exception:
                pass
        elif "res=" in text.lower() or "resol" in text.lower():
            m = re.search(r"max_res(?:ol(?:ution)?)?=(\d+)", text, re.IGNORECASE)
            if m:
                max_r = max(0, min(4, int(m.group(1))))
                labels = {0: "0 (SD / Low)", 1: "1 (HD / Medium)", 2: "2 (FHD / High)", 3: "3 (QHD)", 4: "4 (4K)"}
                parsed_opts = [{"value": r, "label": labels.get(r, str(r))} for r in range(max_r + 1)]

        if parsed_opts:
            self.supported_resolutions = parsed_opts
            safe_print(f"🎞️ [{self.worker.name}] Reported resolution capabilities: {[o['label'] for o in parsed_opts]}")

    def _handle_data_drw(self, data: bytes, pkt_id: int):
        pkt_len = struct.unpack(">H", data[2:4])[0]
        if pkt_len < 8 or len(data) < 8:
            return
        payload = data[8:4 + pkt_len]
        if not payload:
            return

        if self.expected_seq is None:
            self.expected_seq = pkt_id

        delta = (pkt_id - self.expected_seq) & 0xFFFF

        # 1. Ignore duplicate / already-processed retransmissions
        if delta > 0x8000:
            return

        # 2. Exact next packet in sequence
        if delta == 0:
            self._process_ordered_payload(payload)
            self.expected_seq = (self.expected_seq + 1) & 0xFFFF
            self._drain_contiguous_reorder_buf()
            return

        # 3. Out-of-order packet within 96-packet sliding window
        if delta < 96:
            if pkt_id not in self.reorder_buf:
                self.reorder_buf[pkt_id] = (time.monotonic(), payload)
            return

        # 4. Sequence jumped far ahead: resync
        self.reorder_buf.clear()
        self.frame_is_bad = True
        self.in_jpeg_frame = False
        self.cur_image.clear()
        self.expected_seq = (pkt_id + 1) & 0xFFFF
        self._process_ordered_payload(payload)

    def _drain_contiguous_reorder_buf(self):
        while self.expected_seq in self.reorder_buf:
            _, payload = self.reorder_buf.pop(self.expected_seq)
            self._process_ordered_payload(payload)
            self.expected_seq = (self.expected_seq + 1) & 0xFFFF

    def _skip_missing_gap(self):
        if not self.reorder_buf or self.expected_seq is None:
            return
        best_seq = min(self.reorder_buf.keys(), key=lambda s: (s - self.expected_seq) & 0xFFFF)
        if best_seq != self.expected_seq:
            self.frame_is_bad = True
        self.expected_seq = best_seq
        self._drain_contiguous_reorder_buf()

    def _process_ordered_payload(self, payload: bytes):
        m_hdr = payload[:4]
        if m_hdr == FRAME_HEADER_MAGIC:
            if len(payload) >= 5 and payload[4] == 3:  # STREAM_TYPE_JPEG
                self._emit_current_frame_if_valid()
                self.in_jpeg_frame = True
                self.frame_is_bad = False
                self.cur_image.clear()
                if len(payload) > 32:
                    chunk = payload[32:]
                    self.cur_image.extend(chunk)
                    if len(self.cur_image) > 1200 and b"\xff\xd9" in chunk:
                        self._emit_current_frame_if_valid()
            else:
                # Single-packet audio/metadata chunk: decode audio WITHOUT resetting self.in_jpeg_frame!
                try:
                    self._handle_non_jpeg_packet(payload, source="stream1")
                except Exception:
                    pass
                return
        elif payload[:3] == JPEG_SOI_MAGIC:
            self._emit_current_frame_if_valid()
            self.in_jpeg_frame = True
            self.frame_is_bad = False
            self.cur_image = bytearray(payload)
            if len(self.cur_image) > 1200 and b"\xff\xd9" in payload:
                self._emit_current_frame_if_valid()
        else:
            if self.in_jpeg_frame and not self.frame_is_bad:
                scan_start = max(0, len(self.cur_image) - 1)
                self.cur_image.extend(payload)
                if len(self.cur_image) > 1200 and self.cur_image.find(b"\xff\xd9", scan_start) != -1:
                    self._emit_current_frame_if_valid()
                elif len(self.cur_image) > 450000:
                    # Safety cap against runaway buffer if EOI marker was lost
                    self.cur_image.clear()
                    self.in_jpeg_frame = False

    def _handle_audio_stream_drw(self, data: bytes):
        """Handle optional dedicated audio DRW stream_id == 2 without touching JPEG frame state."""
        try:
            pkt_len = struct.unpack(">H", data[2:4])[0]
            if pkt_len < 8 or len(data) < 8:
                return
            payload = data[8:4 + pkt_len]
            if not payload:
                return
            if payload[:4] == FRAME_HEADER_MAGIC:
                self._handle_non_jpeg_packet(payload, source="stream2")
            else:
                if ("stream2", -1) not in self._logged_non_jpeg_types:
                    self._logged_non_jpeg_types.add(("stream2", -1))
                    safe_print(
                        f"🔊 [{self.worker.name}] Observed stream2 packet (no magic, len={len(payload)}): "
                        f"hdr={payload[:32].hex()}"
                    )
                if 16 <= len(payload) <= 4096 and payload[:2] != b"\xff\xd8":
                    pcm16 = decode_g711_alaw(payload)
                    self._on_decoded_audio(pcm16, "G.711a(stream2)", len(payload))
        except Exception:
            pass

    def _handle_non_jpeg_packet(self, payload: bytes, source: str = "stream1"):
        """
        Inspect and decode non-JPEG packets arriving under FRAME_HEADER_MAGIC (payload[4] != 3).
        NEVER modifies JPEG frame assembly state (self.in_jpeg_frame / self.cur_image).
        """
        stream_type = payload[4] if len(payload) > 4 else -1
        key = (source, stream_type)
        if key not in self._logged_non_jpeg_types:
            self._logged_non_jpeg_types.add(key)
            safe_print(
                f"🔊 [{self.worker.name}] Observed non-JPEG stream ({source}, type={stream_type}, "
                f"len={len(payload)}): hdr={payload[:32].hex()}"
            )

        if len(payload) <= 32:
            return

        # Extract exact payload length from 32-byte PPPP frame header (offset 16..20 LE uint32, e.g. 0x03c0 = 960)
        body_max = len(payload) - 32
        frame_len = struct.unpack_from("<I", payload, 16)[0] if len(payload) >= 20 else 0
        if 16 <= frame_len <= body_max:
            raw = payload[32:32 + frame_len]
        else:
            alt_len = struct.unpack_from("<I", payload, 12)[0] if len(payload) >= 16 else 0
            if 16 <= alt_len <= body_max:
                raw = payload[32:32 + alt_len]
            else:
                raw = payload[32:]

        # Guard against tiny metadata, huge non-audio blobs, JPEG, or H.264 NAL units
        if len(raw) < 16 or len(raw) > 4096:
            return
        if raw[:2] == b"\xff\xd8" or raw[:4] == b"\x00\x00\x00\x01" or raw[:3] == b"\x00\x00\x01":
            return

        # Map A9 / YsxLite / PPPP audio stream types (verified live: type=6 is 8kHz G.711 A-law)
        if stream_type == 6:
            pcm16 = decode_g711_alaw(raw)
            codec_name = "G.711a"
        elif stream_type == 7:
            pcm16 = decode_g711_ulaw(raw)
            codec_name = "G.711u"
        elif stream_type in (8, 0xAA):
            pcm16, self._adpcm_pred, self._adpcm_index = decode_ima_adpcm(
                raw, self._adpcm_pred, self._adpcm_index
            )
            codec_name = "IMA-ADPCM"
        elif stream_type == 10:
            pcm16 = bytes(raw[: len(raw) - (len(raw) % 2)])
            codec_name = "PCM16"
        else:
            # Default fallback for other audio stream types on YsxLite/A9 clones: G.711 A-law
            pcm16 = decode_g711_alaw(raw)
            codec_name = f"G.711a(type={stream_type})"

        if pcm16:
            self._on_decoded_audio(pcm16, codec_name, len(raw))

    def _on_decoded_audio(self, pcm16: bytes, codec_name: str, raw_len: int):
        if not pcm16:
            return
        self.audio_available = True
        self.audio_codec_name = codec_name
        self.audio_last_rx_time = time.monotonic()
        if not self._audio_detected_logged:
            self._audio_detected_logged = True
            safe_print(
                f"🎤 [{self.worker.name}] Audio stream active ({codec_name}, {raw_len}B -> {len(pcm16)}B PCM16 @ 8kHz)"
            )
        self.worker.on_audio_pcm(time.time(), pcm16)

    def _emit_current_frame_if_valid(self):
        if self.in_jpeg_frame and not self.frame_is_bad and len(self.cur_image) > 1200:
            soi = self.cur_image.find(b"\xff\xd8")
            eoi = self.cur_image.rfind(b"\xff\xd9")
            if soi != -1 and eoi != -1 and eoi > soi + 800:
                jpg_bytes = bytes(self.cur_image[soi:eoi + 2])
                self.frame_queue.append(jpg_bytes)
                self.last_frame_time = time.monotonic()
                self.frame_event.set()
        self.cur_image.clear()
        self.in_jpeg_frame = False
        self.frame_is_bad = False

    def poll_frame(self, timeout: float = 0.20):
        if not self.frame_queue:
            self.frame_event.wait(timeout=timeout)
        self.frame_event.clear()

        # Always decode the newest frame first so worker never lags behind
        while self.frame_queue:
            jpg_bytes = self.frame_queue.pop()
            self.frame_queue.clear()
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
        return None

    def close(self, send_close_pkt: bool = True):
        with self.lock:
            was_running = self.running
            sock = self.sock
            addr = self.addr
            rx_thread = self.rx_thread

            self.running = False
            self.sock = None
            self.rx_thread = None
            self.logged_in = False
            self.unacked.clear()
            self.audio_available = False
            self.audio_codec_name = ""
            self.audio_last_rx_time = 0.0

        # Release self.lock strictly BEFORE sleeping or joining rx_thread to prevent deadlocks
        if send_close_pkt and was_running and sock and addr:
            close_pkt = build_close()
            for _ in range(3):
                try:
                    sock.sendto(close_pkt, addr)
                except Exception:
                    pass
                time.sleep(0.02)

        if rx_thread and rx_thread.is_alive() and threading.current_thread() is not rx_thread:
            rx_thread.join(timeout=0.3)

        if sock:
            try:
                sock.close()
            except Exception:
                pass
        self.frame_event.set()


# ================= Legacy HTTP MJPEG Stream =================
class DirectMJPEGStream:
    MAX_BUF_BYTES = 512 * 1024

    def __init__(self, url, timeout=10.0):
        self.url = url
        self.timeout = timeout
        self.resp = None
        self.buf = bytearray()
        self._opened = False
        try:
            req = urllib.request.Request(self.url, headers={"User-Agent": "Mozilla/5.0"})
            self.resp = urllib.request.urlopen(req, timeout=self.timeout)
            self._opened = True
        except Exception:
            self.release()

    def isOpened(self):
        return self._opened and (self.resp is not None)

    def read(self):
        if not self.isOpened():
            return False, None
        try:
            while True:
                start = self.buf.find(b"\xff\xd8")
                if start != -1:
                    if start > 0:
                        del self.buf[:start]
                    end = self.buf.find(b"\xff\xd9", 2)
                    if end != -1:
                        jpg = bytes(self.buf[:end + 2])
                        del self.buf[:end + 2]
                        if len(jpg) >= 1200:
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                return True, frame
                        continue
                if len(self.buf) > self.MAX_BUF_BYTES:
                    self.buf.clear()
                chunk = self.resp.read(4096)
                if not chunk:
                    self.release()
                    return False, None
                self.buf.extend(chunk)
                if len(self.buf) > self.MAX_BUF_BYTES:
                    self.buf.clear()
        except Exception:
            self.release()
            return False, None

    def release(self):
        self._opened = False
        if self.resp:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None
        self.buf.clear()
