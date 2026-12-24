import os
import time
import threading
import traceback
import cv2

try:
    cv2.setLogLevel(0)
except Exception:
    pass

from config import (
    CAMERA_IP,
    SEND_STARTUP_TEST_ALERT,
    GLOBAL_WORKERS,
    WORKERS_BY_CAM_ID,
    WORKERS_BY_IP,
    workers_lock,
    load_config_dat,
    prune_config_backups,
    get_discovery_mode,
    install_stderr_filter,
    safe_print,
)
from pppp_protocol import udp_discovery_broadcaster
from worker import CameraWorker
from dashboard import start_dashboard_server, console_command_listener
from notifications import post_to_discord, wait_for_pending_deliveries

SHUTDOWN_TIMEOUT_SEC = 10.0


def main():
    safe_print("=" * 78)
    safe_print("Starting Hlidac v2 Pure-Python PPPP Surveillance Pipeline...")
    safe_print("=" * 78)

    cfg = load_config_dat()
    prune_config_backups()
    install_stderr_filter()

    if not cfg.get("cameras") and get_discovery_mode() == "quiet":
        safe_print(
            "💡 [Config] No cameras configured and discovery is QUIET. "
            "Run 'mode auto' to discover cameras on your LAN, or copy config.example.dat to config.dat."
        )

    if SEND_STARTUP_TEST_ALERT:
        post_to_discord(
            f"✅ **[SYSTEM] Hlidac v2 Started** (Mode: `{get_discovery_mode().upper()}`, config.dat loaded)."
        )

    stop_event = threading.Event()
    discovery_thread = None
    dashboard_server = None
    workers = []

    try:
        for cam_conf in cfg.get("cameras", []):
            if not cam_conf.get("is_node", True) and not CAMERA_IP:
                continue

            worker = CameraWorker(cam_conf, stop_event)
            with workers_lock:
                GLOBAL_WORKERS[worker.name] = worker
                if worker.cam_id and worker.cam_id != "AUTO":
                    WORKERS_BY_CAM_ID[worker.cam_id] = worker
                if worker.saved_ip:
                    WORKERS_BY_IP[worker.saved_ip] = worker
            workers.append(worker)
            worker.start()

        discovery_thread = threading.Thread(
            target=udp_discovery_broadcaster,
            args=(stop_event, CameraWorker),
            name="pppp-discovery",
            daemon=True,
        )
        discovery_thread.start()

        dashboard_server = start_dashboard_server()

        safe_print("=" * 78)
        safe_print("CONSOLE COMMANDS: status | mode quiet | mode auto | res 0|1|2 | <number> to reboot")
        for idx, w in enumerate(workers):
            safe_print(f"  [{idx+1}] {w.name} (ID: {w.cam_id}, SavedIP: {w.saved_ip}, Mode: {w.mode})")
        safe_print("=" * 78)

        threading.Thread(
            target=console_command_listener,
            args=(stop_event,),
            name="console-listener",
            daemon=True,
        ).start()

        while not stop_event.wait(15.0):
            with workers_lock:
                workers_snapshot = list(GLOBAL_WORKERS.values())
            status_parts = [
                f"{w.name}:{w.current_state}({w.processed_fps:.1f}fps,Br:{w.current_brightness:.0f})"
                for w in workers_snapshot
                if not w.is_ignored_or_disabled()
            ]
            safe_print(
                "📊 Status:",
                " | ".join(status_parts) if status_parts else "All cameras ignored/idle",
                verbose=True,
            )
    except KeyboardInterrupt:
        safe_print("🛑 Shutdown requested (Ctrl+C)...")
    except Exception:
        safe_print(f"❌ Unexpected error in main loop:\n{traceback.format_exc().rstrip()}")
    finally:
        stop_event.set()
        shutdown_deadline = time.monotonic() + SHUTDOWN_TIMEOUT_SEC

        if dashboard_server is not None:
            try:
                dashboard_server.shutdown()
            except Exception:
                pass
            try:
                dashboard_server.server_close()
            except Exception:
                pass

        if discovery_thread is not None and discovery_thread.is_alive():
            discovery_thread.join(timeout=min(1.5, max(0.0, shutdown_deadline - time.monotonic())))

        with workers_lock:
            active_workers = list(GLOBAL_WORKERS.values())

        for w in active_workers:
            w.close_recording()

        for w in active_workers:
            rem = max(0.0, min(1.5, shutdown_deadline - time.monotonic()))
            w.join(timeout=rem)

        for w in active_workers:
            w.close_recording()
            w.recorder.begin_shutdown()

        stuck_threads = []
        if discovery_thread is not None and discovery_thread.is_alive():
            stuck_threads.append(discovery_thread)
        for w in active_workers:
            if w.is_alive():
                stuck_threads.append(w)
            rem = max(0.0, shutdown_deadline - time.monotonic())
            stuck_threads.extend(w.recorder.wait_finished(timeout=rem))

        rem = max(0.0, shutdown_deadline - time.monotonic())
        stuck_threads.extend(wait_for_pending_deliveries(timeout=rem))

        if stuck_threads:
            names = ", ".join(t.name for t in stuck_threads)
            safe_print(
                f"⚠️ Shutdown timed out after {SHUTDOWN_TIMEOUT_SEC:.0f}s with stuck thread(s) ({names}); forcing exit."
            )
            os._exit(0)

        safe_print("Shutdown complete.")


if __name__ == "__main__":
    main()
