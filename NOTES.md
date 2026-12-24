# Empirical Notes — A9 / YsxLite PPPP Cameras (`hlidac_a9`)

This file records hardware/firmware quirks and implementation details observed during live testing with real A9 / YsxLite Wi-Fi cameras.

## 1. Per-Camera Quality (`CTRL_VIDEO_PARAM_SET`: `0 / 1 / 2`)
- On tested A9 cameras, changing Quality (`0`, `1`, `2`) via `CTRL_VIDEO_PARAM_SET` (`0x1830`) did **not** change pixel dimensions.
- Switching `0 -> 1` caused a noticeable framerate drop, while switching `1 -> 2` restored framerate.
- Likely behavior: the parameter adjusts JPEG compression / bitrate targets differently depending on firmware revision rather than changing sensor resolution. Kept configurable per camera (and globally via `res 0|1|2`).

## 2. Audio Streams, Codecs & Recording Sidecars
- **Transport streams handled (`pppp_protocol.py`)**:
  - **Muxed `stream1` (`stream_id == 1`)**: Non-JPEG packets beginning with `FRAME_HEADER_MAGIC` (`55 aa 15 a8`) where `stream_type` (`payload[4]`) is not `3`. These are decoded inline **without** interrupting or resetting an in-progress multi-packet JPEG video frame.
  - **Dedicated `stream2` (`stream_id == 2`)**: Optional separate audio DRW stream, supported both with a 32-byte `FRAME_HEADER_MAGIC` header and as raw audio payloads (decoded as G.711 A-law).
- **Live packet capture (`stream1`, `type=6`, `len=992`)**:
  ```
  Observed non-JPEG stream (stream1, type=6, len=992):
  hdr=55aa15a8 06 02 00 00 00 00 00 00 00 00 00 00 c0 03 00 00 06 06 8a 06 07 07 07 07 00 00 00 00
  ```
  - Bytes `0..3`: `55 aa 15 a8` (`FRAME_HEADER_MAGIC`)
  - Byte `4`: `0x06` (`stream_type = 6`)
  - Bytes `16..19`: `c0 03 00 00` = `0x03c0` = **960 bytes** little-endian payload length (`32 + 960 = 992` bytes total; falls back to offset `12..16` or remainder if out of range)
  - Payload (`payload[32:32+960]`): **8 kHz mono G.711 A-law** (960 bytes = 120 ms per packet), matching David Ventura's `cam-reverse` spec.
- **Implemented decoders (all output 8 kHz mono 16-bit signed LE PCM)**:
  - `stream_type == 6` (and default fallback for other audio types / raw `stream2`): **G.711 A-law** (`decode_g711_alaw`)
  - `stream_type == 7`: **G.711 µ-law** (`decode_g711_ulaw`)
  - `stream_type in (8, 0xAA)`: **IMA-ADPCM** (`decode_ima_adpcm`, auto-detecting optional 4-byte `(predictor_i16, step_index_u8, 0x00)` block headers)
  - `stream_type == 10`: **Raw PCM16** (16-bit LE)
- **Live playback & recording pipeline**:
  - **Live dashboard audio**: `/audio/<cam>` streams an endless 8 kHz mono 16-bit RIFF/WAVE PCM stream to the browser's Web Audio API.
  - **Recorded clips**: When audio packets are present, `AsyncVideoRecorder` writes a companion 8 kHz mono 16-bit **`.wav` sidecar** (seeded from the pre-record audio ring buffer) alongside the `.mp4` recording.
  - **MP4 transcoding**: After closing a clip, `transcode_to_h264()` transcodes the OpenCV `mp4v` file to browser/Discord-compatible H.264 (`yuv420p` + `+faststart`) with **`-an`** (silent video track). The `.wav` sidecar remains intact on disk, and both `.mp4` and `.wav` files are counted and pruned together by per-camera `enforce_dir_quota()`.

## 3. OpenCV / `libjpeg` Stderr Noise & Log Persistence
- Under minor UDP packet loss, `cv2.imdecode()` invokes C-level `libjpeg`, which writes `Corrupt JPEG data: N extraneous bytes before marker 0xd9` directly to OS file descriptor `2` (`stderr`), bypassing Python's `sys.stderr`.
- **POSIX-only `fd 2` filter**: `install_stderr_filter()` in `config.py` redirects OS file descriptor `2` through a background pipe reader on POSIX systems (Linux/macOS) and is a safe **no-op on Windows**.
- **`essential` vs `verbose` gating**:
  - In `essential` mode (default), console display respects `suppress_jpeg_stderr` (hides `libjpeg` extraneous-bytes noise) and `suppress_routine_chatter` (hides 15s status summaries and routine verbose messages). Both toggles can be changed from the Config/Console modal gear menu or `config.dat`.
  - In `verbose` mode (`log verbose`), all display filters are bypassed and everything is shown on the console.
- **Complete disk logging**: Regardless of `essential`/`verbose` console filters, every `safe_print()` message and every unfiltered `fd 2` `[STDERR]` line is always appended to rotating **`.logs/hlidac.log`** (`RotatingFileHandler`: 10 MB per file, up to 10 backups ≈ 100 MB cap).
