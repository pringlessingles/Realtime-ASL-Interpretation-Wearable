# ESP32-P4 OV5647 Camera Firmware

This firmware targets the **Waveshare ESP32-P4-WIFI6** with an **OV5647
MIPI-CSI camera**. H.264 over TCP to the Jetson is enabled by default for the demo.
Browser H.264 and MJPEG remain alternate build modes.

## Jetson demo configuration (default)

The checked-in defaults select **Send H.264 over TCP to Jetson** with:

- Wi-Fi SSID `ASLHotspot`, password `YourStrongPassphrase`
- Jetson `10.42.0.1:5000`
- Native OV5647 capture at **1920x1080**, with a **15 FPS** capture output target and no resize
- **GPIO2** as the active-low input for the external stream button
- Manual startup with the stream idle after Wi-Fi connects

Power the board off, then wire a normally open momentary switch between the
header pin labeled `2` and `GND`. The firmware enables GPIO2's internal pull-up.
The onboard BOOT button is used to enter the bootloader.
[Waveshare board schematic, page 2](https://files.waveshare.com/wiki/ESP32-P4-WIFI6/ESP32-P4-WIFI6-datasheet.pdf#page=2)

Run `jetson-code/main.py` from `new-model-training` on the Jetson with
`INFER_ON_CONNECT` unset. After Wi-Fi connects and the firmware prints `ready`,
the external button cycles through three states.

1. **Positioning** starts video streaming with the Jetson model off.
2. **Translating** turns the model on over the same TCP connection.
3. **Idle** closes the connection so the Jetson can send recognized words to
   Ollama. The next press starts positioning again.

Once streaming starts, expect `connected to Jetson at 10.42.0.1:5000` and
`stats:` lines every five seconds. Approximately 15 FPS is the demo throughput
target. Measured throughput depends on the hardware and network.

The sensor stays in its native 1080p30 mode. The video driver delivers every
other frame, so encoding and streaming run at 15 FPS. The Jetson defaults to
`FRAME_STRIDE=1` to use every delivered frame and match the model's 15 FPS training.

Existing local `sdkconfig` values override defaults. Before rebuilding an
existing checkout, set **Stream button GPIO** to **2** in
`idf.py menuconfig` and check the streaming mode, network settings, and
resolution.

## Browser H.264 mode

The camera's native YUV420 frames go directly to the P4 hardware H.264 encoder.
The ESP packages the resulting H.264 access units as fragmented MP4 and serves
them over HTTP. Its embedded browser player uses MediaSource and a video element:

    http://<esp32-ip>/

No Jetson, cloud service, browser extension, or WebCodecs/HTTPS setup is needed.
Use a browser with H.264-in-MP4 MediaSource support, such as a supported desktop
Chrome/Edge build. The player checks the exact codec from the encoder's SPS and
shows an error if the browser cannot decode it. It uses no CDN assets.

The defaults are native **1920x1080**, a **15 FPS** capture output target, **4 Mbps**
H.264 target bitrate, three camera buffers, two encoded buffers, and a 32 KiB
TCP send buffer. Actual sent/displayed FPS still depends on Wi-Fi and decoding.
There is no CPU resize or JPEG re-encoding. The MJPEG width/height settings are
ignored in this mode; changing the sensor's native mode changes H.264 resolution.

Click **Start**/**Stop** to control playback. One browser viewer is supported at
a time; stop/close the current player before opening another. The HTTP server
handles the long-lived stream synchronously, so other requests can wait while
it is active. Stopping/reconnecting starts a fresh encoder and IDR sequence.
Encoded dependent frames are not dropped during a session. The browser bounds
its playback buffer and catches up to the live edge if it falls behind.

While streaming, serial logs print `H264 stats` every five seconds: encoded/sent
frame counts, measured sent FPS and bitrate, encode/mux/send times, frame age,
and queue depth. The page also shows browser playback statistics when available.
These measurements are separate from the configured camera FPS. `/stream.mp4`
is the continuous fragmented-MP4 endpoint consumed by the player.

Both browser modes keep Wi-Fi modem sleep disabled (higher power consumption)
and enable TCP_NODELAY. Keep the board and browser on the same trusted LAN.
The HTTP endpoint has no authentication or encryption; do not expose it publicly.

## Browser MJPEG fallback

The MJPEG firmware captures RGB565 frames at the sensor's native 1920x1080,
resizes them to 1280x720 on the P4, JPEG-encodes them with the hardware JPEG
encoder, and serves an HTTP MJPEG stream:

    http://<esp32-ip>/
    http://<esp32-ip>/stream

Connect the ESP32-P4 and your laptop/phone to the same Wi-Fi network. The IP
address and browser URL are printed by `idf.py monitor` after boot.

## Requirements

- ESP-IDF 5.4 or newer
- Waveshare ESP32-P4-WIFI6
- OV5647 connected to the board's MIPI-CSI connector
- Network access during the first build so the ESP-IDF component manager can
  fetch the pinned esp_video package and its example initialization component

## Configure

    cd esp32-p4
    idf.py set-target esp32p4
    idf.py menuconfig

Set these menu items:

1. **Example Connection Configuration**
   - Wi-Fi SSID and password (2.4 GHz).
2. **Camera Streaming Configuration**
   - Under **Streaming mode**, select **Send H.264 over TCP to Jetson** for the demo.
   - Set Jetson IP **10.42.0.1**, TCP port **5000**, button GPIO **2**,
     capture dimensions **1920x1080**, and capture frame rate **15**.
   - Enable **Start streaming automatically after Wi-Fi connects** to enter
     positioning at startup. The first press then enables translation.
   - For direct browser playback, select **Serve browser H.264 stream (native
     capture)** and adjust its HTTP port and H.264 settings if needed.
   - To restore MJPEG, select **Serve browser MJPEG stream**. Set **Frame width
     (MJPEG output / Jetson capture)** to **1280** and **Frame height (MJPEG
     output / Jetson capture)** to **720** for its resized 720p output.

The checked-in defaults already select the Waveshare board's ESP32-C6 over
4-bit SDIO, its GPIO wiring, 32 MB flash, 32 MB PSRAM at 200 MHz, the OV5647
MIPI-CSI sensor, the ISP pipeline, and the ESP32-P4 hardware video support.

The MJPEG fallback performance defaults are:

- 1920x1080 capture, resized to a 1280x720 MJPEG stream
- 15 FPS capture output configuration (measured stream FPS depends on throughput)
- JPEG quality 70
- Three camera buffers
- 32 KiB TCP send buffer (uses more RAM while sending)

Browser streaming disables Wi-Fi modem sleep, enables TCP_NODELAY, and sends
the MJPEG boundary and part header together to reduce transport delays.
Keeping Wi-Fi awake increases power use. At boot, the firmware logs the access
point's RSSI/channel; stream startup logs the configured TCP send buffer size.
The common 1920x1080-to-1280x720 resize uses a specialized 3:2 loop that keeps
the same center-sampled pixels and full field of view as the general resizer.

Existing `sdkconfig` settings take precedence over defaults. There is no need
to run `set-target` again when this project is already targeting `esp32p4`;
that command resets project configuration, including Wi-Fi credentials.

The camera's capture dimensions and the JPEG output dimensions are logged
separately. For 720p, expect `camera ready: 1920x1080 @ 15 fps` followed by
`MJPEG output: 1280x720`. The nearest-neighbor resize samples the entire image
without cropping, preserving the field of view when the aspect ratio matches.
Matching the output dimensions to capture dimensions bypasses resizing.

While a browser is streaming, `MJPEG stats` reports measured sent FPS,
average JPEG size, and average wait/resize/encode/send times every five
seconds. These are server throughput measurements, not browser display FPS.

The resize helper can also be checked on a computer with GCC, from `esp32-p4`:

    gcc -std=c11 -O2 -Wall -Wextra -Werror -I main main/rgb565_resize.c tests/test_rgb565_resize.c -o build/test_rgb565_resize.exe
    ./build/test_rgb565_resize.exe

## Build and flash

    idf.py build
    idf.py -p <PORT> flash monitor

In Jetson mode with manual startup, wait for the ESP32 to join Wi-Fi and print
`ready`, then press the external button to start positioning. In an alternate
browser mode, open the printed URL.

Open logs without flashing with `idf.py -p <PORT> monitor`; exit with Ctrl+].

## Host checks

With Python and GCC available, use these host checks for the button cycle,
START framing, reconnects, and encoder buffer handling.

    python tests/test_jetson_stream_control.py
    python tests/test_jetson_buffer_backpressure.py

The buffer test holds both encoder outputs to simulate a slow TCP receiver,
then checks that encoding waits, resumes after a buffer is requeued, and stops
cleanly. It also covers reconnect and failed buffer requeue behavior.

From `esp32-p4`, with GCC and Node.js available:

    gcc -std=c11 -O2 -Wall -Wextra -Werror -I main main/h264_mp4.c tests/test_h264_mp4.c -o build/test_h264_mp4.exe
    ./build/test_h264_mp4.exe
    node --test tests/test_h264_player.mjs

The MP4 checks cover Annex-B framing, SPS/PPS, init/fragment boxes, keyframe
flags, timestamps, and output-buffer bounds. The player checks cover its live
buffer policy and asynchronous append/cancellation behavior. A camera and a
flashed board are still required to measure end-to-end FPS.

## Jetson H.264 mode

The default sender is **Send H.264 over TCP to Jetson**
under **Camera Streaming Configuration -> Streaming mode**. Configure the Jetson
IP, TCP port, H.264 settings, and stream button. Use the sensor's native capture
dimensions (normally 1920x1080); this sender has no 720p resize stage.

That mode sends each access unit as:

    [4-byte big-endian payload length][H.264 access unit]

The sender uses the same framing for the 12-byte `ASLCTL START` control
payload. It sends START once per connection when translating, including after
a reconnect during translation.

## Jetson command

Run these commands from `jetson-code` on the `new-model-training` branch.

    unset INFER_ON_CONNECT
    PAYLOAD_FORMAT=h264 \
    MODEL_PATH=/absolute/path/to/models/action.h5 \
    python3 main.py

Set `PREVIEW_HTTP=1 PREVIEW_LANDMARKS=1 SENTENCE_LLM=1` for the viewer with
positioning landmarks and Ollama sentence generation.

## H.264 performance output

Every five seconds the ESP prints:

    stats: encoded=75 sent=75 fps=15.0 bitrate=3.92Mbps queue=0 age=2.1ms

The Jetson prints receive, decode, inference, queue, drop, and end-to-end
latency measurements separately. Use both lines when tuning:

- If ESP encoded FPS is low, investigate camera/ISP/encoder configuration.
- If ESP queue depth or buffer age rises, investigate Wi-Fi or TCP throughput.
- The sender reserves an encoder output buffer before capture/encoding and
  returns it after sending, so a slow receiver applies backpressure without
  exhausting the hardware encoder's queued buffers.
- If Jetson decode FPS matches receive FPS but inference FPS is low, the
  MediaPipe/model stage is the bottleneck.

## Important H.264 rule

Do not discard encoded P-frames to reduce latency. Decode every H.264 access
unit in order and drop only fully decoded RGB frames. The Jetson implementation
in this repository follows that rule.
