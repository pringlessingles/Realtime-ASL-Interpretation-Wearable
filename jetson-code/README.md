# Jetson Runtime for NARM ASL Glasses

This guide describes **`jetson-deploy`**, the branch used by the device. If reading this guide on `main`, switch to `jetson-deploy` before running the commands. The deployment checkout includes the matching ESP32-P4 sender, 36-word models, browser viewer, Ollama integration, and host services.

```bash
git fetch origin
git switch jetson-deploy
git pull --ff-only origin jetson-deploy
```

## Runtime overview

`main.py` receives length-prefixed H.264 over TCP, decodes with PyAV, extracts MediaPipe Pose + Hands landmarks, and runs a TensorFlow/Keras LSTM. Accepted labels are collected into a phrase. Stopping the ESP32 stream submits that phrase to local Ollama. A browser shows live video, landmarks, words, and the generated sentence, with optional browser speech.

The TCP protocol is a four-byte unsigned big-endian payload length followed by one complete H.264 access unit. The default listener is `0.0.0.0:5000`. Preview HTTP uses port `8000` when enabled.

| Component | Current deployment |
| --- | --- |
| Platform | Jetson Orin Nano Super, JetPack 6, Python 3.10 container |
| Container | `asl_infer`, host networking, repository mounted at `/workspace/group-project-team-narm` |
| TensorFlow | 2.15.1, with Keras 2.15 model exports |
| MediaPipe | 0.10.18, `mp.solutions.pose` and `mp.solutions.hands` |
| Supporting packages | NumPy 1.26.4, protobuf 4.25.9, OpenCV headless 4.10.0.84, PyAV 17.0.0 |
| Default checkpoint | `models/asl_36word_old/asl_36word_old.h5` |
| Sentence model | Ollama `llama3.2:3b` at `http://127.0.0.1:11434` |

To try GPU Pose and Hands on the current JetPack installation, follow the
[GPU landmark setup and comparison guide](GPU_SETUP.md). It covers the optional
dependencies, an on-device GPU check, live testing, boot selection and rollback.

## First-time container setup

Run these commands on the **Jetson host**. The project has used the following team-local image tag. Obtain the prepared image from the team or supply a compatible image available on your Jetson; the repository does not contain its Dockerfile or a public image registry location.

```bash
cd ~/group-project-team-narm
JETSON_IMAGE=tensorflow2:2.21.0-r36.4.tegra-aarch64-cu126-22.04-tensorflow2_2.21.0
docker image inspect "$JETSON_IMAGE"
docker run -it --name asl_infer --net=host \
  -v "$PWD:/workspace/group-project-team-narm" \
  "$JETSON_IMAGE" bash
```

Reuse an existing `asl_infer` container if it is already configured. The image tag describes the base image; the application package pins below select TensorFlow 2.15.1.

Run the following **inside the container**, using its Python 3.10 environment. The wheel index must supply compatible Linux aarch64 packages.

```bash
cd /workspace/group-project-team-narm/jetson-code
apt-get update
apt-get install -y libxcb1
export PIP_INDEX_URL=https://pypi.jetson-ai-lab.io/jp6/cu126
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install "matplotlib==3.10.8" --only-binary=:all:
python3 -m pip install -r requirements.txt
python3 -m pip install "mediapipe==0.10.18" --no-deps
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python3 -c "import tensorflow, mediapipe, cv2, av, numpy; print('Runtime imports passed')"
```

[requirements.txt](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/jetson-code/requirements.txt) keeps the package pins. Install MediaPipe separately in this order to avoid its dependency resolver replacing the compatible stack. Complete a first model startup while internet is available so required MediaPipe model assets are cached.

## ASLHotspot setup

Run this section on the **Jetson host, outside Docker**. The Jetson provides the Wi-Fi access point and DHCP service. The ESP32 camera sender and the viewing phone or laptop connect as clients. Provision Python packages and the Ollama model while internet access is available.

Create or reactivate the hotspot from the Jetson's local console or an Ethernet SSH connection. Switching the Wi-Fi adapter into access-point mode can disconnect a session using that adapter's existing Wi-Fi connection. Use Ethernet or a second adapter if the Jetson also needs an upstream internet connection during setup.

### 1. Identify the Wi-Fi adapter and existing profile

```bash
nmcli device status
nmcli -f NAME,TYPE,DEVICE connection show
read -r -p "Jetson Wi-Fi interface (for example wlan0): " ASL_WIFI_IFACE
nmcli -f WIFI-PROPERTIES.AP device show "$ASL_WIFI_IFACE"
```

Use the actual Wi-Fi interface from `device status`. The AP capability should show `yes`. If it shows `no`, check the adapter and its driver for access-point support. If `nmcli` is missing, install NetworkManager on the Jetson host. NetworkManager's shared mode also needs its DHCP/DNS helper, supplied by `dnsmasq-base` on the documented Ubuntu environment.

```bash
sudo apt-get update
sudo apt-get install -y network-manager dnsmasq-base
```

If a saved connection named `ASLHotspot` already exists, continue with step 2. For a first-time setup, create the profile once.

```bash
sudo nmcli connection add type wifi ifname "$ASL_WIFI_IFACE" \
  con-name ASLHotspot ssid ASLHotspot
```

### 2. Set the demo's network configuration

Apply these settings to the new or existing profile. The fixed address keeps the ESP32 destination and viewer URL consistent. `ipv4.method shared` enables client address assignment. Empty connection permissions make the saved profile available before a desktop user logs in.

```bash
sudo nmcli connection modify ASLHotspot \
  connection.interface-name "$ASL_WIFI_IFACE" \
  connection.permissions "" \
  connection.autoconnect yes \
  connection.autoconnect-priority 100 \
  802-11-wireless.ssid ASLHotspot \
  802-11-wireless.mode ap \
  802-11-wireless.band bg \
  802-11-wireless-security.key-mgmt wpa-psk \
  802-11-wireless-security.proto rsn \
  ipv4.method shared \
  ipv4.addresses 10.42.0.1/24 \
  ipv6.method disabled
```

Enter a WPA2 passphrase of 8-63 ASCII characters. The example reads it locally without echoing it in the terminal. Enter the same passphrase in the ESP32's local Wi-Fi configuration and on the viewing device.

```bash
read -r -s -p "ASLHotspot Wi-Fi password: " ASL_WIFI_PASSWORD
printf '\n'
sudo nmcli connection modify ASLHotspot \
  802-11-wireless-security.psk "$ASL_WIFI_PASSWORD" \
  802-11-wireless-security.psk-flags 0
unset ASL_WIFI_PASSWORD
sudo nmcli connection up ASLHotspot
```

The firmware's checked-in `YourStrongPassphrase` value is an example. Set your chosen passphrase under **Example Connection Configuration** in `idf.py menuconfig`, then rebuild and flash. Existing local `sdkconfig` values take precedence over `sdkconfig.defaults`.

### 3. Verify the hotspot and connect clients

```bash
nmcli connection show --active
ip -4 address show dev "$ASL_WIFI_IFACE"
nmcli -f 802-11-wireless.ssid,802-11-wireless.band,ipv4.method,ipv4.addresses,connection.autoconnect connection show ASLHotspot
```

Expected settings are SSID `ASLHotspot`, band `bg` (2.4 GHz), IPv4 method `shared`, and `10.42.0.1/24` on the Jetson's Wi-Fi interface. Clients receive their own addresses on `10.42.0.0/24`.

Configure these firmware values on the development computer, then flash the ESP32.

| Firmware menu setting | Value |
| --- | --- |
| Wi-Fi SSID | `ASLHotspot` |
| Wi-Fi password | The passphrase saved above |
| Jetson IP | `10.42.0.1` |
| Jetson TCP port | `5000` |
| Stream button GPIO | `2` |

Join `ASLHotspot` from the viewing device and keep that connection when it reports no internet access. Start `main.py` or the app service, then open [the local viewer](http://10.42.0.1:8000/). After the ESP32 connects to Wi-Fi, press GPIO2 to start its stream.

On the Jetson host, inspect client neighbors and application listeners.

```bash
ip neigh show dev "$ASL_WIFI_IFACE"
ss -ltnp 'sport = :5000 or sport = :8000'
```

Port 5000 should be listening while `main.py` runs. Port 8000 also listens when `PREVIEW_HTTP=1`. With the documented host-networked container, both listeners are reachable through the Jetson address. If a firewall is enabled, allow inbound TCP 5000 and 8000 on the hotspot interface from `10.42.0.0/24`, along with the DHCP/DNS traffic used by NetworkManager's shared connection.

### 4. Check startup after reboot

First verify manual hotspot and camera operation, then follow **Automatic startup and shutdown** below. The installer checks for the saved profile. The application service explicitly runs `nmcli connection up ASLHotspot` before starting inference, so the profile name must match exactly. A stored system-wide passphrase allows activation without an interactive password prompt.

After reboot, connect the viewer to `ASLHotspot` and inspect these on the Jetson host.

```bash
nmcli connection show --active
sudo systemctl status asl-infer.service --no-pager -l
sudo journalctl -u asl-infer.service -b --no-pager
```

| Symptom | Check |
| --- | --- |
| `ASLHotspot` is missing from the client Wi-Fi list | AP capability, actual interface name, radio state, active profile, and NetworkManager logs |
| ESP32 cannot join | Exact SSID/password, 2.4 GHz band, and the settings actually flashed from local `sdkconfig` |
| Client stays at an unassigned address | Shared IPv4 mode, `dnsmasq-base`, DHCP traffic, and NetworkManager logs |
| Hotspot uses another gateway address | Explicitly set `ipv4.addresses 10.42.0.1/24` and reactivate the profile |
| Viewer cannot connect | Client remains on ASLHotspot, app listener on port 8000, host networking, firewall, and viewer pairing |
| Network works manually but not at boot | Profile named exactly `ASLHotspot`, empty `connection.permissions`, stored passphrase, and app service logs |
| Phone reports no internet | Local-only operation is expected after provisioning; stay on the hotspot to use the viewer |

For NetworkManager errors, run `sudo journalctl -u NetworkManager -b --no-pager`. The application logs and ESP32 serial logs distinguish network connection failures from later inference failures.

Network configuration references are the [NetworkManager connection settings](https://networkmanager.pages.freedesktop.org/NetworkManager/NetworkManager/nm-settings-nmcli.html) and [nmcli command reference](https://networkmanager.pages.freedesktop.org/NetworkManager/NetworkManager/nmcli.html).

## Local Ollama

On the **Jetson host**, with Ollama installed, prepare the local sentence model.

```bash
sudo systemctl start ollama.service
ollama pull llama3.2:3b
curl http://127.0.0.1:11434/api/tags
```

Test actual generation inside the prepared container.

```bash
cd /workspace/group-project-team-narm/jetson-code
python3 gloss_to_sentence.py water want
```

The app logs successful preload and sentence generation separately. If the request fails or returns empty text, it falls back to the recognized labels. Generation is prompted to preserve the supplied meaning; evaluate generated sentences for fidelity as well as fluency.

## Manual startup

If the automatic app service is installed and running, stop it on the host before launching a manual instance.

```bash
sudo systemctl stop asl-infer.service
```

On the **Jetson host**, start the prepared container and open a shell.

```bash
docker start asl_infer
docker exec -it asl_infer bash
```

Inside the container, run the same settings used by the automatic launcher.

```bash
cd /workspace/group-project-team-narm/jetson-code
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
MODEL_PATH=/workspace/group-project-team-narm/jetson-code/models/asl_36word_old/asl_36word_old.h5 \
FRAME_STRIDE=1 QUALITY_GATE=0 REQUIRE_CURRENT_HAND=1 \
PREVIEW_HTTP=1 PREVIEW_PORT=8000 PREVIEW_LANDMARKS=1 \
SENTENCE_LLM=1 OLLAMA_HOST_URL=http://127.0.0.1:11434 \
python3 -u main.py
```

The receiver waits for camera frames before producing predictions. Open [the viewer](http://10.42.0.1:8000/) from a phone or laptop on the same network. Substitute the Jetson's actual IP if different. TCP port 5000 carries the camera stream.

The firmware starts idle after Wi-Fi readiness. The external GPIO2 button starts video and recognition with the first press. The second press closes the stream and submits the collected words to Ollama. The next press starts another session. The firmware's **Start streaming automatically after Wi-Fi connects** option changes the initial state if enabled.

The viewer pairs with one device at a time by default. A silent viewer releases the slot after the pairing idle timeout. Enable speech in the viewer to use that client's speech engine and audio output. Offline speech depends on the available client voice.

## Automatic startup and shutdown

Run installation on the **Jetson host**, after the saved hotspot, host-networked container, dependencies, and Ollama are working.

```bash
cd ~/group-project-team-narm/jetson-code/scripts
sudo bash install_demo_services.sh
sudo systemctl start asl-infer.service
sudo journalctl -u asl-infer.service -f
```

The installer enables application startup at boot and leaves the existing app session alone during installation. At startup, the service activates `ASLHotspot`, starts `asl_infer`, waits for Ollama's HTTP API, and runs `main.py` with the settings above. `Restart=no` means an app exit requires a manual start or reboot. Ctrl+C exits the log viewer while the service keeps running.

The optional J14 power-button listener is installed disabled. Follow the [service and J14 guide](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/jetson-code/scripts/README.md) for board-specific wiring, a dry-run button test, and enabling real shutdown. It is separate from the ESP32 stream button.

The host-side shutdown helper previews its command sequence by default.

```bash
sudo python3 /opt/asl/asl_runtime.py shutdown
```

To execute shutdown over a hotspot SSH session, use the detached helper documented in the service guide so it continues after the hotspot disconnects.

```bash
sudo systemd-run --unit=asl-demo-shutdown --collect /usr/bin/python3 /opt/asl/asl_runtime.py shutdown --execute
```

## Models and recognition settings

Keep `model_meta.json` beside its `.h5` file. `main.py` loads the model's actions, 258-feature layout, window, image size, MediaPipe settings, and acceptance settings. Environment variables override individual settings. The deployed default processes every delivered frame with `FRAME_STRIDE=1` because the camera stream targets 15 FPS; the metadata's stride 2 describes the original 30 FPS recordings.

| Model folder | Classes | Pose / Hands complexity | Confidence |
| --- | --- | --- | --- |
| `asl_36word_old` | 36 signs and `_idle` | 0 / 0 | 0.8 |
| `asl_36word_new` | 36 signs and `_idle` | 0 / 1 | 0.8 |
| `asl_32word_v3` | 32 signs and `_idle` | 0 / 0 | 0.7 |

Use `MODEL_PATH` to select a checkpoint. The default 36-word model uses a 30-frame window, 640 x 360 image input, eight agreeing predictions, and a minimum hand-presence fraction of 0.6. `REQUIRE_CURRENT_HAND=1` also requires a hand in the current frame. Low hand coverage or a failed current-hand check clears the agreement streak. Stream changes and decoded-frame gaps over one second reset recognition history.

Supported signs in the 36-word models are allergy, arm, back, bathroom, breathe, cant, chest, cold, cough, dizzy, doctor, dont_understand, eat, family, fever, head, help, hot, left, leg, medicine, need, no, pain, right, sick, stomach, strong, thank_you, throat, vomit, wait, want, water, worse, and yes. `_idle` produces no accepted word.

At a sustained 15 inference FPS, 30 frames cover about two seconds. At 8 FPS they cover about 3.75 seconds. Compare actual inference rate with the intended sampling rate when assessing recognition.

### Runtime options

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `models/asl_36word_old/asl_36word_old.h5` relative to this folder | Checkpoint and adjacent metadata |
| `HOST`, `PORT` | `0.0.0.0`, `5000` | Camera TCP listener |
| `PAYLOAD_FORMAT` | `h264` | Sender payload format |
| `FRAME_STRIDE` | `1` | Process every Nth decoded frame |
| `THRESHOLD`, `STABLE_N`, `MIN_HAND_FRAC`, `REPEAT_RESET` | Model metadata | Acceptance confidence, agreement count, hand coverage, and repeat release count |
| `FRAME_SIZE`, `MODEL_COMPLEXITY`, `HANDS_COMPLEXITY` | Model metadata | Image geometry and detector configuration |
| `PARALLEL_MEDIAPIPE` | `1` | Run legacy Pose and Hands concurrently |
| `PIPELINE_LSTM` | `1` | Track the next frame while classifying the previous one. Set to 0 for serial processing. |
| `STRICT_CONFIDENCE` | `0` | Require threshold confidence throughout the agreement streak when enabled |
| `QUALITY_GATE`, `REQUIRE_CURRENT_HAND` | `0`, `1` | Full framing-quality check and basic current-hand check |
| `INFER_MAX_GAP_SEC` | `1.0` | Processed decoded-frame gap that resets tracking/history |
| `PAYLOAD_QUEUE_SIZE`, `DECODED_QUEUE_SIZE` | `64`, `2` | Compressed and decoded queue capacities |
| `TCP_IDLE_TIMEOUT_SEC` | `10` | Receive stall timeout |
| `STATS_INTERVAL_SEC` | `5` | Statistics interval |
| `PREVIEW_HTTP`, `PREVIEW_PORT` | `0`, `8000` | Enable the web viewer and select its port |
| `PREVIEW_FPS`, `PREVIEW_WIDTH`, `PREVIEW_JPEG_QUALITY` | `15`, `640`, `75` | Preview refresh cap, width, and JPEG quality |
| `PREVIEW_LANDMARKS`, `PREVIEW_LANDMARK_MAX_AGE_MS` | `1`, `250` | Overlay visibility and maximum source-frame age |
| `PREVIEW_MAX_SENTENCE` | `12` | Recent labels retained per phrase |
| `PREVIEW_PAIRING`, `PAIRING_IDLE_SEC` | `1`, `30` | One-device viewer lock and idle release |
| `PREVIEW_HTTPS`, `PREVIEW_HTTPS_HOST` | `0`, `10.42.0.1` | Optional self-signed HTTPS viewer |
| `H264_THREAD_TYPE`, `H264_THREADS` | `SLICE`, `2` | PyAV decode threading |
| `SENTENCE_LLM` | `1` | Generate English after stream stop; disabled mode joins labels |
| `OLLAMA_HOST_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX` | `http://127.0.0.1:11434`, `llama3.2:3b`, `2048` | Sentence-generation endpoint, model, and context size |

These are standalone `main.py` defaults. The automatic launcher explicitly enables preview and landmarks through its `APP_ENV` settings. To persist changes for the boot service, update `jetson-code/scripts/asl_runtime.py` and rerun the installer so `/opt/asl/asl_runtime.py` receives the change. Shell variables alone do not replace that launcher's settings.

## Diagnostics and verification

The application prints startup configuration, `[gloss]` accepted labels, `[stats]` throughput and drops, and `[timing]` per-stage processing time. Compare accepted labels with the intended signing before evaluating generated English.

For a 15 FPS test, look at several consecutive reports during continuous signing. In
`interval(decoded_drops=3,no_hands=4/72)`, the inference queue lost three frames and
the detector found no hands on four of the 72 processed frames in that reporting period.
Hands at rest or outside the picture also count. The earlier `drops(...)` and
`infer_errors` counters are cumulative. The Jetson can only count incoming payloads
and local losses. Compare `rx` with the ESP32 serial log to investigate sender stalls.

The timing fields are averages in milliseconds. `payload_wait` measures time in the
compressed queue, `decode_rgb` includes color conversion, and `shared_resize` is the
single resize used when preview and classifier geometry match. `decoded_wait` measures
delay before tracking starts. `receive_to_result` measures elapsed time from receiving
a complete payload to completing classification or a gating decision. It excludes
camera capture, wireless delivery and browser rendering. The stages can overlap, and
`lstm` only includes windows that qualified for inference.

| Symptom | Check |
| --- | --- |
| No frames | ESP32 ready state, GPIO2 start press, SSID, receiver IP, port, sender mode, and TCP logs |
| Decode near 15 FPS but lower inference FPS | MediaPipe/LSTM timings, decoded-drop increases, preview overhead, and other Jetson workload |
| Overlay disappears while video continues | Results expire at 250 ms from source decode time; this display policy is separate from detector success |
| Hands disappear or `No hands detected` appears | Framing, focus, lighting, occlusion, and current-hand acceptance |
| Correct candidate rarely accepted | Confidence threshold, agreement streak, hand checks, and actual sampling rate |
| Repeated identical words disappear | Classifier repeat suppression and consecutive-word deduplication in phrase storage |
| No sentence after stop | `[sentence] sending` log, Ollama model availability, preload/generation errors, and API reachability |
| Viewer says the device is in use | Existing paired device and pairing idle timeout |
| Import or model-shape error | Pinned packages, 258-feature checkpoint, window, action order, and matching metadata |

The browser headline shows guesses only above 80% confidence, even when another checkpoint accepts at a lower threshold. Compare laptop **Last accepted**, console `[gloss]`, and stored words consistently. A longer overlay timeout affects the display; it does not restore missing model features.

### Camera-only preview

Inside the prepared container, stop `main.py` first so the TCP port is available.

```bash
cd /workspace/group-project-team-narm/jetson-code
python3 standalone_preview.py --tcp-port 5000 --http-port 8000
```

### Unit and host tests

Run from the deployment repository root in an environment with NumPy and OpenCV.

```bash
python3 -B -m unittest discover -s jetson-code/tests -v
python3 -B -m unittest discover -s esp32-p4/tests -p 'test_jetson*.py' -v
node --test esp32-p4/tests/test_h264_player.mjs
```

Tests use doubles for inference logic. PyAV decoder checks require PyAV and an available H.264 fixture encoder. Firmware host harnesses require GCC. Install those dependencies for the corresponding checks; review skipped tests in the output. Live model accuracy and hardware throughput require a signing session or a controlled recording test.

## Laptop testing and benchmark recordings

The full Windows setup and benchmark dependencies are included on `main` after consolidation of `new-model-training`. Use a separate clone to keep the deployed checkout available.

```powershell
git clone --branch main https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable.git group-project-team-narm-training
cd group-project-team-narm-training
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\jetson-code\requirements-local.txt
.\.venv\Scripts\python.exe .\jetson-code\live_local.py --check
.\.venv\Scripts\python.exe .\jetson-code\live_local.py
```

The `main` webcam script defaults to `asl_32word_test3`, while `jetson-deploy` defaults to `asl_36word_old`. Select the same model and companion metadata when comparing PC and Jetson behavior. `--check` loads the model and runs synthetic inference. Omit it to open the webcam and evaluate live recognition.

The deployment branch also contains `live_local.py`, with the deployed model default and optional `--words cant eat need pain` trial scoring. Running it requires a Python 3.10/3.11 environment with GUI-capable OpenCV and compatible TensorFlow/MediaPipe dependencies. The container's headless OpenCV is intended for the browser workflow.

For recording and scoring benchmark clips, follow the [benchmark guide](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/main/docs/ASL_Benchmark.md). The deployment [TCP replay tool](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/jetson-code/tools/pc_replay.py) can stream existing training clips at 15 FPS and requires PyAV, GUI-independent OpenCV, and access to the recording/split files referenced by its `--split` option.
