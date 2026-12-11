# NARM - Offline ASL Recognition Glasses

CMPE 195B, Senior Design Project II, San Jose State University, Fall 2026

NARM is a wearable prototype that recognizes a supported vocabulary of ASL signs and generates short English sentences from the recognized labels. An OV5647 camera and ESP32-P4 send video over local Wi-Fi to a Jetson Orin Nano Super. Recognition and Ollama sentence generation run locally. A paired browser displays the video, recognized words, and generated sentence, with optional speech through the browser.

## Choose the branch

The complete project source, training workflow, recordings, models, and evaluation results are maintained on **`main`**. The device runs **[jetson-deploy](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/tree/jetson-deploy)**. Use that branch for the matching firmware, model, runtime, and startup services. This README describes that deployed workflow.

| Branch | Contents |
| --- | --- |
| `main` | Complete project source, training/evaluation tools, recordings, exported models, hardware designs, and documentation |
| `jetson-deploy` | Current ESP32-P4 and Jetson runtime, deployed models, web viewer, and boot/shutdown services |
| `new-model-training` | Development history for the training and evaluation work now merged into `main` |
| `demo-vids` | Earlier prototype demonstrations and supporting files |

For a fresh deployment checkout, run the following on the Jetson host and the firmware development computer.

```bash
git clone --branch jetson-deploy https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable.git group-project-team-narm
cd group-project-team-narm
```

For an existing deployment checkout, commit or move aside local changes before updating.

```bash
git fetch origin
git switch jetson-deploy
git pull --ff-only origin jetson-deploy
```

## Full project checkout and laptop test

Clone the default branch for the complete project, including the training recordings and evaluation tools. Install Git LFS before retrieving the MP4 assets.

```bash
git clone https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable.git group-project-team-narm
git -C group-project-team-narm lfs pull
```

The `main` webcam test uses `asl_32word_test3` by default. From the repository root in PowerShell, with Python 3.11 installed, run the following.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\jetson-code\requirements-local.txt
.\.venv\Scripts\python.exe .\jetson-code\live_local.py --check
.\.venv\Scripts\python.exe .\jetson-code\live_local.py
```

`--check` verifies model loading with synthetic inference. The final command opens the webcam. The Nano's `jetson-deploy` runtime uses its own deployment defaults, startup services, and matching firmware. Select that branch for the device setup below.

## System architecture

```mermaid
flowchart LR
    Camera[OV5647 camera] -->|MIPI-CSI| P4[ESP32-P4 H.264 encoder]
    P4 -->|ESP32-C6 Wi-Fi / TCP| Decode[Jetson PyAV decoder]
    Decode --> Features[MediaPipe Pose + Hands]
    Features --> Model[LSTM sign recognition]
    Model --> Words[Accepted sign labels]
    Words -->|Stream button stops session| LLM[Local Ollama sentence generation]
    Decode --> Viewer[Browser viewer]
    Words --> Viewer
    LLM --> Viewer
    Viewer --> Speech[Browser speech synthesis]
```

The encoder sends each H.264 access unit with a four-byte big-endian length prefix. Compressed frames are decoded in order. When inference falls behind, the Jetson discards older decoded RGB frames to keep processing recent video.

The ESP32 targets **1920 x 1080 at 15 FPS** with a **4 Mbps** H.264 target bitrate. MediaPipe uses a centered **640 x 360** image. The model receives a rolling window of **30 frames with 258 features per frame**. Runtime statistics report actual delivery and inference rates.

## Hardware and Software

- [Waveshare ESP32-P4-WIFI6 with its ESP32-C6 Wi-Fi coprocessor.](https://www.waveshare.com/esp32-p4-wifi6.htm?srsltid=AY6E9601flkAjXJLVgTWVIqIgifZlXTMJjqW-RMp_uVgL3vdpIYq1dgW)
- [OV5647 MIPI-CSI camera](https://a.co/d/0724GwOR) and a [normally open stream button](https://www.newegg.com/p/1W7-00WA-05N18?item=9SIC8C4M4F3152&utm_source=google&utm_medium=organic+shopping&utm_campaign=knc-googleadwords-_-built-in%20ovens-_-traditions%20(generic)-_-9SIC8C4M4F3152&source=region&negg_topt=0&srsltid=AYCX9vIi0wIJTlYj_l3r4kpo7TeV4_XfV1Gxw6rW9HcvGGC9y_vMvT2NVmY) connected between GPIO2 and GND.
- [Jetson Orin Nano Super](https://a.co/d/0hWyyVxG) with JetPack 6, a compatible Docker environment, and local Ollama.
- ESP-IDF 5.4 or newer for firmware development.
- Python 3.10 in the documented Jetson container, TensorFlow 2.15.1, MediaPipe 0.10.18, NumPy 1.26.4, OpenCV, and PyAV.
- A phone or laptop browser on the same local network for the viewer and optional speech.
- Jetson [power bank](https://www.amazon.com/dp/B0DB86W481?lv=shuf&channelId=500&plpRedirect=mhFallback) and [USB Type-C Female to DC Male adapter](https://a.co/d/03LnfVXr)

Initial tool installation, model downloads, and dependency provisioning require internet access. After provisioning, sign recognition and Ollama generation use the local network. Browser speech uses voices provided by the client device; offline availability depends on the installed voice.

## Set up and run

### 1. Prepare the Jetson

Follow the [Jetson setup guide](jetson-code/README.md) to prepare the `asl_infer` container, install the pinned dependencies, start Ollama, and run `main.py`. The guide covers manual startup and the automatic boot services.

The default deployed model is `asl_36word_old`, with **36 signs plus an idle class**. The `asl_36word_new` checkpoint is also included, with a different MediaPipe Hands configuration. Each model has companion metadata that supplies its vocabulary, input format, detector settings, and acceptance settings.

### 2. Set up ASLHotspot

The Jetson hosts the local Wi-Fi network. The ESP32 and viewing phone or laptop both join **ASLHotspot**. NetworkManager gives clients an address, while the Jetson keeps **10.42.0.1**. Complete the [first-time ASLHotspot setup](jetson-code/README.md#aslhotspot-setup) on the Jetson host before installing the boot services. It includes adapter checks, profile creation, password entry, and a fixed address.

| Setting | Value to match |
| --- | --- |
| Saved NetworkManager profile and Wi-Fi SSID | `ASLHotspot` |
| Wi-Fi band | 2.4 GHz |
| Jetson hotspot IPv4 address | `10.42.0.1/24` |
| ESP32 receiver destination | `10.42.0.1:5000` |
| Browser viewer | `http://10.42.0.1:8000/` |
| Wi-Fi password | The same locally chosen password on the hotspot, ESP32, and viewer |

For an existing configured hotspot, run these on the Jetson host, replacing `wlan0` with the adapter's actual interface name.

```bash
sudo nmcli connection up ASLHotspot
nmcli connection show --active
ip -4 address show dev wlan0
```

Check that the Wi-Fi interface has `10.42.0.1/24`. Join **ASLHotspot** from the viewing device and stay connected if it reports that the network has no internet. The local viewer and recognition work without an upstream internet connection after provisioning.

The automatic launcher activates the saved profile named `ASLHotspot` at boot. Its installer expects the profile to exist already. Keep the profile name and SSID aligned with these instructions, and configure the same password in the ESP32's local `menuconfig`. The Jetson hotspot setup runs on the host, outside Docker.

### 3. Build and flash the ESP32-P4

Use a configured ESP-IDF terminal on the development computer. For a fresh build directory, select the target before opening the configuration menu.

```bash
cd esp32-p4
idf.py set-target esp32p4
idf.py menuconfig
idf.py build
idf.py -p PORT flash monitor
```

Replace `PORT` with the board's serial port. Under **Example Connection Configuration**, set Wi-Fi credentials. Under **Camera Streaming Configuration**, select **Send H.264 over TCP to Jetson**, GPIO **2**, the Jetson address and port **5000**, capture dimensions **1920 x 1080**, and **15 FPS**. Keep automatic streaming disabled for the two-press demo workflow. Existing `sdkconfig` values override checked-in defaults.

The [firmware guide](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/esp32-p4/README.md) contains the camera and build details. Use `jetson-deploy` for both sides of the current device.

### 4. Use the device

1. Start the Jetson application manually or through its boot service.
2. Power the ESP32 and wait for Wi-Fi readiness.
3. Connect the viewing device to the same network and open [the demo viewer](http://10.42.0.1:8000/).
4. Press the external GPIO2 button to start video and recognition.
5. Perform supported signs with the upper body and hands in frame. Accepted signs appear in the viewer and as `[gloss]` lines in the Jetson log.
6. Press GPIO2 again to stop the stream and send the collected words to Ollama. The generated sentence appears in the viewer. Enable the viewer's speech control to hear output through that device.
7. Press again to begin another session.

The GPIO2 stream button and optional Jetson J14 shutdown button have separate roles. The [boot and shutdown guide](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/jetson-code/scripts/README.md) covers service installation, button testing, and orderly poweroff.

## Recognition scope and evaluation

The prototype recognizes a fixed vocabulary and generates English from the accepted labels. Facial grammar and wider conversational context are outside the current feature representation. Sentence fluency alone does not establish that a complete ASL message was translated accurately.

Supported labels, including `_idle`, are listed in the [deployed model metadata](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/jetson-deploy/jetson-code/models/asl_36word_old/model_meta.json). Detection quality depends on framing, lighting, motion blur, and the frame rate actually reaching inference. The 15 FPS setting is a target; use device logs when reporting performance.

Training and evaluation are included on `main`, along with the history merged from `new-model-training`. Use the development and benchmark tools from the same branch as their dependencies and model metadata.

- [Recording and model-comparison workflow](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/main/docs/ASL_Benchmark.md).
- [Model-comparison results](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/main/docs/ASL_Model_Comparison_Results.txt).
- [Recorded TCP load results](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/main/docs/tcp_ingest_load_results.json) and [reproduction script](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/blob/main/docs/tcp_ingest_load.py).

These experiments have their own datasets and conditions. Measure live accepted-sign accuracy, false accepts during rest, latency, and sustained inference FPS separately.

## Tests and troubleshooting

Run these from the `jetson-deploy` repository root in a Python environment with NumPy and OpenCV.

```bash
python3 -B -m unittest discover -s jetson-code/tests -v
python3 -B -m unittest discover -s esp32-p4/tests -p 'test_jetson*.py' -v
node --test esp32-p4/tests/test_h264_player.mjs
```

Some tests require additional dependencies such as PyAV or a host C compiler and report skips when those dependencies are absent. Firmware compilation requires ESP-IDF. These checks exercise implementation behavior; recognition accuracy requires recorded or live signing tests.

| Symptom | Check |
| --- | --- |
| No camera connection | Wi-Fi credentials, Jetson address, port 5000, H.264 sender mode, and GPIO2 start press |
| Video works but no accepted words | Model startup settings, hand visibility, warm-up window, confidence, and inference FPS |
| Overlay blinks | Landmark age and inference time; the preview expires results after 250 ms by default |
| Correct words but no English sentence | Stop the stream, then inspect Ollama readiness, selected model, and generation logs |
| Phone cannot open viewer | Same network, port 8000, and the one-device pairing lock |
| Slow or delayed predictions | Compare ESP32 queue age and sent FPS with Jetson receive, decode, inference, and drop statistics |

See the [Jetson guide](jetson-code/README.md) for exact commands and runtime settings.

## Project files and demonstration

| Location | Purpose |
| --- | --- |
| [`jetson-deploy/jetson-code`](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/tree/jetson-deploy/jetson-code) | Inference, preview, sentence generation, and host services |
| [`jetson-deploy/esp32-p4`](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/tree/jetson-deploy/esp32-p4) | Current camera sender and matching stream-button firmware |
| [`main/training`](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/tree/main/training) | Collection notebooks, recordings, and training workflow |
| [`main/glassesparts`](https://github.com/pringlessingles/Realtime-ASL-Interpretation-Wearable/tree/main/glassesparts) | Glasses and enclosure CAD/STL files |

[Prototype demonstration](https://drive.google.com/file/d/1A4Y7zdy7tJOgDVsvDLxaS4mWCQmrubZf/view?usp=sharing). This linked artifact records an earlier prototype stage.

## Team

| Name | GitHub |
| --- | --- |
| Newton Tran | [@pringlessingles](https://github.com/pringlessingles) |
| Robert Trinh | [@under-dogeey](https://github.com/under-dogeey) |
| Aaron Jimenez | [@ajimenez8203](https://github.com/ajimenez8203) |
| Min Khant Ko Ko | [@mkhantkk](https://github.com/mkhantkk) |

Advisor: Kaikai Liu

See [LICENSE](LICENSE) for licensing terms.
