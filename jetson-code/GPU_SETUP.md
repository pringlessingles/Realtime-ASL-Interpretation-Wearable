# Try GPU hand and pose tracking on the Jetson Orin Nano Super

Start with the JetPack 6 installation and the working `asl_infer` container. The first trial takes one online install and a restart of the ASL app. You can use the existing ESP32 firmware, hotspot and 36-sign classifier throughout.

The new option moves the MediaPipe **hand and pose landmark models** to a requested GPU delegate. The LSTM still receives 30 frames of 258 features through the existing normalizer. Tasks uses a different hand model bundle from the legacy complexity-0 tracker, so recognition can change even with the same classifier. Compare accepted signs before choosing a boot default. Google lists Linux ARM64 GPU support through WebGPU/Vulkan and publishes an ARM64 wheel. Compatibility with your Jetson driver and container needs an on-device check. [MediaPipe Python setup](https://developers.google.com/edge/mediapipe/solutions/setup_python) · [MediaPipe 1.4.0 wheels](https://pypi.org/project/mediapipe/1.4.0/#files)

## 1. Update the checkout and record your baseline

The adapter maps Tasks handedness labels back to the legacy training slots. Both trackers see the same unmirrored image. The pinned graphs name the two handedness classes in opposite order. [Legacy label order](https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.18/mediapipe/modules/hand_landmark/handedness.txt) · [Tasks label mapping](https://github.com/google-ai-edge/mediapipe/blob/v1.4.0/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc#L118-L131)

On the **Jetson host**, use the checkout mounted into Docker. Keep an internet connection during provisioning. If your Wi-Fi is serving ASLHotspot, Ethernet is convenient.

```bash
cd ~/group-project-team-narm
git switch jetson-deploy
git pull --ff-only origin jetson-deploy
head -n 1 /etc/nv_tegra_release
docker inspect --format 'runtime={{.HostConfig.Runtime}} network={{.HostConfig.NetworkMode}}' asl_infer
docker inspect --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' asl_infer
```

Check that the destination is `/workspace/group-project-team-narm`. With the normal service running, sign a short, known sequence several times. Include a one-handed sign, a two-handed sign and a pair your model confuses. Write down the intended words, what the browser accepted, any extra words, and any misses. Save the log on the host immediately afterward.

```bash
sudo journalctl -u asl-infer.service --since '10 minutes ago' --no-pager > ~/asl-legacy.log
```

If you normally run the app manually, use the launch command in step 3 with `LANDMARK_BACKEND=legacy` and `python3` to collect the baseline. Stop any manual receiver with Ctrl+C before running another.

## 2. Install the optional packages and check the GPU

On the **host**, stop the boot service so there is only one receiver. Its stop action stops the container too. Start the container again, then enter it.

```bash
sudo systemctl stop asl-infer.service
docker start asl_infer
docker exec -it asl_infer bash
```

**Inside the container**, run:

```bash
cd /workspace/group-project-team-narm/jetson-code
bash scripts/install_gpu_landmarks.sh
```

The installer checks the existing Python 3.10 app environment, creates `/opt/asl-mp-tasks`, installs the packages from `requirements-gpu.txt`, and downloads checksum-verified pose-lite and hand bundles. Both 36-word checkpoints specify pose complexity 0. For a custom pose complexity 1 or 2, pass `full` or `heavy` to the installer. Tasks uses the same hand bundle for both checkpoints. The old `HANDS_COMPLEXITY` and `PARALLEL_MEDIAPIPE` settings apply to the legacy detector.

The final test creates both landmarkers with the GPU delegate and runs one dummy RGB frame through both. Look for:

```text
[check] tasks-gpu processed a frame, 258 finite features
```

Check the native runtime log for a GPU/WebGPU delegate. There is no application-level retry on CPU. Some graph operations can still use CPU. A blank frame checks initialization and inference; real signing checks the landmark and recognition paths. Once installed, the tasks load their assets locally.

## 3. Run the actual ESP32 stream

After the downloads finish, use a **second terminal on the Jetson host** to activate the camera network. Switching the Wi-Fi connection can disconnect a remote shell.

```bash
sudo nmcli connection up ASLHotspot
```

Return to the **container** and launch the app. These settings match the documented boot configuration, including preview, so you can compare it to the baseline. If you customized your running model, preview or sentence settings, match those in both runs.

```bash
cd /workspace/group-project-team-narm/jetson-code
set -o pipefail
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python LANDMARK_BACKEND=tasks-gpu \
  FRAME_STRIDE=1 PIPELINE_LSTM=1 PREVIEW_HTTP=1 PREVIEW_PORT=8000 PREVIEW_LANDMARKS=1 \
  QUALITY_GATE=0 REQUIRE_CURRENT_HAND=1 SENTENCE_LLM=1 \
  /opt/asl-mp-tasks/bin/python -u main.py 2>&1 | tee /tmp/asl-tasks-gpu.log
```

Look for `landmark_backend=tasks-gpu` and the TCP listening message. Use the ESP32 button and browser on ASLHotspot as usual. Repeat the same signs with the same camera distance and light. Stop and restart the stream at least once to test tracker reset. From a **second host terminal**, optionally run `sudo tegrastats --interval 1000` during signing. Watch GPU activity, CPU load and temperature alongside the app timings. GPU activity alone can include the classifier and other processes.

After warm-up, compare several minutes of continuous signing:

| Readout | What to look for |
| --- | --- |
| `[stats] rx`, `decode`, `infer` | Check whether inference keeps pace in each reporting interval. A sender delivering under 15 FPS limits the number of fresh frames the Jetson can process. |
| `drops(...,decoded=...)` | Record the increase between the start and end of the run. This cumulative counter shows decoded frames discarded before inference. |
| `[timing] mediapipe`, `lstm` and `[stats] latency` | Compare tracking time and post-receipt delay. At 15 FPS, a fresh frame arrives about every 66.7 ms. |
| `[gloss]` and browser output | Score correct signs, misses and extra words. Check left-only and right-only signing and watch the overlay for tracking loss. |

To isolate the scheduling change before changing detector models, run the command
above twice with `LANDMARK_BACKEND=legacy` and `python3`. Use `PIPELINE_LSTM=0`
first and `PIPELINE_LSTM=1` second. Give each log a unique filename. Both settings
feed the same 30-frame windows in order. Compare `interval(decoded_drops=...)`,
`decoded_wait` and `receive_to_result` with a similar incoming frame rate.
Keep the faster setting for the next comparison. The [timing guide](README.md#diagnostics-and-verification)
explains what each counter measures.

On stream stop, the receiver waits for the final queued prediction, then passes the
accepted words to the sentence worker. Tasks processes one blank image internally
to release hand and pose tracks while keeping the GPU models loaded. That image
is excluded from the preview, classifier and frame counts. The classifier starts
each stream with an empty window. If you see `reopening trackers`, the quick reset
failed and reloading the models may delay the next stream.

For a repeatable comparison, use the **same labeled recording** on every run. If your laptop has the training clips, the repository's `jetson-code/tools/pc_replay.py` can send them to the Nano, for example `python tools/pc_replay.py water want --host 10.42.0.1 --fps 15 --take 0` from the laptop's `jetson-code` directory on ASLHotspot. Stop the ESP32 stream during replay. Use held-out clips to evaluate accuracy, then repeat with the actual ESP32 to evaluate live performance.

If recognition changes, repeat step 3 with `LANDMARK_BACKEND=tasks-cpu`, the same overlay interpreter, and a different log filename. **Legacy vs Tasks CPU** tests the detector migration. **Tasks CPU vs Tasks GPU** compares delegates using the same bundles. Faster landmarks can reduce missed frames; they cannot recover detail absent from the camera image.

## 4. Keep the winner or switch back

Press Ctrl+C to stop the manual run and type `exit` to return to the **host**. To resume the original deployment immediately:

```bash
sudo systemctl start asl-infer.service
```

To select GPU at boot **after a successful live trial**, install the updated launcher and one named service override on the host. These commands assume you already have the working boot service.

```bash
cd ~/group-project-team-narm
sudo install -m 755 jetson-code/scripts/asl_runtime.py /opt/asl/asl_runtime.py
sudo mkdir -p /etc/systemd/system/asl-infer.service.d
printf '[Service]\nEnvironment=LANDMARK_BACKEND=tasks-gpu\n' | \
  sudo tee /etc/systemd/system/asl-infer.service.d/60-landmarks.conf
sudo systemctl daemon-reload
sudo systemctl restart asl-infer.service
sudo journalctl -u asl-infer.service -f
```

If serial mode performed better, include `Environment=PIPELINE_LSTM=0` under
`[Service]` in the same override and repeat the daemon reload and restart.
Verify the backend line, connect the camera, and sign a word. Ctrl+C exits the log viewer. To roll back this selection later:

```bash
sudo rm -f /etc/systemd/system/asl-infer.service.d/60-landmarks.conf
sudo systemctl daemon-reload
sudo systemctl restart asl-infer.service
```

## If setup or GPU initialization fails

- **Missing venv, curl or Vulkan diagnostics.** Inside the Ubuntu container, run `apt-get update && apt-get install -y python3.10-venv curl libvulkan1 vulkan-tools`, then rerun step 2. If the base-environment check fails, first use the [existing container setup](README.md#first-time-container-setup) with its original Python interpreter.
- **No compatible wheel.** Run `uname -m`, `ldd --version` and `python3 --version` inside Docker. Expect aarch64, glibc 2.28 or later and the project's Python 3.10. The installer uses public PyPI for the overlay wheel and the existing container's Jetson TensorFlow package.
- **Delegate, Vulkan adapter or shared library error.** Save the first native error. Inside Docker, run `vulkaninfo --summary` and `/opt/asl-mp-tasks/bin/python tasks_detector.py tasks-cpu`. Look for an NVIDIA physical GPU. A software Vulkan adapter such as llvmpipe does not demonstrate hardware acceleration. If Tasks CPU works, focus on GPU driver/container access. If both fail, check the missing library or asset reported. Start with your existing JetPack version.
- **GPU visible on the host only.** Check `docker info --format '{{json .Runtimes}}'` on the host for the NVIDIA runtime. A running container cannot acquire new GPU runtime options through `docker exec`. With the original service stopped and the camera idle, you can test a second local container from the prepared environment:

  ```bash
  docker stop asl_infer
  docker commit asl_infer asl-infer-local:landmark-trial
  docker run -dit --name asl_gpu_trial --network host --runtime=nvidia \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    --volumes-from asl_infer asl-infer-local:landmark-trial bash
  docker exec -it asl_gpu_trial bash
  ```

  Repeat steps 2 and 3 inside this trial container. The snapshot is local and needs free disk space. Mounted data comes from `--volumes-from`. If you choose this container for boot, add `Environment=ASL_CONTAINER=asl_gpu_trial` to the same `60-landmarks.conf` before restarting. Stop any manual trial process before switching. Removing the override selects the original container and legacy detector again.
