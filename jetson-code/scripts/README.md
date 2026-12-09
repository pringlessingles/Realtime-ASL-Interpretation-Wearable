# Demo: automatic startup and J14 shutdown button

The Jetson starts Ollama, brings up `ASLHotspot`, starts the existing `asl_infer`
container, waits for Ollama's HTTP API and launches the ASL application inside
the container. No login, mouse or keyboard is required for startup. An optional
host service turns a short J14 button press into an orderly Linux poweroff.
The ESP32's existing stream start/stop button is unchanged and separate.

Run all installation commands on the **Jetson host, outside Docker**.
The existing container, installed Python packages and model files are reused.
The installer expects host networking for `asl_infer` and an existing saved
`ASLHotspot` connection, as in the current manual setup.

## One-time installation

If Python is running manually inside the container, stop it with Ctrl+C and
enter `exit` to return to the host. Stop any existing automatic app service:

```bash
sudo systemctl stop asl-infer.service
```

If the service does not exist yet, that message can be ignored. From a repository
checkout on `jetson-deploy`:

```bash
cd ~/group-project-team-narm/jetson-code/scripts
sudo bash install_demo_services.sh
```

If you copied only the scripts folder to `~/asl-demo-scripts`, use
`cd ~/asl-demo-scripts` instead.

The installer copies the launcher to `/opt/asl`, installs `asl-infer.service`
and enables it at boot. It replaces the earlier `asl-infer.service` from the chat
instructions. It does not start/restart the app during installation. If the
previous `asl-power-button.service` exists, it is stopped and disabled so the
input can be tested before enabling live shutdown again.

## J14 button: install, test, enable

On the standard NVIDIA Orin Nano developer kit carrier, connect a normally
open momentary button across **J14 pin 11 (GND) and J14 pin 12 (power button)**.
J14 is the separate 12-pin button header beneath the module, not the 40-pin
expansion header. Disconnect power before wiring. No external resistor is needed
on this dedicated input. Leave auto-power-on pins 5/6 open.
See [NVIDIA's J14 pin reference](https://docs.nvidia.com/jetson/archives/r36.2/DeveloperGuide/AT/BoardAutomation.html).

The installer copies the listener but leaves it disabled. Test on the Jetson
host, outside Docker:

```bash
sudo python3 /opt/asl/asl_power_button.py --dry-run
```

Briefly press and release the button (roughly 0.2-1 second). It must log
`Button press accepted` and `DRY RUN: would request systemctl poweroff`
without shutting down. Press Ctrl+C to finish the test. If it cannot identify
the input, run `sudo python3 /opt/asl/asl_power_button.py --list` and retry with
`--device /dev/input/eventN` using the board's device from that output. No accepted
press means the button is not verified; use manual shutdown until resolved.

After a successful dry run, enable real shutdown now and at every boot:

```bash
sudo systemctl enable --now asl-power-button.service
sudo systemctl status asl-power-button.service --no-pager -l
```

If you needed an explicit device, save it first, replacing the example number:

```bash
echo 'ASL_BUTTON_DEVICE=/dev/input/event0' | sudo tee /etc/asl-power-button.env
```

Prefer auto-selection when it works because Linux input device numbers may
change across boots. The live service always uses `--execute`; the old
`ASL_BUTTON_ARGS` setting from the earlier package is no longer used.

The listener exclusively grabs the board's power-key input so GNOME/logind
cannot race its action. It requests **only `systemctl poweroff`**, which initiates
normal OS shutdown. Systemd stops `asl-infer.service`, whose `ExecStop` stops
the container; Linux also shuts down networking. No `exit` or separate hotspot
command is necessary for this button action. The manual helper below retains
the explicit cleanup sequence for use without the button.

This service works without a desktop login or a running ASL app and uses the
host Python standard library; no pip install, GPIO pinmux edit or ESP32 reflash
is needed. It waits for input events and adds no video-processing work.
It ignores repeats, very short bounce and keys already held at startup. A valid
short press triggers once; further presses are ignored during shutdown.

**Use a short press and release. Do not hold the button:** a long hold can force
hardware power loss and bypass OS cleanup. Wait for shutdown to finish before
unplugging. Test a real button shutdown once, then reconnect power and verify
the application and button service both start at boot.

## Test now, then test a reboot

```bash
sudo systemctl start asl-infer.service
sudo journalctl -u asl-infer.service -f
```

Startup happens in the background. Wait for the model/server startup logs, then
use the ESP32 stream button as usual. The preview remains at
`http://10.42.0.1:8000` while connected to the hotspot. The browser itself is not
automatically opened by this service; you can use a phone/laptop on the hotspot.
Ctrl+C stops viewing the logs without stopping the app.

Once this works, reboot to verify automatic startup:

```bash
sudo reboot
```

The launcher waits for hotspot activation and container startup to complete.
It then waits up to about 60 seconds for Ollama's local `/api/tags` endpoint.
This check confirms HTTP readiness, not successful LLM model loading/generation;
check the app logs for that. A startup failure is logged instead of silently
launching without the requested prerequisites.

The Python app runs from `/workspace/group-project-team-narm/jetson-code` with
the same settings as the manual command:

```text
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
MODEL_PATH=/workspace/group-project-team-narm/jetson-code/models/asl_36word_old/asl_36word_old.h5
FRAME_STRIDE=1
QUALITY_GATE=0
REQUIRE_CURRENT_HAND=1
PREVIEW_HTTP=1
PREVIEW_PORT=8000
PREVIEW_LANDMARKS=1
SENTENCE_LLM=1
OLLAMA_HOST_URL=http://127.0.0.1:11434
```

Camera orientation, preprocessing, model confidence and translation behavior
are unchanged. The launcher starts the app once; it does not process video or
add work to inference. No automatic app restart is configured, so stopping the
container during shutdown will not unexpectedly launch it again.

## Manual shutdown after the demo

On the Jetson host:

```bash
sudo python3 /opt/asl/asl_runtime.py shutdown --execute
```

This waits for each stage: stop the app service, also stop the container to
cover manual runs, disconnect `ASLHotspot`, and request system poweroff.
Cleanup commands have timeouts; an already stopped container or inactive
hotspot does not prevent the final poweroff attempt. Omit `--execute` to print
the sequence without changing anything.

If using SSH over the hotspot, bringing the hotspot down disconnects SSH.
Run the shutdown helper detached so it continues after that disconnect:

```bash
sudo systemd-run --unit=asl-demo-shutdown --collect /usr/bin/python3 /opt/asl/asl_runtime.py shutdown --execute
```

Wait for shutdown to finish before unplugging. Loss of Wi-Fi alone is not proof
that shutdown has finished. The helper cannot recover a completely hung OS.

## Troubleshooting / return to manual startup

```bash
sudo systemctl status asl-infer.service --no-pager -l
sudo journalctl -u asl-infer.service -b --no-pager
sudo journalctl -u asl-power-button.service -b --no-pager
```

To disable automatic startup and stop the app:

```bash
sudo systemctl disable --now asl-infer.service
```

You can then use the original `docker start -ai asl_infer` and Python command.
To disable custom button handling separately, run
`sudo systemctl disable --now asl-power-button.service`. J14 then reverts to the
OS/desktop's normal button handling, which may show a dialog or suspend.
