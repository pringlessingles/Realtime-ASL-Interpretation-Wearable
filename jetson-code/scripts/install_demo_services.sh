#!/usr/bin/env bash
# Run on the Jetson HOST, from any directory. Does not start or stop the app.
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
    echo "Run with sudo bash $0" >&2
    exit 1
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for tool in systemctl docker nmcli python3; do
    command -v "$tool" >/dev/null || { echo "Missing required command: $tool" >&2; exit 1; }
done
docker inspect asl_infer >/dev/null
network_mode="$(docker inspect --format '{{.HostConfig.NetworkMode}}' asl_infer)"
if [[ $network_mode != host ]]; then
    echo "asl_infer must use host networking for these settings; found: $network_mode" >&2
    exit 1
fi
nmcli connection show ASLHotspot >/dev/null

# Leave the button disabled until its dry-run hardware test succeeds.
if systemctl cat asl-power-button.service >/dev/null 2>&1; then
    systemctl disable --now asl-power-button.service
fi
install -d -m 755 /opt/asl
install -m 755 "$script_dir/asl_runtime.py" "$script_dir/asl_power_button.py" /opt/asl/
install -m 644 "$script_dir/asl-infer.service" "$script_dir/asl-power-button.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable docker.service ollama.service asl-infer.service
echo "Installed. App enabled at boot; current app was not restarted."
echo "J14 button handler installed but disabled. Test it first:"
echo "  sudo python3 /opt/asl/asl_power_button.py --dry-run"
echo "Then enable live shutdown: sudo systemctl enable --now asl-power-button.service"
echo "Start now: sudo systemctl start asl-infer.service"
echo "Logs: sudo journalctl -u asl-infer.service -f"
