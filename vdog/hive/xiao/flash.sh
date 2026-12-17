#!/usr/bin/env bash
# Build (and optionally flash) HiveCam for a XIAO ESP32S3 Sense.
#   vdog/hive/xiao/flash.sh A            # compile only, ID "A"
#   vdog/hive/xiao/flash.sh B upload     # compile + upload to the auto-detected XIAO (VID 303a)
#   vdog/hive/xiao/flash.sh A upload /dev/cu.usbmodemXXXX
#   SERIAL_MODE=1 vdog/hive/xiao/flash.sh A upload   # boot straight into USB frame mode
set -euo pipefail
ROBOT_PORT=${HIVEFLY_ROBOT_PORT:-}   # the Bittle robot dog's serial port: never touch
ID="${1:-A}"
ACTION="${2:-compile}"
PORT="${3:-}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
FQBN="esp32:esp32:XIAO_ESP32S3:PSRAM=opi"
OUT="$ROOT/results/hive/xiao/build-$ID"
FLAGS="-DHIVECAM_ID=\"$ID\" -DHIVECAM_SERIAL_MODE=${SERIAL_MODE:-0}"

arduino-cli compile -b "$FQBN" --build-property "compiler.cpp.extra_flags=$FLAGS" \
  --output-dir "$OUT" "$ROOT/vdog/hive/xiao/hivecam"

if [[ "$ACTION" == "upload" ]]; then
  if [[ -z "$PORT" ]]; then
    # pick the Espressif USB JTAG/serial device (VID 0x303a); never the robot port
    PORT="$(arduino-cli board list --format json 2>/dev/null | python3 -c '
import json,sys
d=json.load(sys.stdin); ports=d.get("detected_ports",d) if isinstance(d,dict) else d
for p in ports:
    port=p.get("port",{}); props=port.get("properties",{}) or {}
    if props.get("vid","").lower() in ("0x303a","303a") and port.get("address")!="'"$ROBOT_PORT"'":
        print(port["address"]); break
')"
  fi
  if [[ -z "$PORT" || "$PORT" == "$ROBOT_PORT" ]]; then
    echo "No XIAO (VID 303a) found. Plug it in; if it still does not show, hold BOOT, tap RESET, release BOOT." >&2
    exit 1
  fi
  echo "Uploading to $PORT"
  arduino-cli upload -b "$FQBN" -p "$PORT" --input-dir "$OUT"
  echo "Done. Read the IP with: arduino-cli monitor -p $PORT -c baudrate=115200"
fi
