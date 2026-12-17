# HiveCam: XIAO ESP32S3 Sense camera for the dogs

Firmware `hivecam/hivecam.ino` streams 320x240 JPEG from the XIAO's camera (OV2640, OV3660 or
OV5640, detected automatically) over WiFi. It also has a USB-serial fallback. `reader.py` reads frames
into OpenCV for the node.

## 1. Flash

Toolchain: `arduino-cli` with the `esp32:esp32` core 4.0.0 (already installed).
FQBN: `esp32:esp32:XIAO_ESP32S3:PSRAM=opi`. **OPI PSRAM must be on**, or the camera falls back to
a single DRAM buffer and runs slowly.

```bash
# from the repository root
# optional: join a network (otherwise the board makes its own AP)
cp vdog/hive/xiao/hivecam/wifi_config.example.h vdog/hive/xiao/hivecam/wifi_config.h
#   edit WIFI_SSID / WIFI_PASSWORD (git-ignored; never commit it)

vdog/hive/xiao/flash.sh A upload      # dog A's camera (auto-detects the XIAO, VID 303a)
vdog/hive/xiao/flash.sh B upload      # dog B's camera
vdog/hive/xiao/flash.sh A             # compile only -> results/hive/xiao/build-A/
```

Set `HIVEFLY_ROBOT_PORT` to the robot dog's own serial port and the script never touches it. To flash by hand:

```bash
arduino-cli compile -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi \
  --build-property 'compiler.cpp.extra_flags=-DHIVECAM_ID="A"' \
  --output-dir results/hive/xiao/build-A vdog/hive/xiao/hivecam
arduino-cli upload -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi -p /dev/cu.usbmodemXXXX \
  --input-dir results/hive/xiao/build-A
```

Get the IP. The board prints a line like this every 3 s:

```bash
arduino-cli monitor -p /dev/cu.usbmodemXXXX -c baudrate=115200
# HIVECAM id=A ip=192.168.4.1 mode=ap ssid=HiveCam-A fps=0.0 sensor=OV2640 stream=http://192.168.4.1:81/stream
```

## 2. WiFi: two options

**Option A: phone hotspot (recommended).** Put the hotspot's name and password in
`wifi_config.h`, flash the board, and join the same hotspot from the Mac. The Mac keeps internet
access and both cameras can share one network. The board's IP is printed on serial, and
`http://hivecam-a.local/` (mDNS) usually resolves too. iPhone hotspot: turn on "Maximize
Compatibility" so it uses 2.4 GHz, because the ESP32 has no 5 GHz radio.

**Option B: the board's own AP (the default when there is no wifi_config.h, or when it can't join
within 10 s).** The board creates the network `HiveCam-A` (or `HiveCam-B`) with password `hivecam123`
(`AP_PASSWORD`). Join it from the Mac, then use `http://192.168.4.1`. **Joining the AP cuts the
Mac's internet**, and the Mac can only join one AP at a time, so with two dogs it can see only one
camera. Two cameras need Option A, or a USB WiFi dongle.

## 3. Endpoints

| URL | What |
|---|---|
| `http://IP/` | preview page |
| `http://IP/capture` | single JPEG |
| `http://IP/status` | JSON `{id, ip, mode, ssid, rssi, fps, sensor, camera_ok, psram, ...}` |
| `http://IP:81/stream` | MJPEG (multipart). `http://IP/stream` redirects here |

Streaming runs on port 81, so `/status` and `/capture` on port 80 keep working during a stream.

## 4. Read frames in Python

```bash
PYTHONPATH=. .venv/bin/python -m vdog.hive.xiao.reader --url http://192.168.4.1 \
  --save results/hive/xiao/frames/ --seconds 10            # MJPEG, reports fps
... --url http://192.168.4.1/capture                       # polling instead of stream
... --serial /dev/cu.usbmodemXXXX                          # USB frame mode (no WiFi)
```

```python
from vdog.hive.xiao.reader import XiaoCamera
cam = XiaoCamera("http://192.168.4.1")   # or ".../capture", or a serial port path
frame, t = cam.read()                    # BGR ndarray or None, unix time of the frame
cam.close()
```

The node can pass the URL as `--camera http://IP:81/stream`. OpenCV's `cv2.VideoCapture` can
also open that URL directly.

**USB serial fallback.** When the reader opens the port it sends `MODE SERIAL`. The board then
sends `HCAM` + uint32-LE length + JPEG, at up to 5 fps (`FPS n` changes the rate, 1 to 10;
`MODE TEXT` switches back to text). To boot straight into this mode, flash with
`SERIAL_MODE=1 vdog/hive/xiao/flash.sh A upload`. This mode needs a USB cable to the laptop, so it
only works when the camera is held by hand or the dog is tethered.

## 5. Mounting and power on the dog

- Power: a small USB-C power bank into the XIAO's USB-C, taped or velcroed on the dog's back. The
  board draws about 250 to 350 mA while streaming. Some power banks shut off at low current; if
  yours does, use one with an "always on" or low-current mode.
- Or use the Bittle's Grove 5 V: wire Grove 5 V to the XIAO's **5V** pin and GND to GND. Don't
  connect USB at the same time unless you add a diode. Check that the robot's battery can supply
  the extra ~0.35 A while the servos are moving; if the camera browns out (reboots) during walking,
  switch to a power bank.
- Point the lens forward, slightly down. Keep the antenna (the U.FL whip that ships with the Sense)
  attached and clear of the metal; range is much worse without it.

## 6. Troubleshooting

- **No port shows up / upload fails:** hold **BOOT** (the small button next to the USB socket), tap
  **RESET** (or plug in USB while holding BOOT), then release. The board appears as an Espressif
  USB JTAG/serial device (VID 303a). Upload, then press RESET to run the sketch.
- **`camera init failed 0x105/0x20004`:** reseat the Sense expansion board, check that the B2B
  connector clicks fully in and that the camera ribbon is seated and latched. Power-cycle.
- **`WARN: no PSRAM found`:** the build was not made with `PSRAM=opi`. Rebuild with the FQBN above.
- **Image upside down:** OV3660/OV5640 get `vflip` automatically. If yours is still wrong, edit
  the `set_vflip` line in `camera_init()`.
- **Low fps / stutter:** weak WiFi (check `rssi` in `/status`; below -75 is poor) or too many
  clients. Use one stream reader at a time, and use `/capture` polling if the link is marginal.
- **Can't reach the IP:** the Mac must be on the same network (Option A), or joined to
  `HiveCam-X` (Option B). Some guest or campus networks block client-to-client traffic, so use
  a phone hotspot instead.
