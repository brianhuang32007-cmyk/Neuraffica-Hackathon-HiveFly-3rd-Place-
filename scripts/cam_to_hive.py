"""Keep dog A's camera picture live on the map pages even when no mission is running."""
import os, time, requests
CAM = os.environ.get("HIVECAM_URL", "http://hivecam-a.local/capture")
HIVE = "http://127.0.0.1:8800/frame?dog=A"
while True:
    try:
        j = requests.get(CAM, timeout=2).content
        if j[:2] == b"\xff\xd8":
            requests.post(HIVE, data=j, headers={"Content-Type": "image/jpeg"}, timeout=1)
    except Exception:
        pass
    time.sleep(0.4)
