#!/bin/sh
# Live two-dog mission. Run through the kit's Bluetooth helper so both dogs get Bluetooth access.
# Bluetooth names are printed by the robot at boot:  DOG_A_BLE=BittleXX DOG_B_BLE=BittleYY scripts/live_mission.sh 75
cd "$(dirname "$0")/.." || exit 1
: "${DOG_A_BLE:?set to dog A's Bluetooth name}" "${DOG_B_BLE:?set to dog B's Bluetooth name}"
export PYTHONPATH=. OMP_NUM_THREADS=1 VDOG_NO_SPIN=1
DUR=${1:-75}
.venv/bin/python -m vdog.hive.node --dog B --role scout --goal exit --ble "$DOG_B_BLE" --camera ${B_CAM:-none} --s-min 90 --exit-w ${EXIT_W:-0.2} --max-range-m 3.5 --approach-m 0.8 \
  --hive http://127.0.0.1:8800 --memory frozen --pose-heading gyro --yaw-sign ${YAW_SIGN:-1} --i-have-space --duration $DUR \
  > results/hive/live_B.log 2>&1 &
BPID=$!
.venv/bin/python -m vdog.hive.node --dog A --role scout --goal exit --ble "$DOG_A_BLE" --camera ${A_CAM:-${HIVECAM_URL:-http://hivecam-a.local/capture}} --rotate 0 \
  --s-min 90 --ext-w 0.066 --exit-w ${EXIT_W:-0.2} --max-range-m 3.5 --approach-m 0.8 \
  --hive http://127.0.0.1:8800 --memory frozen --pose-heading gyro --yaw-sign ${YAW_SIGN:-1} \
  --obstacle-url http://127.0.0.1:8870 --avoider fly --i-have-space --duration $DUR \
  > results/hive/live_A.log 2>&1
wait $BPID
