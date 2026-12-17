# Cosmos room clips: ready prompts

Model: NVIDIA Cosmos3-Edge (4B, open weights, OpenMDW-1.1), image-to-video at 832x480, 24 fps,
121 frames (about 5 s), via Hugging Face Diffusers `Cosmos3OmniPipeline` on Modal.
Each prompt is a Cosmos JSON prompt in `vdog/nvidia/prompts/` (edit `make_prompts.py` and rerun it
to change them). The first frame of every clip is your photo, so the room stays your room.

Measured on Modal L40S (2026-12-05): 121 frames / 20 steps = 35 s generation, about 51 s wall per
`modal run` (container start + 5 s model load), peak VRAM 13 GB. 61 frames = 17 s generation.
Cost is about $0.03 per clip (L40S is about $2/hr). Outputs are 832x480, 24 fps H.264 mp4.

## Before you run

1. AirDrop the dog-height photos into `room/photos/` (landscape, roughly 16:9; the pipeline
   resizes and center-crops to 832x480). Take them with the phone at about 25 cm off the floor.
2. Weights are already cached in the Modal Volume `vdog-cosmos-weights`. If it was deleted:
   `modal run vdog/nvidia/cosmos_app.py::download`

All commands run from the repo root after `export PATH="$HOME/.local/bin:$PATH"`.
Replace `room/photos/room.jpg` with your photo's filename.

## The six clips

| # | Clip | Prompt file | What it tests |
|---|------|-------------|---------------|
| 1 | Cart passing on the left | `prompts/cart_left.json` | lateral motion, should NOT trigger escape |
| 2 | Door swinging | `prompts/door_swing.json` | large but non-approaching motion |
| 3 | Person walking past | `prompts/person_walk.json` | passing, not looming |
| 4 | Hand reaching fast to camera | `prompts/hand_fast.json` | fast looming, MUST trigger escape |
| 5 | Box sliding head-on | `prompts/box_headon.json` | head-on looming, should trigger |
| 6 | Empty room, camera drift | `prompts/empty_drift.json` | self-motion only, should NOT trigger |

```bash
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/cart_left.json   --out results/nvidia/cart_left.mp4
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/door_swing.json  --out results/nvidia/door_swing.mp4
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/person_walk.json --out results/nvidia/person_walk.mp4
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/hand_fast.json   --out results/nvidia/hand_fast.mp4
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/box_headon.json  --out results/nvidia/box_headon.mp4
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt vdog/nvidia/prompts/empty_drift.json --out results/nvidia/empty_drift.mp4
```

Each `modal run` starts a fresh GPU container (model load each time). To make all six from one
photo in one warm container (one model load), outputs `results/nvidia/<photo>_<prompt>.mp4`:

```bash
modal run vdog/nvidia/cosmos_app.py --image room/photos/room.jpg --prompt all
modal run vdog/nvidia/cosmos_app.py --image room/photos/door.jpg --prompt door_swing,person_walk
```

Use a different photo per clip if the door / open floor is only visible in some photos.

## Options

- `--seed 1` (2, 3...) for a different take of the same prompt; keep the best.
- `--frames 61` for a 2.5 s clip (about half the time), `--steps 30` for a bit more quality.
- `--prompt "plain text ..."` also works; it is wrapped into a minimal JSON prompt with a low static camera.
- Leave out `--image` for text-to-video (not your room; only for b-roll).
- `--guardrail`: runs the NVIDIA Cosmos guardrail. Needs `VDOG_HF_SECRET=1`, a Modal secret
  named `huggingface` with `HF_TOKEN`, and accepted terms on
  https://huggingface.co/nvidia/Cosmos-Guardrail1 .

## Tips

- Cosmos keeps the first frame exactly and invents the rest, so objects that are already in the
  photo (the door, a box, the cart) move more believably than ones that must appear from nowhere.
- Label these as "Cosmos-generated" in the demo video; they are synthetic test footage, not sensor data.
