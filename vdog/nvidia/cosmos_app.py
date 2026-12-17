"""NVIDIA Cosmos3-Edge on Modal: room photo (dog-height) -> short "world model" video clip.

Inference path follows the official Cosmos3-Edge model card (Hugging Face Diffusers,
`Cosmos3OmniPipeline`, BF16, 832x480, UniPC flow_shift=12, 20 steps, guidance 6).

Usage (from repo root):
    export PATH="$HOME/.local/bin:$PATH"
    modal run vdog/nvidia/cosmos_app.py::download            # one-time, caches ~9 GB weights in a Volume
    modal run vdog/nvidia/cosmos_app.py --image room/photos/x.jpg \
        --prompt vdog/nvidia/prompts/cart_left.json --out results/nvidia/x.mp4
    modal run vdog/nvidia/cosmos_app.py --prompt "plain text prompt" --out results/nvidia/t2v.mp4   # text-to-video

`--prompt` is either a plain string or a path to a Cosmos JSON ("upsampled") prompt file.
Plain strings are wrapped into a minimal JSON prompt with a fixed low dog-height camera.

Guardrail: the Cosmos guardrail (nvidia/Cosmos-Guardrail1) is a gated HF repo. It is used only
when `--guardrail` is passed AND the Modal secret `huggingface` (HF_TOKEN) is attached, which
happens when you run with VDOG_HF_SECRET=1 in the environment.
"""

import json
import os
import time
from pathlib import Path

import modal

MODEL_ID = "nvidia/Cosmos3-Edge"
CACHE = "/cache"
GPUS = ["L40S", "H100"]  # Modal tries in order

app = modal.App("vdog-cosmos")
weights = modal.Volume.from_name("vdog-cosmos-weights", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "diffusers==0.43.0",  # first release with Cosmos3OmniPipeline
        "transformers",
        "accelerate",
        "av",
        "imageio",
        "imageio-ffmpeg",
        "huggingface_hub[hf_transfer]",
        "pillow",
    )
    .env({"HF_HOME": CACHE, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# Attach the HF secret only when asked (it does not exist by default). In the container, mirror
# whatever was attached so the function definition stays consistent.
_use_secret = (
    os.environ.get("VDOG_HF_SECRET") == "1" if modal.is_local() else "HF_TOKEN" in os.environ
)
secrets = [modal.Secret.from_name("huggingface")] if _use_secret else []
guardrail_image = image.pip_install("cosmos_guardrail") if _use_secret else image


@app.function(image=image, volumes={CACHE: weights}, secrets=secrets, timeout=1800, cpu=4)
def download():
    from huggingface_hub import snapshot_download

    t = time.time()
    path = snapshot_download(MODEL_ID)
    weights.commit()
    return f"{path} ({time.time() - t:.0f}s)"


def wrap_prompt(text: str, has_image: bool, seconds: float) -> str:
    """Minimal Cosmos JSON prompt around a plain-text description."""
    return json.dumps(
        {
            "context": text,
            "temporal_caption": text,
            "background_setting": "The same indoor room as the first frame"
            if has_image
            else "An indoor warehouse-like room with a smooth floor",
            "cinematography": {
                "camera_motion": "Static camera, almost no motion",
                "framing": "Wide shot",
                "camera_angle": "Very low angle, about 25 cm above the floor, like a small robot dog's camera",
                "depth_of_field": "Deep",
            },
            "style_medium": "Live-action video",
            "artistic_style": "Realistic handheld-free robot camera footage",
            "aspect_ratio": "16,9",
            "duration": f"{seconds:.0f}s",
            "fps": 24,
        }
    )


@app.cls(
    image=guardrail_image,
    gpu=GPUS,
    volumes={CACHE: weights},
    secrets=secrets,
    timeout=1200,
    scaledown_window=60,
)
class Cosmos:
    guardrail: bool = modal.parameter(default=False)

    @modal.enter()
    def load(self):
        import torch
        from diffusers import Cosmos3OmniPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
        from huggingface_hub import hf_hub_download

        t = time.time()
        self.pipe = Cosmos3OmniPipeline.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, enable_safety_checker=self.guardrail
        )
        self.pipe.to("cuda")
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(
            self.pipe.scheduler.config, flow_shift=12.0, use_karras_sigmas=False
        )
        neg = hf_hub_download(MODEL_ID, "assets/negative_prompt.json")
        self.negative = json.dumps(json.loads(Path(neg).read_text()))
        self.gpu = torch.cuda.get_device_name(0)
        self.load_s = time.time() - t

    @modal.method()
    def generate(
        self,
        image_bytes: bytes | None,
        prompt: str,
        num_frames: int = 121,
        steps: int = 20,
        seed: int = 0,
        width: int = 832,
        height: int = 480,
    ) -> dict:
        import io
        import tempfile

        import torch
        from diffusers.utils import export_to_video
        from PIL import Image

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB") if image_bytes else None
        t = time.time()
        out = self.pipe(
            prompt=prompt,
            negative_prompt=self.negative,
            image=img,
            num_frames=num_frames,
            height=height,
            width=width,
            fps=24.0,
            num_inference_steps=steps,
            guidance_scale=6.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            add_resolution_template=False,
            add_duration_template=False,
            enable_safety_check=self.guardrail,
        )
        gen_s = time.time() - t
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            export_to_video(out.video, f.name, fps=24, macro_block_size=1)
            video = Path(f.name).read_bytes()
        return {
            "video": video,
            "gpu": self.gpu,
            "load_s": round(self.load_s, 1),
            "gen_s": round(gen_s, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        }


@app.local_entrypoint()
def main(
    prompt: str,
    out: str = "results/nvidia",
    image: str = "",
    frames: int = 121,
    steps: int = 20,
    seed: int = 0,
    guardrail: bool = False,
):
    """--prompt is a plain string, a .json prompt file, or `all` / `name1,name2` (files in
    vdog/nvidia/prompts/) to render several clips from one photo in one warm container; in that
    batch mode --out is a directory and files are named <photo>_<prompt>.mp4."""
    if guardrail and not _use_secret:
        raise SystemExit("--guardrail needs VDOG_HF_SECRET=1 and a Modal secret named 'huggingface'")
    pdir = Path(__file__).parent / "prompts"
    p = Path(prompt)
    if p.suffix == ".json" and p.exists():
        jobs = [(json.dumps(json.loads(p.read_text())), Path(out))]
    elif prompt == "all" or (prompt and all((pdir / f"{n}.json").exists() for n in prompt.split(","))):
        files = sorted(pdir.glob("*.json")) if prompt == "all" else [pdir / f"{n}.json" for n in prompt.split(",")]
        stem = Path(image).stem if image else "t2v"
        jobs = [(json.dumps(json.loads(f.read_text())), Path(out) / f"{stem}_{f.stem}.mp4") for f in files]
    else:
        jobs = [(wrap_prompt(prompt, bool(image), frames / 24), Path(out))]
    image_bytes = Path(image).read_bytes() if image else None

    model = Cosmos(guardrail=guardrail)
    for prompt_text, dest in jobs:
        t = time.time()
        r = model.generate.remote(image_bytes, prompt_text, num_frames=frames, steps=steps, seed=seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.pop("video"))
        print(f"saved {dest}  wall={time.time() - t:.0f}s  {r}")
