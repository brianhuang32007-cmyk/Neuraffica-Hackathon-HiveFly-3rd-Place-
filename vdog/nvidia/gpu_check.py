import modal
app = modal.App("vdog-gpu-check")

@app.function(gpu="L40S", timeout=300)
def smi():
    import subprocess
    return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout

@app.local_entrypoint()
def main():
    print(smi.remote())
