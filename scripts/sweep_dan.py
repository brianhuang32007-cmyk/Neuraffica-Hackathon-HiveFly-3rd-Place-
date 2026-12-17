"""DAN-routed memory sweep. Seeds 0-2 were used to develop the method (dose, readout gain
k=20 fixed before this sweep); seeds 3-12 here are held out."""
from vdog.farm import sweep
if __name__ == "__main__":
    grid = []
    for s in range(3, 13):
        base = {"seed": s, "room_seed": s, "reflex": "fly", "memory": "virtualdish_dan"}
        for w in ("flywire", "shuffled", "random"):
            for c in ("plastic", "unpaired"):
                grid.append({**base, "wiring": w, "condition": c})
        grid.append({**base, "wiring": "flywire", "condition": "plasticity_off"})
        for mem in ("table", "none"):
            grid.append({**base, "memory": mem, "wiring": "na", "condition": "na"})
    sweep(grid, workers=5, out="results/sweep_dan.jsonl")
