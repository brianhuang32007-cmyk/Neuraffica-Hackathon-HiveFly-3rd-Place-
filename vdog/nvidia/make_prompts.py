"""Writes Cosmos JSON prompts (prompts/*.json) for the real room photos. Run: python vdog/nvidia/make_prompts.py"""
import json
from pathlib import Path

CAM = {
    "camera_motion": "Completely static camera mounted on a small robot dog, no pan, no zoom",
    "framing": "Wide shot of the room exactly as in the first frame",
    "camera_angle": "Very low angle, about 25 cm above the floor, looking straight ahead",
    "depth_of_field": "Deep",
    "focus": "Sharp focus throughout",
}
BASE = {
    "background_setting": "The same indoor room shown in the first frame: keep walls, floor, furniture, lighting and layout unchanged.",
    "lighting": {"conditions": "Same indoor lighting as the first frame", "shadows": "Consistent soft shadows on the floor"},
    "style_medium": "Live-action video",
    "artistic_style": "Realistic, unedited robot onboard camera footage",
    "aspect_ratio": "16,9",
    "duration": "5s",
    "fps": 24,
}

def subj(desc, action, location, size, changes=""):
    return {"description": desc, "appearance_details": desc, "relationship": "Moving object seen by the robot dog camera",
            "location": location, "relative_size": size, "orientation": "", "pose": "", "action": action,
            "state_changes": changes, "number_of_subjects": 1}

P = {
 "cart_left": dict(
   subjects=[subj("A grey metal warehouse push cart with four small black wheels, loaded with two cardboard boxes",
                  "Rolls steadily across the floor from the left edge toward the center-left, passing the camera at about 1.5 m distance",
                  "Left third of the frame, on the floor", "Medium, growing larger as it passes")],
   cam="Completely static camera", 
   caption="Static low robot-dog view of the room. A grey metal push cart loaded with boxes rolls in from the left edge of the frame and passes across the left side of the room at walking speed, its wheels rolling smoothly on the floor, then continues out of view. Everything else in the room stays still."),
 "door_swing": dict(
   subjects=[subj("The room's door", "Swings open quickly toward the camera, then stops", "Wherever the door is in the first frame",
                  "Medium", "Closed at first, then wide open")],
   cam="Completely static camera",
   caption="Static low robot-dog view of the room. The door visible in the frame swings open quickly on its hinges, revealing the doorway, and comes to a stop. No person is visible. Everything else in the room stays still."),
 "person_walk": dict(
   subjects=[subj("An adult in jeans and a plain dark t-shirt, seen from the knees down to full body from a low angle",
                  "Walks at a normal pace from the right side of the frame to the left, passing about 2 m in front of the camera without looking at it",
                  "Crossing the middle of the frame on the floor", "Large, legs dominate the low view")],
   cam="Completely static camera",
   caption="Static low robot-dog view of the room. A person walks across the room from right to left at a normal pace, about two meters from the camera; from this low angle mostly their legs and shoes are visible. They exit the frame on the left. The rest of the room stays still."),
 "hand_fast": dict(
   subjects=[subj("A human hand and forearm, open palm", "Reaches very fast straight toward the camera lens, filling most of the frame within one second, then holds still",
                  "Enters from the top right and moves to the center, very close to the lens", "Small at first, then fills most of the frame",
                  "Far to extremely close in about one second")],
   cam="Completely static camera",
   caption="Static low robot-dog view of the room. Suddenly a human hand reaches fast toward the camera from the upper right, the open palm rapidly growing until it nearly fills the frame, slightly motion blurred, then it stops just in front of the lens. The room behind stays unchanged."),
 "box_headon": dict(
   subjects=[subj("A medium cardboard box", "Slides across the floor straight toward the camera, head-on, accelerating, stopping just before the lens",
                  "Center of the frame on the floor", "Small at first, then large in the lower half of the frame", "Far to very close")],
   cam="Completely static camera",
   caption="Static low robot-dog view of the room. A cardboard box slides along the floor directly toward the camera from the far side of the room, growing quickly larger as it approaches head-on, and stops just in front of the lens. Nothing else moves."),
 "empty_drift": dict(
   subjects=[],
   cam="Very slow, slight camera drift: the robot dog's head sways a few degrees left and right and bobs gently, as if standing and breathing",
   caption="Low robot-dog view of the empty room. Nothing in the room moves. The camera drifts very slightly, swaying a few degrees left and right with a gentle bob, as if a small robot dog is standing still. Lighting stays constant."),
}

out = Path(__file__).parent / "prompts"
out.mkdir(exist_ok=True)
for name, p in P.items():
    j = {"subjects": p["subjects"], **BASE, "cinematography": {**CAM, "camera_motion": p["cam"]},
         "context": "Test footage for a warehouse robot dog's collision-avoidance reflex, recorded from its onboard camera.",
         "temporal_caption": p["caption"]}
    (out / f"{name}.json").write_text(json.dumps(j, indent=2))
    print("wrote", out / f"{name}.json")
