"""Draw the README diagrams as SVG (docs/images/*.svg). Standard library only.

    python docs/figures/make_diagrams.py
"""
from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "images"
INK, INK2, LINE = "#191919", "#5c5c5c", "#8a8a8a"
FILL = {"plain": ("#ffffff", "#c9c9c9"), "fly": ("#e8f2fe", "#257de0"), "hive": ("#fff3d6", "#d99a00"),
        "robot": ("#f1f1f1", "#8a8a8a"), "net": ("#f0ecfd", "#6a4ce2"), "out": ("#e3f5e6", "#008a17"), "dop": ("#fdeadf", "#f47230")}
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""


class Svg:
    def __init__(self, w, h, title, sub=""):
        self.w, self.h, self.b = w, h, []
        self.text(32, 44, title, 24, weight=700)
        if sub:
            self.text(32, 70, sub, 15, INK2)

    def text(self, x, y, s, size=15, color=INK, weight=400, anchor="start"):
        self.b.append(f'<text x="{x}" y="{y}" {FONT} font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def lines(self, x, y, ls, size=14, color=INK2, lh=20, anchor="start"):
        for i, s in enumerate(ls):
            self.text(x, y + i * lh, s, size, color, anchor=anchor)

    def box(self, x, y, w, h, title, body=(), kind="plain", size=16):
        f, s = FILL[kind]
        self.b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{s}" stroke-width="1.5"/>')
        self.text(x + 16, y + 28, title, size, weight=700)
        self.lines(x + 16, y + 50, body)

    def area(self, x, y, w, h, label):
        self.b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#fafafa" stroke="#dddddd"/>')
        self.text(x + 18, y + 28, label, 14, INK2, 700)

    def arrow(self, pts, label=None, lx=0, ly=0, color=LINE, anchor="middle", dash=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        da = ' stroke-dasharray="6 5"' if dash else ""
        self.b.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" marker-end="url(#a{color[1:]})"{da}/>')
        if label:
            for i, s in enumerate(label if isinstance(label, (list, tuple)) else [label]):
                self.text(lx, ly + 18 * i, s, 13.5, INK2, anchor=anchor)

    def save(self, name):
        mk = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                     for c in (LINE, "#257de0", "#f47230", "#008a17", "#d99a00"))
        s = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}">'
             f'<defs>{mk}</defs><rect width="{self.w}" height="{self.h}" fill="#ffffff"/>' + "\n".join(self.b) + "</svg>\n")
        (OUT / f"{name}.svg").write_text(s)
        print("wrote", name)


def architecture():
    s = Svg(1200, 800, "How the pieces connect", "The robots are the bodies. Both brains, the shared map and the depth network run on one laptop.")
    s.area(24, 96, 250, 670, "ON THE FLOOR")
    s.box(44, 140, 210, 118, "Camera on dog A", ["XIAO ESP32S3 Sense", "320 x 240 JPEG", "over Wi-Fi"], "robot")
    s.box(44, 372, 210, 118, "Dog A", ["Petoi Bittle X", "motion sensor, legs", "over Bluetooth"], "robot")
    s.box(44, 612, 210, 118, "Dog B", ["Petoi Bittle X", "no camera", "over Bluetooth"], "robot")
    s.area(298, 96, 878, 670, "ON THE LAPTOP")
    s.box(330, 140, 250, 118, "Depth service  :8870", ["Depth Anything V2", "distance left, centre, right", "and a 3-D point map"], "net")
    s.box(330, 330, 250, 200, "Brain of dog A", ["fly eye and pursuit: steering", "fly escape: obstacle reflex", "compass and step counting", "colour detector: green, red", "fly memory: synapse weights", "10 decisions a second"], "fly")
    s.box(330, 590, 250, 150, "Brain of dog B", ["the same program, no eye", "steers to shared coordinates", "with its own pursuit circuit"], "fly")
    s.box(700, 330, 230, 410, "The Hive  :8800", ["one map for all dogs:", "", "poses and paths", "landmarks, fused from", "every dog's sightings", "confidence per landmark", "shortest route (A*)", "target for each dog", "synapse changes", "latest camera picture", "", "FastAPI, WebSocket,", "JSON file on disk"], "hive")
    s.box(1000, 200, 156, 100, "Point cloud", ["browser page", ":8870"], "out")
    s.box(1000, 350, 156, 84, "2-D map", [":8800"], "out")
    s.box(1000, 474, 156, 84, "3-D map", [":8860"], "out")
    s.box(1000, 598, 156, 84, "Exit route", [":8880"], "out")
    s.arrow([(254, 199), (328, 199)])
    s.arrow([(254, 225), (290, 225), (290, 360), (328, 360)])
    s.arrow([(455, 258), (455, 328)], "nearest obstacle", 466, 298, anchor="start")
    s.arrow([(254, 416), (328, 416)])
    s.arrow([(330, 456), (256, 456)], color="#257de0")
    s.arrow([(254, 656), (328, 656)])
    s.arrow([(330, 696), (256, 696)], color="#257de0")
    s.text(291, 476, "gaits", 13.5, INK2, anchor="middle")
    s.text(291, 716, "gaits", 13.5, INK2, anchor="middle")
    s.arrow([(580, 390), (698, 390)], ["pose, sightings,", "synapses"], 639, 358)
    s.arrow([(700, 470), (582, 470)], ["exit position,", "other dog's", "synapses"], 641, 492, color="#d99a00")
    s.arrow([(580, 640), (698, 640)], "pose", 639, 630)
    s.arrow([(700, 690), (582, 690)], "exit position, route", 641, 712, color="#d99a00")
    s.arrow([(580, 180), (970, 180), (970, 250), (998, 250)])
    for y in (392, 516, 640):
        s.arrow([(930, y), (998, y)])
    s.save("architecture")


def tick():
    s = Svg(1200, 450, "One decision, ten times a second", "What vdog/hive/node.py does on every tick for each dog.")
    X = [24, 222, 420, 618, 816, 1014]
    top = [("1  Feel", ["motion sensor", "gives the turn rate"], "robot"), ("2  Heading", ["fly compass ring and", "plain gyro side by side"], "fly"),
           ("3  Position", ["heading + speed of", "the gait in progress"], "plain"), ("4  Look", ["find green and red", "shapes in the frame"], "plain"),
           ("5  Decide", ["pick a behaviour,", "pursuit circuit steers"], "fly"), ("6  Protect", ["escape circuit may", "take over for 2.5 s"], "fly")]
    for x, (t, b, k) in zip(X, top):
        s.box(x, 100, 164, 104, t, b, k)
    for x in X[:-1]:
        s.arrow([(x + 164, 152), (x + 196, 152)])
    s.arrow([(1096, 204), (1096, 262)])
    s.box(1014, 264, 164, 104, "7  Walk", ["send one gait to", "the legs"], "robot")
    s.arrow([(1014, 316), (982, 316)])
    s.box(816, 264, 164, 104, "8  Share", ["post to the Hive in", "a background thread"], "hive")
    s.text(24, 262, "Behaviours in step 5", 16, weight=700)
    st = [("explore", "walk, turn at walls and at random"), ("approach", "chase a landmark the camera sees"), ("search", "lost it: turn back the way it went"),
          ("back off", "landmark pinned: step back, move on"), ("go", "an exit is on the shared map: walk there"), ("stop", "within 0.6 m of it: report the visit")]
    for i, (a, b) in enumerate(st):
        y = 292 + i * 26
        s.text(24, y, a, 15, weight=700)
        s.text(112, y, b, 15, INK2)
    s.text(470, 262, "From turn command to gait", 16, weight=700)
    for i, (a, b) in enumerate((("under 40 deg/s", "walk straight"), ("40 to 95", "walk a curve"), ("over 95", "turn on the spot"), ("", "(a curve on carpet)"))):
        s.text(470, 292 + i * 26, a, 15, weight=700)
        s.text(594, 292 + i * 26, b, 15, INK2)
    s.save("decision-loop")


def memory():
    s = Svg(1200, 584, "The memory: a spiking model of the fly's mushroom body", "6,479 neurons and 83,642 connections from FlyWire. Only the orange connections ever change.")
    s.box(24, 190, 200, 150, "Pattern in", ["2 electrodes per pattern", "40 pulses a second", "for a quarter second"], "robot")
    s.box(330, 130, 260, 270, "Kenyon cells (KC)", ["5,177 neurons", "", "each pattern wakes a small,", "mostly different group,", "the way a smell does"], "fly")
    s.box(800, 190, 260, 150, "Output neurons (MBON)", ["add up what reaches them:", "this is the response", "we read out"], "fly")
    s.box(800, 440, 260, 120, "Dopamine neurons", ["PAM12, PAM13, PAM14", "fire when a trial was safe"], "dop")
    s.arrow([(224, 265), (328, 265)])
    for y0, y1 in ((190, 225), (240, 250), (290, 275), (340, 300)):
        s.arrow([(590, y0), (798, y1)], color="#f47230")
    s.text(694, 160, "21,438 plastic connections", 15, weight=700, anchor="middle")
    s.text(694, 182, "KC to MBON", 14, INK2, anchor="middle")
    s.arrow([(930, 440), (930, 342)], "dopamine, through real fly connections", 942, 396, color="#f47230", anchor="start")
    s.text(330, 452, "The learning rule", 16, weight=700)
    s.lines(330, 478, ["If a Kenyon cell was just active when dopamine", "arrives, its connection to that output neuron", "gets weaker. No dopamine, almost no change."], 15, INK2, 22)
    s.arrow([(1060, 265), (1110, 265)])
    s.lines(1116, 254, ["response", "before and", "after"], 14, INK2, 19)
    s.save("mushroom-body")


def trial():
    s = Svg(1200, 520, "One training trial", "Time runs left to right, in simulated seconds. The quiet time keeps one trial's dopamine from leaking into the next.")
    x0, k = 190, 340
    X = lambda t: x0 + (t + 1.0) * k
    rows = [("Safe trial", 130), ("Threat trial", 270), ("Wrong-time control", 390)]
    for n, y in rows:
        s.text(24, y + 26, n, 16, weight=700)

    def bar(t0, t1, y, h, fill, stroke, label=None, dy=0, lx=None):
        s.b.append(f'<rect x="{X(t0):.1f}" y="{y}" width="{(t1 - t0) * k:.1f}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}"/>')
        if label:
            s.text(lx if lx is not None else X((t0 + t1) / 2), y + h / 2 + 5 + dy, label, 13.5, INK, anchor="middle")
    q = ("#f5f5f5", "#d5d5d5")
    bar(-1, 0, 130, 40, *q, "1.0 s quiet")
    bar(0, 0.25, 130, 40, "#cce3fd", "#257de0", "pattern")
    bar(0.25, 0.5, 130, 40, *q)
    bar(0.5, 1.75, 130, 40, *q, "1.25 s quiet, dopamine fades")
    bar(0.05, 0.35, 180, 30, "#fdeadf", "#f47230", "dopamine")
    s.text(X(0.38), 200, "starts 50 ms after the pattern, 30 pulses at 100 Hz", 13.5, INK2)
    bar(0, 0.25, 270, 40, "#cce3fd", "#257de0", "pattern")
    bar(0.25, 0.5, 270, 40, *q)
    s.text(X(0.53), 295, "no dopamine, so most of the response to this pattern is kept", 13.5, INK2)
    u = 0.62
    U = lambda t: x0 + t * k * u
    for a, b, f, st, lab in ((0, 1.0, *q, "1.0 s quiet"), (1.0, 2.5, *q, "1.5 s quiet"), (2.5, 2.75, "#cce3fd", "#257de0", ""), (2.75, 3.0, *q, "")):
        s.b.append(f'<rect x="{U(a):.1f}" y="390" width="{(b - a) * k * u:.1f}" height="40" rx="5" fill="{f}" stroke="{st}"/>')
        if lab:
            s.text(U((a + b) / 2) + (20 if a == 1.0 else 0), 415, lab, 13.5, anchor="middle")
    s.b.append(f'<rect x="{U(1.0):.1f}" y="440" width="{0.3 * k * u:.1f}" height="30" rx="5" fill="#fdeadf" stroke="#f47230"/>')
    s.text(U(1.36), 460, "same dopamine, 1.5 s too early", 13.5, INK2)
    s.text(U(3.05), 415, "pattern arrives after the dopamine has gone", 13.5, INK2)
    s.text(24, 502, "This row is drawn at a smaller scale. If timing did not matter, this control would learn as well as the safe trial.", 13.5, INK2)
    s.save("training-trial")


def pipeline():
    s = Svg(1200, 470, "From one training run to a score", "One run = one room, one seed, one wiring. We ran 240 of them.")
    B = [("Make a room", ["3 to 6 of the six patterns,", "how often each happens,", "which ones are harmless"], "plain"),
         ("Test before", ["200 unseen episodes", "fly escape circuit,", "no memory"], "plain"),
         ("Train", ["60 episodes, one at a time", "harmless: dopamine", "threat: no dopamine"], "dop"),
         ("Set the gates", ["weaker response means", "a higher trigger level", "for that pattern only"], "fly"),
         ("Test after", ["the same 200 episodes", "false alarms per minute,", "threats caught"], "out")]
    for i, (t, b, k) in enumerate(B):
        x = 24 + i * 234
        s.box(x, 104, 208, 124, t, b, k)
        if i < 4:
            s.arrow([(x + 208, 166), (x + 232, 166)])
    s.arrow([(830, 228), (830, 262), (596, 262), (596, 230)], "repeat, testing every 10 episodes", 713, 282)
    s.text(24, 330, "The gate", 16, weight=700)
    s.lines(24, 356, ["trigger level for a pattern = normal level x (1 + 20 x how much its response fell, compared with the least changed pattern)",
                      "The 20 was fixed on seeds 0 to 2. The results use seeds 3 to 12, which were never used for tuning."], 15, INK2, 24)
    s.text(24, 424, "The comparisons", 16, weight=700)
    s.text(24, 450, "Real, shuffled and random wiring.  Dopamine on time, at the wrong time, or learning off.  A plain lookup table.  No memory at all.", 15, INK2)
    s.save("training-pipeline")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (architecture, tick, memory, trial, pipeline):
        f()
