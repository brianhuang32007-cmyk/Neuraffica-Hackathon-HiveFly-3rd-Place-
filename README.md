# HiveFly

**Two robot dogs that find the way out of a building together, steered by circuits copied from a fruit fly's brain.**

3rd place of 30+ teams, Neuraffica "Fly Brain & Tiny Machines" hackathon, Berkeley, 5 December 2026. Built in one day.

## The problem

When a building fills with smoke, the exits disappear. People inside and the responders going in can't see the signs, GPS doesn't work indoors, and every minute spent searching for a way out is dangerous. Robots could scout ahead, but today's indoor robots depend on expensive sensors and large trained neural networks, and each robot learns its surroundings alone: what one robot discovers doesn't help the next one through the door.

## The solution

HiveFly sends small, cheap robot dogs in first and lets them share what they find. One dog with a camera spots an exit and writes it onto a shared map, the Hive. A second dog with no camera at all walks to that same exit using the map, and anyone with a browser can pull up the shortest route out from any spot. Instead of a trained network, the dogs steer, avoid obstacles and remember what is safe using circuits copied neuron by neuron from a real fruit fly's brain (the FlyWire connectome). These circuits are small enough to run on a laptop, need no training data to steer, and can be shared between robots as a single learned memory.

**Why a fly brain, and not a trained network.** The fruit fly's connectome comes with two things a robot would otherwise have to be taught.

- **Learning is already wired in.** The fly's own dopamine neurons (types PAM12, PAM13 and PAM14) connect to specific outputs of its memory center, the mushroom body. HiveFly trains the dogs the way a fly learns: when a pattern turns out harmless, those dopamine neurons fire, and the brain's real wiring decides which connections weaken. There is no backpropagation, no labeled dataset and no GPU, just a few repeats of a local, biological learning rule. Letting the connectome route the dopamine, instead of flooding every neuron with it, is what made the fly's wiring learn better than random wiring.
- **It is built to steer by color.** Flies find mates and food through a visual system tuned to color and motion. HiveFly feeds the camera's green signal, one slice of the image per eye column, straight into the fly's own 232 LC10a visual neurons, with the left and right eyes kept separate as in the real circuit. A green exit sign becomes a turn toward it with no target-direction code at all. When the wiring is shuffled, the sense of direction disappears.

Because the circuit is the same on every dog, what one dog learns can be sent to the next as a short list of synapse changes.

![Two Bittle robot dogs walking to a green can that stands in for an exit sign](docs/images/dogs-to-exit.webp)

Smoke hides exits, and GPS does not work indoors. HiveFly sends small robots in first. One dog has a camera. When it sees an exit (a green sign; in our demo, a green can), the exit goes onto a map both dogs share. The second dog has no camera at all, and it walks to the same exit using the shared map. Anyone with a browser can watch the map and get the shortest route out from any spot.

What makes it unusual is what does the thinking. The dogs do not steer with a trained neural network. They use the **FlyWire connectome**, the neuron-by-neuron wiring diagram of a real fruit fly:

| Job | What does it | Where it comes from |
|---|---|---|
| Turn toward what the camera sees | Pursuit circuit, 265 neurons | Real fly wiring |
| Stop and back away from obstacles | Escape circuit, 351 neurons | Real fly wiring |
| Remember what is safe, and share it | Mushroom body, 6,479 spiking neurons | Real fly wiring, trained by us with dopamine |
| Estimate distance from one camera | Depth Anything V2 | A standard neural network, not a fly circuit |
| Spot green and red | Colour thresholds | Ordinary computer vision |

**Contents:** [Results](#results-at-a-glance) · [How it fits together](#how-it-fits-together) · [The backend](#the-backend) · [The fly circuits](#the-fly-circuits) · [Training the memory](#training-the-memory) · [Sharing a memory](#sharing-a-memory-between-dogs) · [On the real robots](#on-the-real-robots) · [Limits](#limits) · [Run it](#run-it) · [Code map](#code-map) · [Credits](#credits-and-licence)

## Results at a glance

Every fly circuit is compared with a **shuffled** copy of itself (same neurons, same number of connections each, different partners) and with a simple non-brain **baseline**. If the shuffled copy did as well, the fly's wiring would not matter.

| Test | Fly wiring | Shuffled wiring | Simple baseline |
|---|---|---|---|
| Obstacle reflex: stops before 0.3 m (72 simulated approaches) | **99%** | 53% | 96% (fixed 0.45 m threshold) |
| Steering: turns toward a target 30° to one side | **yes** | 2 of 10 shuffles | not compared |
| Memory: false alarms per minute after training (started at 5.57) | 0.11 | 0.79 | **0.02** (lookup table) |
| Memory: real threats still caught | 545 of 545 | 501 of 545 | 545 of 545 |
| Real robots: both dogs reached the shared exit | 3 of 9 runs | not tested | not tested |

The lookup table beats the fly memory on its own task. What the memory result shows is that the fly's real wiring learns this better than shuffled or random wiring does. [Limits](#limits) lists what we have not shown.

## How it fits together

![Architecture: camera and dogs on the floor, two fly brains, depth service and the Hive on a laptop, and browser pages](docs/images/architecture.svg)

The dogs are [Petoi Bittle X](https://www.petoi.com/) robots, each about the size of a hand. Their own boards only run the legs. Each dog's "brain" is a Python program on a laptop, connected over Bluetooth. A XIAO ESP32S3 Sense board on dog A streams pictures over Wi-Fi.

![The two robot dogs, one carrying its camera and cables, beside the green can used as the exit](docs/images/robots.jpg)

Each dog repeats the same loop ten times a second:

![The eight steps of the decision loop, the six behaviours, and how a turn command becomes a gait](docs/images/decision-loop.svg)

Nothing slow runs inside that loop. Network calls, memory updates and camera reads each have their own thread, so a Wi-Fi hiccup cannot freeze a walking robot. When the program ends for any reason, the first thing it does is make the dog lie down.

## The backend

### The Hive: one map for every dog

The Hive ([`vdog/hive/server.py`](vdog/hive/server.py)) is a small FastAPI server. Dogs report to it, and they read from it. They never talk to each other directly, so adding a third dog means starting one more program.

![The 2-D map replaying the real 15:08 mission](docs/images/map-2d.png)

*The firefighter map, replaying a real mission from its logs. Dog A has reached the exit at (0.90, 1.53). Dog B, which never saw it, is on its way. The faint exits at the edges are single, uncertain sightings that the Hive does not trust yet.*

**How sightings become landmarks.** A colour detector is easily fooled, so one sighting is not believed straight away.

1. A dog sees green. Its position, heading and the size of the green patch give an estimated spot on the floor.
2. If an exit is already pinned within 0.6 m, the two are averaged, weighted by confidence. Otherwise a new pin is made.
3. Evidence adds up: `confidence = 1 - e^(-evidence / 2)`. If two different dogs agree, the remaining doubt is halved.
4. A glimpse from far away counts for at most 0.35. Walking up to within range and looking again counts for up to 0.95.
5. At 0.2 confidence the dogs will walk to an exit. At 0.3 the map will route people to it.

**How routes are found.** The floor is a grid of 10 cm squares. Furniture is grown by 20 cm so a route never scrapes past it, and A* finds the shortest path from any point to the nearest trusted exit.

![Exit route page with arrows over the whole floor pointing to the exit](docs/images/exit-route.png)

*The exit route page during the same replay. From any spot, follow the grey arrows.*

<details>
<summary><b>Hive API</b></summary>

| Call | What it does |
|---|---|
| `POST /pose` | A dog reports position, heading and gait (5 times a second) |
| `POST /sighting` | A dog reports an exit or extinguisher; returns the fused landmark |
| `POST /visit` | A dog has arrived at a landmark |
| `GET /assign?dog=B&kind=exit` | Where should this dog go next? Prefers landmarks another dog found |
| `GET /route?x=1&y=2` | Shortest path from a point to the nearest trusted exit |
| `POST /synapses`, `GET /synapses?since=0&not_from=B` | Share and collect learned synapse changes |
| `POST /frame?dog=A`, `GET /frame.jpg?dog=A` | Latest camera picture |
| `GET /state`, `WS /ws` | Everything, once or as a live stream |
| `POST /reset` | Clear the map |

State is kept in memory and saved to a JSON file, so a restart does not lose the map. There is no login: run it on a network you trust.

</details>

### The 3-D map

![3-D map with two dogs, exits, extinguishers, furniture and an escape route](docs/images/map-3d.png)

*The 3-D view of the same shared map, shown here with its built-in demo data in an 8 x 6 m room.*

### Distance from a single camera

Dog A judges distance from its camera picture alone, with [`scripts/depth_cloud.py`](scripts/depth_cloud.py). It runs Depth Anything V2 (metric, indoor, small) on the laptop's GPU at about 28 ms a picture, four pictures a second.

![A real robot camera frame, its estimated depth, and the nearest obstacle on the left, centre and right](docs/images/depth.png)

Each depth picture is used twice:

- **For the reflex.** Keep only points 3 to 45 cm above the floor and within 3 m. Split them into left, centre and right, and take the near edge of each (the 10th percentile, so one bad pixel cannot cause a stop).
- **For the map.** Every point is placed in the room using the dog's position and added to a coloured 3-D cloud of 5 cm cubes, which fills in as the dog moves.

### The camera

[`vdog/hive/xiao`](vdog/hive/xiao) holds the firmware: 320 x 240 JPEG over Wi-Fi, with a fallback to its own access point and then to a USB cable. If the stream freezes, the dog ignores pictures older than half a second. Our [code review on the day](#what-went-wrong-and-what-fixed-it) found that without this, a frozen picture would make the dog walk forward forever.

## The fly circuits

The circuits come from Neuraffica's [flybrain](https://github.com/Neuraffica/flybrain) starter kit, which extracts them from FlyWire. We connected them to a camera, to depth, and to each other.

### Steering: the picture drives the fly's visual neurons

Flies track small moving objects with **LC10a** neurons, each watching its own slice of the visual field. They feed a few neurons in between, and those drive **DNa02**, one on each side of the brain. When the left one is more active, the fly turns left.

The kit feeds this circuit one number, the direction of the target. We replaced that with the picture itself ([`vdog/hive/flyeye.py`](vdog/hive/flyeye.py)): each LC10a neuron is driven by how much green falls inside its own slice. No target direction is worked out beforehand. The circuit does it.

![From camera picture, to green per column, to the drive on 232 LC10a neurons, to the DNa02 output](docs/images/fly-eye.png)

Does the fly's wiring matter here? Below, blue excites and red inhibits. In the real circuit, the left eye and right eye stay in separate columns. Shuffling mixes them, and the sense of direction goes with it.

![Wiring matrices of the real and the shuffled pursuit circuit](docs/images/pursuit-wiring.png)

![Turn command against target direction: the real wiring turns toward the target, shuffled copies mostly do not](docs/images/steering-curve.png)

With the target 30° to the left, the real wiring commands a strong left turn. Eight of ten shuffled copies turn the wrong way, and all ten are weak.

### Reflex: the escape circuit stops the dog

Flies escape a swatter through **LC4** and **LPLC2** neurons, which respond to things growing in view, and the **giant fibre**, which triggers the jump. We feed the left and right obstacle distances into that circuit ([`vdog/hive/obstacle.py`](vdog/hive/obstacle.py)). When it fires, it overrides everything else for 2.5 seconds: stop, back up, turn away from the closer side.

![Share of approaches stopped in time: fly 99%, threshold 96%, fly without averaging 82%, shuffled 53%](docs/images/obstacle-eval.png)

Two adjustments were needed, and both matter when reading that chart:

- **The trigger level was lowered by hand**, from 1 to 0.3. The circuit was tuned for a fast hand swipe, and a walking dog approaches things slowly.
- **Two mirrored copies are averaged.** This one fly's brain is lopsided: its right giant fibre gets about half again as many of these synapses as its left. Run raw, it misses many obstacles on one side (82%).

### Heading: the fly's compass

The kit's ring attractor, built from the fly's central complex, turns the motion sensor into a heading. It works, but it carries a bias of up to about 25° depending on direction. In simulation that more than doubled the map error (0.42 m against 0.18 m), so **the real missions used the plain gyro heading** and logged the ring beside it.

## Training the memory

The steering and reflex circuits are fixed. The memory is the part that **learns**.

### The problem it solves

The escape circuit is jumpy. It fires at a cart that always stops short just as it fires at something about to hit the robot: more than five false alarms a minute in our simulated rooms. A fly would learn to ignore the cart. So should the robot, without ever ignoring a real threat.

We trained on six kinds of approach, as the robot's two infrared sensors would see them. Three end in contact. Three look alarming and then stop.

![Six approach patterns on the left and right sensors](docs/images/training-patterns.png)

The memory has to act before the reflex fires, so a small classifier names the pattern from its first 150 ms. It is right 99% of the time.

### The network

![The mushroom body: pattern in, Kenyon cells, plastic connections to output neurons, dopamine](docs/images/mushroom-body.svg)

Flies learn which smells matter in the **mushroom body**. We used a spiking simulation of it, with 6,479 neurons wired as in FlyWire. Each approach pattern plays the part of a smell: it stimulates its own pair of virtual electrodes, which wakes its own small group of Kenyon cells.

Learning follows the fly's rule. When a pattern turns out harmless, dopamine neurons fire. Wherever dopamine meets a Kenyon cell that was just active, that connection weakens. After enough repeats, a harmless pattern barely gets a response. There is no backpropagation and no loss function: the 21,438 plastic connections change only by this local rule.

### One trial

![Timeline of a safe trial, a threat trial and the wrong-time control](docs/images/training-trial.svg)

The quiet gaps turned out to be essential. With trials back to back, leftover dopamine spread onto the next pattern: the threat pattern's connections fell to 0.65 of their strength, almost as far as the safe pattern's 0.55. With the gaps, the memory became specific.

### From trials to a score

![Training pipeline: make a room, test before, train, set gates, test after](docs/images/training-pipeline.svg)

The memory never triggers or blocks the reflex itself. It only raises the trigger level for patterns it has learned are harmless. Here is the effect on one cart that stops short:

![Reflex Studio: the same approach before and after learning](docs/images/reflex-studio.png)

*Reflex Studio ([`vdog/studio`](vdog/studio)), our page for stepping through episodes. This example uses the lookup-table baseline's gate. The fly memory sets its gates the same way.*

### What happened

![Training curves: false alarms per minute against training episodes for each wiring and the lookup table](docs/images/training-curves.png)

| After 60 training episodes | False alarms per minute (95% interval) | Threats caught | Reaction to real threats |
|---|---|---|---|
| No memory | 5.57 (4.97 to 6.18) | 545 of 545 | 55 ms |
| **Fly wiring** | **0.11 (0.02 to 0.23)** | **545 of 545** | 80 ms |
| Shuffled wiring | 0.79 (0.36 to 1.26) | 501 of 545 | 77 ms |
| Random wiring | 4.41 (3.33 to 5.44) | 545 of 545 | 60 ms |
| Lookup table (baseline) | 0.02 (0.00 to 0.04) | 545 of 545 | 55 ms |

- **The fly wiring cut false alarms by 98%** and kept every real threat. The price is about 25 ms of reaction time.
- **The 44 threats shuffled wiring missed all come from one seed of ten**, where it learned to ignore every threat. The other nine caught them all.
- **The lookup table wins.** It counts how often each pattern was harmless, and for six tidy patterns nothing beats counting.

### The version that failed first

Our first version applied dopamine to every output neuron at once. It learned, but **random wiring learned better than the real brain**. By our own test, the fly's wiring was not helping.

![Version 1 and version 2 compared across wirings and controls](docs/images/training-controls.png)

A real fly does not flood its brain with dopamine. Specific dopamine neurons reach specific output neurons. In version 2 we stimulated the simulated fly's own dopamine neurons (types PAM12, PAM13 and PAM14) and let the connectome decide where the dopamine went. That reversed the order: real wiring now learns best, and random wiring hardly learns at all.

The method was settled on seeds 0 to 2, then tested once on seeds 3 to 12. One control is imperfect. Dopamine at the wrong time should teach nothing, and with fly wiring it still cut false alarms to 2.08. So part of the effect is general weakening and not a specific memory.

### Looking inside

![Learned threat value for harmless and threatening patterns under each wiring](docs/images/learned-values.png)

With real wiring, harmless patterns drop clearly below threats (0.80 against 0.91). With shuffled wiring they overlap (0.88 against 0.90). With random wiring almost nothing changes.

![Distribution of synapse changes in one trained memory, and the response left for each landmark](docs/images/synapse-change.png)

Training is cheap but not instant. The two sweeps came to 240 runs and about six hours of simulated brain time. The second one, 90 runs, took 76 minutes on five laptop cores.

## Sharing a memory between dogs

Because both dogs have the same wiring, what one learns can be **copied as a list of synapse changes**. Dog A sends messages like "connection 1,207 is now 12% weaker" for a few thousand connections, and dog B applies the same changes to its own brain ([`vdog/hive/synapse_share.py`](vdog/hive/synapse_share.py)).

For this test the patterns stand for landmarks, exit and extinguisher, and dog B is never trained.

![Dog B's response after receiving nothing, dog A's memory, or dog C's memory](docs/images/synapse-sharing.png)

With real wiring, dog B picks up what the sender learned: the exit from dog A, the extinguisher from dog C, in all five seeds. With shuffled wiring the message loses its meaning. Two memories can also be merged by keeping the weaker value for each connection, and receiving the same message twice changes nothing.

**On the robots, this memory is replayed and not learned live.** Simulating the full mushroom body is too slow to run beside two walking dogs. Each dog therefore loads changes computed beforehand, and sends them through the Hive when it confirms its first landmark. In real runs these messages were about 4,000 connections long. The code labels them `replayed_from_simulation`.

## On the real robots

![Map and timeline of the real 15:08 mission](docs/images/real-mission.png)

This is the run we are proudest of. Dog A explored for a minute, its reflex firing eight times along the way. It found the green object, walked up to it and pinned it. Dog B was on the far side facing away, with no camera. It turned round and walked to the same spot.

<img src="docs/images/dog-finds-exit.webp" width="360" alt="Overhead view of a dog walking up to the green can and nudging it">

All nine goal runs on real hardware, in order:

| Time | Exit pinned at | Dog A arrived | Dog B arrived | What happened |
|---|---|---|---|---|
| 14:56 | 26 s | no | no | Steering went weak when the exit was behind the dog |
| 14:59 | 25 s | 26 s | no | The pin was in the wrong place, next to dog A |
| 15:01 | 28 s | no | no | Turning on the spot did not work on carpet |
| 15:04 | 20 s | no | no | Both dogs walked away from the exit: turn direction was reversed |
| 15:07 | 30 s | stopped early | 50 s | First real arrival |
| **15:08** | **62 s** | **65 s** | **82 s** | **Both arrived, with dog B blind** |
| 15:12 | never | no | no | Confidence reached 0.28; the level was 0.30 |
| 15:15 | 14 s | 19 s | 14 s | Both arrived; the laptop's camera was the eye, and dog B was already close |
| 15:16 | 12 s | 19 s | 12 s | Both arrived; dog B was already close |

### What went wrong, and what fixed it

| Problem | Fix |
|---|---|
| Feet catch on carpet, so turning on the spot barely turns the dog | Walk a curve instead (`VDOG_NO_SPIN=1`) |
| The motion sensor counts turns the opposite way from the code | `--yaw-sign -1` |
| The exit can be outside the fly's field of view | Beyond 70°, turn to face it first and then let the circuit steer |
| The detector expects an A4 sign and judges a small can to be far away | Tell it the real width (`--exit-w`) |
| A frozen camera picture looks like a target that never gets closer | Ignore pictures older than half a second |
| The exit itself sets off the obstacle reflex | Switch the reflex off within 1 m of the goal |

### One dog or two?

![One dog against two dogs in simulation: landmarks found, room covered, false landmarks](docs/images/two-dogs.png)

In simulation, two dogs found all four landmarks in every run. One dog never did in 90 seconds. Two dogs also make more false pins, because each adds its own uncertain glimpses. Most of the gain comes from starting in different halves of the room, not from clever cooperation.

## Limits

- **It finds green things, not exits.** There is no sign reading. A green can works, and so does a green shirt.
- **Positions drift.** Each dog estimates where it is from step counting and its motion sensor. "Arrived" means within 0.6 m of the pin by the dog's own estimate. We did not measure true positions.
- **The robot results are a demonstration, not a measurement.** There were nine runs, we fixed things between them, and no shuffled circuit was tried on the robots.
- **The obstacle, memory and two-dog numbers are simulations.** On the robots the memory has no effect on how they move.
- **The fly circuits are not better than simple code here.** The reflex is level with a plain threshold (99% and 96%), and the lookup table beats the memory. The finding is that real wiring beats shuffled wiring.
- **A plain distance threshold gives no false alarms** on the six training patterns. It is slower to react, 113 ms against 55 ms. A jumpy, fast reflex is the case where a memory helps.
- **Never tested in smoke, heat or the dark.** Colour cameras do not see through smoke. A real version would need thermal or radar sensing.

## Run it

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and the Neuraffica kit next to this folder.

```bash
git clone https://github.com/brianhuang32007-cmyk/Neuraffica-Hackathon-HiveFly-3rd-Place-.git hivefly
git clone https://github.com/Neuraffica/flybrain.git
git -C flybrain checkout 7430231        # the version we used

cd hivefly
uv venv --python 3.11
uv pip install -r requirements.txt \
  -e ../flybrain/packages/flybrain-data -e ../flybrain/packages/flybrain-models -e ../flybrain/packages/flybrain-edge
export PYTHONPATH=.
```

**Watch the real mission again, no robots needed**

```bash
.venv/bin/python -m vdog.hive.server --state ''       # terminal 1, then open http://127.0.0.1:8800
.venv/bin/python scripts/replay_mission.py --speed 2  # terminal 2
.venv/bin/python scripts/serve_evac.py                # optional: exit route page on :8880
.venv/bin/python scripts/serve_3d.py                  # optional: 3-D map on :8860
```

**Run both brains on simulated dogs**

```bash
.venv/bin/python -m vdog.hive.server --state '' --layout results/hive/twodog/layout.json   # terminal 1
.venv/bin/python -m vdog.hive.node --dog A --mock --camera mock --layout results/hive/twodog/layout.json --duration 60   # terminal 2
.venv/bin/python -m vdog.hive.node --dog B --mock --camera mock --layout results/hive/twodog/layout.json --duration 60   # terminal 3
```

Add `--brain rewired` to steer with shuffled wiring.

<details>
<summary><b>Run it on real dogs</b></summary>

1. Measure the floor and write it to `room/layout.json`. The dogs refuse to walk without it.
2. Flash the camera: [`vdog/hive/xiao/README.md`](vdog/hive/xiao/README.md).
3. Start the depth service in its own environment, because it needs newer packages:
   ```bash
   uv venv .venv-depth --python 3.11
   uv pip install --python .venv-depth torch transformers opencv-python-headless pillow requests
   .venv-depth/bin/python scripts/depth_cloud.py --camera http://hivecam-a.local/capture
   ```
   It listens on every network interface and shows the live camera, so use a network you trust.
4. Start the Hive, then the mission:
   ```bash
   DOG_A_BLE=BittleXX DOG_B_BLE=BittleYY YAW_SIGN=-1 sh scripts/live_mission.sh 110
   ```
   On a Mac, the terminal may not be allowed to use Bluetooth. The kit has a helper for that:
   run `uv run flybrain-bittle ble-run -- sh -c '...'` from the `flybrain` folder, with the line above
   (and the full path to the script) inside the quotes.

The legs only move with `--i-have-space`, which the mission script passes. Keep a person beside the dogs.

</details>

<details>
<summary><b>Retrain the memory</b></summary>

Training runs on VirtualDish, a teammate's spiking simulator of the fly mushroom body. **It is private and not part of this repository**, so `vdog/brain.py`, `vdog/brain_dan.py` and the training sweeps cannot run without it. Everything else works, including the trained weights the dogs use. With VirtualDish installed:

```bash
.venv/bin/python -m vdog.farm --seeds 10 --workers 12   # version 1
.venv/bin/python scripts/sweep_dan.py                   # version 2, the one reported above
.venv/bin/python scripts/share_demo.py                  # memory sharing
```

The baselines need no simulator: `.venv/bin/python -m vdog.farm --only table,none`.

</details>

**Tests and figures**

```bash
.venv/bin/python -m pytest -q                       # simulator tests are skipped if it is missing
.venv/bin/python docs/figures/make_figures.py       # every chart on this page, from results/
python docs/figures/make_diagrams.py                # every diagram
```

## Code map

| Path | What is in it |
|---|---|
| [`vdog/hive/node.py`](vdog/hive/node.py) | A dog's whole program: senses, behaviours, legs, sharing |
| [`vdog/hive/server.py`](vdog/hive/server.py), [`layout.py`](vdog/hive/layout.py) | The Hive: landmark fusion, targets, routes |
| [`vdog/hive/flyeye.py`](vdog/hive/flyeye.py) | Camera picture to LC10a neurons |
| [`vdog/hive/obstacle.py`](vdog/hive/obstacle.py) | Depth to escape circuit to a back-up-and-turn |
| [`vdog/hive/detect.py`](vdog/hive/detect.py), [`odometry.py`](vdog/hive/odometry.py) | Colour detection; heading and position |
| [`vdog/hive/memory_hook.py`](vdog/hive/memory_hook.py), [`synapse_share.py`](vdog/hive/synapse_share.py) | Loading, sending and merging learned synapses |
| [`vdog/hive/map/`](vdog/hive/map) | The four browser pages |
| [`vdog/hive/xiao/`](vdog/hive/xiao) | Camera firmware and reader |
| [`vdog/brain.py`](vdog/brain.py), [`brain_dan.py`](vdog/brain_dan.py) | The trainable memory, versions 1 and 2 |
| [`vdog/episodes.py`](vdog/episodes.py), [`room.py`](vdog/room.py), [`reflex.py`](vdog/reflex.py) | Training patterns, rooms, and the gated reflex |
| [`vdog/farm.py`](vdog/farm.py), [`analysis.py`](vdog/analysis.py) | Training sweeps and statistics |
| [`vdog/nvidia/`](vdog/nvidia) | An experiment with NVIDIA Cosmos for generating test clips; not used in the results |
| [`scripts/`](scripts) | Depth service, mission launcher, replay, evaluations |
| [`results/`](results) | The recorded data behind every chart |

## Credits and licence

- **Fly circuits, robot link and firmware tools:** [Neuraffica flybrain](https://github.com/Neuraffica/flybrain), PolyForm Noncommercial 1.0.0. HiveFly builds on it, so use HiveFly for noncommercial purposes only. See [NOTICE.md](NOTICE.md).
- **Connectome:** the FlyWire consortium (Dorkenwald et al. 2024; Schlegel et al. 2024), CC BY 4.0.
- **Mushroom body simulator:** VirtualDish, by a teammate, used with permission and not included.
- **Depth:** [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), downloaded when the depth service first runs.
