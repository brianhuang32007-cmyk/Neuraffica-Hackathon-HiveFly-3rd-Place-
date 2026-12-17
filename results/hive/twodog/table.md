| brain | pose heading | dogs | seeds | landmarks found (of 4) | mean map error (m) | time to find all (s) [runs] | explored (Hive map) | explored (true path) | false landmarks |
|---|---|---|---|---|---|---|---|---|---|
| connectome | gyro | 1 | 3 | 2.67 +- 0.47 [2, 3, 3] | 0.18 +- 0.06 | n/a [0/3] | 0.28 +- 0.02 | 0.24 +- 0.08 | 1.00 +- 0.82 |
| connectome | gyro | 2 | 3 | 4.00 +- 0.00 [4, 4, 4] | 0.16 +- 0.01 | 52 +- 12 [3/3] | 0.52 +- 0.01 | 0.47 +- 0.06 | 2.33 +- 0.47 |
| connectome | ring | 1 | 3 | 2.33 +- 0.47 [2, 2, 3] | 0.42 +- 0.11 | n/a [0/3] | 0.30 +- 0.02 | 0.24 +- 0.02 | 2.00 +- 0.82 |
| connectome | ring | 2 | 3 | 4.00 +- 0.00 [4, 4, 4] | 0.37 +- 0.04 | 58 +- 16 [3/3] | 0.51 +- 0.03 | 0.44 +- 0.06 | 5.00 +- 0.82 |
| baseline | ring | 1 | 3 | 2.67 +- 0.47 [3, 2, 3] | 0.15 +- 0.10 | n/a [0/3] | 0.24 +- 0.03 | 0.21 +- 0.06 | 1.67 +- 1.25 |
| baseline | ring | 2 | 3 | 4.00 +- 0.00 [4, 4, 4] | 0.14 +- 0.04 | 58 +- 5 [3/3] | 0.50 +- 0.03 | 0.47 +- 0.02 | 1.67 +- 0.47 |
| rewired | ring | 1 | 3 | 2.67 +- 0.47 [3, 2, 3] | 0.39 +- 0.17 | n/a [0/3] | 0.28 +- 0.03 | 0.25 +- 0.05 | 1.33 +- 0.47 |
| rewired | ring | 2 | 3 | 3.67 +- 0.47 [3, 4, 4] | 0.24 +- 0.09 | 64 +- 11 [2/3] | 0.50 +- 0.08 | 0.45 +- 0.05 | 2.33 +- 0.47 |

**Setup.** 90 s per run, in real time (the node has no speed-up). 3 seeds per row. Each run used a real Hive (`server.create_app`) on its own port (8821-8844) and real `vdog.hive.node` instances (`--mock --camera mock`), with the dogs on threads inside a worker process (2 workers + parent = 3 processes). Starts: A (1,1) and B (7,1), both facing 90 deg; B's seed is A's + 1000. Truth: 2 exits and 2 extinguishers (layout.json). A Hive landmark counts as found if it has the same kind and lies within 1.0 m of a true landmark. "False" = a Hive landmark with no true landmark of its kind within 1.0 m. Explored = share of 0.1 m cells within 1 m of a path: "Hive map" uses the odometry paths, "true path" the simulated ones.

**Findings (honest):**
- Two dogs beat one dog on coverage. They found all 4 landmarks in 3/3 seeds for each heading mode, in 35-74 s. One dog found 2-3 of 4 and never all 4 in 90 s. Explored area was about 2x larger (0.47 vs 0.24 of the room). This is mostly division of labour (the dogs start in opposite halves), not cooperation: the dogs do not use each other's map while exploring.
- Map error barely changes with two dogs: 0.37 vs 0.42 m (ring), 0.16 vs 0.18 m (gyro). Seed spread overlaps. The heading source matters much more: the connectome ring compass, with its angle-dependent bias, gives about 2.3x the error of the gyro integrator.
- Two dogs also make MORE false landmarks (ring: 5.0 vs 2.0; gyro: 2.3 vs 1.0). Each dog's far, unconfirmed sightings (range from apparent width, odometry heading error) fall outside the Hive's 0.6 m merge radius, and two dogs post twice as many of them. Ring heading makes this worse.
- Steering brain (ring heading): baseline 2 dogs 4.0/4, 0.14 m; connectome 4.0/4, 0.37 m; rewired 3.67/4, 0.24 m. With `--brain baseline` the pose heading falls back to the gyro integrator (there is no ring), so the lower error comes from the heading, not the steering. 3 seeds cannot separate connectome steering from rewired steering.
- Caveats: the mock camera sees the true pose, with no occlusion by boxes and a 5 m range. The speed errors are only +-8%. This is a simulation, not robot data.
