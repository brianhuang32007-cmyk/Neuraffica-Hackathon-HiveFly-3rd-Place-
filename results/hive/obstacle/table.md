# Obstacle avoidance: synthetic replay (scripts/obstacle_eval.py)

72 approaches per avoider (left/centre/right x 0.1/0.2/0.3/0.4 m/s x 6), 36 non-threat runs (pass-by at 0.8 m left/right, static clutter at 1.0 m); readings at 4 Hz, 10% multiplicative noise, 10% dropouts.

| avoider | stop before 0.3 m | mean stop dist (m) | false stops (non-threat) | correct turn side | stop L / C / R |
|---|---|---|---|---|---|
| fly | 99% | 0.55 | 0% | 100% | 23/24 / 24/24 / 24/24 |
| fly (no mirror) | 82% | 0.57 | 6% | 100% | 11/24 / 24/24 / 24/24 |
| rewired | 53% | 0.49 | 0% | 100% | 5/24 / 24/24 / 9/24 |
| threshold | 96% | 0.43 | 0% | 100% | 24/24 / 22/24 / 23/24 |
