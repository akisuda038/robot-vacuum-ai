# Robot Vacuum Navigation

A robot vacuum with a low battery has to reach its charger on a 5×5 grid without falling into a pit. The catch is that its wheels slip: 20% of the time it moves in a random direction. I compared four ways to solve this.

## Results

| Method | Reached charger | Fell in pit | Average reward |
|---|---|---|---|
| A* (fixed plan) | 29% | 17% | -5.8 |
| Genetic algorithm | 36% | 63% | -10.1 |
| Value iteration | 99.9% | 0.1% | 1.3 |
| Q-learning | 99.5% | 0.5% | 1.0 |

Average of 20 full runs (random seeds 0 to 19), with 500 test trips per method in each run. The robot can also run out of steps, so the first two columns don't always add up to 100%.

## What the results show

- **A\*** finds the shortest path, but it follows a fixed list of moves. One slip and the rest of the plan is wrong.
- **Value iteration** knows how often the wheels slip, so it plans a move for every square and stays away from the pit.
- **Q-learning** is never told about the slipping. It learns from 5,000 practice trips and ends up almost as good.
- **The genetic algorithm** was not reliable. Its success rate went from 0% to 98% depending on the run. It only replaces two policies per generation, so it can get stuck early.

## Run it

Needs only Python 3, no extra packages.

```bash
python3 stochastic_gridworld.py
```

It prints each method's path or policy, its scores and a heat map of the squares it visited.
