import random
import heapq
from collections import defaultdict

# -------------------------------------------------
# Environment
# -------------------------------------------------

ARROWS = {
    "U": "↑",
    "D": "↓",
    "L": "←",
    "R": "→"
}

class Gridworld:
    """Simple gridworld environment with stochastic actions, a goal, and a pit."""

    def __init__(self, goal, pit, width=5, height=5, slip_prob=0.2):
        self.width = width
        self.height = height
        self.slip_prob = slip_prob
        self.actions = ["U","D","L","R"]
        self.goal = goal  # e.g. (4,4)
        self.pit = pit

    def in_bounds(self, s):
        """Returns True if a state lies within the grid boundaries."""
        x, y = s
        return 0 <= x < self.width and 0 <= y < self.height

    def reward(self, next_state):
        """Returns rewards for goal, pit, and regular squares."""
        if next_state == self.goal:
            return 10
        if next_state == self.pit:
            return -10
        return -1

    def move(self, state, action):
        """Maps direction to resulting new coordinates."""
        x, y = state

        if action == "U":
            nxt = (x, y - 1)
        elif action == "D":
            nxt = (x, y + 1)
        elif action == "L":
            nxt = (x - 1, y)
        else:
            nxt = (x + 1, y)

        if not self.in_bounds(nxt):
            return state
        return nxt

    def stochastic_step(self, state, action):
        """Executes an action with slip noise and returns the next state and reward."""
        if random.random() > self.slip_prob:
            a = action
        else:
            a = random.choice(self.actions)

        next_state = self.move(state, a)
        reward = self.reward(next_state)
        return next_state, reward

    def states(self):
        """Returns a list of all grid states."""
        return [(x, y) for x in range(self.width) for y in range(self.height)]

    def terminal(self, s):
        return s == self.goal or s == self.pit


# -------------------------------------------------
# Deterministic A* baseline
# -------------------------------------------------

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(grid, start, goal):
    frontier = []
    heapq.heappush(frontier, (0, start))

    came_from = {}
    cost_so_far = {}

    came_from[start] = None
    cost_so_far[start] = 0

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal:
            break

        for a in grid.actions:
            nxt = grid.move(current, a)

            # Don't push any future actions from the pit!
            if nxt == grid.pit:
                continue

            # Minimize cost in A*, so we must negate the reward
            step_cost = -grid.reward(nxt)
            new_cost = cost_so_far[current] + step_cost

            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + manhattan(nxt, goal)
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current

    return came_from

def reconstruct_astar_path(came_from, start, goal):
    """Reconstructs the path from start to goal using A* parent pointers."""
    if goal not in came_from:
        return None

    path = []
    current = goal

    while current != start:
        path.append(current)
        current = came_from[current]
    path.append(start)
    path.reverse()
    return path

def path_to_actions(path):
    """Converts a list of states into the actions needed to follow that path."""
    actions = []
    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]
        if x2 == x1 + 1:
            actions.append("R")
        elif x2 == x1 - 1:
            actions.append("L")
        elif y2 == y1 + 1:
            actions.append("D")
        elif y2 == y1 - 1:
            actions.append("U")
    return actions


# -------------------------------------------------
# Genetic Algorithm
# -------------------------------------------------

def random_policy(grid):
    """Creates a random action policy for every nonterminal state."""
    policy = {}
    for s in grid.states():
        if not grid.terminal(s):
            policy[s] = random.choice(grid.actions)
    return policy

def policy_fitness(grid, start, policy, episodes=80):
    """Gets the mean reward per episode of stochastic passes through grid for a given policy"""
    total_reward = 0
    for _ in range(episodes):
        s = start
        episode_reward = 0
        for _ in range(100):
            if grid.terminal(s):
                break
            a = policy[s]
            s, r = grid.stochastic_step(s, a)
            episode_reward += r
        total_reward += episode_reward

    return total_reward / episodes

def tournament_select(scored_population, k=3):
    """Randomly samples k individuals and returns the one with the best fitness."""
    competitors = random.sample(scored_population, k)
    competitors.sort(reverse=True, key=lambda x: x[0])
    return competitors[0][1]

def mutate(grid, policy, mutation_rate=0.1):
    """Randomly modifies actions in a policy to introduce variation."""
    new_policy = policy.copy()
    for s in new_policy:
        if random.random() < mutation_rate:
            new_policy[s] = random.choice(grid.actions)
    return new_policy

def crossover(p1, p2):
    """Creates a child policy by mixing actions from two parent policies."""
    child = {}
    for s in p1:
        if random.random() < 0.5:
            child[s] = p1[s]
        else:
            child[s] = p2[s]
    return child

def genetic_policy_search(grid, start, pop_size=50, generations=60):
    """Evolves a population of policies using selection, crossover, and mutation."""
    population = [random_policy(grid) for _ in range(pop_size)]
    for g in range(generations):
        scored = [(policy_fitness(grid, start, p), p) for p in population]
        scored.sort(reverse=True, key=lambda x: x[0])
        print("Generation", g, "best fitness", scored[0][0])

        population = [p for _, p in scored]
        p1 = tournament_select(scored)
        p2 = tournament_select(scored)
        child1 = crossover(p1, p2)
        child1 = mutate(grid, child1)
        child2 = crossover(p2, p1)
        child2 = mutate(grid, child2)

        population[-1] = child1
        population[-2] = child2

    best = max(population, key=lambda p: policy_fitness(grid, start, p))
    return best


# -------------------------------------------------
# Value Iteration
# -------------------------------------------------

def value_iteration(grid, gamma=0.9, iterations=100):
    """Computes an optimal policy using the value iteration dynamic programming update."""
    V = defaultdict(float)
    policy = {}

    for _ in range(iterations):
        newV = defaultdict(float)
        for s in grid.states():
            if grid.terminal(s):
                continue

            best_v = float("-inf")
            best_a = None

            for intended_action in grid.actions:
                val = 0
                for actual_action in grid.actions:
                    if actual_action == intended_action:
                        prob = (1 - grid.slip_prob) + (grid.slip_prob / 4)
                    else:
                        prob = grid.slip_prob / 4

                    nxt = grid.move(s, actual_action)
                    r = grid.reward(nxt)
                    val += prob * (r + gamma * V[nxt])

                if val > best_v:
                    best_v = val
                    best_a = intended_action

            newV[s] = best_v
            policy[s] = best_a

        V = newV

    return V, policy


# -------------------------------------------------
# Q-Learning
# -------------------------------------------------

def q_learning(grid, episodes=5000, alpha=0.1, gamma=0.9, epsilon=0.1):
    """Learns a policy through repeated interaction with the environment."""
    Q = defaultdict(float)
    start = (0, 0)

    for _ in range(episodes):
        s = start

        while not grid.terminal(s):
            if random.random() < epsilon:
                a = random.choice(grid.actions)
            else:
                a = max(grid.actions, key=lambda act: Q[(s, act)])

            s_prime, r = grid.stochastic_step(s, a)
            best_next = max(Q[(s_prime, a2)] for a2 in grid.actions)
            Q[(s, a)] += alpha * (r + gamma * best_next - Q[(s, a)])
            s = s_prime

    policy = {}
    for s in grid.states():
        policy[s] = max(grid.actions, key=lambda a: Q[(s, a)])
    return Q, policy


# -------------------------------------------------
# Visualization
# -------------------------------------------------

def visualize_path(grid, path, start):
    """Displays a grid showing the deterministic path produced by A*."""
    path_set = set(path) if path else set()
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            s = (x, y)
            if s == start:
                row.append("S")
            elif s == grid.goal:
                row.append("G")
            elif s == grid.pit:
                row.append("X")
            elif s in path_set:
                row.append("*")
            else:
                row.append(".")
        print(" ".join(row))
    print()

def visualize_policy(grid, policy, start):
    """Displays the action chosen by a policy in each grid cell."""
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            s = (x, y)
            if s == start:
                row.append("S")
            elif s == grid.goal:
                row.append("G")
            elif s == grid.pit:
                row.append("X")
            elif s in policy:
                row.append(ARROWS[policy[s]])
            else:
                row.append(".")
        print(" ".join(row))
    print()

def print_visit_heatmap(grid, visits):
    """Prints a heatmap showing how often each state was visited during evaluation."""
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            s = (x, y)
            if s == grid.goal:
                row.append("  G ")
            elif s == grid.pit:
                row.append("  X ")
            else:
                row.append(f"{visits[s]:4}")
        print(" ".join(row))


# -------------------------------------------------
# Run algorithms
# -------------------------------------------------

def run_astar_episode(grid, start, actions, visits=None):
    """Execute the fixed A* action sequence in the stochastic world.
    If a visits dictionary is provided, state visit counts are recorded."""
    s = start
    total_reward = 0

    if visits is not None:
        visits[s] += 1

    for a in actions:
        s, r = grid.stochastic_step(s, a)
        total_reward += r

        if visits is not None:
            visits[s] += 1

        if grid.terminal(s):
            break

    return s, total_reward

def run_policy_episode(grid, start, policy, visits=None, max_steps=100):
    """Executes a policy in the stochastic environment.
    If a visits dictionary is provided, state visit counts are recorded."""
    s = start
    total_reward = 0

    if visits is not None:
        visits[s] += 1

    for _ in range(max_steps):
        if grid.terminal(s):
            break
        a = policy[s]
        s, r = grid.stochastic_step(s, a)
        total_reward += r
        if visits is not None:
            visits[s] += 1
    return s, total_reward

def evaluate_agent(grid, start, runner, runs=500, track_visits=False):
    """Runs multiple episodes to measure success rate, pit rate, and average reward."""
    successes = 0
    pits = 0
    rewards = []
    visits = defaultdict(int) if track_visits else None

    for _ in range(runs):
        final_state, total_reward = runner(visits)
        rewards.append(total_reward)
        if final_state == grid.goal:
            successes += 1
        if final_state == grid.pit:
            pits += 1

    print("Success rate:", successes / runs)
    print("Pit rate:", pits / runs)
    print("Average reward:", sum(rewards) / len(rewards))
    print()
    return visits


if __name__ == "__main__":
    start = (0, 0)
    goal = (4, 4)
    pit = (0, 3)

    grid = Gridworld(goal, pit)

    print("\nA* deterministic path\n")
    came_from = astar(grid, start, grid.goal)
    path = reconstruct_astar_path(came_from, start, grid.goal)
    visualize_path(grid, path, start)

    print("\nGenetic Algorithm Policy\n")
    ga_policy = genetic_policy_search(grid, start)
    visualize_policy(grid, ga_policy, start)

    print("\nValue Iteration Policy\n")
    V, vi_policy = value_iteration(grid)
    visualize_policy(grid, vi_policy, start)

    print("\nQ-learning Policy\n")
    Q, rl_policy = q_learning(grid)
    visualize_policy(grid, rl_policy, start)

    print("\n--- Evaluating agents in stochastic world ---\n")

    astar_actions = path_to_actions(path)
    print("A* plan evaluation")
    visits_astar = evaluate_agent(
        grid,
        start,
        lambda v: run_astar_episode(grid, start, astar_actions, v),
        runs=500,
        track_visits=True
    )

    print("Genetic algorithm policy evaluation")
    visits_ga = evaluate_agent(
        grid,
        start,
        lambda v: run_policy_episode(grid, start, ga_policy, v),
        runs=500,
        track_visits=True
    )

    print("Value iteration policy evaluation")
    visits_vi = evaluate_agent(
        grid,
        start,
        lambda v: run_policy_episode(grid, start, vi_policy, v),
        runs=500,
        track_visits=True
    )

    print("Q-learning policy evaluation")
    visits_q = evaluate_agent(
        grid,
        start,
        lambda v: run_policy_episode(grid, start, rl_policy, v),
        runs=500,
        track_visits=True
    )

    print("A* visit heatmap")
    print_visit_heatmap(grid, visits_astar)

    print("Genetic Algorithm visit heatmap")
    print_visit_heatmap(grid, visits_ga)

    print("Value Iteration visit heatmap")
    print_visit_heatmap(grid, visits_vi)

    print("Q-learning visit heatmap")
    print_visit_heatmap(grid, visits_q)