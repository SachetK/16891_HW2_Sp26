import copy
import heapq
import time as timer
from collections import Counter, defaultdict

from kr_cbs import detect_collisions_among_all_paths, standard_splitting
from single_agent_planner import (
    a_star,
    build_constraint_table,
    compute_heuristics,
    get_location,
    get_sum_of_cost,
    is_constrained,
    move,
)


def _constraint_key(constraint):
    return (
        constraint['agent'],
        tuple(constraint['loc']),
        constraint['timestep'],
    )


def _constraint_set_key(constraints):
    return frozenset(_constraint_key(constraint) for constraint in constraints)


def _path_signature(paths):
    return tuple(tuple(path) for path in paths)


class SmartKRCBSSolver(object):
    """KRCBS variant with SMART-aware soft costs and post-processing."""

    def __init__(self, my_map, starts, goals, k=0, smart_weights=None, smoothing_rounds=2):
        self.start_time = None
        self.my_map = my_map
        self.starts = starts
        self.goals = goals
        self.num_of_agents = len(goals)
        self.k = k

        self.num_of_generated = 0
        self.num_of_expanded = 0
        self.CPU_time = 0

        self.open_list = []
        self.closed_node_signatures = set()

        self.heuristics = [compute_heuristics(my_map, goal) for goal in self.goals]
        self.hotspot_scores = self._compute_hotspot_scores()
        self.smoothing_rounds = smoothing_rounds

        defaults = {
            'soft_occupancy': 0.45,
            'soft_edge': 0.4,
            'soft_follow': 0.3,
            'soft_wait': 0.2,
            'soft_turn': 0.08,
            'soft_hotspot': 0.15,
            'soft_cell_pressure': 0.12,
        }
        self.smart_weights = defaults
        if smart_weights:
            self.smart_weights.update(smart_weights)

    def _in_map(self, loc):
        return 0 <= loc[0] < len(self.my_map) and 0 <= loc[1] < len(self.my_map[0])

    def _free_neighbors(self, loc):
        neighbors = []
        for direction in range(4):
            nxt = move(loc, direction)
            if self._in_map(nxt) and not self.my_map[nxt[0]][nxt[1]]:
                neighbors.append(nxt)
        return neighbors

    def _compute_hotspot_scores(self):
        scores = {}
        for row in range(len(self.my_map)):
            for col in range(len(self.my_map[0])):
                if self.my_map[row][col]:
                    continue
                loc = (row, col)
                degree = len(self._free_neighbors(loc))
                obstacle_neighbors = 4 - degree
                score = 0.0
                if degree <= 2:
                    score += 1.0
                elif degree >= 3:
                    score += 0.75
                if obstacle_neighbors >= 2:
                    score += 0.25
                if loc in self.starts or loc in self.goals:
                    score += 0.2
                scores[loc] = score
        return scores

    def _is_corridor(self, loc):
        return self.hotspot_scores.get(loc, 0.0) >= 1.0 and len(self._free_neighbors(loc)) <= 2

    def _is_intersection(self, loc):
        return len(self._free_neighbors(loc)) >= 3

    def _local_risk_window(self, loc):
        return self.k + (1 if self.hotspot_scores.get(loc, 0.0) >= 1.0 else 0)

    def _soft_weights(self):
        return {
            'occupancy': self.smart_weights['soft_occupancy'],
            'edge': self.smart_weights['soft_edge'],
            'follow': self.smart_weights['soft_follow'],
            'wait': self.smart_weights['soft_wait'],
            'turn': self.smart_weights['soft_turn'],
            'hotspot': self.smart_weights['soft_hotspot'],
            'cell_pressure': self.smart_weights['soft_cell_pressure'],
        }

    def _build_soft_conflicts(self, paths, excluded_agent):
        vertex_usage = defaultdict(Counter)
        edge_usage = defaultdict(Counter)
        cell_pressure = Counter()
        risk_window = max(1, self.k)

        for agent, path in enumerate(paths):
            if agent == excluded_agent or path is None:
                continue
            last_timestep = len(path) - 1 + risk_window
            for t in range(last_timestep + 1):
                loc = get_location(path, t)
                vertex_usage[t][loc] += 1
                cell_pressure[loc] += 1.0 + 0.25 * self.hotspot_scores.get(loc, 0.0)
                if t == 0:
                    continue
                prev_loc = get_location(path, t - 1)
                edge_usage[t][(prev_loc, loc)] += 1

        return {
            'vertex_usage': dict(vertex_usage),
            'edge_usage': dict(edge_usage),
            'cell_pressure': dict(cell_pressure),
            'hotspot_scores': self.hotspot_scores,
            'risk_window': risk_window,
        }

    def _plan_agent(self, agent, constraints, paths, fallback_path=None):
        soft_conflicts = self._build_soft_conflicts(paths, agent)
        path = a_star(
            self.my_map,
            self.starts[agent],
            self.goals[agent],
            self.heuristics[agent],
            agent,
            constraints,
            soft_conflicts=soft_conflicts,
            soft_weights=self._soft_weights(),
        )
        if path is None:
            path = a_star(
                self.my_map,
                self.starts[agent],
                self.goals[agent],
                self.heuristics[agent],
                agent,
                constraints,
            )
        if path is None:
            return None
        if fallback_path is None:
            return path
        if not self._path_obeys_constraints(agent, fallback_path, constraints):
            return path
        return path

    def _path_obeys_constraints(self, agent, path, constraints):
        constraint_table = build_constraint_table(constraints, agent)
        if is_constrained(path[0], path[0], 0, constraint_table):
            return False
        for timestep in range(1, len(path)):
            if is_constrained(path[timestep - 1], path[timestep], timestep, constraint_table):
                return False
        final_loc = path[-1]
        for timestep in range(len(path), max(constraint_table.keys(), default=-1) + 1):
            if is_constrained(final_loc, final_loc, timestep, constraint_table):
                return False
        return True

    def _refine_paths(self, paths, constraints, rounds=1):
        best_paths = [list(path) for path in paths]
        best_cost = get_sum_of_cost(best_paths)
        agent_order = sorted(
            range(self.num_of_agents),
            key=lambda agent: self.hotspot_scores.get(self.starts[agent], 0.0) + self.hotspot_scores.get(self.goals[agent], 0.0),
            reverse=True,
        )

        for _ in range(rounds):
            improved = False
            for agent in agent_order:
                candidate_path = self._plan_agent(agent, constraints, best_paths, fallback_path=best_paths[agent])
                if candidate_path is None or candidate_path == best_paths[agent]:
                    continue
                candidate_paths = [list(path) for path in best_paths]
                candidate_paths[agent] = candidate_path
                candidate_cost = get_sum_of_cost(candidate_paths)
                if candidate_cost <= best_cost:
                    best_paths = candidate_paths
                    best_cost = candidate_cost
                    improved = True
            if not improved:
                break
        return best_paths

    def push_node(self, node):
        node_signature = (_constraint_set_key(node['constraints']), _path_signature(node['paths']))
        if node_signature in self.closed_node_signatures:
            return
        self.closed_node_signatures.add(node_signature)
        heapq.heappush(
            self.open_list,
            (
                node['soc_cost'],
                len(node['collisions']),
                self.num_of_generated,
                node,
            ),
        )
        self.num_of_generated += 1

    def pop_node(self):
        _, _, _, node = heapq.heappop(self.open_list)
        self.num_of_expanded += 1
        return node

    def _candidate_smoothing_moves(self, paths):
        candidates = []
        for agent, path in enumerate(paths):
            for timestep in range(1, len(path)):
                curr = path[timestep - 1]
                nxt = path[timestep]
                if curr == nxt:
                    continue
                risk = self.hotspot_scores.get(curr, 0.0) + self.hotspot_scores.get(nxt, 0.0)
                if timestep == 1:
                    risk += 0.5
                if risk <= 0:
                    continue
                candidates.append((risk, agent, timestep))
        candidates.sort(reverse=True)
        return candidates

    def _smooth_paths(self, paths):
        return paths

    def _build_root(self):
        root = {
            'cost': 0,
            'soc_cost': 0,
            'constraints': [],
            'paths': [None for _ in range(self.num_of_agents)],
            'collisions': [],
        }

        agent_order = sorted(
            range(self.num_of_agents),
            key=lambda agent: self.heuristics[agent].get(self.starts[agent], float('inf')),
            reverse=True,
        )
        for agent in agent_order:
            path = self._plan_agent(agent, root['constraints'], root['paths'])
            if path is None:
                raise BaseException('No solutions')
            root['paths'][agent] = path

        root['paths'] = self._refine_paths(root['paths'], root['constraints'], rounds=1)
        root['soc_cost'] = get_sum_of_cost(root['paths'])
        root['cost'] = root['soc_cost']
        root['collisions'] = detect_collisions_among_all_paths(root['paths'], self.k)
        return root

    def find_solution(self):
        self.start_time = timer.time()
        root = self._build_root()
        self.push_node(root)

        while self.open_list:
            node = self.pop_node()
            if len(node['collisions']) == 0:
                smoothed_paths = self._smooth_paths(node['paths'])
                if not detect_collisions_among_all_paths(smoothed_paths, self.k):
                    node['paths'] = smoothed_paths
                    node['soc_cost'] = get_sum_of_cost(node['paths'])
                    node['cost'] = node['soc_cost']
                self.print_results(node)
                return node['paths']

            collision = node['collisions'][0]
            constraints = standard_splitting(collision)
            for constraint in constraints:
                if constraint in node['constraints']:
                    continue

                child = copy.deepcopy(node)
                child['constraints'].append(constraint)

                agent = constraint['agent']
                replanned_path = self._plan_agent(agent, child['constraints'], child['paths'], fallback_path=child['paths'][agent])
                if replanned_path is None:
                    continue
                if replanned_path == child['paths'][agent]:
                    continue

                child['paths'][agent] = replanned_path
                child['soc_cost'] = get_sum_of_cost(child['paths'])
                child['cost'] = child['soc_cost']
                child['collisions'] = detect_collisions_among_all_paths(child['paths'], self.k)
                self.push_node(child)

        raise BaseException('No solutions')

    def print_results(self, node):
        print("\n Found a congestion-aware solution! \n")
        CPU_time = timer.time() - self.start_time
        print("CPU time (s):    {:.2f}".format(CPU_time))
        print("Sum of costs:    {}".format(node['soc_cost']))
        print("Expanded nodes:  {}".format(self.num_of_expanded))
        print("Generated nodes: {}".format(self.num_of_generated))
