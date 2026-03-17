import copy
import time as timer
import heapq
import random
from single_agent_planner import compute_heuristics, a_star, get_location, get_sum_of_cost


def _collision_priority(collision):
    if collision['type'] == 'vertex':
        return min(collision['t1'], collision['t2']), abs(collision['t1'] - collision['t2']), 0
    return collision['timestep'], 0, 1


def _constraint_key(constraint):
    return (
        constraint['agent'],
        tuple(constraint['loc']),
        constraint['timestep'],
    )


def _constraint_set_key(constraints):
    return frozenset(_constraint_key(constraint) for constraint in constraints)


def detect_first_collision_for_path_pair(path1, path2, k):
    ##############################
    # Return the first collision between two robot paths (or None if there is no collision).
    # For k == 0, use regular CBS conflicts (same-time vertex and edge conflicts).
    # For k > 0, use k-delay vertex conflicts.
    max_t = max(len(path1), len(path2))
    if k == 0:
        for t in range(max_t):
            loc1 = get_location(path1, t)
            loc2 = get_location(path2, t)
            if loc1 == loc2:
                return {'type': 'vertex', 'loc': [loc1], 't1': t, 't2': t}
            if t == 0:
                continue
            prev_loc1 = get_location(path1, t - 1)
            prev_loc2 = get_location(path2, t - 1)
            if prev_loc1 == loc2 and prev_loc2 == loc1:
                return {'type': 'edge', 'loc': [prev_loc1, loc1], 'timestep': t}
        return None

    for t in range(max_t):
        loc1 = get_location(path1, t)
        loc2 = get_location(path2, t)
        if loc1 == loc2:
            return {'type': 'vertex', 'loc': [loc1], 't1': t, 't2': t}
        for delta in range(1, k + 1):
            delayed_t = t + delta
            if delayed_t >= max_t:
                break
            delayed_loc2 = get_location(path2, delayed_t)
            if loc1 == delayed_loc2:
                return {'type': 'vertex', 'loc': [loc1], 't1': t, 't2': delayed_t}
            delayed_loc1 = get_location(path1, delayed_t)
            if delayed_loc1 == loc2:
                return {'type': 'vertex', 'loc': [loc2], 't1': delayed_t, 't2': t}
    return None


def detect_collisions_among_all_paths(paths, k):
    ##############################
    # Return a list of first collisions between all robot pairs.
    # A collision can be represented as dictionary that contains the id of the two robots, the vertex or edge
    # causing the collision, and the timestep at which the collision occurred.
    # You should use your detect_collision function to find a collision between two robots.
    collisions = []
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            collision = detect_first_collision_for_path_pair(paths[i], paths[j], k)
            if collision is not None:
                pair_collision = {
                    'a1': i,
                    'a2': j,
                    'type': collision['type'],
                    'loc': collision['loc']
                }
                if collision['type'] == 'vertex':
                    pair_collision['t1'] = collision['t1']
                    pair_collision['t2'] = collision['t2']
                else:
                    pair_collision['timestep'] = collision['timestep']

                collisions.append(pair_collision)
    collisions.sort(key=_collision_priority)
    return collisions


def standard_splitting(collision):
    ##############################
    # Return a list of (two) constraints to resolve the given collision.
    if collision['type'] == 'vertex':
        return [
            {
                'agent': collision['a1'],
                'loc': collision['loc'],
                'timestep': collision['t1'],
            },
            {
                'agent': collision['a2'],
                'loc': collision['loc'],
                'timestep': collision['t2'],
            }
        ]

    return [
        {
            'agent': collision['a1'],
            'loc': collision['loc'],
            'timestep': collision['timestep'],
        },
        {
            'agent': collision['a2'],
            'loc': list(reversed(collision['loc'])),
            'timestep': collision['timestep'],
        }
    ]


class KRCBSSolver(object):
    """The high-level search of K-Robust CBS."""
    def __init__(self, my_map, starts, goals, k=0):
        """my_map   - list of lists specifying obstacle positions
        starts      - [(x1, y1), (x2, y2), ...] list of start locations
        goals       - [(x1, y1), (x2, y2), ...] list of goal locations
        k           - the parameter for K-Robust CBS
        """

        self.start_time = None
        self.my_map = my_map
        self.starts = starts
        self.goals = goals
        self.num_of_agents = len(goals)

        self.num_of_generated = 0
        self.num_of_expanded = 0
        self.CPU_time = 0

        self.open_list = []
        self.closed_constraint_sets = set()

        # Compute heuristics for the low-level search.
        self.heuristics = []
        for goal in self.goals:
            self.heuristics.append(compute_heuristics(my_map, goal))

        # The parameter for K-Robust CBS.
        self.k = k

    def push_node(self, node):
        constraint_key = _constraint_set_key(node['constraints'])
        if constraint_key in self.closed_constraint_sets:
            return
        self.closed_constraint_sets.add(constraint_key)
        heapq.heappush(self.open_list, (node['cost'], len(node['collisions']), self.num_of_generated, node))
        self.num_of_generated += 1

    def pop_node(self):
        _, _, id, node = heapq.heappop(self.open_list)
        self.num_of_expanded += 1
        return node

    def find_solution(self):
        """ Finds paths for all agents from their start locations to their goal locations

        """
        self.start_time = timer.time()

        # Generate the root node
        # constraints   - list of constraints
        # paths         - list of paths, one for each agent
        #               [[(x11, y11), (x12, y12), ...], [(x21, y21), (x22, y22), ...], ...]
        # collisions     - list of collisions in paths
        root = {'cost': 0,
                'constraints': [],
                'paths': [],
                'collisions': []}
        for i in range(self.num_of_agents):  # Find initial path for each agent
            path = a_star(self.my_map, self.starts[i], self.goals[i], self.heuristics[i],
                          i, root['constraints'])
            if path is None:
                raise BaseException('No solutions')
            root['paths'].append(path)

        root['cost'] = get_sum_of_cost(root['paths'])
        root['collisions'] = detect_collisions_among_all_paths(root['paths'], self.k)
        self.push_node(root)

        ##############################
        # High-Level Search
        # Repeat the following as long as the open list is not empty:
        #   1. Get the next node from the open list (you can use self.pop_node()
        #   2. If this node has no collision, return solution
        #   3. Otherwise, choose the first collision and convert to a list of constraints (using your
        #      standard_splitting function). Add a new child node to your open list for each constraint
        # Ensure to create a copy of any objects that your child nodes might inherit

        # These are just to print debug output - can be modified once you implement the high-level search
        # self.print_results(root)
        # return root['paths']
        while len(self.open_list) > 0:
            node = self.pop_node()
            if len(node['collisions']) == 0:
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
                old_path = child['paths'][agent]
                path = a_star(
                    self.my_map,
                    self.starts[agent],
                    self.goals[agent],
                    self.heuristics[agent],
                    agent,
                    child['constraints'],
                )
                if path is None:
                    continue
                if path == old_path:
                    continue
                child['paths'][agent] = path
                child['collisions'] = detect_collisions_among_all_paths(child['paths'], self.k)
                child['cost'] = get_sum_of_cost(child['paths'])
                self.push_node(child)

        raise BaseException('No solutions')

    def print_results(self, node):
        print("\n Found a solution! \n")
        CPU_time = timer.time() - self.start_time
        print("CPU time (s):    {:.2f}".format(CPU_time))
        print("Sum of costs:    {}".format(get_sum_of_cost(node['paths'])))
        print("Expanded nodes:  {}".format(self.num_of_expanded))
        print("Generated nodes: {}".format(self.num_of_generated))
