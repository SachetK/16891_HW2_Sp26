# Generic imports.
import copy
import time as timer
import heapq
import random
# Project imports.
from hungarian import hungarian_algorithm
from single_agent_planner import compute_heuristics, a_star, get_location, get_sum_of_cost
from kr_cbs import detect_first_collision_for_path_pair, detect_collisions_among_all_paths, KRCBSSolver, standard_splitting


class TACBSSolver(KRCBSSolver):
    """The high-level search of TA-CBS."""
    def __init__(self, my_map, starts, goals, k=0):
        """my_map   - list of lists specifying obstacle positions
        starts      - [(x1, y1), (x2, y2), ...] list of start locations
        goals       - [(x1, y1), (x2, y2), ...] list of goal locations
        k           - the parameter for K-Robust CBS
        """
        super().__init__(my_map, starts, goals, k)
        self.start_time = None
        self.my_map = my_map
        self.starts = starts
        self.goals = goals
        self.num_of_agents = len(goals)

        self.num_of_generated = 0
        self.num_of_expanded = 0
        self.CPU_time = 0

        self.open_list = []

        # compute heuristics for the low-level search
        self.heuristics = []
        for goal in self.goals:
            self.heuristics.append(compute_heuristics(my_map, goal))

        # The parameter for K-Robust CBS.
        self.k = k

    def _compute_agent_goal_paths(self, constraints, agent):
        paths = []
        costs = []
        for goal_id, goal in enumerate(self.goals):
            path = a_star(
                self.my_map,
                self.starts[agent],
                goal,
                self.heuristics[goal_id],
                agent,
                constraints,
            )
            paths.append(path)
            if path is None:
                costs.append(float('inf'))
            else:
                costs.append(len(path) - 1)
        return paths, costs

    def _update_assignment_and_paths(self, node):
        try:
            assignment = hungarian_algorithm(node['Mc'])
        except ValueError:
            return False
        paths = []
        for agent in range(self.num_of_agents):
            goal_id = assignment[agent]
            path = node['goal_paths'][agent][goal_id]
            if path is None or node['Mc'][agent][goal_id] == float('inf'):
                return False
            paths.append(path)

        node['assignment'] = assignment
        node['paths'] = paths
        node['cost'] = sum(node['Mc'][agent][assignment[agent]] for agent in range(self.num_of_agents))
        return True

    def find_solution(self):
        """
        Finds shortest paths and an optimal target assignment for all agents.
        """
        self.start_time = timer.time()
        # Generate the root node
        # constraints - list of constraints.
        # paths       - list of paths, one for each agent
        #             [[(x11, y11), (x12, y12), ...], [(x21, y21), (x22, y22), ...], ...]
        # collisions  - list of collisions in paths.
        # Mc          - Mc[i][j] is the cost of the shortest path (under constraints) for agent i to target j.
        root = {'cost': 0,
                'constraints': [],  # Like in CBS, a list of dictionaries, each dictionary is a constraint.
                'collisions': [],  # Like in CBS.
                'paths': [],  # The paths, one for each agent, that are planned for the optimal assignment under Mc.
                'goal_paths': {i: [None for _ in range(len(self.goals))] for i in range(self.num_of_agents)},
                'Mc': {i: [float('inf') for g in range(len(self.goals))] for i in range(self.num_of_agents)}
                            # Dict[Int: List[Int]]
                            # Mc[i][j] is the cost of the shortest path (under constraints) for agent i to target j.
                }
        ##############################
        # Find initial paths for each agent to all targets.
        # Populate root['paths'] and root['Mc'] with the paths and costs.
        for agent in range(self.num_of_agents):
            goal_paths, costs = self._compute_agent_goal_paths(root['constraints'], agent)
            root['goal_paths'][agent] = goal_paths
            root['Mc'][agent] = costs

        if not self._update_assignment_and_paths(root):
            raise BaseException('No solutions')

        root['cost'] = get_sum_of_cost(root['paths'])
        root['collisions'] = detect_collisions_among_all_paths(root['paths'], self.k)
        self.push_node(root)

        ##############################
        # High-Level Search
        #  Repeat the following as long as the open list is not empty:
        #    1. Get the next node from the open list (you can use self.pop_node()
        #    2. If this node has no collisions, return the solution stored in its 'paths' field.
        #    3. Otherwise, choose the first collision and convert to a list of constraints (using your
        #       standard_splitting function).
        #       For each constraint created:
        #         3a. Create a new child CT node.
        #         3b. Replan the affected agent paths to all goals and update Mc with the costs.
        #         3c. Find the new optimal assignment and paths.
        #         3d. Add the new child CT node to the open list.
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
                goal_paths, costs = self._compute_agent_goal_paths(child['constraints'], agent)
                child['goal_paths'][agent] = goal_paths
                child['Mc'][agent] = costs

                if not self._update_assignment_and_paths(child):
                    continue

                child['collisions'] = detect_collisions_among_all_paths(child['paths'], self.k)
                self.push_node(child)

        raise BaseException('No solutions')
