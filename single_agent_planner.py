import heapq

def move(loc, dir):
    directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    return loc[0] + directions[dir][0], loc[1] + directions[dir][1]


def is_valid_motion(old_loc, new_loc):
    ##############################
    # Check if a move from old_loc to new_loc is valid
    # Check if two agents are in the same location (vertex collision)
    if len(set(new_loc)) != len(new_loc):
        return False

    # Check edge collision
    for i in range(len(old_loc)):
        for j in range(i + 1, len(old_loc)):
            if old_loc[i] == new_loc[j] and old_loc[j] == new_loc[i]:
                return False

    return True


def get_sum_of_cost(paths):
    rst = 0
    if paths is None:
        return -1
    for path in paths:
        rst += len(path) - 1
    return rst


def compute_heuristics(my_map, goal):
    # Use Dijkstra to build a shortest-path tree rooted at the goal location
    open_list = []
    closed_list = dict()
    root = {'loc': goal, 'cost': 0}
    heapq.heappush(open_list, (root['cost'], goal, root))
    closed_list[goal] = root
    while len(open_list) > 0:
        (cost, loc, curr) = heapq.heappop(open_list)
        for dir in range(4):
            child_loc = move(loc, dir)
            child_cost = cost + 1
            if child_loc[0] < 0 or child_loc[0] >= len(my_map) \
                    or child_loc[1] < 0 or child_loc[1] >= len(my_map[0]):
                continue
            if my_map[child_loc[0]][child_loc[1]]:
                continue
            child = {'loc': child_loc, 'cost': child_cost}
            if child_loc in closed_list:
                existing_node = closed_list[child_loc]
                if existing_node['cost'] > child_cost:
                    closed_list[child_loc] = child
                    heapq.heappush(open_list, (child_cost, child_loc, child))
            else:
                closed_list[child_loc] = child
                heapq.heappush(open_list, (child_cost, child_loc, child))

    # Build the heuristics table.
    h_values = dict()
    for loc, node in closed_list.items():
        h_values[loc] = node['cost']
    return h_values


def build_constraint_table(constraints, agent):
    ##############################
    # Return a table that constains the list of constraints of
    #               the given agent for each time step. The table can be used
    #               for a more efficient constraint violation check in the 
    #               is_constrained function.
    constraint_table = {}
    for constraint in constraints:
        if constraint['agent'] != agent:
            continue
        timestep = constraint['timestep']
        if timestep not in constraint_table:
            constraint_table[timestep] = []
        constraint_table[timestep].append(constraint['loc'])
    return constraint_table


def get_location(path, time):
    if time < 0:
        return path[0]
    elif time < len(path):
        return path[time]
    else:
        return path[-1]  # wait at the goal location


def get_path(goal_node):
    path = []
    curr = goal_node
    while curr is not None:
        path.append(curr['loc'])
        curr = curr['parent']
    path.reverse()
    return path


def _get_direction(curr_loc, next_loc):
    return next_loc[0] - curr_loc[0], next_loc[1] - curr_loc[1]


def _get_soft_conflict_penalty(curr, next_loc, next_time, soft_conflicts, soft_weights):
    if not soft_conflicts:
        return 0.0

    soft_weights = soft_weights or {}
    vertex_usage = soft_conflicts.get('vertex_usage', {})
    edge_usage = soft_conflicts.get('edge_usage', {})
    cell_pressure = soft_conflicts.get('cell_pressure', {})
    hotspot_scores = soft_conflicts.get('hotspot_scores', {})
    risk_window = max(0, int(soft_conflicts.get('risk_window', 0)))

    occupancy_weight = soft_weights.get('occupancy', 0.0)
    edge_weight = soft_weights.get('edge', 0.0)
    follow_weight = soft_weights.get('follow', 0.0)
    hotspot_weight = soft_weights.get('hotspot', 0.0)
    wait_weight = soft_weights.get('wait', 0.0)
    turn_weight = soft_weights.get('turn', 0.0)
    cell_pressure_weight = soft_weights.get('cell_pressure', 0.0)

    penalty = 0.0
    curr_loc = curr['loc']
    next_dir = _get_direction(curr_loc, next_loc)

    penalty += hotspot_weight * hotspot_scores.get(next_loc, 0.0)
    penalty += cell_pressure_weight * cell_pressure.get(next_loc, 0.0)

    for delta in range(0, risk_window + 1):
        time_weight = 1.0 if delta == 0 else 1.0 / float(delta + 1)
        for query_time in {next_time - delta, next_time + delta}:
            if query_time < 0:
                continue
            usage_at_time = vertex_usage.get(query_time)
            if usage_at_time is not None:
                penalty += occupancy_weight * time_weight * usage_at_time.get(next_loc, 0)

    same_time_edges = edge_usage.get(next_time, {})
    reverse_flow = same_time_edges.get((next_loc, curr_loc), 0)
    same_flow = same_time_edges.get((curr_loc, next_loc), 0)
    penalty += edge_weight * reverse_flow
    penalty += 0.5 * edge_weight * same_flow

    for delta in range(1, risk_window + 1):
        time_weight = 1.0 / float(delta + 1)
        for query_time in (next_time - delta, next_time + delta):
            if query_time < 0:
                continue
            nearby_edges = edge_usage.get(query_time, {})
            reverse_flow = nearby_edges.get((next_loc, curr_loc), 0)
            same_flow = nearby_edges.get((curr_loc, next_loc), 0)
            penalty += follow_weight * time_weight * (reverse_flow + 0.5 * same_flow)

    if next_loc == curr_loc:
        penalty += wait_weight * (1.0 + hotspot_scores.get(next_loc, 0.0))

    prev_dir = curr.get('prev_dir')
    if prev_dir is not None and next_dir != (0, 0) and prev_dir != (0, 0) and next_dir != prev_dir:
        penalty += turn_weight

    return penalty


def is_constrained(curr_loc, next_loc, next_time, constraint_table):
    ##############################
    # Check if a move from curr_loc to next_loc at time step next_time violates
    # any given constraint. For efficiency the constraints are indexed in a constraint_table
    # by time step, see build_constraint_table.

    if next_time not in constraint_table:
        return False
    for loc in constraint_table[next_time]:
        if len(loc) == 1:
            if loc[0] == next_loc:
                return True
        elif len(loc) == 2:
            if loc[0] == curr_loc and loc[1] == next_loc:
                return True
    return False


def push_node(open_list, node):
    heapq.heappush(
        open_list,
        (
            node['g_val'] + node['h_val'],
            node['h_val'],
            node['timestep'],
            node['loc'],
            node.get('prev_dir'),
            node,
        ),
    )


def pop_node(open_list):
    _, _, _, _, _, curr = heapq.heappop(open_list)
    return curr


def compare_nodes(n1, n2):
    """Return true is n1 is better than n2."""
    return n1['g_val'] + n1['h_val'] < n2['g_val'] + n2['h_val']


def in_map(map, loc):
    if loc[0] >= len(map) or loc[1] >= len(map[0]) or min(loc) < 0:
        return False
    else:
        return True


def all_in_map(map, locs):
    for loc in locs:
        if not in_map(map, loc):
            return False
    return True


def a_star(my_map, start_loc, goal_loc, h_values, agent, constraints, soft_conflicts=None, soft_weights=None):
    """ my_map      - binary obstacle map
        start_loc   - start position
        goal_loc    - goal position
        h_values    - precomputed heuristic values for each location on the map
        agent       - the agent that is being re-planned
        constraints - constraints defining where robot should or cannot go at each timestep
    """

    #############################
    # Extend the A* search to search in the space-time domain
    #           rather than space domain, only.

    open_list = []
    closed_list = dict()
    constraint_table = build_constraint_table(constraints, agent)
    earliest_goal_timestep = 0
    for timestep, locs in constraint_table.items():
        for loc in locs:
            if len(loc) == 1 and loc[0] == goal_loc:
                earliest_goal_timestep = max(earliest_goal_timestep, timestep)
    max_constraint_timestep = max(constraint_table.keys(), default=0)
    max_time = max(max_constraint_timestep, len(my_map) * len(my_map[0]))
    if is_constrained(start_loc, start_loc, 0, constraint_table):
        return None
    h_value = h_values[start_loc]
    root = {'loc': start_loc, 'g_val': 0, 'h_val': h_value, 'parent': None, 'timestep': 0, 'prev_dir': None}
    push_node(open_list, root)
    closed_list[(root['loc'], root['timestep'], root['prev_dir'])] = root
    while len(open_list) > 0:
        curr = pop_node(open_list)
        #############################
        # Adjust the goal test condition to handle goal constraints
        if curr['loc'] == goal_loc and curr['timestep'] >= earliest_goal_timestep:
            return get_path(curr)
        for dir in range(5):
            if dir < 4:
                child_loc = move(curr['loc'], dir)
            else:
                child_loc = curr['loc']
            if curr['timestep'] + 1 > max_time:
                continue
            if not in_map(my_map, child_loc) or my_map[child_loc[0]][child_loc[1]]:
                continue
            if is_constrained(curr['loc'], child_loc, curr['timestep'] + 1, constraint_table):
                continue
            step_penalty = _get_soft_conflict_penalty(
                curr,
                child_loc,
                curr['timestep'] + 1,
                soft_conflicts,
                soft_weights,
            )
            child = {'loc': child_loc,
                     'g_val': curr['g_val'] + 1 + step_penalty,
                     'h_val': h_values[child_loc],
                     'parent': curr,
                     'timestep': curr['timestep'] + 1,
                     'prev_dir': _get_direction(curr['loc'], child_loc)}
            child_key = (child['loc'], child['timestep'], child['prev_dir'])
            if child_key in closed_list:
                existing_node = closed_list[child_key]
                if compare_nodes(child, existing_node):
                    closed_list[child_key] = child
                    push_node(open_list, child)
            else:
                closed_list[child_key] = child
                push_node(open_list, child)

    return None  # Failed to find solutions
