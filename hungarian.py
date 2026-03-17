import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_algorithm(agent_goal_costs):
    """
    :param agent_goal_costs: A dictionary mapping agent ids to a list of costs for each goal.
                            The order of goals is the same for all agents.
    :return: A dictionary mapping agent id to goal id.
    """
    ##############################
    # Implement the Hungarian algorithm.
    # Return the optimal assignment as a dictionary mapping agent id to goal id.
    if not agent_goal_costs:
        return {}

    agent_ids = sorted(agent_goal_costs.keys())
    cost_matrix = np.array([agent_goal_costs[agent_id] for agent_id in agent_ids], dtype=float)

    if cost_matrix.ndim != 2:
        raise ValueError("agent_goal_costs must describe a 2D cost matrix.")

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    assignment = {}
    for row, col in zip(row_ind, col_ind):
        assignment[agent_ids[row]] = int(col)
    return assignment

