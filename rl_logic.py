import numpy as np
import itertools
import pickle


with open("rl_policy.pkl", "rb") as file:
    rl_data = pickle.load(file)

best_Q = rl_data["best_Q"]
transactions_bins = rl_data["transactions_bins"]
value_bins = rl_data["value_bins"]




common_actions = {
    0: "Do Nothing",
    1: "Promote Transaction Activity"
}


system_actions = {

    "CliQ": {
        2: "Increase Legal Entity Participation",
        3: "Promote Money Transfer Usage"
    },

    "JoMoPay": {
        2: "Increase Wallet Usage",
        3: "Reduce Cash-Out Dependency"
    },

    "eFAWATEERcom": {
        2: "Promote Digital Bill Payments",
        3: "Reduce Cash Bill Payments"
    },

    "ECCU": {
        2: "Reduce Returned Cheque Rate",
        3: "Reduce Returned Cheque Value"
    },

    "ACH": {
        2: "Promote Currency Transfer Activity",
        3: "Support High-Value Settlement Activity"
    }
}



action_costs = {
    0: 0,
    1: 10,
    2: 20,
    3: 25
}



all_states = list(
    itertools.product(
        [0, 1, 2],
        [0, 1, 2]
    )
)

state_to_index = {
    state: i
    for i, state in enumerate(all_states)
}

def discretize_value(value, bins):
    if value <= bins[1]:
        return 0   # Low
    elif value <= bins[2]:
        return 1   # Medium
    else:
        return 2   # High

# =========================
# STATE TRANSITION
# =========================

def get_next_state(state, action):

    transactions_level, value_level = state

    if action == 0:
        # Do Nothing
        next_state = state

    elif action == 1:
        # Promote Transaction Activity
        transactions_level = min(
            transactions_level + 1,
            2
        )

        next_state = (
            transactions_level,
            value_level
        )

    elif action == 2:
        # System-specific improvement
        value_level = min(
            value_level + 1,
            2
        )

        next_state = (
            transactions_level,
            value_level
        )

    else:
        # System-specific improvement
        transactions_level = min(
            transactions_level + 1,
            2
        )

        value_level = min(
            value_level + 1,
            2
        )

        next_state = (
            transactions_level,
            value_level
        )

    return next_state

def calculate_reward(state, next_state, action):

    old_transactions, old_value = state
    new_transactions, new_value = next_state

    improvement = (
        (new_transactions - old_transactions) +
        (new_value - old_value)
    )

    cost = action_costs[action]

    reward = improvement * 10

    reward -= cost * 0.2

    if next_state == state and action != 0:
        reward -= 5

    if state == (2, 2) and action != 0:
        reward -= 5

    if state == (2, 2) and action == 0:
        reward += 10

    return reward


def is_terminal(state, remaining_budget, step, max_steps=5):

    if state == (2, 2):
        return True

    if remaining_budget < min(
        cost for action, cost in action_costs.items()
        if action != 0
    ):
        return True

    if step >= max_steps:
        return True

    return False



def recommend_intervention(
    system,
    transactions_level,
    value_level,
    budget
):

    state = (
        transactions_level,
        value_level
    )

    state_idx = state_to_index[state]

    ranked_actions = np.argsort(
        best_Q[state_idx]
    )[::-1]

    selected_action = None

    for action in ranked_actions:

        if action_costs[action] <= budget:
            selected_action = action
            break

    if selected_action is None:
        selected_action = 0

    cost = action_costs[selected_action]

    next_state = get_next_state(
        state,
        selected_action
    )

    reward = calculate_reward(
        state,
        next_state,
        selected_action
    )

    remaining_budget = budget - cost

    if selected_action in common_actions:

        action_name = common_actions[
            selected_action
        ]

    else:

        action_name = system_actions[
            system
        ][selected_action]

    return {
        "system": system,
        "current_state": state,
        "recommended_action": action_name,
        "next_state": next_state,
        "reward": reward,
        "intervention_cost": cost,
        "remaining_budget": remaining_budget
    }
    
def recommend_sequence(
    system,
    transactions_total,
    transaction_value_jod,
    budget,
    max_steps=5
):

    transactions_level = discretize_value(
        transactions_total,
        transactions_bins
    )

    value_level = discretize_value(
        transaction_value_jod,
        value_bins
    )

    current_state = (
        transactions_level,
        value_level
    )

    remaining_budget = budget
    sequence = []
    step = 0

    while not is_terminal(
        current_state,
        remaining_budget,
        step,
        max_steps
    ):

        result = recommend_intervention(
            system,
            current_state[0],
            current_state[1],
            remaining_budget
        )

        sequence.append({
            "step": step + 1,
            "action": result["recommended_action"],
            "current_state": current_state,
            "next_state": result["next_state"],
            "reward": result["reward"],
            "cost": result["intervention_cost"],
            "remaining_budget": result["remaining_budget"]
        })

        if result["recommended_action"] == "Do Nothing":
            break

        if result["next_state"] == current_state:
            break

        current_state = result["next_state"]
        remaining_budget = result["remaining_budget"]
        step += 1

    return sequence