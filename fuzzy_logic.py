import numpy as np
import skfuzzy as fuzz


transaction_universe = np.arange(
    1260000,
    14980001,
    10000
)

users_universe = np.arange(
    1850000,
    3000001,
    1000
)

cash_out_universe = np.arange(
    59110,
    198101,
    100
)

growth_universe = np.arange(
    0,
    101,
    1
)


transaction_low = fuzz.trimf(
    transaction_universe,
    [1260000, 1260000, 5085000]
)

transaction_medium = fuzz.trimf(
    transaction_universe,
    [2727500, 5085000, 9225000]
)

transaction_high = fuzz.trimf(
    transaction_universe,
    [5085000, 14980000, 14980000]
)


users_low = fuzz.trimf(
    users_universe,
    [1850000, 1850000, 2315000]
)

users_medium = fuzz.trimf(
    users_universe,
    [2120000, 2315000, 2662500]
)

users_high = fuzz.trimf(
    users_universe,
    [2315000, 3000000, 3000000]
)


# Cash-Out Dependency
cash_out_low = fuzz.trimf(
    cash_out_universe,
    [59110, 59110, 147750]
)

cash_out_medium = fuzz.trimf(
    cash_out_universe,
    [99000, 147750, 169875]
)

cash_out_high = fuzz.trimf(
    cash_out_universe,
    [147750, 198100, 198100]
)



growth_fragile = fuzz.trimf(
    growth_universe,
    [0, 0, 30]
)

growth_unbalanced = fuzz.trimf(
    growth_universe,
    [20, 40, 60]
)

growth_healthy = fuzz.trimf(
    growth_universe,
    [45, 65, 85]
)

growth_sustainable = fuzz.trimf(
    growth_universe,
    [70, 100, 100]
)

def evaluate_growth(transaction_input, users_input, cash_out_input):

    # Fuzzification

    transaction_level_low = fuzz.interp_membership(
        transaction_universe,
        transaction_low,
        transaction_input
    )

    transaction_level_medium = fuzz.interp_membership(
        transaction_universe,
        transaction_medium,
        transaction_input
    )

    transaction_level_high = fuzz.interp_membership(
        transaction_universe,
        transaction_high,
        transaction_input
    )


    users_level_low = fuzz.interp_membership(
        users_universe,
        users_low,
        users_input
    )

    users_level_medium = fuzz.interp_membership(
        users_universe,
        users_medium,
        users_input
    )

    users_level_high = fuzz.interp_membership(
        users_universe,
        users_high,
        users_input
    )


    cash_out_level_low = fuzz.interp_membership(
        cash_out_universe,
        cash_out_low,
        cash_out_input
    )

    cash_out_level_medium = fuzz.interp_membership(
        cash_out_universe,
        cash_out_medium,
        cash_out_input
    )

    cash_out_level_high = fuzz.interp_membership(
        cash_out_universe,
        cash_out_high,
        cash_out_input
    )


    # Fuzzy Rules

    # Rule 1:
    # High transactions + High users + Low cash-out
    # = Sustainable Growth
    rule1 = np.fmin(
        transaction_level_high,
        np.fmin(
            users_level_high,
            cash_out_level_low
        )
    )

    # Rule 2:
    # High transactions + High users + Medium cash-out
    # = Healthy Growth
    rule2 = np.fmin(
        transaction_level_high,
        np.fmin(
            users_level_high,
            cash_out_level_medium
        )
    )

    # Rule 3:
    # High transactions + High cash-out
    # = Unbalanced Growth
    rule3 = np.fmin(
        transaction_level_high,
        cash_out_level_high
    )

    # Rule 4:
    # High transactions + Medium users + Low cash-out
    # = Healthy Growth
    rule4 = np.fmin(
        transaction_level_high,
        np.fmin(
            users_level_medium,
            cash_out_level_low
        )
    )

    # Rule 5:
    # Medium transactions + High users + Low cash-out
    # = Healthy Growth
    rule5 = np.fmin(
        transaction_level_medium,
        np.fmin(
            users_level_high,
            cash_out_level_low
        )
    )

    # Rule 6:
    # Medium transactions + Medium users + Medium cash-out
    # = Healthy Growth
    rule6 = np.fmin(
        transaction_level_medium,
        np.fmin(
            users_level_medium,
            cash_out_level_medium
        )
    )

    # Rule 7:
    # Medium transactions + Low users + High cash-out
    # = Unbalanced Growth
    rule7 = np.fmin(
        transaction_level_medium,
        np.fmin(
            users_level_low,
            cash_out_level_high
        )
    )

    # Rule 8:
    # Medium transactions + Medium users + High cash-out
    # = Unbalanced Growth
    rule8 = np.fmin(
        transaction_level_medium,
        np.fmin(
            users_level_medium,
            cash_out_level_high
        )
    )

    # Rule 9:
    # Low transactions + Low users
    # = Fragile Growth
    rule9 = np.fmin(
        transaction_level_low,
        users_level_low
    )

    # Rule 10:
    # Low transactions + Medium users + High cash-out
    # = Fragile Growth
    rule10 = np.fmin(
        transaction_level_low,
        np.fmin(
            users_level_medium,
            cash_out_level_high
        )
    )


    # Apply Rules to Output

    sustainable_activation = rule1

    healthy_activation = np.fmax(
        rule2,
        np.fmax(
            rule4,
            np.fmax(
                rule5,
                rule6
            )
        )
    )

    unbalanced_activation = np.fmax(
        rule3,
        np.fmax(
            rule7,
            rule8
        )
    )

    fragile_activation = np.fmax(
        rule9,
        rule10
    )


    # Aggregation

    growth_sustainable_cut = np.fmin(
        sustainable_activation,
        growth_sustainable
    )

    growth_healthy_cut = np.fmin(
        healthy_activation,
        growth_healthy
    )

    growth_unbalanced_cut = np.fmin(
        unbalanced_activation,
        growth_unbalanced
    )

    growth_fragile_cut = np.fmin(
        fragile_activation,
        growth_fragile
    )

    aggregated = np.fmax(
        growth_fragile_cut,
        np.fmax(
            growth_unbalanced_cut,
            np.fmax(
                growth_healthy_cut,
                growth_sustainable_cut
            )
        )
    )
    # Defuzzification

    growth_score = fuzz.defuzz(
        growth_universe,
        aggregated,
        "centroid"
    )


    # Growth Quality Level

    if growth_score < 25:
        growth_level = "Fragile Growth"

    elif growth_score < 50:
        growth_level = "Unbalanced Growth"

    elif growth_score < 75:
        growth_level = "Healthy Growth"

    else:
        growth_level = "Sustainable Growth"


    # Activated Rules

    # Activated Rules

    activated_rules = []

    if rule1 > 0:
        activated_rules.append(
            "High transactions + High users + Low cash-out = Sustainable Growth"
        )

    if rule2 > 0:
        activated_rules.append(
            "High transactions + High users + Medium cash-out = Healthy Growth"
        )

    if rule3 > 0:
        activated_rules.append(
            "High transactions + High cash-out = Unbalanced Growth"
        )

    if rule4 > 0:
        activated_rules.append(
            "High transactions + Medium users + Low cash-out = Healthy Growth"
        )

    if rule5 > 0:
        activated_rules.append(
            "Medium transactions + High users + Low cash-out = Healthy Growth"
        )

    if rule6 > 0:
        activated_rules.append(
            "Medium transactions + Medium users + Medium cash-out = Healthy Growth"
        )

    if rule7 > 0:
        activated_rules.append(
            "Medium transactions + Low users + High cash-out = Unbalanced Growth"
        )

    if rule8 > 0:
        activated_rules.append(
            "Medium transactions + Medium users + High cash-out = Unbalanced Growth"
        )

    if rule9 > 0:
        activated_rules.append(
            "Low transactions + Low users = Fragile Growth"
        )

    if rule10 > 0:
        activated_rules.append(
            "Low transactions + Medium users + High cash-out = Fragile Growth"
        )

    # Explanation

    if growth_level == "Fragile Growth":
        explanation = (
            "JoMoPay growth appears fragile because transaction activity "
            "and user participation are relatively weak."
        )

    elif growth_level == "Unbalanced Growth":
        explanation = (
            "JoMoPay growth appears unbalanced because high cash-out "
            "dependency reduces the quality of digital growth."
        )

    elif growth_level == "Healthy Growth":
        explanation = (
            "JoMoPay shows healthy growth because transaction activity "
            "and user participation are at good levels while cash-out "
            "dependency remains manageable."
        )

    else:
        explanation = (
            "JoMoPay shows sustainable growth because transaction activity "
            "and user participation are strong while cash-out dependency "
            "is relatively low."
        )


    return (
        round(growth_score, 2),
        growth_level,
        activated_rules,
        explanation
    )