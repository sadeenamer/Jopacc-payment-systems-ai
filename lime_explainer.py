import joblib
import numpy as np
import pandas as pd

from lime.lime_tabular import LimeTabularExplainer


encoder = joblib.load(
    "models/onehot_encoder.pkl"
)

numeric_features = [
    "report_year",
    "users_total",
    "transactions_total",
    "user_existing_count",
    "user_new_count",
    "user_jordanian_count",
    "user_non_jordanian_count",
    "user_male_count",
    "user_female_count",
    "user_age_under_30_count",
    "user_age_31_50_count",
    "user_age_51_plus_count",
    "tx_cash_out_count",
    "returned_cheque_count_rate_pct"
]

system_features = encoder.get_feature_names_out(
    ["system"]
)

FEATURE_NAMES = numeric_features + list(system_features)

regression_model = joblib.load(
    "models/jopacc_regression_model.pkl"
)

classification_model = joblib.load(
    "models/jopacc_classification_model.pkl"
)


regression_data = joblib.load(
    "models/preprocessed_regression.pkl"
)

classification_data = joblib.load(
    "models/preprocessed_classification.pkl"
)

X_train_reg = np.array(
    regression_data["X_train"]
)

X_train_class = np.array(
    classification_data["X_train"]
)


lime_reg_explainer = LimeTabularExplainer(
    X_train_reg,
    feature_names=FEATURE_NAMES,
    mode="regression",
    random_state=43
)


def explain_regression_lime(input_values):

    input_values = np.array(
        input_values
    ).flatten()

    explanation = lime_reg_explainer.explain_instance(
        input_values,
        regression_model.predict
    )

    lime_df = pd.DataFrame(
        explanation.as_list(),
        columns=[
            "Feature",
            "Contribution"
        ]
    )

    return lime_df



lime_class_explainer = LimeTabularExplainer(
    X_train_class,
    feature_names=FEATURE_NAMES,
    class_names=classification_model.classes_,
    mode="classification",
    random_state=43
)


def explain_classification_lime(input_values):

    input_values = np.array(
        input_values
    ).flatten()

    explanation = lime_class_explainer.explain_instance(
        input_values,
        classification_model.predict_proba
    )

    lime_df = pd.DataFrame(
        explanation.as_list(),
        columns=[
            "Feature",
            "Contribution"
        ]
    )

    return lime_df