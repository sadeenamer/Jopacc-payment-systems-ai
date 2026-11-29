import joblib
import numpy as np
import pandas as pd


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

regression_scaler = joblib.load(
    "models/scaler.pkl"
)

classification_scaler = joblib.load(
    "models/classification_scaler.pkl"
)

shap_reg_explainer = joblib.load(
    "models/shap_regression_explainer.pkl"
)

shap_class_explainer = joblib.load(
    "models/shap_classification_explainer.pkl"
)

anomaly_model = joblib.load(
    "models/isolation_forest_model.pkl"
)

anomaly_scaler = joblib.load(
    "models/anomaly_scaler.pkl"
)

anomaly_encoder = joblib.load(
    "models/anomaly_encoder.pkl"
)

anomaly_num_cols = joblib.load(
    "models/anomaly_num_cols.pkl"
)

anomaly_cat_cols = joblib.load(
    "models/anomaly_cat_cols.pkl"
)

def predict_regression(input_values):

    input_values = np.array(
        input_values
    ).reshape(1, -1)

    prediction = regression_model.predict(
        input_values
    )[0]

    return prediction


def regression_shap(input_values):

    input_values = np.array(
        input_values
    ).reshape(1, -1)

    shap_values = shap_reg_explainer(
        input_values
    )

    explanation = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "SHAP Value": shap_values.values[0]
    })

    explanation = explanation.sort_values(
        by="SHAP Value",
        ascending=False
    )

    return explanation


def predict_classification(input_values):

    input_values = np.array(
        input_values
    ).reshape(1, -1)

    prediction = classification_model.predict(
        input_values
    )[0]

    return prediction


def classification_shap(input_values):

    input_values = np.array(
        input_values
    ).reshape(1, -1)

    prediction = classification_model.predict(
        input_values
    )[0]

    class_index = list(
        classification_model.classes_
    ).index(prediction)

    shap_values = shap_class_explainer(
        input_values
    )

    values = shap_values.values[
        0,
        :,
        class_index
    ]

    explanation = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "SHAP Value": values
    })

    explanation = explanation.sort_values(
        by="SHAP Value",
        ascending=False
    )

    return explanation

def check_anomaly(input_data):

    num_values = [
        input_data[col]
        for col in anomaly_num_cols
    ]

    cat_values = [
        input_data[col]
        for col in anomaly_cat_cols
    ]

    X_num = anomaly_scaler.transform(
        [num_values]
    )

    X_cat = anomaly_encoder.transform(
        [cat_values]
    )

    X_input = np.hstack([
        X_num,
        X_cat
    ])

    label = anomaly_model.predict(
        X_input
    )[0]

    score = anomaly_model.decision_function(
        X_input
    )[0]

    status = (
        "Anomaly"
        if label == -1
        else "Normal"
    )

    unusual_features = []

    if label == -1:

        scaled_values = X_num[0]

        indexes = np.argsort(
            np.abs(scaled_values)
        )[::-1][:3]

        for index in indexes:
            unusual_features.append(
                anomaly_num_cols[index]
            )

    return status, score, unusual_features