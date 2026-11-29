from flask import Flask, render_template, request, session
import numpy as np
import pandas as pd
from fuzzy_logic import evaluate_growth
from rl_logic import recommend_sequence
import joblib

from model import (
    encoder,
    regression_scaler,
    classification_scaler,
    predict_regression,
    regression_shap,
    predict_classification,
    classification_shap,
    check_anomaly
)

from lime_explainer import (
    explain_regression_lime,
    explain_classification_lime
)

from groq_api import (
    explain_regression_with_groq,
    explain_classification_with_groq
)


app = Flask(__name__)
app.secret_key = "jopacc_project"

fair_regression_model = joblib.load(
    "models/jopacc_fair_regression_model.pkl"
)

fair_classification_model = joblib.load(
    "models/jopacc_fair_classification_model.pkl"
)


@app.route("/")
def home():

    mode = request.args.get("mode")

    return render_template(
        "home.html",
        mode=mode
    )

@app.route("/validate", methods=["POST"])
def validate():

    input_data = {
        "system": request.form["system"],
        "report_year": float(request.form["report_year"]),
        "users_total": float(request.form["users_total"]),
        "transactions_total": float(request.form["transactions_total"]),
        "user_existing_count": float(request.form["user_existing_count"]),
        "user_new_count": float(request.form["user_new_count"]),
        "user_jordanian_count": float(request.form["user_jordanian_count"]),
        "user_non_jordanian_count": float(request.form["user_non_jordanian_count"]),
        "user_male_count": float(request.form["user_male_count"]),
        "user_female_count": float(request.form["user_female_count"]),
        "user_age_under_30_count": float(request.form["user_age_under_30_count"]),
        "user_age_31_50_count": float(request.form["user_age_31_50_count"]),
        "user_age_51_plus_count": float(request.form["user_age_51_plus_count"]),
        "tx_cash_out_count": float(request.form["tx_cash_out_count"]),
        "returned_cheque_count_rate_pct": float(
            request.form["returned_cheque_count_rate_pct"]
        )
    }

    status, score, unusual_features = check_anomaly(
        input_data
    )

    if status == "Anomaly":

        session.pop("input_data", None)

        return render_template(
            "anomaly.html",
            status=status,
            score=score,
            unusual_features=unusual_features
        )

    session["input_data"] = input_data

    return render_template(
        "home.html",
        validated=True,
        status=status,
        score=score
    )


def prepare_input(input_data, scaler):

    numeric_values = [
        input_data["report_year"],
        input_data["users_total"],
        input_data["transactions_total"],
        input_data["user_existing_count"],
        input_data["user_new_count"],
        input_data["user_jordanian_count"],
        input_data["user_non_jordanian_count"],
        input_data["user_male_count"],
        input_data["user_female_count"],
        input_data["user_age_under_30_count"],
        input_data["user_age_31_50_count"],
        input_data["user_age_51_plus_count"],
        input_data["tx_cash_out_count"],
        input_data["returned_cheque_count_rate_pct"]
    ]

    system_data = pd.DataFrame(
        [[input_data["system"]]],
        columns=["system"]
    )

    system_encoded = encoder.transform(
        system_data
    )

    input_values = np.concatenate([
        numeric_values,
        system_encoded[0]
    ])

    input_values = np.array(
        input_values
    ).reshape(1, -1)

    scaled_input = scaler.transform(
        input_values
    )

    return scaled_input


@app.route("/regression")
def regression():

    input_data = session.get(
        "input_data"
    )

    if input_data is None:
        return render_template(
            "home.html"
        )

    regression_input = prepare_input(
        input_data,
        regression_scaler
    )

    prediction = predict_regression(
        regression_input[0]
    )
    
    fair_prediction = fair_regression_model.predict(
    regression_input
    )[0]

    shap_result = regression_shap(
        regression_input[0]
    )

    lime_result = explain_regression_lime(
        regression_input[0]
    )

    llm_explanation = explain_regression_with_groq(
        prediction,
        shap_result.head(10).to_string(
            index=False
        ),
        lime_result.to_string(
            index=False
        )
    )

    return render_template(
        "regression.html",
        prediction=prediction,
        fair_prediction=fair_prediction,
        shap_result=shap_result.to_html(
            index=False
        ),
        lime_result=lime_result.to_html(
            index=False
        ),
        llm_explanation=llm_explanation
    )


@app.route("/classification")
def classification():

    input_data = session.get(
        "input_data"
    )

    if input_data is None:
        return render_template(
            "home.html"
        )

    classification_input = prepare_input(
        input_data,
        classification_scaler
    )

    prediction = predict_classification(
        classification_input[0]
    )
    
    fair_prediction = fair_classification_model.predict(
    classification_input
    )[0]

    shap_result = classification_shap(
        classification_input[0]
    )

    lime_result = explain_classification_lime(
        classification_input[0]
    )

    llm_explanation = explain_classification_with_groq(
        prediction,
        shap_result.head(10).to_string(
            index=False
        ),
        lime_result.to_string(
            index=False
        )
    )

    return render_template(
        "classification.html",
        prediction=prediction,
        fair_prediction=fair_prediction,
        shap_result=shap_result.to_html(
            index=False
        ),
        lime_result=lime_result.to_html(
            index=False
        ),
        llm_explanation=llm_explanation
    )
    
@app.route("/fuzzy", methods=["GET", "POST"])
def fuzzy():

    if request.method == "POST":

        transaction_input = float(
            request.form["transactions_total"]
        )

        users_input = float(
            request.form["users_total"]
        )

        cash_out_input = float(
            request.form["tx_cash_out_count"]
        )

        growth_score, growth_level, activated_rules, explanation = evaluate_growth(
            transaction_input,
            users_input,
            cash_out_input
        )

        return render_template(
            "fuzzy.html",
            growth_score=growth_score,
            growth_level=growth_level,
            activated_rules=activated_rules,
            explanation=explanation
        )

    return render_template("fuzzy.html")

@app.route("/rl", methods=["GET", "POST"])
def rl():

    if request.method == "POST":

        system = request.form["system"]

        transactions_total = float(
            request.form["transactions_total"]
        )

        transaction_value_jod = float(
            request.form["transaction_value_jod"]
        )

        budget = float(
            request.form["budget"]
        )

        sequence = recommend_sequence(
            system,
            transactions_total,
            transaction_value_jod,
            budget
        )

        return render_template(
            "rl.html",
            sequence=sequence,
            system=system,
            transactions_total=transactions_total,
            transaction_value_jod=transaction_value_jod,
            budget=budget
        )

    return render_template("rl.html")


if __name__ == "__main__":
    app.run(debug=True)