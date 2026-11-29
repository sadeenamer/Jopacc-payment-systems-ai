import os
from groq import Groq


# Set your key as an environment variable instead of writing it here:
#   Windows:   set GROQ_API_KEY=your_key_here
#   Mac/Linux: export GROQ_API_KEY=your_key_here
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")


client = Groq(
    api_key=GROQ_API_KEY
)


def ask_groq(prompt):

    response = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        model="openai/gpt-oss-20b",
    )

    return response.choices[0].message.content


def explain_regression_with_groq(
    prediction,
    shap_results,
    lime_results
):

    prompt = f"""
You are explaining a regression machine learning prediction
to a non-technical user.

The predicted transaction value is:
{prediction} JOD

SHAP results:
{shap_results}

LIME results:
{lime_results}

Explain the prediction clearly and simply.

Follow this structure:

Prediction:
Clearly state the predicted transaction value and what it represents.

SHAP Explanation:
Explain the most important SHAP features.
Clearly mention which features increased the predicted value
and which features decreased it.
Focus only on the strongest and most meaningful features.

LIME Explanation:
Explain the most important LIME results in simple language.
Describe which factors supported a higher prediction and which
supported a lower prediction.

Comparison:
Briefly explain whether SHAP and LIME generally identify similar
important factors.

Conclusion:
Give a short overall explanation of the main factors responsible
for the prediction.

Important rules:
- Use simple language suitable for a non-technical user.
- Focus only on the most important features.
- Do not explain every feature.
- Positive SHAP values increase the prediction and negative SHAP
  values decrease the prediction.
- Do not interpret standardized or scaled LIME values such as
  -0.47 or -1.08 as actual real-world values.
- Do not invent information that is not provided in the results.
- Do not claim that one feature causes another.
- Keep the explanation concise, clear, and easy to read.
"""

    return ask_groq(prompt)


def explain_classification_with_groq(
    prediction,
    shap_results,
    lime_results
):

    prompt = f"""
You are explaining a classification machine learning prediction
to a non-technical user.

The predicted class is:
{prediction}

SHAP results:
{shap_results}

LIME results:
{lime_results}

Explain the classification result clearly and simply.

Follow this structure:

Prediction:
Clearly state which class the model predicted.

SHAP Explanation:
Explain the most important SHAP features that influenced the
classification.
Focus on the strongest features and explain how they influenced
the model's decision.

LIME Explanation:
Explain the most important LIME results in simple language.
Describe which features supported the predicted class and which
features worked against it.

Comparison:
Briefly explain whether SHAP and LIME generally identify similar
important factors.

Conclusion:
Give a short overall explanation of the main factors that led
the model to select this class.

Important rules:
- Use simple language suitable for a non-technical user.
- Focus only on the most important features.
- Do not explain every feature.
- Do not interpret standardized or scaled LIME values as actual
  real-world values.
- Do not invent information that is not provided in the results.
- Do not claim that a feature causes the prediction.
- Keep the explanation concise, clear, and easy to read.
"""

    return ask_groq(prompt)