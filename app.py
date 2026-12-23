"""CHARLS five-year fall-risk research calculator for community-dwelling adults aged 60+."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

# The 36 predictors of the final model, in the order used for fitting.
FEATURES = [
    "r3agey", "female", "raeducl", "married", "rural",
    "bmi", "r3mwaist",
    "r3shlta", "r3iadla", "r3adlfive",
    "r3imrc", "r3dlrc", "r3draw", "r3cesd10", "r3drinkev", "r3smokev",
    "baseline_fall_2015",
    "r3hibpe", "r3diabe", "r3cancre", "r3lunge", "r3hearte", "r3stroke", "r3psyche",
    "r3arthre", "r3livere", "r3kidneye", "r3digeste", "r3asthmae", "r3memrye",
    "vision_impaired", "hearing_impaired", "body_pain", "pain_medication", "r3rxhibp", "r3rxpsych",
]

# Measured values outside these ranges were set to missing in the development data.
HEIGHT_CM = (130.0, 210.0)
WEIGHT_KG = (25.0, 180.0)
WAIST_CM = (40.0, 150.0)
BMI_RANGE = (12.0, 60.0)

# Probability bands and observed fall rates in the hold-out test set.
BANDS = [(0.20, "below 20%", 0.171), (0.30, "of 20% to below 30%", 0.270),
         (0.40, "of 30% to below 40%", 0.338), (1.01, "of 40% or above", 0.557)]


def load_model(path=MODEL_PATH):
    model = joblib.load(path)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("model feature order differs from the manuscript specification")
    return model


def bmi_from(height_cm, weight_kg):
    """Body mass index (kg/m2) from measured height and weight."""
    if height_cm is None or weight_kg is None:
        return None
    return weight_kg / (height_cm / 100.0) ** 2


def derive_sensory(vision_distance, vision_near, hearing):
    """Self-ratings 1 excellent to 5 poor; fair or poor (4 or 5) counts as impaired.
    Vision is impaired when distance or near vision is fair or poor."""
    out = {}
    if vision_distance is not None and vision_near is not None:
        out["vision_impaired"] = 1.0 if max(vision_distance, vision_near) >= 4 else 0.0
    if hearing is not None:
        out["hearing_impaired"] = 1.0 if hearing >= 4 else 0.0
    return out


def counted_medication(condition, medication):
    """CHARLS asks about medication for pain only of respondents who report frequent body
    pain; others are coded as not taking it. An unknown condition leaves the answer as given."""
    if medication is None:
        return None
    if condition is not None and not (isinstance(condition, float) and np.isnan(condition)) \
            and float(condition) == 0.0:
        return 0.0
    return float(medication)


def assemble_row(inputs):
    """Map named inputs to the 36-predictor vector; anything not given becomes missing."""
    row = {f: np.nan for f in FEATURES}
    for k, v in inputs.items():
        if k in row and v is not None and not (isinstance(v, float) and np.isnan(v)):
            row[k] = float(v)
    return pd.DataFrame([row])[FEATURES]


@st.cache_resource
def cached_model():
    """Load the bundled model once per server process."""
    return load_model()


def main():
    st.set_page_config(page_title="CHARLS Fall-Risk Research Calculator", layout="wide")
    model = cached_model()

    st.title("CHARLS 5-Year Fall-Risk Research Calculator")
    st.caption("Five-year probability of any self-reported fall in community-dwelling Chinese "
               "adults aged 60 years and older, from a model developed on CHARLS (2015–2020).")
    st.warning("**Research use only; not a diagnostic device.** Discrimination is moderate "
               "(AUROC 0.686) and the model has not been externally validated. Once validated, "
               "it may help prioritise places in longer-term preventive programmes; it does not "
               "decide who needs immediate multifactorial assessment.")

    with st.sidebar:
        st.header("Model card")
        st.markdown("""
**Population** Community-dwelling adults aged ≥60 years, CHARLS 2015–2020

**Development data** N = 7,976; 2,965 fallers (37.2%)

**Model** Logistic regression with 36 predictors; no physical-performance test

**Hold-out test set** AUROC 0.686 (95% CI 0.663–0.706); calibration slope 0.84, intercept −0.01
""")
        st.caption("Zhang J, Wang H. Manuscript under review.")

    st.subheader("Enter baseline information")
    st.caption("All items are required. No physical-performance test is needed.")

    with st.form("calc"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            age = st.number_input("Age (years)", 60, 105, 68, 1)
            sex_female = st.radio("Sex", ["Female", "Male"], horizontal=True) == "Female"
            edu = st.selectbox("Highest education completed",
                               ["Middle school or below", "High school or vocational school",
                                "College or above"])
            edu_code = {"Middle school or below": 1, "High school or vocational school": 2,
                        "College or above": 3}[edu]
            married = 1.0 if st.radio("Married or cohabiting", ["Yes", "No"],
                                      horizontal=True) == "Yes" else 0.0
            rural = 1.0 if st.radio(
                "Household registration (hukou)", ["Agricultural", "Non-agricultural"],
                horizontal=True,
                help="Hukou type, not place of residence. Choose Non-agricultural for a "
                     "unified resident hukou."
            ) == "Agricultural" else 0.0

            st.markdown("**Anthropometry**")
            height = st.number_input("Height (cm)", HEIGHT_CM[0], HEIGHT_CM[1], value=None,
                                     step=0.5, format="%.1f", key="height")
            weight = st.number_input("Weight (kg)", WEIGHT_KG[0], WEIGHT_KG[1], value=None,
                                     step=0.5, format="%.1f", key="weight")
            waist = st.number_input("Waist circumference (cm)", WAIST_CM[0], WAIST_CM[1],
                                    value=None, step=0.5, format="%.1f", key="waist")

        with c2:
            st.markdown("**Functional status**")
            srh = st.selectbox("Self-rated health",
                               ["1 Very good", "2 Good", "3 Fair", "4 Poor", "5 Very poor"],
                               index=2)
            adl5 = st.number_input("Five-item ADL: number of activities with difficulty (0–5)",
                                   0, 5, 0, 1,
                                   help="Bathing, dressing, eating, getting in or out of bed, "
                                        "using the toilet.")
            iadl = st.number_input("IADL: number of activities with difficulty (0–3)",
                                   0, 3, 0, 1,
                                   help="Using the telephone, managing money, taking medications.")

            st.markdown("**Vision, hearing and pain**")
            levels = ["1 Excellent", "2 Very good", "3 Good", "4 Fair", "5 Poor"]
            vision_far = st.selectbox("Eyesight for seeing things at a distance (with glasses if "
                                      "worn)", levels, index=None, key="vision_far")
            vision_near = st.selectbox("Eyesight for seeing things up close, such as reading a "
                                       "newspaper (with glasses if worn)", levels, index=None,
                                       key="vision_near")
            hearing = st.selectbox("Hearing (with a hearing aid if normally used)", levels,
                                   index=None, key="hearing")
            pain = st.radio("Often troubled by body pain", ["Yes", "No"], horizontal=True,
                            index=None, key="pain")
            pain_med = st.radio("Taking Western medication for the pain", ["Yes", "No"],
                                horizontal=True, index=1, key="pain_med",
                                help="Counted only if the answer to the previous question is Yes.")

        with c3:
            st.markdown("**Mood, cognition and behaviours**")
            cesd = st.number_input("CES-D-10 depressive symptoms score (0–30)", 0, 30,
                                   value=None, step=1, key="cesd")
            imrc = st.number_input("Immediate word recall (0–10)", 0, 10, value=None, step=1,
                                   key="imrc")
            dlrc = st.number_input("Delayed word recall (0–10)", 0, 10, value=None, step=1,
                                   key="dlrc")
            draw = st.radio("Figure drawing completed", ["Yes", "No"], horizontal=True,
                            index=None, key="draw")
            drink = 1.0 if st.radio("Ever drunk alcohol", ["Yes", "No"],
                                    horizontal=True, index=1) == "Yes" else 0.0
            smoke = 1.0 if st.radio("Ever smoked", ["Yes", "No"],
                                    horizontal=True, index=1) == "Yes" else 0.0

            st.markdown("**Fall history**")
            prior_fall = 1.0 if st.radio("Any fall in the past 2 years", ["Yes", "No"],
                                         horizontal=True, index=1,
                                         key="prior_fall") == "Yes" else 0.0
            st.caption("Ask about the past 2 years, as in CHARLS; a 12-month history "
                       "understates the risk.")

            st.markdown("**Physician-diagnosed chronic conditions**")
            chronic_labels = {
                "r3hibpe": "Hypertension", "r3diabe": "Diabetes",
                "r3cancre": "Cancer", "r3lunge": "Chronic lung disease",
                "r3hearte": "Heart disease", "r3stroke": "Stroke",
                "r3psyche": "Emotional or psychiatric problem",
                "r3arthre": "Arthritis or rheumatism",
                "r3livere": "Liver disease", "r3kidneye": "Kidney disease",
                "r3digeste": "Digestive disease", "r3asthmae": "Asthma",
                "r3memrye": "Memory-related disease"}
            chronic = {k: (1.0 if st.checkbox(lab, key=k) else 0.0)
                       for k, lab in chronic_labels.items()}

            st.markdown("**Medication**")
            bp_med = 1.0 if st.radio(
                "Taking Western medication for high blood pressure", ["Yes", "No"],
                horizontal=True, index=1, key="bp_med") == "Yes" else 0.0
            psych_med = 1.0 if st.radio(
                "Taking antidepressants, tranquillisers or sleeping pills for an emotional or "
                "psychiatric problem", ["Yes", "No"], horizontal=True, index=1, key="psych_med"
            ) == "Yes" else 0.0

        submitted = st.form_submit_button("Estimate fall risk", type="primary",
                                          use_container_width=True)

    if not submitted:
        return

    # A blank would be read as survey non-response, so every item is required.
    required = {"height": height, "weight": weight, "waist circumference": waist,
                "CES-D-10 score": cesd, "immediate word recall": imrc,
                "delayed word recall": dlrc, "figure drawing": draw,
                "distance vision": vision_far, "near vision": vision_near,
                "hearing": hearing, "body pain": pain}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        st.error("Please complete every item. Missing: " + ", ".join(missing) + ".")
        return

    bmi = bmi_from(height, weight)
    if not (BMI_RANGE[0] <= bmi <= BMI_RANGE[1]):
        st.error(f"Height and weight give a body mass index of {bmi:.1f}, outside "
                 f"{BMI_RANGE[0]:.0f}–{BMI_RANGE[1]:.0f} kg/m². Please check both.")
        return

    has_pain = 1.0 if pain == "Yes" else 0.0
    inputs = {
        "r3agey": age, "female": 1.0 if sex_female else 0.0,
        "raeducl": edu_code, "married": married, "rural": rural,
        "bmi": bmi, "r3mwaist": waist,
        "r3shlta": int(srh[0]), "r3iadla": iadl, "r3adlfive": adl5,
        "r3imrc": imrc, "r3dlrc": dlrc,
        "r3draw": 1.0 if draw == "Yes" else 0.0,
        "r3cesd10": cesd, "r3drinkev": drink, "r3smokev": smoke,
        "baseline_fall_2015": prior_fall,
        **chronic,
        **derive_sensory(int(vision_far[0]), int(vision_near[0]), int(hearing[0])),
        "body_pain": has_pain,
        "pain_medication": counted_medication(has_pain, 1.0 if pain_med == "Yes" else 0.0),
        "r3rxhibp": bp_med, "r3rxpsych": psych_med,
    }
    prob = float(model.predict_proba(assemble_row(inputs))[0, 1])
    band = next(b for b in BANDS if prob < b[0])

    st.divider()
    st.metric("Predicted 5-year fall probability", f"{prob*100:.0f}%")
    st.info(f"In the hold-out test set, {band[2]*100:.1f}% of people with a predicted risk "
            f"{band[1]} reported a fall over five years.")
    st.caption("In very old or frail people, read the estimate as a reason for assessment, "
               "not as an absolute risk: people who died during follow-up without a "
               "reported fall were not in the development data.")


if __name__ == "__main__":
    main()
