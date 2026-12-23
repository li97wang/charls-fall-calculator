# CHARLS five-year fall-risk calculator

Online calculator for the prediction model in Zhang J, Wang H. *Key predictors of five-year
fall risk in community-dwelling older Chinese adults: development and internal validation of
a prediction model using CHARLS* (under review).

https://charls-fall-calculator-xo9obs45l2raljaeguytha.streamlit.app/

Logistic regression with 36 predictors for community-dwelling adults aged 60 years and older
(CHARLS 2015–2020; N = 7,976; hold-out AUROC 0.686). The model has not been externally
validated and is for research use only. No entered data are stored.

To run locally:

    pip install -r requirements.txt
    streamlit run app.py
