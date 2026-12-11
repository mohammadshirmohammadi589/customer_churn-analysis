# RetentionIQ — Churn Intelligence Demo

An English-language Streamlit demo built around the supplied IBM Telco churn dataset and serialized model pipeline.

## Files to place in this folder

Copy these two existing project files into the same folder as `app.py`:

- `voting_classifier_final_model.pkl`
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The ZIP intentionally does not include your model or dataset because they were not attached in the current conversation turn.

## Run locally (Windows)

1. Extract the ZIP.
2. Copy the two files above into the extracted `RetentionIQ_Churn_Demo` folder.
3. Open Command Prompt or PowerShell in that folder.
4. Create and activate a virtual environment:

   ```bash
   py -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the app:

   ```bash
   streamlit run app.py
   ```

## Data compatibility

The model requires the IBM Telco feature columns, including `customerID`, and expects the same feature meanings and category values used during training. A random SaaS or e-commerce CSV will not work simply by uploading it. The app validates required columns and stops with an explanation if the schema is incompatible.

`TotalCharges` is converted from text to numeric. Invalid/missing numeric values are rejected rather than silently replaced with fabricated values.

## Important interpretation

- Class `1` is treated as Churn = Yes, matching the mapping checked in the project workflow.
- The risk threshold is configurable and is not claimed to be optimized.
- Model predictions are demo outputs, not guaranteed outcomes.
- Monthly charges associated with flagged customers are exposure, not profit or guaranteed savings.
- The scenario calculator is hypothetical and estimates revenue retained under user-entered assumptions.
- The dashboard does not present the previously calculated full-dataset metrics as validated test performance.

## Privacy note

The app has no database and no explicit file-saving feature. Uploaded data is processed in the Streamlit app session. If deployed to a hosting provider, that provider may have its own logging, backup, and retention policies. Do not upload real customer data until deployment privacy and access controls have been reviewed.
