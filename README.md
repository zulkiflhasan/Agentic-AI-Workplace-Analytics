# Task-wise instructor solution
Run `pip install -r requirements.txt`, `python solution.py`, and `streamlit run app.py` from this directory. The analysis script writes the cleaned data, charts, model comparisons, subgroup tables, and agent traces. The app imports the script and consequently reruns analysis on initial load. No API keys or LLM required.

## Architecture (Tasks 4–5)
Question -> bounded keyword planner -> allowlisted typed tool -> evidence -> answer.
Multi-agent simulator: supervisor -> audit -> analytics / ML / recommendation -> repeated tool check -> approval gate -> report. Roles are procedural, not independent LLMs. Session memory is in Streamlit session state only; reset clears it. Logs are local files. The demonstration verifier checks repeated calls for non-null outputs, not full equality; this is not production-grade verification. Routing is deliberately limited to supported question patterns. Unsupported questions abstain. No external actions or arbitrary code execution. Dashboard filters apply to dashboard only.

## Task 2 chart interpretation
Missingness: errors have most missing entries. Year and industry adoption: compare within-group shares, not population rates. Productivity histogram: variability and extreme observations. Cost scatter: extreme costs can obscure the majority. Correlation: pairwise complete numeric observations, noncausal. Trust and satisfaction: descriptive means with uncertain scale. Risk and collaboration: within-group distributions, not causal effects. Group CSV files provide means and valid counts; missing counts are rows minus valid counts.

## Task 3
Prediction at planned adoption, using context, planned usage/type, skill and training hours assumed known. All other measured outcomes excluded. Model choice based on train CV, not held-out performance. Class labels are normalized, not imputed. Regression target missing rows removed. Small sample and synthetic nature limit generalization. Age subgroup MAE is descriptive; flag n<20. No individual employment decisions.

## Tasks 6–7
Cost units unspecified; hourly value assumed in same currency as cost; paired complete cases only. No ROI claim. Training pilot is a proposal, not a demonstrated causal effect. Evaluation CSV checks status expectations only, not independent numerical correctness; full manual baseline, repeat stability and semantic verification are not completed. No token cost because no LLM. No hard time timeout or retry loop implemented. Dashboard source provided, not browser-tested; screenshots not supplied. No executed notebook provided. AI-assisted solution generated with ChatGPT.
