import re
import json
import traceback
from pathlib import Path

import pandas as pd
from langchain_ollama import OllamaLLM

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "input_dataset.csv"
MODEL_NAME = "mistral"

OUTPUT_DIR = Path("outputs")
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORTS_DIR = OUTPUT_DIR / "reports"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"Dataset Shape: {df.shape}")

# ============================================================
# SCHEMA EXTRACTION
# ============================================================

schema_info = {
    "shape": df.shape,
    "columns": df.columns.tolist(),
    "dtypes": df.dtypes.astype(str).to_dict(),
    "missing_values": df.isna().sum().to_dict(),
    "duplicate_rows": int(df.duplicated().sum())
}

# ============================================================
# INITIALIZE LLM
# ============================================================

llm = OllamaLLM(model=MODEL_NAME)

# ============================================================
# CODER AGENT
# ============================================================

print("\nRunning Coder Agent...")

coder_prompt = f"""
You are a Senior Data Scientist.

Dataset metadata:

{json.dumps(schema_info, indent=2)}

Generate ONLY executable Python code.

Rules:
1. Inspect column datatypes before analysis.
2. Use only numerical columns for correlation analysis.
3. Use only numerical columns for histograms.
4. Use categorical columns for frequency plots.
5. Do not assume all columns are numeric.

Requirements:

1. Use pandas, matplotlib and seaborn.
2. DataFrame variable already exists as df. The path of csv file is input_dataset.csv
3. Save all plots inside outputs/plots.
4. Generate:
   - summary statistics
   - missing value visualization
   - correlation heatmap (use numeric_df for all correlation analysis)
   - histograms for all numeric columns
5. Store summary statistics in a variable named:
   analysis_summary
6. Do not use markdown.
7. Do not use triple backticks.
8. Return code only.
"""

generated_code = llm.invoke(coder_prompt)

# ============================================================
# CLEAN RESPONSE
# ============================================================

generated_code = generated_code.strip()

match = re.search(
    r"```(?:python)?\n(.*?)```",
    generated_code,
    re.DOTALL
)

if match:
    generated_code = match.group(1)

# Save generated code for inspection

with open("generated_eda.py", "w", encoding="utf-8") as f:
    f.write(generated_code)

print("Generated code saved as generated_eda.py")

# ============================================================
# VALIDATE CODE
# ============================================================

print("Validating generated code...")

try:
    compile(generated_code, "<generated_code>", "exec")

except Exception as e:

    raise RuntimeError(
        f"\nGenerated code failed validation:\n\n{e}"
    )

# ============================================================
# EXECUTE GENERATED CODE
# ============================================================

print("Executing generated code...")

numeric_df = df.select_dtypes(include='number')

execution_scope = {
    "df": df,
    "numerc_df": numeric_df,
    "__builtins__": __builtins__
}

try:

    exec(generated_code, execution_scope)

except Exception:

    print("\nExecution failed.")
    print("Attempting automatic repair...\n")

    repair_prompt = f"""
The following Python code failed.

CODE:

{generated_code}

ERROR:

{traceback.format_exc()}

Return corrected executable Python code only.

Do not include markdown.
Do not include explanations.
Return code only.
"""

    repaired_code = llm.invoke(repair_prompt)

    repaired_code = repaired_code.strip()

    match = re.search(
        r"```(?:python)?\n(.*?)```",
        repaired_code,
        re.DOTALL
    )

    if match:
        repaired_code = match.group(1)

    compile(repaired_code, "<repair>", "exec")

    exec(repaired_code, execution_scope)

    generated_code = repaired_code

    print("Repair successful.")

# ============================================================
# PREPARE INPUT FOR ANALYST AGENT
# ============================================================

print("\nPreparing analysis artifacts...")

analysis_summary = execution_scope.get(
    "analysis_summary",
    df.describe(include="all").to_string()
)

correlation_matrix = (
    df.select_dtypes(include="number")
      .corr()
      .round(3)
      .to_string()
)

missing_report = (
    df.isna()
      .sum()
      .sort_values(ascending=False)
      .to_string()
)

# ============================================================
# ANALYST AGENT
# ============================================================

print("Running Analyst Agent...")

analyst_prompt = f"""
You are a Principal Data Scientist.

Dataset Metadata:

{json.dumps(schema_info, indent=2)}

Summary Statistics:

{analysis_summary}

Correlation Matrix:

{correlation_matrix}

Missing Value Report:

{missing_report}

Generate a professional EDA report.

Include:

1. Executive Summary
2. Data Quality Findings
3. Important Patterns
4. Potential Risks
5. Feature Engineering Ideas
6. Modeling Recommendations
7. Suggested Next Steps
"""

insights = llm.invoke(analyst_prompt)

# ============================================================
# SAVE REPORT
# ============================================================

report_path = REPORTS_DIR / "eda_report.md"

with open(report_path, "w", encoding="utf-8") as f:

    f.write("# Autonomous EDA Report\n\n")
    f.write(insights)

print("\n================================================")
print("WORKFLOW COMPLETED")
print("================================================")

print(f"\nReport saved to: {report_path}")
print(f"Plots saved to:  {PLOTS_DIR}")
print("Generated code saved to: generated_eda.py")