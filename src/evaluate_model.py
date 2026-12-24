
import pandas as pd 
import joblib 
import json  

import matplotlib.pyplot as plt 
import seaborn as sns 

from pathlib import Path 

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/best_model.pkl"
TEST_PATH = ROOT / "data/processed/test_data.csv"
REPORT_DIR = ROOT / "reports"

model = joblib.load(MODEL_PATH)
test_df = pd.read_csv(TEST_PATH)

x_test = test_df.drop(columns = ["y"])
y_test = test_df["y"]

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)[:, 1]

report = classification_report(
    y_test,
    y_pred,
    target_names = ["No", "Yes"],
    output_dict= True
)

with open(REPORT_DIR / "classification_report.json", "w") as f:
    json.dump(report, f, indent=4)

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot(cmap = "Purples")
plt.title("Confusion Matrix")
plt.savefig(REPORT_DIR / "confusion_matrix.png")
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(8,8))
plt.plot(fpr, tpr, label = f"ROC-AUC = {auc:.3f}")
plt.plot([0,1], [0,1], linestyle = "--" )

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig(REPORT_DIR / "roc_curve.png")
plt.show()

print("Evalutation Completed!")

