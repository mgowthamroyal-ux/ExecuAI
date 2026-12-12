"""Regenerates all derived outputs (health, anomalies, trends, forecasts, risk, benchmarks, evaluations)."""
import sys, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services import db, anomaly, forecast, risk
def main():
    db.persist_health(); db.validate_health(); a = anomaly.run(); json.dump(anomaly.precision(a), open(db.OUT / "anomaly_eval.json", "w"), indent=2); anomaly.early_warning(a)
    forecast.trends(); forecast.run(); risk.run(); risk.benchmarks(); print("pipeline complete")
if __name__ == "__main__": main()
