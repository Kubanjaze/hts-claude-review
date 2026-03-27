"""Phase 96 — HTS Classifier + Claude Top-20 Review.

Trains an RF classifier on CETP inhibitor library, ranks compounds by predicted
hit probability, sends top-N to Claude for structured risk/recommendation review.
"""
import sys
import os

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, classification_report
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
from anthropic import Anthropic
from dotenv import load_dotenv

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# .env loader
# ---------------------------------------------------------------------------
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HTS classifier → Claude top-N review",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="compounds.csv", help="Input CSV (compound_name, smiles, pic50)")
    p.add_argument("--n", type=int, default=20, help="Number of top compounds to review")
    p.add_argument("--threshold", type=float, default=8.0, help="pIC50 threshold for hit label")
    p.add_argument("--model", default="claude-haiku-4-5-20251001", help="Claude model for review")
    p.add_argument("--output", default="output", help="Output directory")
    return p.parse_args()


def smiles_to_fp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    """Generate Morgan fingerprint from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp)


def train_and_rank(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Train RF classifier with cross-val, return df with predicted probabilities."""
    # Generate fingerprints
    fps = []
    valid_idx = []
    for i, row in df.iterrows():
        fp = smiles_to_fp(row["smiles"])
        if fp is not None:
            fps.append(fp)
            valid_idx.append(i)
        else:
            print(f"  WARNING: invalid SMILES for {row['compound_name']}, skipping")

    df_valid = df.loc[valid_idx].copy()
    X = np.array(fps)
    y = (df_valid["pic50"] >= threshold).astype(int).values

    print(f"  Dataset: {len(df_valid)} compounds, {y.sum()} hits (pIC50 >= {threshold})")

    # Cross-validated predictions
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    probs = cross_val_predict(clf, X, y, cv=min(5, len(df_valid)), method="predict_proba")[:, 1]

    df_valid["predicted_prob"] = probs
    df_valid["hit_label"] = y

    # Fit final model for completeness
    clf.fit(X, y)
    auc = roc_auc_score(y, probs) if len(np.unique(y)) > 1 else float("nan")
    print(f"  Cross-val ROC-AUC: {auc:.3f}")

    return df_valid.sort_values("predicted_prob", ascending=False).reset_index(drop=True)


def claude_review(top_compounds: pd.DataFrame, model: str) -> list[dict]:
    """Send top compounds to Claude for structured review."""
    client = Anthropic()

    compound_block = "\n".join(
        f"- {row['compound_name']}: SMILES={row['smiles']}, pIC50={row['pic50']:.2f}, "
        f"predicted_hit_prob={row['predicted_prob']:.3f}"
        for _, row in top_compounds.iterrows()
    )

    prompt = f"""You are a medicinal chemistry reviewer evaluating HTS hit candidates.

Below are the top predicted hit compounds from a CETP inhibitor screen, ranked by
a Random Forest classifier's predicted hit probability.

Compounds:
{compound_block}

For each compound, provide a structured assessment as a JSON array. Each element must have:
- "compound_name": string
- "smiles": string
- "predicted_prob": float
- "risk_level": "low" | "medium" | "high"
- "recommendation": "advance" | "deprioritize" | "flag_for_review"
- "rationale": string (1-2 sentences explaining the assessment)

Consider: structural alerts, drug-likeness, predicted potency, and scaffold diversity.

Return ONLY the JSON array, no other text."""

    print(f"\n[2] Calling Claude ({model}) for structured review...")
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text[: text.rfind("```")]
        text = text.strip()

    reviews = json.loads(text)
    print(f"  Received {len(reviews)} compound reviews")
    return reviews


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and classify
    print(f"[1] Loading {args.data} and training RF classifier...")
    df = pd.read_csv(args.data)
    ranked = train_and_rank(df, args.threshold)

    top_n = ranked.head(args.n).copy()
    top_csv = out_dir / "top_compounds.csv"
    top_n.to_csv(top_csv, index=False)
    print(f"  Saved top-{args.n} to {top_csv}")

    # 2. Claude review
    reviews = claude_review(top_n, args.model)

    # 3. Save report
    report = {
        "phase": 96,
        "description": "HTS classifier + Claude top-N review",
        "model": args.model,
        "n_compounds_reviewed": len(reviews),
        "threshold": args.threshold,
        "reviews": reviews,
    }
    report_path = out_dir / "hts_review_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[3] Report saved to {report_path}")

    # Summary
    risk_counts = {}
    rec_counts = {}
    for r in reviews:
        risk_counts[r.get("risk_level", "unknown")] = risk_counts.get(r.get("risk_level", "unknown"), 0) + 1
        rec_counts[r.get("recommendation", "unknown")] = rec_counts.get(r.get("recommendation", "unknown"), 0) + 1

    print("\n=== Review Summary ===")
    print(f"Risk levels: {dict(risk_counts)}")
    print(f"Recommendations: {dict(rec_counts)}")
    print("Done.")


if __name__ == "__main__":
    main()
