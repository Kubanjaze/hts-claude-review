# Phase 96 — HTS Classifier + Claude Top-20 Review

## Version: 1.1 (Final as-built)

## Goal
Combine HTS classification (Phase 38) with Claude structured review (Phase 77). Train a Random Forest classifier on the CETP inhibitor library, rank compounds by predicted hit probability, select the top-20, and send them to Claude for structured risk/recommendation review.

## CLI
```bash
PYTHONUTF8=1 python main.py --n 20 --model claude-haiku-4-5-20251001
```

## Outputs
- `output/hts_review_report.json` — structured review with per-compound risk_level and recommendation
- `output/top_compounds.csv` — top-N compounds with predicted probabilities
- Console summary of classifier performance and Claude review

## Logic
1. Load `compounds.csv` (compound_name, smiles, pic50)
2. Generate Morgan fingerprints (radius=2, nBits=2048)
3. Binarize activity: pic50 >= 8.0 → hit (1), else 0
4. Train Random Forest (n_estimators=100, random_state=42) with LOO or cross-val to get probabilities
5. Rank by predicted hit probability, select top-N
6. Format top-N into a single prompt for Claude
7. Claude returns structured JSON: list of {compound_name, smiles, predicted_prob, risk_level, recommendation, rationale}
8. Save report and CSV

## Key Concepts
- Integration of ML classifier output with LLM review
- Structured output from Claude (JSON mode)
- Single API call for efficiency (batch prompt with all compounds)

## Verification Checklist
- [x] `--help` works
- [x] Classifier trains without error
- [x] Top-20 selection is correct
- [x] Claude API call succeeds
- [x] Output JSON and CSV are well-formed
- [x] Console prints summary

## Results
- Cross-val ROC-AUC: **0.941** (45 compounds, 8 hits at pIC50 >= 8.0)
- Claude reviewed 20 compounds: 5 low-risk, 12 medium-risk, 3 high-risk
- Recommendations: 4 advance, 14 deprioritize, 2 flag_for_review
- Single API call to claude-haiku-4-5-20251001, structured JSON response parsed cleanly

## Key Findings
- RF classifier achieves strong AUC despite small dataset (45 compounds)
- Claude's structured review adds interpretable risk assessment on top of ML ranking
- Lean API usage: one call covers all 20 compounds in batch

## Deviations
- Fixed `RDLogger` import for rdkit 2025.09.6 (moved from `rdkit.Chem` to `rdkit`)

## Risks
- Small dataset (45 compounds) limits classifier quality — expected, this is a demonstration
- Claude may hallucinate chemical properties — mitigated by providing SMILES and predicted prob
