"""How the ML team plugs a real trained model into the explainability module.

Usage with real artefacts (run from the project root):

    python examples/integrate_your_model.py \
        --model artefacts/model.joblib \
        --background artefacts/train_features.parquet \
        --events artefacts/test_features.parquet \
        --feature-names artefacts/feature_names.json \
        --event-id 17 \
        [--cdms artefacts/test_cdms.parquet] [--class-mapping '{"0":"Safe","1":"Elevated","2":"Critical"}']

Without arguments it runs end-to-end on the SYNTHETIC stand-in model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from explainability import (  # noqa: E402
    DEFAULT_REGISTRY,
    CollisionRiskExplainer,
    FeatureMetadata,
    to_json,
)


def read_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="joblib/pickle file with the fitted classifier")
    p.add_argument("--background", help="CSV/parquet of training-derived feature rows")
    p.add_argument("--events", help="CSV/parquet of encounters to explain (features + optional event_id)")
    p.add_argument("--feature-names", help="JSON list of feature names in training order")
    p.add_argument("--event-id", type=int, help="event_id of the encounter to explain")
    p.add_argument("--cdms", help="Optional raw CDM table of the SAME split as --events (display only)")
    p.add_argument("--class-mapping", help='JSON {"model_label": "tier"} if labels are not 0..2 or tier names')
    p.add_argument("--calibrated", action="store_true", help="predict_proba has been calibrated by the ML team")
    args = p.parse_args()

    if args.model:
        import joblib

        model = joblib.load(args.model)
        feature_names = json.loads(Path(args.feature_names).read_text())
        background = read_table(args.background)[feature_names]  # select features only - no labels / IDs
        events = read_table(args.events)
        row = events.loc[events["event_id"] == args.event_id].iloc[0]  # event_id is split off automatically
        cdms = read_table(args.cdms) if args.cdms else None
        history = cdms[cdms["event_id"] == args.event_id] if cdms is not None else None
        mapping = None
        if args.class_mapping:
            raw = json.loads(args.class_mapping)
            mapping = {(int(k) if k.lstrip("-").isdigit() else k): v for k, v in raw.items()}
        synthetic = False
    else:
        from explainability.synthetic_data import build_demo

        print("No --model given: using the SYNTHETIC stand-in model.\n")
        model, train, test = build_demo()
        feature_names = list(train.features.columns)
        background = train.features
        eid = int(test.features.index[0])
        row = test.features.loc[eid].copy()
        row["event_id"] = eid
        history = test.cdms[test.cdms["event_id"] == eid]
        mapping = None
        synthetic = True

    # Optional: describe any new engineered feature so operators see a proper label and unit.
    DEFAULT_REGISTRY.register(FeatureMetadata(
        "example_custom_feature", "Example custom feature",
        "Replace with a description supplied by the ML team.", unit=None, category="custom",
    ))

    explainer = CollisionRiskExplainer(       # build ONCE and reuse for many encounters
        model,
        background_data=background,
        feature_names=feature_names,
        class_names=["Safe", "Elevated", "Critical"],
        class_mapping=mapping,
        probabilities_calibrated=args.calibrated,
    )
    result = explainer.explain(row, cdm_history=history, is_synthetic=synthetic)

    print(result["narrative"], "\n")
    print("Top features:")
    for c in result["shap"]["top_features"]:
        print(f"  {c['rank']}. {c['label']:<45} {c['shap_value']:+.4f}  ({c['direction']})")
    print(f"\nOutput space: {result['shap']['output_space']}; additivity passed: "
          f"{result['shap']['additivity']['passed']}")
    out = Path("explanation_example.json")
    out.write_text(to_json(result))
    print(f"Full JSON written to {out.resolve()}")


if __name__ == "__main__":
    main()
