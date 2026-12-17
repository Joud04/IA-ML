"""Test chronologique complémentaire. Lancer python -m src.evaluate_future."""
import json

from src.config import MODELS_DIR, SELECTED_COLUMNS
from src.features import add_features
from src.forest_variants import FORM_FEATURES
from src.preprocessing import convert_types, load_all_listings, prepare_listings
from src.train import (
    BENCHMARK,
    regression_metrics,
    select_course_model,
    select_form,
    split_by_host,
    train_and_evaluate,
)


def temporal_split(raw):
    # Séparer les dates avant de garder une seule observation par logement.
    latest = raw.snapshot_quarter.max()
    before = raw.loc[raw.snapshot_quarter < latest]
    after = raw.loc[raw.snapshot_quarter == latest]
    train = prepare_listings(before, {})
    test = prepare_listings(after, {})

    # Conserver les mêmes hôtes de test que dans l'expérience principale.
    _, _, _, reserved = split_by_host(prepare_listings(raw, {}))
    test = test[test.host_id.isin(reserved.host_id)]
    train = train[~train.host_id.isin(reserved.host_id) & ~train.id.isin(test.id)]
    if train.empty or test.empty or train.snapshot_date.max() >= test.snapshot_date.min():
        raise ValueError("Il faut deux périodes distinctes avec des prix.")
    return add_features(train), add_features(test)


def main():
    raw = convert_types(load_all_listings(usecols=SELECTED_COLUMNS))
    train, test = temporal_split(raw)
    # Même règle que pour le test principal, avec uniquement les dates passées.
    learning, validation, _, _ = split_by_host(train)
    scores, _, _ = train_and_evaluate(learning, validation)
    name = select_course_model(scores)
    _, _, preds = train_and_evaluate(train, test, names=[name, BENCHMARK])
    form, form_name, form_scores = select_form(learning, validation)
    form.fit(train[FORM_FEATURES], train.price)
    reference = test.city.map(train.groupby("city").price.median())
    report = {
        "model": name,
        "form_model": form_name,
        "form_validation_mae": form_scores,
        "validation_mae": dict(zip(scores["modèle"], scores["mae"], strict=True)),
        "train_until": str(train.snapshot_date.max().date()),
        "test_from": str(test.snapshot_date.min().date()),
        "n_train": len(train),
        "n_test": len(test),
        "city_median": regression_metrics(test.price, reference),
        "test": regression_metrics(test.price, preds[name]),
        "benchmark_model": BENCHMARK,
        "benchmark": regression_metrics(test.price, preds[BENCHMARK]),
        "form": regression_metrics(test.price, form.predict(test[FORM_FEATURES])),
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    (MODELS_DIR / "temporal_metrics.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
