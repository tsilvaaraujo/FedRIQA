"""The attribute-metrics reporting helpers (riqa.explain)."""
from riqa.explain import attribute_rows, format_attribute_table, format_fire_rate_table

METRICS = {
    "round": 2,
    "EyeQ/kappa": 0.71,
    "DeepDRiD/attr/clarity/auroc": 0.82,
    "DeepDRiD/attr/clarity/f1": 0.6,
    "DeepDRiD/attr/clarity/balanced_acc": 0.75,
    "DeepDRiD/attr/clarity/acc": 0.8,
    "DeepDRiD/attr/field/f1": 0.4,
    "DeepDRiD/attr/field/balanced_acc": 0.5,
    "DeepDRiD/attr/field/acc": 0.55,
    "DeepDRiD/attr/macro_f1": 0.5,
    "MSHF/attr/contrast/auroc": 0.9,
    "MSHF/attr/contrast/f1": 0.7,
    "MSHF/attr/contrast/balanced_acc": 0.68,
    "MSHF/attr/contrast/acc": 0.72,
}


def test_attribute_rows_groups_by_dataset_and_attribute():
    rows = attribute_rows(METRICS)
    keys = [(r["dataset"], r["attribute"]) for r in rows]
    assert keys == [("DeepDRiD", "clarity"), ("DeepDRiD", "field"), ("MSHF", "contrast")]

    clarity = next(r for r in rows if r["attribute"] == "clarity")
    assert clarity["auroc"] == 0.82 and clarity["f1"] == 0.6


def test_attribute_rows_ignores_macros_and_non_attribute_metrics():
    rows = attribute_rows(METRICS)
    assert all("macro" not in r["attribute"] for r in rows)
    assert all(r["dataset"] != "EyeQ" for r in rows)


def test_format_table_marks_missing_metric_and_aligns():
    table = format_attribute_table(METRICS)
    lines = table.splitlines()
    assert lines[0].split()[:2] == ["dataset", "attribute"]
    field_line = next(line for line in lines if "field" in line)
    assert "-" in field_line.split()  # field has no AUROC
    assert "0.820" in next(line for line in lines if "clarity" in line)


def test_format_table_empty_when_no_attribute_metrics():
    assert format_attribute_table({"EyeQ/kappa": 0.7, "round": 1}) == ""


def test_fire_rate_table_marks_unpredicted_class():
    table = format_fire_rate_table({
        "EyeQ/fidelity/fire_rate/clarity/good": 0.05,
        "EyeQ/fidelity/fire_rate/clarity/reject": 0.8,
        "EyeQ/fidelity/good_silence": 0.9,
    })
    header, row = table.splitlines()
    assert header.split() == ["dataset", "attribute", "fires|good", "fires|usable", "fires|reject"]
    assert row.split() == ["EyeQ", "clarity", "0.050", "-", "0.800"]
    assert format_fire_rate_table(METRICS) == ""
