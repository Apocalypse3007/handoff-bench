import pandas as pd
import pytest

from handoffbench.data import labmap

D_LABITEMS = pd.DataFrame(
    {
        "itemid": [50912, 50971, 52024, 51006, 99999],
        "label": ["Creatinine", "Potassium", "Creatinine, Whole Blood", "Urea Nitrogen", "Potassium, Whole Blood"],
        "fluid": ["Blood", "Blood", "Blood", "Blood", "Blood"],
    }
)


def test_verify_itemids_ok() -> None:
    expected = {"creatinine": {"itemid": 50912, "label": "Creatinine"}, "bun": {"itemid": 51006, "label": "Urea Nitrogen"}}
    assert labmap.verify_mimic_itemids(expected, D_LABITEMS) == {"creatinine": 50912, "bun": 51006}


def test_verify_itemids_label_mismatch_fails_with_candidates() -> None:
    expected = {"potassium": {"itemid": 50912, "label": "Potassium"}}  # wrong itemid
    with pytest.raises(labmap.LabMapError) as e:
        labmap.verify_mimic_itemids(expected, D_LABITEMS)
    msg = str(e.value)
    assert "potassium" in msg and "50971" in msg and "99999" in msg  # candidates by label search


def test_verify_itemids_missing_itemid_fails() -> None:
    with pytest.raises(labmap.LabMapError):
        labmap.verify_mimic_itemids({"lactate": {"itemid": 50813, "label": "Lactate"}}, D_LABITEMS)


def test_verify_itemids_label_compare_is_case_and_space_insensitive() -> None:
    expected = {"creatinine": {"itemid": 50912, "label": "  creatinine "}}
    assert labmap.verify_mimic_itemids(expected, D_LABITEMS) == {"creatinine": 50912}


def test_verify_itemids_reports_all_failures_at_once() -> None:
    expected = {"a": {"itemid": 1, "label": "X"}, "b": {"itemid": 2, "label": "Y"}}
    with pytest.raises(labmap.LabMapError) as e:
        labmap.verify_mimic_itemids(expected, D_LABITEMS)
    assert "a" in str(e.value) and "b" in str(e.value)


NAMES = pd.Series(["creatinine", "urinary creatinine", "potassium", "PT - INR", "PT", "Hgb", "bedside glucose"])


def test_verify_eicu_names_ok() -> None:
    expected = {"creatinine": "creatinine", "inr": "PT - INR", "hemoglobin": "Hgb"}
    assert labmap.verify_eicu_labnames(expected, NAMES) == expected


def test_verify_eicu_names_missing_fails_with_candidates() -> None:
    with pytest.raises(labmap.LabMapError) as e:
        labmap.verify_eicu_labnames({"glucose": "glucose"}, NAMES)
    assert "bedside glucose" in str(e.value)


def test_verify_eicu_names_exact_match_required() -> None:
    # "Creatinine" (capitalised) must not silently match "creatinine"
    with pytest.raises(labmap.LabMapError):
        labmap.verify_eicu_labnames({"creatinine": "Creatinine"}, NAMES)


def test_candidates_search() -> None:
    assert labmap.label_candidates("creat", ["Creatinine", "urinary creatinine", "Sodium"]) == [
        "Creatinine", "urinary creatinine"
    ]


def test_verify_inputevent_items() -> None:
    d_items = pd.DataFrame({"itemid": [225152, 221906], "label": ["Heparin Sodium", "Norepinephrine"]})
    assert labmap.verify_mimic_itemids(
        {"heparin": {"itemid": 225152, "label": "Heparin Sodium"}}, d_items
    ) == {"heparin": 225152}
    with pytest.raises(labmap.LabMapError):
        labmap.verify_mimic_itemids({"norepi": {"itemid": 225152, "label": "Norepinephrine"}}, d_items)
