import pytest

from handoffbench.data import drugs
from handoffbench.data.schema import MedOrder


# ---- classify: real strings seen in MIMIC-IV Demo / eICU Demo plus brand names --------------
@pytest.mark.parametrize(
    "name, expected",
    [
        # anticoagulants
        ("WARFARIN SODIUM 5 MG PO TABS", ["anticoagulant"]),
        ("Coumadin", ["anticoagulant"]),
        ("Heparin", ["anticoagulant"]),
        ("hePARIN subcutaneous", ["anticoagulant"]),
        ("1 ML  -  HEPARIN SODIUM (PORCINE) 5000 UNIT/ML IJ SOLN", ["anticoagulant"]),
        ("Heparin (units/hr)", ["anticoagulant"]),
        ("Volume (ml) Heparin-heparin 25,000 units in dextrose 500 mL infusion (ml/hr)", ["anticoagulant"]),
        ("ENOXAPARIN SODIUM 40 MG/0.4ML SC SOLN", ["anticoagulant"]),
        ("Lovenox", ["anticoagulant"]),
        ("apixaban", ["anticoagulant"]),
        ("Eliquis 5 mg", ["anticoagulant"]),
        ("XARELTO", ["anticoagulant"]),
        ("dabigatran etexilate", ["anticoagulant"]),
        # heparin that is NOT systemic anticoagulation
        ("Heparin Flush (10 units/ml)", []),
        ("Heparin Flush (100 units/ml)", []),
        ("Heparin (CRRT Machine Priming)", []),
        ("Heparin (Hemodialysis)", []),
        ("heparin lock flush", []),
        # nsaid
        ("Ibuprofen", ["nsaid"]),
        ("KETOROLAC 30 MG/ML IJ SOLN", ["nsaid"]),
        ("Toradol", ["nsaid"]),
        ("naproxen 500 mg", ["nsaid"]),
        ("diclofenac sodium topical gel 1%", []),
        # potassium
        ("Potassium Chloride", ["potassium_supplement"]),
        ("KCl (Bolus)", ["potassium_supplement"]),
        ("K-Dur 20 mEq", ["potassium_supplement"]),
        ("Klor-Con", ["potassium_supplement"]),
        ("KCl (CRRT)", []),
        ("Potassium Chl 20 mEq / 1000 mL D5 1/2 NS", ["potassium_supplement"]),
        ("Potassium Chl 40 mEq / 1000 mL NS", ["potassium_supplement"]),
        ("Aspartic Acid", []),
        ("ZVancomycin (Trough)", []),             # drug-level lab item, not an order
        ("ZGentamicin (Peak)", []),
        ("Heparin Sodium (CRRT-Prefilter)", []),
        ("HEPARIN SODIUM LOCK FLUSH 10 UNIT/ML IV SOLN", []),
        ("Vancomycin Oral Liquid", []),
        ("Vancomycin Enema", []),
        ("Sodium Chloride 0.9%  Flush", []),
        # ACEi / ARB
        ("Lisinopril", ["acei_arb"]),
        ("enalaprilat", ["acei_arb"]),
        ("CAPTOPRIL 25 MG PO TABS", ["acei_arb"]),
        ("Losartan Potassium", ["acei_arb"]),
        ("valsartan", ["acei_arb"]),
        # insulin
        ("Insulin - Regular", ["insulin"]),
        ("INSULIN (REGULAR) 100 UNITS in 1", ["insulin"]),
        ("Humalog", ["insulin"]),
        ("Insulin (units/hr)", ["insulin"]),
        ("glargine", ["insulin"]),
        # vasopressors
        ("Norepinephrine", ["vasopressor"]),
        ("Norepinephrine (mcg/min)", ["vasopressor"]),
        ("Levophed", ["vasopressor"]),
        ("Vasopressin (units/min)", ["vasopressor"]),
        ("Epinephrine", ["vasopressor"]),
        ("Phenylephrine (ml/hr)", ["vasopressor"]),
        ("DOPamine STD 400 mg Dextrose 5% 250 ml  Premix (mcg/kg/min)", ["vasopressor"]),
        ("Lidocaine 1% with epinephrine", []),
        ("racepinephrine inhalation", []),
        ("desmopressin", []),
        ("dobutamine", []),
        # metformin
        ("metFORMIN (Glucophage)", ["metformin"]),
        ("METFORMIN HCL 500 MG PO TABS", ["metformin"]),
        # loop diuretics
        ("Furosemide", ["loop_diuretic"]),
        ("FUROSEMIDE", ["loop_diuretic"]),
        ("Lasix", ["loop_diuretic"]),
        ("bumetanide", ["loop_diuretic"]),
        # nephrotoxins
        ("Vancomycin", ["nephrotoxin"]),
        ("vancomycin 125 mg PO caps", []),
        ("Piperacillin-Tazobactam", ["nephrotoxin"]),
        ("Zosyn", ["nephrotoxin"]),
        ("Gentamicin", ["nephrotoxin"]),
        ("iohexol (Omnipaque) contrast", ["nephrotoxin"]),
        # unrelated
        ("ACETAMINOPHEN", []),
        ("NaCl 0.9% MBP", []),
        ("Magnesium Sulfate", []),
        ("", []),
    ],
)
def test_classify(name: str, expected: list[str]) -> None:
    assert drugs.classify(name) == expected


def test_classify_none() -> None:
    assert drugs.classify(None) == []


def test_classify_multi_class_sorted() -> None:
    # combination product carries both classes, sorted
    assert drugs.classify("losartan / heparin test combo") == ["acei_arb", "anticoagulant"]


def test_norepinephrine_does_not_also_count_as_epinephrine_twice() -> None:
    assert drugs.classify("Norepinephrine") == ["vasopressor"]


def test_classify_is_case_insensitive() -> None:
    assert drugs.classify("WARFARIN") == drugs.classify("warfarin") == drugs.classify("WaRfArIn")


def test_every_class_in_yaml_has_include_patterns() -> None:
    cfg = drugs.load_drug_rules()
    assert set(cfg.classes) == {
        "anticoagulant", "nsaid", "potassium_supplement", "acei_arb", "insulin",
        "vasopressor", "metformin", "loop_diuretic", "nephrotoxin",
    }
    for name, c in cfg.classes.items():
        assert c.include, name


# ---- route / dose parsing -------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("SC", "SC"), ("SubQ", "SC"), ("Subcut", "SC"), ("Subcutan", "SC"), ("SUBQ", "SC"),
        ("subcutaneous", "SC"), ("SQ", "SC"),
        ("IV", "IV"), ("Intravenous", "IV"), ("IV Push", "IV"), ("IVP", "IV"), ("IVPB", "IV"),
        ("IV PUSH", "IV"), ("IV DRIP", "IV"),
        ("PO", "PO"), ("Oral", "PO"), ("ORAL", "PO"), ("PO/NG", "PO"), ("NG", "PO"),
        ("IM", "IM"), ("TD", "TD"),
        ("DIALYS", "DIALYS"), (".ROUTE", None), ("", None), (None, None), ("  ", None),
    ],
)
def test_normalise_route(raw: str | None, expected: str | None) -> None:
    assert drugs.normalise_route(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("5000", 5000.0), ("5,000", 5000.0), ("25,000", 25000.0), ("5,000 unit(s)", 5000.0),
        ("5,000 5", 5000.0), ("40", 40.0), ("0.4", 0.4), (".5", 0.5), ("2500 UNIT", 2500.0),
        ("1-2", 1.0), (5000, 5000.0), (2.5, 2.5),
        ("PYXIS", None), ("Manual Charge", None), ("", None), (None, None), (float("nan"), None),
    ],
)
def test_parse_dose_number(raw: object, expected: float | None) -> None:
    assert drugs.parse_dose_number(raw) == expected


# ---- therapeutic vs prophylactic anticoagulation (R2 / R9 input) ---------------------------
def _order(name: str, route: str | None = None, dose: str | None = None, kind: str = "order") -> MedOrder:
    return MedOrder(
        stay_id="eicu:1", drug_raw=name, drug_class=drugs.classify(name), t_start=0.0, t_stop=None,
        route=route, dose=dose, kind=kind,
    )


@pytest.mark.parametrize(
    "order, therapeutic",
    [
        # heparin drips are therapeutic
        (_order("Heparin (units/hr)", None, "1250 units/hr", kind="infusion"), True),
        (_order("Heparin Sodium", "IV", "1250.2 units/hour", kind="infusion"), True),
        (_order("Heparin Sodium", "IV", "25,000"), True),
        (_order("HEPARIN 25,000 unit(s) in D5W 25", "IV"), True),
        # SC prophylactic heparin is not
        (_order("Heparin", "SC", "5000"), False),
        (_order("HEPARIN 5000 UNIT/ML 1ML INJ", "SubQ", "5,000 unit(s)"), False),
        (_order("hePARIN subcutaneous", "Subcutan", "5,000 unit(s)"), False),
        (_order("Heparin", "SC", "7500"), False),          # boundary: <= 7500 is prophylactic
        (_order("Heparin", "SC", "10000"), True),          # above the cut-off
        (_order("Heparin", "SC", None), False),            # SC, unknown dose -> prophylactic
        (_order("Heparin Sodium (Prophylaxis)", None, "1 dose", kind="administration"), False),
        # flush / circuit heparin has no anticoagulant class at all
        (_order("Heparin Flush (10 units/ml)", "IV", "5"), False),
        (_order("Heparin (CRRT Machine Priming)", "DIALYS", "5000"), False),
        # LMWH by dose
        (_order("ENOXAPARIN SODIUM 40 MG/0.4ML SC SOLN", "SC", "40"), False),
        (_order("Enoxaparin Sodium", "SC", "80"), True),
        (_order("enoxaparin", "SC", "1 mg/kg"), True),     # 1 <= 40 numerically, but mg/kg is weight-based
        (_order("dalteparin", "SC", "5000"), False),
        (_order("dalteparin", "SC", "10000"), True),
        # oral anticoagulants always therapeutic
        (_order("WARFARIN SODIUM 5 MG PO TABS", "PO", "5"), True),
        (_order("apixaban", "PO", "5"), True),
        # not anticoagulants
        (_order("ASPIRIN EC 81 MG PO TBEC", "PO", "81"), False),
        (_order("Ibuprofen", "PO", "400"), False),
    ],
)
def test_is_therapeutic_anticoagulant(order: MedOrder, therapeutic: bool) -> None:
    assert drugs.is_therapeutic_anticoagulant(order) is therapeutic


# ---- coverage report ------------------------------------------------------------------------
def test_coverage_report() -> None:
    names = ["Heparin", "Heparin", "ACETAMINOPHEN", "ACETAMINOPHEN", "ACETAMINOPHEN", "Zofran", None]
    rep = drugs.coverage_report(names, top_n=1)
    assert rep["n_rows"] == 7
    assert rep["n_mapped"] == 2
    assert rep["pct_mapped"] == pytest.approx(100 * 2 / 7, abs=0.01)
    assert rep["top_unmapped"] == [["ACETAMINOPHEN", 3]]


def test_coverage_report_empty() -> None:
    rep = drugs.coverage_report([])
    assert rep["n_rows"] == 0 and rep["pct_mapped"] == 0.0 and rep["top_unmapped"] == []
