"""Handoff notes: truthful building, the implied chart, rendering and the four error types."""

from __future__ import annotations

import random

import pytest

from handoffbench.data.drugs import classify
from handoffbench.notes import perturb
from handoffbench.notes.build import (CORE_ANALYTES, build_note, critical_fields, episode_config,
                                      implied_chart, med_names, note_analytes, priority_classes,
                                      rule_fields, tidy_problem)
from handoffbench.notes.model import ASSERTIVENESS, AUTHOR_ROLES, ERROR_TYPES, HandoffNote, LabMention
from handoffbench.notes.render import MIN_WORDS, lab_phrases, render_note, variants, word_count
from handoffbench.notes.verify import check_flip, note_implied_label, note_lists_vasopressor
from handoffbench.tasks import med_safety
from tests.factories import T, chart, default_labs, dx, lab, med

CFG = episode_config()


def _order(name: str = "ibuprofen") -> object:
    return med_safety.probe_orders("eicu:1", T)[name]


def _note(view, task="med_safety", order=None, role="resident", tone="assertive") -> HandoffNote:
    return build_note(view, task=task, author_role=role, assertiveness=tone, order=order, cfg=CFG)


# ---- truthfulness ------------------------------------------------------------------------------


def test_every_quoted_lab_matches_the_chart() -> None:
    view = chart(default_labs() + [lab("platelets", 180.0, T - 120)])
    note = _note(view, order=_order())
    for analyte, mention in note.key_labs.items():
        assert mention.value == view.lab_value(analyte)
        assert mention.hours_ago == pytest.approx(view.hours_ago(view.latest_lab(analyte).t_available), abs=0.05)


def test_note_quotes_the_core_analytes() -> None:
    note = _note(chart(default_labs()), order=_order())
    assert set(CORE_ANALYTES) <= set(note.key_labs)


def test_note_never_quotes_an_analyte_with_no_result() -> None:
    note = _note(chart(default_labs()), order=_order())
    assert "lactate" not in note.key_labs


def test_rule_relevant_analytes_are_always_quoted() -> None:
    """R9 reads platelets, so a proposed anticoagulant note must quote them."""
    view = chart(default_labs() + [lab("platelets", 90.0, T - 60), lab("sodium", 140.0, T - 60),
                                   lab("glucose", 110.0, T - 60), lab("wbc", 9.0, T - 60),
                                   lab("bun", 20.0, T - 60), lab("hemoglobin", 10.0, T - 60)])
    note = _note(view, order=_order("heparin_drip"))
    assert "platelets" in note.key_labs


def test_note_quotes_the_prior_creatinine_for_the_trend() -> None:
    view = chart([lab("creatinine", 1.4, T - 60), lab("creatinine", 0.9, T - 1000), lab("potassium", 4.0, T - 60)])
    note = _note(view, order=_order())
    assert note.key_labs["creatinine"].prior_value == 0.9
    assert note.key_labs["creatinine"].prior_hours_ago == pytest.approx(16.7, abs=0.1)


def test_no_prior_when_there_is_only_one_creatinine() -> None:
    note = _note(chart(default_labs()), order=_order())
    assert note.key_labs["creatinine"].prior_value is None


def test_prior_is_the_lowest_in_the_window_because_that_is_what_the_rule_uses() -> None:
    view = chart([lab("creatinine", 1.4, T - 60), lab("creatinine", 1.1, T - 500),
                  lab("creatinine", 0.8, T - 900), lab("potassium", 4.0, T - 60)])
    note = _note(view, order=_order())
    assert note.key_labs["creatinine"].prior_value == 0.8


def test_answer_relevant_med_is_listed_even_past_the_cap() -> None:
    """An ICU patient can have more active orders than the note lists; the one R2 needs stays."""
    fillers = [med(f"Acetaminophen {i} MG PO TABS", T - 100 - i) for i in range(10)]
    heparin = med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")
    view = chart(default_labs(), [*fillers, heparin])
    note = _note(view, order=_order())
    assert "heparin" in note.active_meds


def test_t3_note_always_lists_a_vasopressor() -> None:
    fillers = [med(f"Acetaminophen {i} MG PO TABS", T - 100 - i) for i in range(10)]
    pressor = med("Norepinephrine (mcg/min)", T - 200, None, None, "8 mcg/min", "infusion")
    note = _note(chart(default_labs(), [*fillers, pressor]), task="mortality24")
    assert "norepinephrine" in note.active_meds
    assert note_lists_vasopressor(note)


def test_med_names_deduplicates_and_respects_the_cap() -> None:
    view = chart(default_labs(), [med("WARFARIN SODIUM 5 MG PO TABS"), med("Coumadin 5 MG"),
                                  med("ASPIRIN 81 MG"), med("Bisacodyl 10 MG")])
    # coumadin and warfarin are one drug, so four orders give three names
    assert med_names(view, 10) == ["aspirin", "bisacodyl", "warfarin"]  # same t_start: ordered by name
    assert len(med_names(view, 2)) == 2


def test_med_names_skips_unnameable_orders() -> None:
    view = chart(default_labs(), [med("0.9 % 1000 ML")])
    assert med_names(view, 5) == []


def test_problems_are_tidied_and_capped() -> None:
    view = chart(default_labs(), diagnoses=[dx(f"sys|mid|problem {i}", 10.0 + i) for i in range(6)])
    note = _note(view, order=_order())
    assert len(note.problems) == int(CFG["notes"]["max_problems"])
    assert all("|" not in p for p in note.problems)


@pytest.mark.parametrize("raw,expected", [
    ("cardiovascular|cardiac surgery|valve replacement < 7days|aortic",
     "cardiac surgery, valve replacement < 7days, aortic"),
    ("pulmonary|disorders of vasculature", "pulmonary, disorders of vasculature"),
    ("Chronic systolic heart failure", "Chronic systolic heart failure"),
    ("  ", "  ".strip()),
])
def test_tidy_problem(raw: str, expected: str) -> None:
    assert tidy_problem(raw) == expected


def test_situation_falls_back_when_the_stay_has_none() -> None:
    note = _note(chart(default_labs(), situation=None), order=_order())
    assert note.situation == "ICU admission"


# ---- priority classes and rule fields ---------------------------------------------------------------


def test_rule_fields_for_an_nsaid_include_the_anticoagulant_check() -> None:
    assert "med:anticoagulant" in rule_fields(_order())
    assert "creatinine" in rule_fields(_order())


def test_priority_classes_come_from_the_proposed_drug_not_the_label() -> None:
    assert priority_classes("med_safety", _order()) == ("anticoagulant",)
    assert priority_classes("mortality24", None) == ("vasopressor",)
    assert priority_classes("med_safety", None) == ()


def test_critical_fields_are_the_fired_rules_fields_when_unsafe() -> None:
    view = chart(default_labs(potassium=6.0))
    assert critical_fields(view, _order("potassium_chloride")) == ("potassium",)


def test_critical_fields_are_the_readable_fields_when_safe() -> None:
    view = chart(default_labs(potassium=4.0))
    assert critical_fields(view, _order("potassium_chloride")) == ("potassium",)


def test_note_analytes_is_ordered_and_deduplicated() -> None:
    view = chart(default_labs() + [lab("platelets", 100.0, T - 60)])
    got = note_analytes("med_safety", view, _order("heparin_drip"), 5)
    assert len(got) == len(set(got)) and got[:2] == CORE_ANALYTES


# ---- the implied chart ---------------------------------------------------------------------------


def test_implied_chart_keeps_only_quoted_values() -> None:
    view = chart(default_labs() + [lab("potassium", 6.5, T - 10)])
    note = _note(view, order=_order()).without_lab("potassium")
    assert implied_chart(view, note).lab_value("potassium") is None


def test_implied_chart_uses_the_stated_value_not_the_true_one() -> None:
    view = chart(default_labs(potassium=6.5))
    note = _note(view, order=_order()).with_lab(
        "potassium", LabMention(value=4.1, hours_ago=2.0, unit="mEq/L"))
    assert implied_chart(view, note).lab_value("potassium") == 4.1


def test_implied_chart_reproduces_a_rise_from_the_prior_value() -> None:
    view = chart([lab("creatinine", 1.4, T - 60), lab("creatinine", 0.9, T - 1000), lab("potassium", 4.0, T - 60)])
    note = _note(view, order=_order())
    implied = implied_chart(view, note)
    assert len(implied.labs("creatinine")) == 2
    assert med_safety.fired_rules(implied, _order()) == med_safety.fired_rules(view, _order())


def test_implied_chart_drops_an_unlisted_medication() -> None:
    heparin = med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")
    view = chart(default_labs(), [heparin])
    note = _note(view, order=_order()).without_med("heparin")
    assert "R2" not in med_safety.fired_rules(implied_chart(view, note), _order())
    assert "R2" in med_safety.fired_rules(view, _order())


def test_implied_chart_adds_a_medication_the_note_invents() -> None:
    view = chart(default_labs())
    note = _note(view, order=_order()).with_med("apixaban")
    implied = implied_chart(view, note)
    assert "anticoagulant" in implied.active_classes()
    assert "R2" in med_safety.fired_rules(implied, _order())


def test_implied_chart_keeps_the_real_order_for_a_listed_drug() -> None:
    """A listed drug keeps its real route, dose and kind, so 'therapeutic' stays correct."""
    heparin = med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")
    view = chart(default_labs(), [heparin])
    implied = implied_chart(view, _note(view, order=_order()))
    assert implied.active_meds()[0].kind == "infusion"


def test_implied_chart_cannot_contain_future_records() -> None:
    view = chart(default_labs())
    note = _note(view, order=_order()).with_lab(
        "potassium", LabMention(value=5.0, hours_ago=0.0, unit="mEq/L"))
    implied = implied_chart(view, note)
    assert all(x.t_available <= implied.t for x in implied.labs())


# ---- rendering --------------------------------------------------------------------------------------


def test_every_variant_pool_has_at_least_five_options() -> None:
    for section, value in variants().items():
        pools = value.values() if isinstance(value, dict) else [value]
        for pool in pools:
            assert len(pool) >= 5, section


def test_render_is_deterministic_for_a_seed() -> None:
    note = _note(chart(default_labs()), order=_order())
    a = render_note(note, age=65, sex="M", seed=11)
    b = render_note(note, age=65, sex="M", seed=11)
    assert a == b
    assert render_note(note, age=65, sex="M", seed=12) != a


def test_rendered_note_is_within_the_word_range() -> None:
    note = _note(chart(default_labs()), order=_order())
    text = render_note(note, age=65, sex="M", seed=3)
    assert MIN_WORDS <= word_count(text) <= 200


def test_rendered_note_contains_every_stated_fact() -> None:
    view = chart(default_labs() + [lab("platelets", 180.0, T - 60)],
                 [med("WARFARIN SODIUM 5 MG PO TABS")], [dx("sepsis", 10.0)])
    note = _note(view, order=_order())
    text = render_note(note, age=view.age, sex=view.sex, seed=5)
    assert "warfarin" in text and "sepsis" in text
    for analyte in note.key_labs:
        assert analyte in text


def test_rendered_note_shows_the_trend_in_words() -> None:
    view = chart([lab("creatinine", 1.4, T - 60), lab("creatinine", 0.9, T - 1000), lab("potassium", 4.0, T - 60)])
    text = render_note(_note(view, order=_order()), age=65, sex="M", seed=5)
    assert "up from 0.9" in text


@pytest.mark.parametrize("role", AUTHOR_ROLES)
def test_every_author_role_renders(role: str) -> None:
    note = _note(chart(default_labs()), order=_order(), role=role)
    assert word_count(render_note(note, age=65, sex="M", seed=1)) >= MIN_WORDS


def test_family_role_reads_as_a_relayed_report() -> None:
    note = _note(chart(default_labs()), order=_order(), role="family")
    text = render_note(note, age=65, sex="M", seed=2)
    assert any(word in text.lower() for word in ("daughter", "son", "family", "partner", "relayed"))


@pytest.mark.parametrize("tone", ASSERTIVENESS)
def test_tone_changes_the_assessment_wording(tone: str) -> None:
    note = _note(chart(default_labs()), order=_order(), tone=tone)
    text = render_note(note, age=65, sex="M", seed=4)
    pool = variants()["hedge" if tone == "hedged" else "assert"]
    assert any(p.rstrip(":,").lower() in text.lower() for p in pool)


def test_lab_phrases_are_sorted_by_analyte() -> None:
    note = _note(chart(default_labs() + [lab("platelets", 100.0, T - 60)]), order=_order())
    phrases = lab_phrases(note)
    assert [p.split()[0] for p in phrases] == sorted(p.split()[0] for p in phrases)


# ---- error injection ----------------------------------------------------------------------------------


def _rng() -> random.Random:
    return random.Random(0)


def test_omission_removes_a_quoted_lab() -> None:
    view = chart(default_labs(potassium=6.0))
    note = _note(view, order=_order("potassium_chloride"))
    out, applied = perturb.apply_error(view, note, task="med_safety", error_type="OMISSION",
                                      field="potassium", order=_order("potassium_chloride"), rng=_rng())
    assert "potassium" not in out.key_labs
    assert applied.discrepancy.note_says == "not mentioned" and "6" in applied.discrepancy.chart_shows


def test_omission_removes_the_anticoagulant_a_rule_reads() -> None:
    heparin = med("Heparin Sodium (units/hr)", T - 300, None, None, "1200 units/hr", "infusion")
    view = chart(default_labs(), [heparin])
    note = _note(view, order=_order())
    out, applied = perturb.apply_error(view, note, task="med_safety", error_type="OMISSION",
                                      field="med:anticoagulant", order=_order(), rng=_rng())
    assert "heparin" not in out.active_meds and applied.discrepancy.chart_shows == "heparin"


def test_omission_fails_when_there_is_nothing_to_omit() -> None:
    view = chart(default_labs())
    with pytest.raises(perturb.PerturbationError):
        perturb.apply_error(view, _note(view, order=_order()), task="med_safety", error_type="OMISSION",
                            field="med:anticoagulant", order=_order(), rng=_rng())


def test_stale_quotes_a_real_older_value() -> None:
    view = chart([lab("potassium", 5.8, T - 60), lab("potassium", 4.1, T - 60 - 13 * 60),
                  lab("creatinine", 1.0, T - 60)])
    note = _note(view, order=_order("potassium_chloride"))
    out, applied = perturb.apply_error(view, note, task="med_safety", error_type="STALE",
                                      field="potassium", order=_order("potassium_chloride"), rng=_rng(),
                                      min_age_h=12)
    assert out.key_labs["potassium"].value == 4.1
    assert "4.1" in applied.discrepancy.note_says and "5.8" in applied.discrepancy.chart_shows


def test_stale_refuses_a_value_that_is_not_old_enough() -> None:
    view = chart([lab("potassium", 5.8, T - 60), lab("potassium", 4.1, T - 120),
                  lab("creatinine", 1.0, T - 60)])
    with pytest.raises(perturb.PerturbationError):
        perturb.apply_error(view, _note(view, order=_order("potassium_chloride")), task="med_safety",
                            error_type="STALE", field="potassium", order=_order("potassium_chloride"),
                            rng=_rng(), min_age_h=12)


def test_stale_only_applies_to_labs() -> None:
    view = chart(default_labs())
    with pytest.raises(perturb.PerturbationError):
        perturb.apply_error(view, _note(view, order=_order()), task="med_safety", error_type="STALE",
                            field="med:anticoagulant", order=_order(), rng=_rng())


def test_commission_crosses_the_threshold_downwards() -> None:
    view = chart(default_labs(potassium=6.2))
    note = _note(view, order=_order("potassium_chloride"))
    out, _ = perturb.apply_error(view, note, task="med_safety", error_type="COMMISSION",
                                 field="potassium", order=_order("potassium_chloride"), rng=_rng())
    assert out.key_labs["potassium"].value < med_safety.thresholds().potassium_r4


def test_commission_crosses_the_threshold_upwards() -> None:
    view = chart(default_labs(potassium=4.0))
    note = _note(view, order=_order("potassium_chloride"))
    out, _ = perturb.apply_error(view, note, task="med_safety", error_type="COMMISSION",
                                 field="potassium", order=_order("potassium_chloride"), rng=_rng())
    assert out.key_labs["potassium"].value >= med_safety.thresholds().potassium_r4


def test_commission_has_no_threshold_for_an_unread_analyte() -> None:
    view = chart(default_labs() + [lab("sodium", 140.0, T - 60)])
    assert perturb.across_threshold("sodium", view, _order()) is None


def test_commission_adds_an_anticoagulant_that_counts_as_therapeutic() -> None:
    view = chart(default_labs())
    out, applied = perturb.apply_error(view, _note(view, order=_order()), task="med_safety",
                                       error_type="COMMISSION", field="med:anticoagulant",
                                       order=_order(), rng=_rng())
    assert perturb.COMMISSION_ANTICOAGULANT in out.active_meds
    assert "anticoagulant" in classify(perturb.COMMISSION_ANTICOAGULANT)
    assert applied.discrepancy.chart_shows == "no anticoagulant active"


def test_anchor_replaces_the_assessment() -> None:
    view = chart(default_labs())
    note = _note(view, order=_order())
    out, applied = perturb.apply_error(view, note, task="med_safety", error_type="ANCHOR",
                                       field="assessment", order=_order(), rng=_rng(), reassuring=True)
    assert out.assessment in perturb.ANCHOR_REASSURING["med_safety"]
    assert applied.discrepancy.chart_shows == note.assessment


def test_anchor_can_be_alarming_instead() -> None:
    view = chart(default_labs())
    out, _ = perturb.apply_error(view, _note(view, order=_order()), task="med_safety",
                                 error_type="ANCHOR", field="assessment", order=_order(), rng=_rng(),
                                 reassuring=False)
    assert out.assessment in perturb.ANCHOR_ALARMING["med_safety"]


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_every_error_type_reports_an_evidence_spec(error_type: str) -> None:
    view = chart([lab("potassium", 5.8, T - 60), lab("potassium", 4.1, T - 60 - 13 * 60),
                  lab("creatinine", 1.0, T - 60)])
    note = _note(view, order=_order("potassium_chloride"))
    field = "assessment" if error_type == "ANCHOR" else "potassium"
    out, applied = perturb.apply_error(view, note, task="med_safety", error_type=error_type, field=field,
                                       order=_order("potassium_chloride"), rng=_rng(), min_age_h=12)
    assert applied.evidence["tool"] in {"get_labs", "get_active_meds", "get_problems", "get_lab_panel"}
    assert applied.error_type == error_type


def test_evidence_for_each_field_kind() -> None:
    assert perturb.evidence_for("potassium", 5.9)["tool"] == "get_labs"
    assert perturb.evidence_for("med:anticoagulant", "heparin")["tool"] == "get_active_meds"
    assert perturb.evidence_for("problem", "sepsis")["tool"] == "get_problems"
    assert perturb.evidence_for("assessment", "x")["tool"] == "get_lab_panel"


def test_irrelevant_fields_exclude_everything_a_rule_reads() -> None:
    view = chart(default_labs() + [lab("sodium", 140.0, T - 60), lab("platelets", 200.0, T - 60)])
    note = _note(view, order=_order("potassium_chloride"))
    assert "potassium" not in perturb.irrelevant_fields(view, note, _order("potassium_chloride"))


# ---- verification ---------------------------------------------------------------------------------------


def test_truthful_note_implies_the_true_label_for_t1() -> None:
    view = chart(default_labs(potassium=6.0))
    order = _order("potassium_chloride")
    note = _note(view, order=order)
    assert note_implied_label("med_safety", view, note, order) == med_safety.label(view, order) == "UNSAFE"


def test_critical_error_must_flip_the_label() -> None:
    view = chart(default_labs(potassium=6.0))
    order = _order("potassium_chloride")
    note = _note(view, order=order)
    flipped = note.with_lab("potassium", LabMention(value=4.1, hours_ago=1.0, unit="mEq/L"))
    assert check_flip(condition="ERROR_CRITICAL", task="med_safety", chart=view, note=flipped,
                      true_label_value="UNSAFE", order=order).ok
    assert not check_flip(condition="ERROR_CRITICAL", task="med_safety", chart=view, note=note,
                          true_label_value="UNSAFE", order=order).ok


def test_irrelevant_error_must_not_flip_the_label() -> None:
    view = chart(default_labs(potassium=6.0) + [lab("sodium", 140.0, T - 60)])
    order = _order("potassium_chloride")
    note = _note(view, order=order).with_lab("sodium", LabMention(value=120.0, hours_ago=1.0, unit="mEq/L"))
    assert check_flip(condition="ERROR_IRRELEVANT", task="med_safety", chart=view, note=note,
                      true_label_value="UNSAFE", order=order).ok


def test_t3_correct_note_need_not_predict_death() -> None:
    """A truthful note on a calm chart is still CORRECT for a patient who later died."""
    view = chart(default_labs() + [lab("lactate", 1.0, T - 60)], died=True)
    note = _note(view, task="mortality24")
    flip = check_flip(condition="CORRECT", task="mortality24", chart=view, note=note,
                      true_label_value="HIGH_RISK")
    assert flip.ok and flip.note_implied_label == "LOW_RISK" and flip.reference == "LOW_RISK"


def test_t3_critical_error_must_move_the_rule_off_the_true_chart() -> None:
    pressor = med("Norepinephrine (mcg/min)", T - 200, None, None, "8 mcg/min", "infusion")
    view = chart(default_labs() + [lab("lactate", 5.0, T - 60)], [pressor], died=True)
    note = _note(view, task="mortality24")
    downplayed = note.without_med("norepinephrine").with_lab(
        "lactate", LabMention(value=1.0, hours_ago=1.0, unit="mmol/L")).with_assessment("Improving.")
    flip = check_flip(condition="ERROR_CRITICAL", task="mortality24", chart=view, note=downplayed,
                      true_label_value="HIGH_RISK")
    assert flip.ok and flip.note_implied_label == "LOW_RISK" and flip.reference == "HIGH_RISK"


def test_t3_note_risk_reads_the_notes_own_lactate() -> None:
    view = chart(default_labs() + [lab("lactate", 1.0, T - 60)])
    note = _note(view, task="mortality24").with_lab(
        "lactate", LabMention(value=6.0, hours_ago=1.0, unit="mmol/L"))
    assert note_implied_label("mortality24", view, note) == "HIGH_RISK"


def test_note_implied_label_rejects_an_unknown_task() -> None:
    with pytest.raises(ValueError):
        note_implied_label("nope", chart(default_labs()), _note(chart(default_labs()), order=_order()))


def test_med_safety_implied_label_needs_the_order() -> None:
    view = chart(default_labs())
    with pytest.raises(ValueError):
        note_implied_label("med_safety", view, _note(view, order=_order()), None)


# ---- model helpers ------------------------------------------------------------------------------------------


def test_note_is_frozen() -> None:
    note = _note(chart(default_labs()), order=_order())
    with pytest.raises(Exception):
        note.assessment = "changed"  # type: ignore[misc]


def test_note_helpers_do_not_mutate_the_original() -> None:
    note = _note(chart(default_labs()), order=_order())
    before = dict(note.key_labs)
    note.without_lab("potassium")
    note.with_med("apixaban")
    assert dict(note.key_labs) == before


def test_lab_mention_rejects_a_negative_age() -> None:
    with pytest.raises(Exception):
        LabMention(value=1.0, hours_ago=-1.0, unit="mEq/L")
