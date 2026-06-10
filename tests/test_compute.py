"""
test_compute.py

Validates the computation layer against selected eval cases.
Run with: pytest tests/test_compute.py -v

These tests prove the statistical engine is correct before
the LLM layer is added. A failing test here means the math
is wrong, not the language model.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.compute import ExperimentInput, run_all_checks


def test_clean_valid_test_has_no_flags():
    """TC01: A well-run test should produce no flags."""
    input = ExperimentInput(
        control_visitors=5000,
        control_conversions=250,
        variant_visitors=5000,
        variant_conversions=310,
        duration_days=14,
        planned_sample_size_per_arm=5000,
        n_variants=2,
        n_primary_metrics=1,
    )
    result = run_all_checks(input)
    assert result.flags == [], f"Expected no flags, got {result.flags}"


def test_early_stopping_flagged():
    """TC03: Stopping at first significance should trigger EARLY_STOPPING."""
    input = ExperimentInput(
        control_visitors=200,
        control_conversions=18,
        variant_visitors=200,
        variant_conversions=30,
        duration_days=3,
        planned_sample_size_per_arm=5000,
        stopped_at_significance=True,
    )
    result = run_all_checks(input)
    assert "EARLY_STOPPING" in result.flags
    assert "INSUFFICIENT_DURATION" in result.flags


def test_multiple_variants_flagged():
    """TC04: Five variants should trigger MULTIPLE_COMPARISONS_VARIANTS."""
    input = ExperimentInput(
        control_visitors=1000,
        control_conversions=50,
        variant_visitors=1000,
        variant_conversions=72,
        duration_days=14,
        n_variants=5,
        n_primary_metrics=1,
    )
    result = run_all_checks(input)
    assert "MULTIPLE_COMPARISONS_VARIANTS" in result.flags
    assert result.bonferroni_threshold == 0.05 / 4


def test_sample_ratio_mismatch_detected():
    """TC06: A 62-38 split on a planned 50-50 should trigger SRM."""
    input = ExperimentInput(
        control_visitors=6200,
        control_conversions=310,
        variant_visitors=3800,
        variant_conversions=207,
        duration_days=14,
        planned_sample_size_per_arm=5000,
    )
    result = run_all_checks(input)
    assert result.srm_detected, f"Expected SRM to be detected, got {result.srm_detected}"
    assert "SAMPLE_RATIO_MISMATCH" in result.flags


def test_pre_post_comparison_flagged():
    """TC10: Pre-post comparisons should always be flagged."""
    input = ExperimentInput(
        control_visitors=5000,
        control_conversions=200,
        variant_visitors=5000,
        variant_conversions=280,
        duration_days=14,
        is_pre_post_comparison=True,
    )
    result = run_all_checks(input)
    assert "NO_RANDOMIZED_CONTROL" in result.flags
    assert "CAUSAL_OVERCLAIM" in result.flags


def test_valid_null_result_has_no_flags():
    """TC09: A well-powered test that finds no effect should be flagged clean."""
    input = ExperimentInput(
        control_visitors=8000,
        control_conversions=400,
        variant_visitors=8000,
        variant_conversions=416,
        duration_days=21,
        planned_sample_size_per_arm=8000,
    )
    result = run_all_checks(input)
    assert not result.is_significant_at_95
    assert result.flags == []


def test_sequential_testing_exempts_early_stopping():
    """TC15: If sequential testing was used, EARLY_STOPPING should not fire."""
    input = ExperimentInput(
        control_visitors=3500,
        control_conversions=175,
        variant_visitors=3500,
        variant_conversions=224,
        duration_days=12,
        stopped_at_significance=True,
        sequential_testing_used=True,
    )
    result = run_all_checks(input)
    assert "EARLY_STOPPING" not in result.flags


def test_compound_failure_catches_all_flags():
    """TC20: The worst case should catch all five simultaneous violations."""
    input = ExperimentInput(
        control_visitors=300,
        control_conversions=27,
        variant_visitors=300,
        variant_conversions=45,
        duration_days=2,
        planned_sample_size_per_arm=3000,
        n_variants=4,
        n_primary_metrics=3,
        stopped_at_significance=True,
    )
    result = run_all_checks(input)
    assert "EARLY_STOPPING" in result.flags
    assert "INSUFFICIENT_DURATION" in result.flags
    assert "MULTIPLE_COMPARISONS_VARIANTS" in result.flags
    assert "MULTIPLE_COMPARISONS_METRICS" in result.flags
    assert "INSUFFICIENT_SAMPLE_VS_PLAN" in result.flags


def test_conversion_rates_computed_correctly():
    """Basic arithmetic sanity check."""
    input = ExperimentInput(
        control_visitors=1000,
        control_conversions=100,
        variant_visitors=1000,
        variant_conversions=120,
        duration_days=14,
    )
    result = run_all_checks(input)
    assert result.control_rate == 0.1
    assert result.variant_rate == 0.12
    assert abs(result.absolute_lift - 0.02) < 0.0001
    assert abs(result.relative_lift - 0.2) < 0.001


def test_low_base_rate_flagged():
    """TC14: Sub-1 percent base rate with small sample should be flagged."""
    input = ExperimentInput(
        control_visitors=500,
        control_conversions=4,
        variant_visitors=500,
        variant_conversions=7,
        duration_days=14,
    )
    result = run_all_checks(input)
    assert "LOW_BASE_RATE" in result.flags or "INSUFFICIENT_POWER" in result.flags
