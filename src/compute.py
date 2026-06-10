"""
compute.py

Statistical computation layer for the experiment auditor.
This module handles all arithmetic. The model never touches numbers.
Every function here is deterministic and testable.
"""

from dataclasses import dataclass, field
from typing import Optional
import math
from scipy import stats
import numpy as np
from statsmodels.stats.proportion import proportions_ztest


@dataclass
class ExperimentInput:
    """Structured representation of an experiment to be audited."""
    control_visitors: int
    control_conversions: int
    variant_visitors: int
    variant_conversions: int
    duration_days: int
    n_variants: int = 2
    n_primary_metrics: int = 1
    planned_sample_size_per_arm: Optional[int] = None
    stopped_at_significance: bool = False
    concurrent_external_events: bool = False
    is_pre_post_comparison: bool = False
    sequential_testing_used: bool = False
    segment_reversal_detected: bool = False
    days_since_prior_test: Optional[int] = None
    claimed_conclusion: str = ""


@dataclass
class ComputedStats:
    """Raw statistical outputs from the computation layer."""
    control_rate: float
    variant_rate: float
    absolute_lift: float
    relative_lift: float
    p_value: float
    is_significant_at_95: bool
    is_significant_at_99: bool
    observed_power: float
    required_n_per_arm: int
    sample_ratio_mismatch_p: float
    srm_detected: bool
    bonferroni_threshold: float
    survives_bonferroni: bool
    flags: list = field(default_factory=list)


def compute_conversion_rates(input: ExperimentInput) -> tuple[float, float]:
    """Compute raw conversion rates for both arms."""
    control_rate = input.control_conversions / input.control_visitors
    variant_rate = input.variant_conversions / input.variant_visitors
    return control_rate, variant_rate


def compute_significance(
    n_control: int,
    conv_control: int,
    n_variant: int,
    conv_variant: int,
) -> tuple[float, bool, bool]:
    """
    Two-proportion z-test.
    Returns p_value, is_significant_at_95, is_significant_at_99.

    Design decision: we use a two-sided test by default.
    One-sided tests are only appropriate when the direction of the effect
    was pre-specified before the experiment ran. We do not assume that.
    """
    _, p_value = proportions_ztest(
        [conv_control, conv_variant],
        [n_control, n_variant],
        alternative="two-sided"
    )
    return p_value, p_value < 0.05, p_value < 0.01


def compute_required_sample_size(
    baseline_rate: float,
    minimum_detectable_effect: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Estimate required sample size per arm using the standard formula
    for comparing two proportions.

    Default MDE of 10 percent relative lift is a conservative assumption
    when the experiment does not specify one. We use this to flag tests
    where the observed sample is likely too small.
    """
    p1 = baseline_rate
    p2 = baseline_rate * (1 + minimum_detectable_effect)

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    p_bar = (p1 + p2) / 2
    numerator = (z_alpha * math.sqrt(2 * p_bar * (1 - p_bar)) +
                 z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    denominator = (p2 - p1) ** 2

    return math.ceil(numerator / denominator)


def compute_observed_power(
    n_control: int,
    n_variant: int,
    control_rate: float,
    variant_rate: float,
    alpha: float = 0.05,
) -> float:
    """
    Estimate observed power given the actual sample sizes and observed rates.
    Power below 0.80 means we have a high chance of missing a real effect,
    and low confidence that a significant result is a true positive.
    """
    if control_rate == variant_rate:
        return alpha

    effect_size = abs(variant_rate - control_rate)
    p_bar = (control_rate + variant_rate) / 2
    n = (n_control + n_variant) / 2

    se = math.sqrt(2 * p_bar * (1 - p_bar) / n)
    if se == 0:
        return 0.0

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    ncp = effect_size / se
    power = 1 - stats.norm.cdf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp)
    return round(min(max(power, 0.0), 1.0), 4)


def check_sample_ratio_mismatch(
    n_control: int,
    n_variant: int,
    planned_split: float = 0.5,
) -> tuple[float, bool]:
    """
    Chi-square test on the assignment counts.
    A significant result means the randomization produced a split
    substantially different from what was planned, which is a strong
    signal that the randomization mechanism is broken.

    A broken randomization invalidates the experiment regardless of
    which direction the outcome went.
    """
    total = n_control + n_variant
    expected_control = total * planned_split
    expected_variant = total * (1 - planned_split)

    chi2, p_value = stats.chisquare(
        [n_control, n_variant],
        [expected_control, expected_variant]
    )
    srm_detected = p_value < 0.001
    return round(p_value, 6), srm_detected


def compute_bonferroni_threshold(
    n_variants: int,
    n_metrics: int,
    base_alpha: float = 0.05,
) -> float:
    """
    Bonferroni-corrected significance threshold.
    The number of comparisons is (n_variants - 1) * n_metrics,
    since each variant is compared to the control across each metric.
    """
    n_comparisons = (n_variants - 1) * n_metrics
    if n_comparisons <= 1:
        return base_alpha
    return base_alpha / n_comparisons


def run_all_checks(input: ExperimentInput) -> ComputedStats:
    """
    Main entry point. Runs every statistical check and returns
    a fully populated ComputedStats object.

    The flags list is populated here. The LLM layer (gate.py and
    interpreter.py) will read these flags and turn them into
    a plain-language verdict. This function never generates text.
    """
    flags = []

    control_rate, variant_rate = compute_conversion_rates(input)
    absolute_lift = variant_rate - control_rate
    relative_lift = (absolute_lift / control_rate) if control_rate > 0 else 0.0

    p_value, sig_95, sig_99 = compute_significance(
        input.control_visitors,
        input.control_conversions,
        input.variant_visitors,
        input.variant_conversions,
    )

    observed_power = compute_observed_power(
        input.control_visitors,
        input.variant_visitors,
        control_rate,
        variant_rate,
    )

    required_n = compute_required_sample_size(
        control_rate, minimum_detectable_effect=0.20
    )

    srm_p, srm_detected = check_sample_ratio_mismatch(
        input.control_visitors,
        input.variant_visitors,
    )

    bonferroni_threshold = compute_bonferroni_threshold(
        input.n_variants,
        input.n_primary_metrics,
    )
    survives_bonferroni = p_value < bonferroni_threshold

    # --- Flag generation ---

    if srm_detected:
        flags.append("SAMPLE_RATIO_MISMATCH")

    if input.is_pre_post_comparison:
        flags.append("NO_RANDOMIZED_CONTROL")
        flags.append("CAUSAL_OVERCLAIM")

    if input.stopped_at_significance and not input.sequential_testing_used:
        flags.append("EARLY_STOPPING")

    if input.duration_days < 7:
        flags.append("INSUFFICIENT_DURATION")
        if input.duration_days <= 5:
            flags.append("NOVELTY_EFFECT_RISK")

    if input.duration_days >= 2 and input.duration_days < 7:
        flags.append("INCOMPLETE_BUSINESS_CYCLE")

    if input.n_variants > 2:
        flags.append("MULTIPLE_COMPARISONS_VARIANTS")

    if input.n_primary_metrics > 1:
        flags.append("MULTIPLE_COMPARISONS_METRICS")

    min_n = min(input.control_visitors, input.variant_visitors)
    if min_n < required_n * 0.4:
        flags.append("INSUFFICIENT_POWER")

    if control_rate < 0.01 and min_n < 1500:
        flags.append("LOW_BASE_RATE")

    if (input.planned_sample_size_per_arm and
            min_n < input.planned_sample_size_per_arm * 0.5):
        flags.append("INSUFFICIENT_SAMPLE_VS_PLAN")

    if input.concurrent_external_events:
        flags.append("EXTERNAL_EVENT_CONTAMINATION")

    if (input.days_since_prior_test is not None and
            input.days_since_prior_test < 3):
        flags.append("INSUFFICIENT_WASHOUT")

    if input.segment_reversal_detected:
        flags.append("SEGMENT_REVERSAL")

    if sig_95 and 0.04 <= p_value <= 0.05:
        flags.append("BORDERLINE_RESULT")

    large_sample = min(input.control_visitors, input.variant_visitors) > 100000
    if large_sample and abs(absolute_lift) < 0.001:
        flags.append("PRACTICAL_SIGNIFICANCE_WARNING")

    return ComputedStats(
        control_rate=round(control_rate, 6),
        variant_rate=round(variant_rate, 6),
        absolute_lift=round(absolute_lift, 6),
        relative_lift=round(relative_lift, 4),
        p_value=round(p_value, 6),
        is_significant_at_95=sig_95,
        is_significant_at_99=sig_99,
        observed_power=observed_power,
        required_n_per_arm=required_n,
        sample_ratio_mismatch_p=srm_p,
        srm_detected=srm_detected,
        bonferroni_threshold=round(bonferroni_threshold, 6),
        survives_bonferroni=survives_bonferroni,
        flags=flags,
    )
