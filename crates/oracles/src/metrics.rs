//! Policy-inert descriptive localization metrics.
//!
//! These functions describe numerical and ranking relationships between
//! already-produced vectors. They do not select a comparison policy, issue a
//! verdict, or establish that one implementation conforms to another.
//!
//! The SQNR orientation is explicit: `reference` is the source signal and
//! `candidate` is compared against it. The metric is
//! `20 * log10(||reference||_2 / ||reference - candidate||_2)`.
//!
//! `margin_to_flip` reports the top-logit margin of one vector, defined as the
//! greatest logit minus the second-greatest logit. `top_k_rank_agreement`
//! reports the fraction of the first `k` ranks occupied by the same token at
//! the same rank in both vectors. All top-logit ties are ordered by the
//! lowest token ID, where a token ID is its zero-based vector index.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// The source of a vector rejected for containing a non-finite value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricSide {
    /// The source/reference vector.
    Reference,
    /// The candidate vector.
    Candidate,
    /// A single logits vector supplied to [`margin_to_flip`].
    Logits,
}

impl fmt::Display for MetricSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Reference => "reference",
            Self::Candidate => "candidate",
            Self::Logits => "logits",
        })
    }
}

/// Invalid input to a descriptive metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricError {
    /// A paired metric received vectors with different lengths.
    LengthMismatch {
        /// Number of elements in the reference vector.
        reference_len: usize,
        /// Number of elements in the candidate vector.
        candidate_len: usize,
    },
    /// A metric requiring at least one value received an empty vector.
    EmptyInput,
    /// The requested top-k value is outside `1..=length`.
    InvalidK {
        /// Requested number of ranks.
        k: usize,
        /// Length of each validated logits vector.
        length: usize,
    },
    /// An input vector contains a NaN or infinite value.
    NonFinite {
        /// Vector containing the invalid value.
        side: MetricSide,
        /// Zero-based vector index of the invalid value.
        index: usize,
    },
    /// A vector index cannot be represented by the public `u32` token ID.
    TokenIdOverflow {
        /// Zero-based vector index that overflowed `u32`.
        index: usize,
    },
}

impl fmt::Display for MetricError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                reference_len,
                candidate_len,
            } => write!(
                formatter,
                "metric vectors have different lengths: reference={reference_len}, candidate={candidate_len}"
            ),
            Self::EmptyInput => formatter.write_str("metric input must not be empty"),
            Self::InvalidK { k, length } => {
                write!(formatter, "top-k value {k} is outside 1..={length}")
            }
            Self::NonFinite { side, index } => {
                write!(formatter, "{side} value at index {index} is non-finite")
            }
            Self::TokenIdOverflow { index } => {
                write!(
                    formatter,
                    "vector index {index} exceeds the u32 token-ID range"
                )
            }
        }
    }
}

impl Error for MetricError {}

/// A finite Euclidean norm or an explicitly reported representation overflow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Norm {
    /// A finite non-negative L2 norm.
    Finite(f64),
    /// The finite mathematical norm exceeds the representable `f64` range.
    Overflow,
}

impl Norm {
    /// Returns the finite norm, or `None` when its representation overflowed.
    #[must_use]
    pub const fn finite(self) -> Option<f64> {
        match self {
            Self::Finite(value) => Some(value),
            Self::Overflow => None,
        }
    }

    /// Reports whether this norm is representable as a finite `f64`.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        matches!(self, Self::Finite(_))
    }
}

/// The finite or degenerate result of the SQNR formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SqnrValue {
    /// A finite result in decibels.
    Finite(f64),
    /// The residual is exactly zero while the reference signal is nonzero;
    /// mathematically this is positive infinity.
    PositiveInfinity,
    /// The reference signal is zero while the residual is nonzero;
    /// mathematically this is negative infinity.
    NegativeInfinity,
    /// Both the reference norm and residual norm are zero, so the ratio is
    /// undefined rather than zero dB.
    Undefined,
}

impl SqnrValue {
    /// Returns the finite decibel value, or `None` for an explicit boundary.
    #[must_use]
    pub const fn finite_db(self) -> Option<f64> {
        match self {
            Self::Finite(value) => Some(value),
            Self::PositiveInfinity | Self::NegativeInfinity | Self::Undefined => None,
        }
    }

    /// Reports whether the SQNR is finite.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        matches!(self, Self::Finite(_))
    }
}

/// SQNR together with the source and residual norms used to derive it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SqnrMeasurement {
    value: SqnrValue,
    reference_norm: Norm,
    residual_norm: Norm,
}

impl SqnrMeasurement {
    /// Returns the explicit SQNR result.
    #[must_use]
    pub const fn value(self) -> SqnrValue {
        self.value
    }

    /// Returns the L2 norm of the source/reference vector.
    #[must_use]
    pub const fn reference_norm(self) -> Norm {
        self.reference_norm
    }

    /// Returns the L2 norm of `reference - candidate`.
    #[must_use]
    pub const fn residual_norm(self) -> Norm {
        self.residual_norm
    }
}

/// Computes source-oriented signal-to-quantization-noise ratio.
///
/// The source attribution is intentional: `reference` supplies the numerator
/// and `candidate` supplies the residual `reference - candidate`. The result
/// is descriptive only and cannot suppress a token difference or produce a
/// conformance verdict.
///
/// Exact and zero-signal boundaries are represented by [`SqnrValue`] variants
/// instead of returning an infinity or NaN as a supposedly finite result.
///
/// # Errors
///
/// Returns [`MetricError::EmptyInput`], [`MetricError::LengthMismatch`], or
/// [`MetricError::NonFinite`] for invalid input vectors.
pub fn sqnr(reference: &[f64], candidate: &[f64]) -> Result<SqnrMeasurement, MetricError> {
    if reference.is_empty() || candidate.is_empty() {
        return Err(MetricError::EmptyInput);
    }
    if reference.len() != candidate.len() {
        return Err(MetricError::LengthMismatch {
            reference_len: reference.len(),
            candidate_len: candidate.len(),
        });
    }
    validate_finite(reference, MetricSide::Reference)?;
    validate_finite(candidate, MetricSide::Candidate)?;

    let reference_norm = l2_norm(reference);
    let residual_norm = residual_l2_norm(reference, candidate);
    let value = sqnr_value(reference_norm, residual_norm);
    Ok(SqnrMeasurement {
        value,
        reference_norm: reference_norm.value,
        residual_norm: residual_norm.value,
    })
}

#[derive(Debug, Clone, Copy)]
struct L2Norm {
    value: Norm,
    natural_log: Option<f64>,
}

fn sqnr_value(reference_norm: L2Norm, residual_norm: L2Norm) -> SqnrValue {
    match (reference_norm.natural_log, residual_norm.natural_log) {
        (None, None) => SqnrValue::Undefined,
        (None, Some(_)) => SqnrValue::NegativeInfinity,
        (Some(_), None) => SqnrValue::PositiveInfinity,
        (Some(reference), Some(residual)) => {
            // Computing from logarithmic norms preserves the finite ratio even
            // when either public norm cannot be represented by `f64`.
            let value = 20.0 * (reference - residual) / std::f64::consts::LN_10;
            debug_assert!(value.is_finite());
            SqnrValue::Finite(value)
        }
    }
}

fn l2_norm(values: &[f64]) -> L2Norm {
    let mut accumulator = ScaledL2Accumulator::default();
    for &value in values {
        accumulator.add(value);
    }
    accumulator.finish()
}

fn residual_l2_norm(reference: &[f64], candidate: &[f64]) -> L2Norm {
    let mut scaled = ScaledL2Accumulator::default();
    let mut logarithmic = LogL2Accumulator::default();
    let mut component_overflow = false;
    for (&reference_value, &candidate_value) in reference.iter().zip(candidate) {
        let difference = reference_value - candidate_value;
        if difference.is_finite() {
            scaled.add(difference);
        } else {
            component_overflow = true;
        }
        logarithmic.add_difference(reference_value, candidate_value);
    }

    if component_overflow {
        L2Norm {
            value: Norm::Overflow,
            natural_log: logarithmic.finish(),
        }
    } else {
        scaled.finish()
    }
}

#[derive(Debug, Default)]
struct ScaledL2Accumulator {
    scale: f64,
    scaled_sum: f64,
}

impl ScaledL2Accumulator {
    fn add(&mut self, value: f64) {
        let absolute = value.abs();
        if absolute == 0.0 {
            return;
        }
        if self.scale == 0.0 {
            self.scale = absolute;
            self.scaled_sum = 1.0;
        } else if absolute > self.scale {
            let ratio = self.scale / absolute;
            self.scaled_sum = 1.0 + self.scaled_sum * ratio * ratio;
            self.scale = absolute;
        } else {
            let ratio = absolute / self.scale;
            self.scaled_sum += ratio * ratio;
        }
    }

    fn finish(self) -> L2Norm {
        if self.scale == 0.0 {
            return L2Norm {
                value: Norm::Finite(0.0),
                natural_log: None,
            };
        }
        let norm = self.scale * self.scaled_sum.sqrt();
        L2Norm {
            value: if norm.is_finite() {
                Norm::Finite(norm)
            } else {
                Norm::Overflow
            },
            natural_log: Some(self.scale.ln() + 0.5 * self.scaled_sum.ln()),
        }
    }
}

#[derive(Debug, Default)]
struct LogL2Accumulator {
    maximum_log: Option<f64>,
    scaled_sum: f64,
}

impl LogL2Accumulator {
    fn add_difference(&mut self, reference: f64, candidate: f64) {
        let Some(logarithm) = log_absolute_difference(reference, candidate) else {
            return;
        };
        if let Some(maximum) = self.maximum_log {
            if logarithm > maximum {
                self.scaled_sum = 1.0 + self.scaled_sum * (2.0 * (maximum - logarithm)).exp();
                self.maximum_log = Some(logarithm);
            } else {
                self.scaled_sum += (2.0 * (logarithm - maximum)).exp();
            }
        } else {
            self.maximum_log = Some(logarithm);
            self.scaled_sum = 1.0;
        }
    }

    fn finish(self) -> Option<f64> {
        self.maximum_log
            .map(|maximum| maximum + 0.5 * self.scaled_sum.ln())
    }
}

fn log_absolute_difference(reference: f64, candidate: f64) -> Option<f64> {
    if reference.partial_cmp(&candidate) == Some(Ordering::Equal) {
        return None;
    }
    if reference.is_sign_positive() == candidate.is_sign_positive() {
        return Some((reference - candidate).abs().ln());
    }

    // Opposite signs turn subtraction into addition. Scale the smaller
    // magnitude before adding so even `MAX - (-MAX)` stays representable in
    // the logarithmic domain.
    let larger = reference.abs().max(candidate.abs());
    let smaller = reference.abs().min(candidate.abs());
    Some(larger.ln() + (smaller / larger).ln_1p())
}

/// The explicit margin result for one logits vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarginValue {
    /// The top-minus-runner-up margin in logit units.
    Finite(f64),
    /// The finite top-minus-runner-up margin exceeds the `f64` range.
    Overflow,
    /// A one-token vector has no alternative token to flip against.
    NoCompetitor,
}

/// Top-logit margin and deterministic token identities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarginToFlip {
    winner_token_id: u32,
    runner_up_token_id: Option<u32>,
    value: MarginValue,
}

impl MarginToFlip {
    /// Returns the deterministic lowest-ID winner among equal maxima.
    #[must_use]
    pub const fn winner_token_id(self) -> u32 {
        self.winner_token_id
    }

    /// Returns the deterministic runner-up, if an alternative exists.
    #[must_use]
    pub const fn runner_up_token_id(self) -> Option<u32> {
        self.runner_up_token_id
    }

    /// Returns the explicit top-logit margin result.
    #[must_use]
    pub const fn value(self) -> MarginValue {
        self.value
    }

    /// Returns a finite margin, or `None` for an explicit boundary.
    #[must_use]
    pub const fn finite_margin(self) -> Option<f64> {
        match self.value {
            MarginValue::Finite(value) => Some(value),
            MarginValue::Overflow | MarginValue::NoCompetitor => None,
        }
    }
}

/// Computes the top-logit margin-to-flip signal.
///
/// The margin is `highest_logit - second_highest_logit`. Numeric ties are
/// ordered by the lowest token ID, so an exact tie has a deterministic winner
/// and a zero finite margin. A one-token vector returns
/// [`MarginValue::NoCompetitor`] because no finite flip boundary exists.
///
/// This metric is descriptive only; it does not declare a near-tie threshold
/// or authorize a token-level verdict.
///
/// # Errors
///
/// Returns [`MetricError::EmptyInput`] or [`MetricError::NonFinite`] for an
/// invalid logits vector.
pub fn margin_to_flip(logits: &[f64]) -> Result<MarginToFlip, MetricError> {
    if logits.is_empty() {
        return Err(MetricError::EmptyInput);
    }
    validate_finite(logits, MetricSide::Logits)?;
    let order = descending_order(logits);
    let winner =
        u32::try_from(order[0]).map_err(|_| MetricError::TokenIdOverflow { index: order[0] })?;
    if order.len() == 1 {
        return Ok(MarginToFlip {
            winner_token_id: winner,
            runner_up_token_id: None,
            value: MarginValue::NoCompetitor,
        });
    }
    let runner_up =
        u32::try_from(order[1]).map_err(|_| MetricError::TokenIdOverflow { index: order[1] })?;
    let difference = logits[order[0]] - logits[order[1]];
    let value = if difference.is_finite() {
        MarginValue::Finite(difference)
    } else {
        MarginValue::Overflow
    };
    Ok(MarginToFlip {
        winner_token_id: winner,
        runner_up_token_id: Some(runner_up),
        value,
    })
}

/// Top-k rank agreement with both rank-sensitive and overlap counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKRankAgreement {
    k: usize,
    reference_top_k: Vec<u32>,
    candidate_top_k: Vec<u32>,
    overlap_count: usize,
    exact_rank_count: usize,
}

impl TopKRankAgreement {
    /// Returns the requested rank depth.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Returns the deterministic reference top-k token IDs in rank order.
    #[must_use]
    pub fn reference_top_k(&self) -> &[u32] {
        &self.reference_top_k
    }

    /// Returns the deterministic candidate top-k token IDs in rank order.
    #[must_use]
    pub fn candidate_top_k(&self) -> &[u32] {
        &self.candidate_top_k
    }

    /// Returns how many token IDs occur in both top-k lists, regardless of rank.
    #[must_use]
    pub const fn overlap_count(&self) -> usize {
        self.overlap_count
    }

    /// Returns how many top-k positions contain the same token ID at the same rank.
    #[must_use]
    pub const fn exact_rank_count(&self) -> usize {
        self.exact_rank_count
    }

    /// Returns exact same-rank agreement as `exact_rank_count / k`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the exact integer counts remain available beside this descriptive fraction"
    )]
    pub fn rank_agreement(&self) -> f64 {
        // The result is intentionally a descriptive floating-point fraction.
        // Counts remain available for callers that require exact arithmetic.
        self.exact_rank_count as f64 / self.k as f64
    }

    /// Returns top-k set overlap as `overlap_count / k`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the exact integer counts remain available beside this descriptive fraction"
    )]
    pub fn overlap_fraction(&self) -> f64 {
        // The exact numerator and denominator are exposed separately.
        self.overlap_count as f64 / self.k as f64
    }

    /// Reports whether every requested rank agrees exactly.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.exact_rank_count == self.k
    }
}

/// Computes deterministic top-k rank agreement for two logits vectors.
///
/// Each vector is sorted by descending finite logit, breaking equal numeric
/// logits by ascending token ID. The reported rank agreement is the count of
/// equal token IDs at equal positions divided by `k`; the separately exposed
/// overlap count ignores positions and is included to avoid conflating the two
/// signals. `k` must satisfy `1 <= k <= vector length`.
///
/// This metric is descriptive only and cannot issue a conformance verdict.
///
/// # Errors
///
/// Returns [`MetricError::EmptyInput`], [`MetricError::LengthMismatch`],
/// [`MetricError::InvalidK`], or [`MetricError::NonFinite`] for invalid input.
pub fn top_k_rank_agreement(
    reference: &[f64],
    candidate: &[f64],
    k: usize,
) -> Result<TopKRankAgreement, MetricError> {
    if reference.is_empty() || candidate.is_empty() {
        return Err(MetricError::EmptyInput);
    }
    if reference.len() != candidate.len() {
        return Err(MetricError::LengthMismatch {
            reference_len: reference.len(),
            candidate_len: candidate.len(),
        });
    }
    if k == 0 || k > reference.len() {
        return Err(MetricError::InvalidK {
            k,
            length: reference.len(),
        });
    }
    validate_finite(reference, MetricSide::Reference)?;
    validate_finite(candidate, MetricSide::Candidate)?;

    let reference_order = descending_order(reference);
    let candidate_order = descending_order(candidate);
    let reference_top_k = reference_order[..k]
        .iter()
        .copied()
        .map(token_id)
        .collect::<Result<Vec<_>, _>>()?;
    let candidate_top_k = candidate_order[..k]
        .iter()
        .copied()
        .map(token_id)
        .collect::<Result<Vec<_>, _>>()?;

    let mut candidate_rank = vec![None; candidate.len()];
    for (rank, &index) in candidate_order[..k].iter().enumerate() {
        candidate_rank[index] = Some(rank);
    }
    let mut overlap_count = 0_usize;
    let mut exact_rank_count = 0_usize;
    for (rank, &index) in reference_order[..k].iter().enumerate() {
        if let Some(candidate_rank) = candidate_rank[index] {
            overlap_count += 1;
            if candidate_rank == rank {
                exact_rank_count += 1;
            }
        }
    }

    Ok(TopKRankAgreement {
        k,
        reference_top_k,
        candidate_top_k,
        overlap_count,
        exact_rank_count,
    })
}

fn validate_finite(values: &[f64], side: MetricSide) -> Result<(), MetricError> {
    values.iter().enumerate().try_for_each(|(index, value)| {
        if value.is_finite() {
            Ok(())
        } else {
            Err(MetricError::NonFinite { side, index })
        }
    })
}

fn descending_order(values: &[f64]) -> Vec<usize> {
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        match values[*right]
            .partial_cmp(&values[*left])
            .expect("finite values have a total partial order")
        {
            Ordering::Equal => left.cmp(right),
            ordering => ordering,
        }
    });
    order
}

fn token_id(index: usize) -> Result<u32, MetricError> {
    u32::try_from(index).map_err(|_| MetricError::TokenIdOverflow { index })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqnr_reports_formula_and_source_orientation() {
        let measurement = sqnr(&[3.0, 4.0], &[3.0, 0.0]).unwrap();
        let SqnrValue::Finite(value) = measurement.value() else {
            panic!("expected finite SQNR")
        };
        let expected = 20.0 * (5.0_f64 / 4.0).log10();
        assert!((value - expected).abs() < 1e-12);
        assert_eq!(measurement.reference_norm(), Norm::Finite(5.0));
        assert_eq!(measurement.residual_norm(), Norm::Finite(4.0));
        assert_ne!(
            sqnr(&[3.0, 0.0], &[3.0, 4.0]).unwrap().value(),
            measurement.value()
        );
    }

    #[test]
    fn sqnr_boundaries_are_explicit() {
        assert_eq!(
            sqnr(&[1.0, -2.0], &[1.0, -2.0]).unwrap().value(),
            SqnrValue::PositiveInfinity
        );
        assert_eq!(
            sqnr(&[0.0, 0.0], &[0.0, 0.0]).unwrap().value(),
            SqnrValue::Undefined
        );
        assert_eq!(
            sqnr(&[0.0, 0.0], &[1.0, 0.0]).unwrap().value(),
            SqnrValue::NegativeInfinity
        );
    }

    #[test]
    fn sqnr_preserves_ratios_when_norms_or_differences_overflow() {
        let both_norms_overflow = sqnr(&[f64::MAX, f64::MAX], &[0.0, 0.0]).unwrap();
        assert_eq!(both_norms_overflow.reference_norm(), Norm::Overflow);
        assert_eq!(both_norms_overflow.residual_norm(), Norm::Overflow);
        let SqnrValue::Finite(equal_norms_db) = both_norms_overflow.value() else {
            panic!("equal overflowed norms must retain a finite ratio")
        };
        assert!(equal_norms_db.abs() < 1e-12);

        let difference_overflows = sqnr(&[f64::MAX], &[-f64::MAX]).unwrap();
        assert_eq!(
            difference_overflows.reference_norm(),
            Norm::Finite(f64::MAX)
        );
        assert_eq!(difference_overflows.residual_norm(), Norm::Overflow);
        let SqnrValue::Finite(value) = difference_overflows.value() else {
            panic!("a finite real ratio must remain finite in the logarithmic domain")
        };
        assert!((value - 20.0 * 0.5_f64.log10()).abs() < 1e-12);
    }

    #[test]
    fn sqnr_handles_subnormal_signals_without_collapsing_them_to_zero() {
        let smallest = f64::from_bits(1);
        let measurement = sqnr(&[smallest], &[0.0]).unwrap();
        assert_eq!(measurement.reference_norm(), Norm::Finite(smallest));
        assert_eq!(measurement.residual_norm(), Norm::Finite(smallest));
        let SqnrValue::Finite(value) = measurement.value() else {
            panic!("equal subnormal norms must produce a finite ratio")
        };
        assert!(value.abs() < 1e-12);
    }

    #[test]
    fn sqnr_rejects_empty_mismatched_and_nonfinite_inputs() {
        assert_eq!(sqnr(&[], &[]).unwrap_err(), MetricError::EmptyInput);
        assert_eq!(
            sqnr(&[1.0], &[1.0, 2.0]).unwrap_err(),
            MetricError::LengthMismatch {
                reference_len: 1,
                candidate_len: 2
            }
        );
        assert_eq!(
            sqnr(&[f64::NAN], &[0.0]).unwrap_err(),
            MetricError::NonFinite {
                side: MetricSide::Reference,
                index: 0
            }
        );
        assert_eq!(
            sqnr(&[0.0], &[f64::INFINITY]).unwrap_err(),
            MetricError::NonFinite {
                side: MetricSide::Candidate,
                index: 0
            }
        );
    }

    #[test]
    fn margin_uses_lowest_token_id_for_exact_ties_and_tracks_adjacent_changes() {
        let margin = margin_to_flip(&[1.0, 1.0, 0.5]).unwrap();
        assert_eq!(margin.winner_token_id(), 0);
        assert_eq!(margin.runner_up_token_id(), Some(1));
        assert_eq!(margin.value(), MarginValue::Finite(0.0));

        let first = margin_to_flip(&[2.0, 1.0, 0.0]).unwrap();
        let adjacent = margin_to_flip(&[2.0, 1.5, 0.0]).unwrap();
        assert_eq!(first.finite_margin(), Some(1.0));
        assert_eq!(adjacent.finite_margin(), Some(0.5));
        assert_eq!(
            margin_to_flip(&[7.0]).unwrap().value(),
            MarginValue::NoCompetitor
        );
        assert_eq!(
            margin_to_flip(&[f64::MAX, -f64::MAX]).unwrap().value(),
            MarginValue::Overflow
        );
    }

    #[test]
    fn margin_rejects_empty_and_nonfinite_logits() {
        assert_eq!(margin_to_flip(&[]).unwrap_err(), MetricError::EmptyInput);
        assert_eq!(
            margin_to_flip(&[f64::NEG_INFINITY]).unwrap_err(),
            MetricError::NonFinite {
                side: MetricSide::Logits,
                index: 0
            }
        );
    }

    #[test]
    fn top_k_rank_agreement_is_rank_sensitive_and_tie_deterministic() {
        let exact = top_k_rank_agreement(&[3.0, 3.0, 1.0], &[3.0, 3.0, 1.0], 2).unwrap();
        assert_eq!(exact.reference_top_k(), &[0, 1]);
        assert_eq!(exact.candidate_top_k(), &[0, 1]);
        assert_eq!(exact.overlap_count(), 2);
        assert_eq!(exact.exact_rank_count(), 2);
        assert!((exact.rank_agreement() - 1.0).abs() < f64::EPSILON);

        let swapped = top_k_rank_agreement(&[3.0, 2.0, 1.0], &[2.0, 3.0, 1.0], 3).unwrap();
        assert_eq!(swapped.overlap_count(), 3);
        assert_eq!(swapped.exact_rank_count(), 1);
        assert!((swapped.rank_agreement() - (1.0 / 3.0)).abs() < 1e-12);

        let one = top_k_rank_agreement(&[1.0, 2.0], &[0.0, 3.0], 1).unwrap();
        assert_eq!(one.reference_top_k(), &[1]);
        assert_eq!(one.candidate_top_k(), &[1]);
        assert_eq!(one.overlap_count(), 1);
        assert_eq!(one.exact_rank_count(), 1);
        assert!((one.rank_agreement() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn top_k_validates_bounds_lengths_and_finiteness() {
        assert_eq!(
            top_k_rank_agreement(&[], &[], 1).unwrap_err(),
            MetricError::EmptyInput
        );
        assert_eq!(
            top_k_rank_agreement(&[1.0], &[1.0, 2.0], 1).unwrap_err(),
            MetricError::LengthMismatch {
                reference_len: 1,
                candidate_len: 2
            }
        );
        assert_eq!(
            top_k_rank_agreement(&[1.0, 0.0], &[1.0, 0.0], 0).unwrap_err(),
            MetricError::InvalidK { k: 0, length: 2 }
        );
        assert_eq!(
            top_k_rank_agreement(&[1.0, 0.0], &[1.0, 0.0], 3).unwrap_err(),
            MetricError::InvalidK { k: 3, length: 2 }
        );
        assert_eq!(
            top_k_rank_agreement(&[f64::NAN], &[0.0], 1).unwrap_err(),
            MetricError::NonFinite {
                side: MetricSide::Reference,
                index: 0
            }
        );
        assert_eq!(
            top_k_rank_agreement(&[0.0], &[f64::INFINITY], 1).unwrap_err(),
            MetricError::NonFinite {
                side: MetricSide::Candidate,
                index: 0
            }
        );
    }
}
