//! Fixed W1.1b FMA-contraction probe expression set (`fma-contraction-v0`).
//!
//! Reviewed input only: each exported function computes one fixed expression
//! class over caller-supplied `f32` values. Every operand is wrapped in
//! `std::hint::black_box` so the classification reflects contraction of the
//! reviewed expression rather than constant folding. This file is compiled
//! under the witnessed lane argv and disassembled; it is never executed and
//! grants no authority. Changing any expression, signature, name, or ordering
//! is a new protocol revision, never a silent edit.
//!
//! `#[unsafe(no_mangle)]` is deliberate and load-bearing: without it the
//! pinned toolchain internalizes and eliminates every function before
//! machine-code emission, leaving nothing to classify. This standalone probe
//! artifact is compiled directly by the launcher-side collector and is not a
//! workspace member, so the workspace-wide `unsafe_code = "forbid"` lint is
//! not applicable here.

use std::hint::black_box;

/// Class `explicit_mul_add`: the reviewed `mul_add` intrinsic anchor.
#[unsafe(no_mangle)]
pub extern "C" fn w1_1b_fma_probe_probe_explicit_mul_add(a: f32, b: f32, c: f32) -> f32 {
    black_box(black_box(a).mul_add(black_box(b), black_box(c)))
}

/// Class `fused_expression`: the plain product-plus-sum expression.
#[unsafe(no_mangle)]
pub extern "C" fn w1_1b_fma_probe_probe_fused_expression(a: f32, b: f32, c: f32) -> f32 {
    black_box(black_box(a) * black_box(b) + black_box(c))
}

/// Class `mixed_products`: the sum of two products.
#[unsafe(no_mangle)]
pub extern "C" fn w1_1b_fma_probe_probe_mixed_products(a: f32, b: f32, c: f32, d: f32) -> f32 {
    black_box(black_box(a) * black_box(b) + black_box(c) * black_box(d))
}

/// Class `square_then_add`: the squared-operand sum.
#[unsafe(no_mangle)]
pub extern "C" fn w1_1b_fma_probe_probe_square_then_add(a: f32, b: f32) -> f32 {
    let square = black_box(a) * black_box(a);
    black_box(square + black_box(b))
}

/// Class `chained_products`: the chained product-and-sum sequence.
#[unsafe(no_mangle)]
pub extern "C" fn w1_1b_fma_probe_probe_chained_products(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let first = black_box(a) * black_box(b);
    let second = black_box(first + black_box(c)) * black_box(d);
    black_box(second)
}
