//! Independence Metropolis Hastings states from precomputed log weights
//! (spec section 9): the serial loop and the chunked parallel prefix scan.
//!
//! Both methods return identical states for every valid input because the
//! composition law uses only comparisons, `max` and selection, which are
//! exact in floating point.

use crate::abi::TJ_SCAN_SERIAL;
use crate::error::{try_vec, Result};
use crate::parallel::{chunk_lengths, run, split, split_mut, thread_count};

/// A block summary `(B, v, a_v)` with the invariant `a_v <= B` (spec 9.2).
/// It maps a state `x` to `v` when `a(x) <= B` and leaves it otherwise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// `B`, the largest threshold in the block.
    pub threshold: f64,
    /// `v`, the state the block moves to.
    pub state: i32,
    /// `a_v`, the log weight of `v`.
    pub weight: f64,
}

impl Summary {
    /// The singleton `(b_t, t, a_t)` of candidate `t`.
    pub fn candidate(t: i32, a: f64, b: f64) -> Self {
        Summary {
            threshold: b,
            state: t,
            weight: a,
        }
    }

    /// `self ⊗ next`: apply `self`, then `next`.
    pub fn then(self, next: Summary) -> Summary {
        let (state, weight) = if self.weight <= next.threshold {
            (next.state, next.weight)
        } else {
            (self.state, self.weight)
        };
        Summary {
            threshold: self.threshold.max(next.threshold),
            state,
            weight,
        }
    }

    /// The state after applying the block to the initial state, whose log
    /// weight is `a0` (spec 9.3).
    pub fn apply_to_initial(self, a0: f64) -> i32 {
        if a0 <= self.threshold {
            self.state
        } else {
            0
        }
    }
}

/// States `s_1..s_m` into `out` with the method of spec 9.4. Inputs must
/// satisfy `a[t] <= b[t]` and contain no NaN.
pub fn states(
    a: &[f64],
    b: &[f64],
    a0: f64,
    method: u32,
    n_threads: u64,
    out: &mut [i32],
) -> Result<()> {
    if method == TJ_SCAN_SERIAL {
        serial(a, b, a0, out);
        Ok(())
    } else {
        chunked(a, b, a0, n_threads, out)
    }
}

/// The transition rule of spec 9.1, one step at a time.
pub fn serial(a: &[f64], b: &[f64], a0: f64, out: &mut [i32]) {
    let (mut state, mut weight) = (0i32, a0);
    for (t, ((&at, &bt), s)) in a.iter().zip(b).zip(out.iter_mut()).enumerate() {
        if weight <= bt {
            state = t as i32 + 1;
            weight = at;
        }
        *s = state;
    }
}

/// The chunked parallel prefix scan of spec 9.4: local inclusive prefixes per
/// chunk in parallel, serial carries between chunks, then the carry applied
/// to every element in parallel.
pub fn chunked(a: &[f64], b: &[f64], a0: f64, n_threads: u64, out: &mut [i32]) -> Result<()> {
    let m = a.len();
    if m == 0 {
        return Ok(());
    }
    let lengths = chunk_lengths(m, thread_count(n_threads, m));
    let starts: Vec<usize> = lengths
        .iter()
        .scan(0, |acc, &len| {
            let start = *acc;
            *acc += len;
            Some(start)
        })
        .collect();
    let mut prefix = try_vec(m, Summary::candidate(0, 0.0, 0.0))?;

    let parts = split_mut(&mut prefix, &lengths, 1)
        .into_iter()
        .zip(split(a, &lengths, 1))
        .zip(split(b, &lengths, 1))
        .zip(starts);
    run(parts.collect(), |(((chunk, a), b), start)| {
        let mut acc: Option<Summary> = None;
        for (i, ((slot, &at), &bt)) in chunk.iter_mut().zip(a).zip(b).enumerate() {
            let single = Summary::candidate((start + i) as i32 + 1, at, bt);
            let next = acc.map_or(single, |s| s.then(single));
            *slot = next;
            acc = Some(next);
        }
        Ok(())
    })?;

    // There is no identity summary when weights can be -inf (spec 9.2), so the
    // first chunk takes no carry at all.
    let mut carries: Vec<Option<Summary>> = Vec::with_capacity(lengths.len());
    let mut carry: Option<Summary> = None;
    for chunk in split(&prefix, &lengths, 1) {
        carries.push(carry);
        let total = chunk[chunk.len() - 1];
        carry = Some(carry.map_or(total, |c| c.then(total)));
    }

    let parts = split(&prefix, &lengths, 1)
        .into_iter()
        .zip(split_mut(out, &lengths, 1))
        .zip(carries);
    run(parts.collect(), |((chunk, out), carry)| {
        for (&local, s) in chunk.iter().zip(out.iter_mut()) {
            *s = carry.map_or(local, |c| c.then(local)).apply_to_initial(a0);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::TJ_SCAN_PARALLEL;
    use crate::rng::Stream;

    /// Pseudo random log weights on a small grid with `-inf`, so ties are
    /// frequent: `a` in `{-inf, -2, ..., 2}` and `b - a` in `{0, 0.5, 1, 1.5}`.
    fn weights(seed: u64, m: usize) -> (Vec<f64>, Vec<f64>) {
        let mut u = vec![0.0; 2 * m];
        Stream::new(seed, 0, 0, 9).fill_uniforms(&mut u);
        let mut a = Vec::with_capacity(m);
        let mut b = Vec::with_capacity(m);
        for pair in u.chunks(2) {
            let level = (pair[0] * 6.0) as i32;
            let at = if level == 0 {
                f64::NEG_INFINITY
            } else {
                f64::from(level - 3)
            };
            let bt = if at == f64::NEG_INFINITY && pair[1] < 0.5 {
                f64::NEG_INFINITY
            } else {
                at.max(-3.0) + f64::from((pair[1] * 4.0) as i32) / 2.0
            };
            a.push(at);
            b.push(bt);
        }
        (a, b)
    }

    /// Applies a summary to a state with log weight `ax`, returning the new weight.
    fn apply(s: Summary, ax: f64) -> f64 {
        if ax <= s.threshold {
            s.weight
        } else {
            ax
        }
    }

    #[test]
    fn composition_is_closed_and_associative() {
        let (a, b) = weights(1, 3000);
        let probes = [
            f64::NEG_INFINITY,
            -3.0,
            -1.5,
            0.0,
            0.5,
            2.0,
            3.5,
            f64::INFINITY,
        ];
        for t in 0..1000 {
            let s: Vec<Summary> = (0..3)
                .map(|j| Summary::candidate((3 * t + j) as i32, a[3 * t + j], b[3 * t + j]))
                .collect();
            let left = s[0].then(s[1]).then(s[2]);
            let right = s[0].then(s[1].then(s[2]));
            assert_eq!(left, right);
            assert!(left.weight <= left.threshold);
            assert!(s[0].then(s[1]).weight <= s[0].then(s[1]).threshold);
            // The third grouping: applying the three maps one at a time.
            for &ax in &probes {
                let stepwise = apply(s[2], apply(s[1], apply(s[0], ax)));
                assert_eq!(apply(left, ax).to_bits(), stepwise.to_bits());
            }
        }
    }

    #[test]
    fn spec_counterexample_shows_the_invariant_is_needed() {
        // Candidate 1 has a > b, which imh_indices rejects; with such input the
        // composition disagrees with the serial loop (spec 9.2).
        let mut out = [0; 2];
        serial(&[5.0, 1.0], &[0.0, 3.0], 2.0, &mut out);
        assert_eq!(out, [0, 2]);
        let s = Summary::candidate(1, 5.0, 0.0).then(Summary::candidate(2, 1.0, 3.0));
        assert_eq!(
            s,
            Summary {
                threshold: 3.0,
                state: 1,
                weight: 5.0
            }
        );
        assert_eq!(s.apply_to_initial(2.0), 1);
    }

    #[test]
    fn chunked_equals_serial_for_every_chunk_count() {
        for (seed, m) in [(2u64, 1usize), (3, 2), (4, 50), (5, 997)] {
            let (a, b) = weights(seed, m);
            for &a0 in &[f64::NEG_INFINITY, -1.0, 0.0, 2.0, f64::INFINITY] {
                let mut expected = vec![0; m];
                serial(&a, &b, a0, &mut expected);
                for &chunks in &[1u64, 2, 3, 7, m as u64 + 5] {
                    let mut got = vec![-1; m];
                    states(&a, &b, a0, TJ_SCAN_PARALLEL, chunks, &mut got).unwrap();
                    assert_eq!(got, expected, "m = {}, a0 = {}, chunks = {}", m, a0, chunks);
                }
            }
        }
    }

    #[test]
    fn serial_accepts_exact_ties() {
        let mut out = [0; 3];
        serial(&[1.0, 1.0, -1.0], &[1.0, 1.0, 0.5], 1.0, &mut out);
        assert_eq!(out, [1, 2, 2]);
        serial(
            &[f64::NEG_INFINITY; 3],
            &[f64::NEG_INFINITY; 3],
            f64::NEG_INFINITY,
            &mut out,
        );
        assert_eq!(out, [1, 2, 3]);
    }
}
