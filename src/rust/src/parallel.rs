//! Scoped worker threads over contiguous chunks (spec section 11).
//!
//! Work is split into contiguous chunks, one per thread, and every result is
//! written to a fixed place, so outputs never depend on the thread count.

use std::thread;

use crate::error::{Error, Result};

/// Ceiling on worker threads. Any `n_threads` is valid input, and the spec
/// lets engines use fewer threads than requested.
const MAX_THREADS: usize = 256;

/// Threads to use for `items` independent work items: `n_threads` with 0
/// meaning 1, never more than `items` or [`MAX_THREADS`], and at least 1.
pub fn thread_count(n_threads: u64, items: usize) -> usize {
    let requested = usize::try_from(n_threads).unwrap_or(usize::MAX);
    requested.clamp(1, items.clamp(1, MAX_THREADS))
}

/// Lengths of `parts` contiguous chunks covering `total` items. Sizes differ
/// by at most one and earlier chunks take the larger sizes (spec section 9.4).
pub fn chunk_lengths(total: usize, parts: usize) -> Vec<usize> {
    let (base, extra) = (total / parts, total % parts);
    (0..parts).map(|k| base + usize::from(k < extra)).collect()
}

/// Splits `slice` into consecutive pieces of `lengths[k] * unit` elements.
pub fn split_mut<'a, T>(
    mut slice: &'a mut [T],
    lengths: &[usize],
    unit: usize,
) -> Vec<&'a mut [T]> {
    let mut pieces = Vec::with_capacity(lengths.len());
    for &len in lengths {
        let (head, tail) = slice.split_at_mut(len * unit);
        pieces.push(head);
        slice = tail;
    }
    pieces
}

/// Shared counterpart of [`split_mut`].
pub fn split<'a, T>(mut slice: &'a [T], lengths: &[usize], unit: usize) -> Vec<&'a [T]> {
    let mut pieces = Vec::with_capacity(lengths.len());
    for &len in lengths {
        let (head, tail) = slice.split_at(len * unit);
        pieces.push(head);
        slice = tail;
    }
    pieces
}

/// Runs `work` on every part, one scoped thread per part (inline when there
/// is a single part), and returns the first error in part order. Spawn
/// failures and panicking workers become `TJ_E_INTERNAL` errors.
pub fn run<T, F>(parts: Vec<T>, work: F) -> Result<()>
where
    T: Send,
    F: Fn(T) -> Result<()> + Sync,
{
    if parts.len() <= 1 {
        return parts.into_iter().try_for_each(&work);
    }
    let work = &work;
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(parts.len());
        for part in parts {
            let handle = thread::Builder::new()
                .spawn_scoped(scope, move || work(part))
                .map_err(|e| Error::internal(format!("thread: cannot start a worker: {}", e)))?;
            handles.push(handle);
        }
        // Join every worker before reporting, so the first error is chosen in part order.
        let results: Vec<Result<()>> = handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(Error::internal(
                        "panic: a worker thread panicked".to_string(),
                    ))
                })
            })
            .collect();
        results.into_iter().collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::TJ_E_INTERNAL;

    #[test]
    fn thread_count_is_clamped() {
        assert_eq!(thread_count(0, 10), 1);
        assert_eq!(thread_count(4, 10), 4);
        assert_eq!(thread_count(40, 10), 10);
        assert_eq!(thread_count(u64::MAX, usize::MAX), MAX_THREADS);
        assert_eq!(thread_count(8, 0), 1);
    }

    #[test]
    fn chunks_cover_and_balance() {
        assert_eq!(chunk_lengths(10, 3), vec![4, 3, 3]);
        assert_eq!(chunk_lengths(2, 2), vec![1, 1]);
        let mut v: Vec<u32> = (0..10).collect();
        let pieces = split_mut(&mut v, &[2, 3], 2);
        assert_eq!(pieces[0], &[0, 1, 2, 3]);
        assert_eq!(pieces[1], &[4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn run_reports_first_error_in_part_order() {
        let err = run(vec![0, 1, 2, 3], |k| {
            if k >= 2 {
                Err(Error::internal(format!("alloc: part {}", k)))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(err.message, "alloc: part 2");
        assert_eq!(err.status, TJ_E_INTERNAL);
        assert!(run(vec![5], |_| Ok(())).is_ok());
    }
}
