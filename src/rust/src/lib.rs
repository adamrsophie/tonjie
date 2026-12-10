//! `tonjie-rs`: the Rust compute engine of tonjie, implementing tonjie spec v1
//! (`spec/spec-v1.md`) behind the C ABI of `src/tonjie_abi.h`.
//!
//! The engine finds the posterior mode of a penalized spline model by Newton
//! iteration, draws candidates from a defensive Student t mixture centered
//! there, and runs independence Metropolis Hastings either serially or as a
//! parallel prefix scan that reproduces the serial states exactly.
//!
//! Callers use [`ffi::tj_engine_rust`], which returns the function table.
//! [`abi`] mirrors the header types, and [`rng`] exposes the Philox streams.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod abi;
pub mod ffi;
pub mod rng;

mod error;
mod fit;
mod fpenv;
mod imh;
mod linalg;
mod model;
mod newton;
mod parallel;
mod proposal;

#[cfg(test)]
mod fixture;
