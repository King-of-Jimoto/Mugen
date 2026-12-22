#![forbid(unsafe_code)]

//! `mugen-core`: Zero-dependency safe Rust core for the Mugen virtual KV & context paging engine.

pub mod allocator;
pub mod config;
pub mod error;
pub mod eval;
pub mod hierarchical;
pub mod key_sketch;
pub mod manifest;
pub mod packer;
pub mod quant;
pub mod rollup_cow;
pub mod rope;
pub mod selector;
pub mod selector_checkpoint;
pub mod session;
pub mod shift;
pub mod storage;
pub mod tier_gc;
pub mod types;
