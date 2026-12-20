#![forbid(unsafe_code)]

//! Unified error model for `mugen-core`.

use core::fmt;

use crate::types::PageId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MugenError {
    InvalidConfig(String),
    OutOfCapacity(String),
    CorruptHeader(String),
    CorruptRecord(String),
    ChecksumMismatch { expected: u32, actual: u32 },
    SignatureMismatch(String),
    PageNotFound(PageId),
    InvalidDimension(String),
    PluginFault(String),
    IoError(String),
}

impl fmt::Display for MugenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::OutOfCapacity(msg) => write!(f, "out of capacity: {msg}"),
            Self::CorruptHeader(msg) => write!(f, "corrupt header: {msg}"),
            Self::CorruptRecord(msg) => write!(f, "corrupt record: {msg}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::SignatureMismatch(msg) => write!(f, "signature mismatch: {msg}"),
            Self::PageNotFound(id) => write!(f, "page not found: {id}"),
            Self::InvalidDimension(msg) => write!(f, "invalid dimension: {msg}"),
            Self::PluginFault(msg) => write!(f, "plugin fault: {msg}"),
            Self::IoError(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for MugenError {}

impl From<std::io::Error> for MugenError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}

pub type Result<T> = core::result::Result<T, MugenError>;
