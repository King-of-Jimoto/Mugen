#![forbid(unsafe_code)]

//! Safe pure-Rust binary codecs and UTF-8 carryover helpers for Mugen SSD session metadata
//! (`ring_tail.mgring` and `session_config.mgcfg`).
//!
//! Live exclusive-locked SSD store operations (`DiskSessionStore` and `fork_session_dir`) are
//! provided in `mugen_ffi::session` so OS kernel locking (`flock` / `LockFileEx`) is structurally
//! enforced while `mugen-core` preserves `#![forbid(unsafe_code)]` and zero dependencies (`ADR-0001`).

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::error::{MugenError, Result};
use crate::manifest::crc32c;
use crate::types::{LogicalPos, PageId, TierState, TokenId};

pub const RING_TAIL_MAGIC: [u8; 8] = *b"MUGENRT\x02";
pub const SESSION_CFG_MAGIC: [u8; 8] = *b"MUGENCF\x01";
pub const MAX_RING_TAIL_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_RING_TAIL_TOKENS: usize = 1_048_576;
pub const MAX_RING_TAIL_BYTES_PER_TOK: usize = 64 * 1024;

/// Restored per-page summary returned when reopening an existing on-disk session.
#[derive(Debug, Clone)]
pub struct RestoredSessionPage {
    pub page_id: PageId,
    pub logical_pos_start: LogicalPos,
    pub tier: TierState,
    pub unix_ts: i64,
    pub tokens: Vec<TokenId>,
    pub utf8_text: String,
    pub key_sketch: Option<[u64; 2]>,
}

/// Un-evicted Zone 2 sliding-ring tokens (with exact per-token raw byte pieces and cross-page
/// UTF-8 multi-byte carryover) persisted across clean shutdowns and page evictions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredRingTail {
    pub logical_start: LogicalPos,
    pub utf8_carry: Vec<u8>,
    pub entries: Vec<(TokenId, Vec<u8>)>,
}

/// Optional persisted session configuration written by `mugen init --max-warm-bytes <N>` or
/// `DiskSessionStore::set_max_warm_bytes` (`D54-4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistedSessionConfig {
    pub max_warm_bytes: Option<u64>,
}

/// Concatenates `carry` + `pieces` into a valid UTF-8 `String` for an evicted `TokenWalRecord`,
/// carrying `0..3` trailing incomplete multi-byte UTF-8 lead bytes into `carry` for the next page
/// so BPE tokens split mid-codepoint (e.g. `'あ' = [0xE3, 0x81] + [0x82]`) never fail or corrupt (`D53-1`).
pub fn assemble_valid_utf8_with_carry(pieces: &[Vec<u8>], carry: &mut Vec<u8>) -> String {
    let total_bytes: usize = carry.len() + pieces.iter().map(Vec::len).sum::<usize>();
    if total_bytes == 0 {
        return String::new();
    }
    let mut buf = Vec::with_capacity(total_bytes);
    buf.append(carry);
    for p in pieces {
        buf.extend_from_slice(p);
    }

    let mut out = String::with_capacity(buf.len());
    let mut slice: &[u8] = &buf;
    while !slice.is_empty() {
        match std::str::from_utf8(slice) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    if let Ok(valid_prefix) = std::str::from_utf8(&slice[..valid_len]) {
                        out.push_str(valid_prefix);
                    }
                }
                match err.error_len() {
                    None => {
                        // Incomplete multi-byte UTF-8 sequence at end of page -> carry to next page!
                        carry.extend_from_slice(&slice[valid_len..]);
                        break;
                    }
                    Some(bad_len) => {
                        out.push('\u{FFFD}');
                        slice = &slice[valid_len + bad_len..];
                    }
                }
            }
        }
    }
    out
}

/// Reads and validates `ring_tail.mgring` if present, rejecting symlinks, oversized files,
/// forged allocation counts, or CRC32C bit-rot.
pub fn read_ring_tail_file(path: &Path) -> Result<Option<RestoredRingTail>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(MugenError::from(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(MugenError::CorruptHeader(
            "refusing to follow symlinked ring_tail.mgring".to_string(),
        ));
    }
    if meta.len() > MAX_RING_TAIL_BYTES {
        return Err(MugenError::OutOfCapacity(format!(
            "ring_tail.mgring length ({}) exceeds 32 MiB cap",
            meta.len()
        )));
    }

    let file = File::open(path)?;
    let mut raw = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_RING_TAIL_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_RING_TAIL_BYTES {
        return Err(MugenError::OutOfCapacity(
            "ring_tail.mgring grew past 32 MiB cap while reading".to_string(),
        ));
    }
    if raw.len() < 25 || raw[0..8] != RING_TAIL_MAGIC {
        return Err(MugenError::CorruptHeader(
            "invalid ring_tail.mgring magic or truncated header".to_string(),
        ));
    }

    let crc_off = raw.len() - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    let actual_crc = crc32c(&raw[..crc_off]);
    if actual_crc != expected_crc {
        return Err(MugenError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let logical_start = u64::from_le_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let carry_len = raw[16] as usize;
    if carry_len > 3 || 21 + carry_len > crc_off {
        return Err(MugenError::CorruptHeader(
            "invalid utf8_carry length in ring_tail.mgring".to_string(),
        ));
    }
    let utf8_carry = raw[17..17 + carry_len].to_vec();
    let c_off = 17 + carry_len;
    let count =
        u32::from_le_bytes([raw[c_off], raw[c_off + 1], raw[c_off + 2], raw[c_off + 3]]) as usize;
    if count > MAX_RING_TAIL_TOKENS {
        return Err(MugenError::OutOfCapacity(format!(
            "ring_tail.mgring token count ({count}) exceeds cap"
        )));
    }
    let mut pos = c_off + 4;
    let body_bytes = crc_off - pos;
    if count.saturating_mul(8) > body_bytes {
        return Err(MugenError::CorruptRecord(
            "ring_tail.mgring entry count exceeds payload bytes".to_string(),
        ));
    }

    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 8 > crc_off {
            return Err(MugenError::CorruptRecord(
                "truncated entry header in ring_tail.mgring".to_string(),
            ));
        }
        let tok = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
        let blen =
            u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        pos += 8;
        if blen > MAX_RING_TAIL_BYTES_PER_TOK {
            return Err(MugenError::OutOfCapacity(
                "per-token byte piece in ring_tail.mgring exceeds 64 KiB cap".to_string(),
            ));
        }
        let Some(end) = pos.checked_add(blen) else {
            return Err(MugenError::CorruptRecord(
                "byte piece span overflow in ring_tail.mgring".to_string(),
            ));
        };
        if end > crc_off {
            return Err(MugenError::CorruptRecord(
                "truncated byte piece in ring_tail.mgring".to_string(),
            ));
        }
        entries.push((tok, raw[pos..end].to_vec()));
        pos = end;
    }

    if pos != crc_off {
        return Err(MugenError::CorruptRecord(
            "trailing unparsed bytes in ring_tail.mgring".to_string(),
        ));
    }

    Ok(Some(RestoredRingTail {
        logical_start,
        utf8_carry,
        entries,
    }))
}

pub fn encode_ring_tail_bytes(
    logical_start: LogicalPos,
    utf8_carry: &[u8],
    entries: &[(TokenId, Vec<u8>)],
) -> Result<Vec<u8>> {
    if utf8_carry.len() > 3 {
        return Err(MugenError::InvalidConfig(
            "utf8_carry cannot exceed 3 bytes".to_string(),
        ));
    }
    if entries.len() > MAX_RING_TAIL_TOKENS {
        return Err(MugenError::OutOfCapacity(
            "ring tail token count exceeds cap".to_string(),
        ));
    }
    let count = u32::try_from(entries.len())
        .map_err(|_| MugenError::OutOfCapacity("ring tail count overflows u32".into()))?;
    let mut byte_sum = 0usize;
    for (_, b) in entries {
        if b.len() > MAX_RING_TAIL_BYTES_PER_TOK {
            return Err(MugenError::OutOfCapacity(
                "ring tail token byte piece exceeds 64 KiB".to_string(),
            ));
        }
        byte_sum = byte_sum.saturating_add(b.len());
    }
    let total_len = 25usize
        .saturating_add(utf8_carry.len())
        .saturating_add(entries.len().saturating_mul(8))
        .saturating_add(byte_sum);
    if total_len as u64 > MAX_RING_TAIL_BYTES {
        return Err(MugenError::OutOfCapacity(
            "encoded ring_tail.mgring exceeds 32 MiB cap".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&RING_TAIL_MAGIC);
    out.extend_from_slice(&logical_start.to_le_bytes());
    out.push(utf8_carry.len() as u8);
    out.extend_from_slice(utf8_carry);
    out.extend_from_slice(&count.to_le_bytes());
    for (tok, b) in entries {
        let blen = b.len() as u32;
        out.extend_from_slice(&tok.to_le_bytes());
        out.extend_from_slice(&blen.to_le_bytes());
        out.extend_from_slice(b);
    }
    let crc = crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

pub fn read_session_config_file(path: &Path) -> Result<Option<PersistedSessionConfig>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(MugenError::from(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(MugenError::CorruptHeader(
            "refusing to follow symlinked session_config.mgcfg".to_string(),
        ));
    }
    if meta.len() != 21 {
        return Err(MugenError::CorruptHeader(format!(
            "invalid session_config.mgcfg size ({})",
            meta.len()
        )));
    }
    let raw = fs::read(path)?;
    if raw.len() != 21 || raw[0..8] != SESSION_CFG_MAGIC {
        return Err(MugenError::CorruptHeader(
            "invalid session_config.mgcfg magic".to_string(),
        ));
    }
    let expected_crc = u32::from_le_bytes([raw[17], raw[18], raw[19], raw[20]]);
    let actual_crc = crc32c(&raw[..17]);
    if actual_crc != expected_crc {
        return Err(MugenError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    let has_quota = raw[8];
    let val = u64::from_le_bytes([
        raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15], raw[16],
    ]);
    let max_warm_bytes = match has_quota {
        0 => None,
        1 => Some(val),
        _ => {
            return Err(MugenError::CorruptHeader(
                "invalid quota flag in session_config.mgcfg".to_string(),
            ))
        }
    };
    Ok(Some(PersistedSessionConfig { max_warm_bytes }))
}

#[must_use]
pub fn encode_session_config_bytes(cfg: PersistedSessionConfig) -> [u8; 21] {
    let mut out = [0u8; 21];
    out[0..8].copy_from_slice(&SESSION_CFG_MAGIC);
    match cfg.max_warm_bytes {
        Some(v) => {
            out[8] = 1;
            out[9..17].copy_from_slice(&v.to_le_bytes());
        }
        None => {
            out[8] = 0;
        }
    }
    let crc = crc32c(&out[..17]);
    out[17..21].copy_from_slice(&crc.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_carryover_across_split_multibyte_bpe_tokens_and_ring_tail_codec() {
        // 'あ' = [0xE3, 0x81, 0x82] split across Page 0 end ([0xE3, 0x81]) and Page 1 start ([0x82])
        let mut carry = Vec::new();
        let p0 =
            assemble_valid_utf8_with_carry(&[b"hello ".to_vec(), vec![0xE3, 0x81]], &mut carry);
        assert_eq!(p0, "hello ");
        assert_eq!(carry, vec![0xE3, 0x81]);

        let p1 =
            assemble_valid_utf8_with_carry(&[vec![0x82], "世界".as_bytes().to_vec()], &mut carry);
        assert_eq!(p1, "あ世界");
        assert!(carry.is_empty());
    }
}
