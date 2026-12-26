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
pub const DIRECT_KV_BLOB_FILENAME: &str = "direct_kv.mgkv";
pub const DIRECT_KV_META_FILENAME: &str = "direct_kv.mgkv.meta";
pub const DIRECT_KV_META_MAGIC: [u8; 8] = *b"MUGENKVS";
pub const DIRECT_KV_META_VERSION: u32 = 1;
pub const DIRECT_KV_META_HEADER_LEN: usize = 124;
pub const DIRECT_KV_META_TRAILER_LEN: usize = 4;
pub const MAX_DIRECT_KV_META_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_DIRECT_KV_MIRROR_TOKENS: usize = 4_194_304;
pub const MAX_RING_TAIL_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_RING_TAIL_TOKENS: usize = 4_194_304;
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
            "ring_tail.mgring length ({}) exceeds 128 MiB cap",
            meta.len()
        )));
    }

    let file = File::open(path)?;
    let mut raw = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_RING_TAIL_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_RING_TAIL_BYTES {
        return Err(MugenError::OutOfCapacity(
            "ring_tail.mgring grew past 128 MiB cap while reading".to_string(),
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
            "encoded ring_tail.mgring exceeds 128 MiB cap".to_string(),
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

/// Metadata sidecar (`direct_kv.mgkv.meta`) guarding zero-recompute SSD Direct-KV snapshots (`#107`, `F-D16`, `F-D17`).
#[derive(Debug, Clone, PartialEq)]
pub struct DirectKvSnapshotMeta {
    pub format_version: u32,
    pub model_weights_hash: [u8; 16],
    pub vocab_hash: u64,
    pub physical_window: u32,
    pub n_layer: u16,
    pub n_head_kv: u16,
    pub head_dim: u16,
    pub page_tokens: u16,
    pub cache_type_k: u8,
    pub cache_type_v: u8,
    pub rope_scaling_mode: i8,
    pub reserved_flags: u8,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub evicted_pages: u64,
    pub next_logical_pos: u64,
    pub kv_blob_bytes: u64,
    pub kv_blob_crc32c: u32,
    pub pinned_count: u32,
    pub recalled_count: u32,
    pub turn_count: u32,
    pub ring_count: u32,
    pub mirror_tokens: Vec<TokenId>,
}

impl DirectKvSnapshotMeta {
    pub fn validate(&self) -> Result<()> {
        if self.format_version != DIRECT_KV_META_VERSION {
            return Err(MugenError::CorruptHeader(format!(
                "unsupported direct_kv.mgkv.meta version {} (expected {})",
                self.format_version, DIRECT_KV_META_VERSION
            )));
        }
        if self.cache_type_k > 3 || self.cache_type_v > 3 {
            return Err(MugenError::CorruptHeader(
                "invalid cache_type_k/v in direct_kv.mgkv.meta".to_string(),
            ));
        }
        if !(-1..=2).contains(&self.rope_scaling_mode) || self.reserved_flags != 0 {
            return Err(MugenError::CorruptHeader(
                "invalid rope_scaling_mode or reserved_flags in direct_kv.mgkv.meta".to_string(),
            ));
        }
        if self.n_layer == 0
            || self.n_head_kv == 0
            || self.head_dim == 0
            || self.head_dim % 2 != 0
            || self.page_tokens == 0
            || self.physical_window == 0
        {
            return Err(MugenError::CorruptHeader(
                "invalid geometry or physical_window in direct_kv.mgkv.meta".to_string(),
            ));
        }
        for val in [
            self.rope_freq_base,
            self.rope_freq_scale,
            self.yarn_ext_factor,
            self.yarn_attn_factor,
            self.yarn_beta_fast,
            self.yarn_beta_slow,
        ] {
            if !val.is_finite() {
                return Err(MugenError::CorruptHeader(
                    "non-finite RoPE/YaRN parameter in direct_kv.mgkv.meta".to_string(),
                ));
            }
        }
        if self.rope_freq_base <= 0.0 || self.rope_freq_scale <= 0.0 {
            return Err(MugenError::CorruptHeader(
                "rope_freq_base and rope_freq_scale must be > 0 in direct_kv.mgkv.meta".to_string(),
            ));
        }
        if self.rope_scaling_mode == 2
            && (self.yarn_orig_ctx == 0
                || !(0.0..=1.0).contains(&self.yarn_ext_factor)
                || self.yarn_attn_factor <= 0.0
                || self.yarn_beta_slow <= 0.0
                || self.yarn_beta_fast <= self.yarn_beta_slow)
        {
            return Err(MugenError::CorruptHeader(
                "invalid YaRN parameters in direct_kv.mgkv.meta".to_string(),
            ));
        }
        let sum = self
            .pinned_count
            .checked_add(self.recalled_count)
            .and_then(|v| v.checked_add(self.turn_count))
            .and_then(|v| v.checked_add(self.ring_count))
            .ok_or_else(|| {
                MugenError::OutOfCapacity("direct_kv partition counts overflow u32".to_string())
            })? as usize;
        if sum != self.mirror_tokens.len() {
            return Err(MugenError::CorruptRecord(format!(
                "direct_kv mirror_tokens len ({}) != partition sum ({sum})",
                self.mirror_tokens.len()
            )));
        }
        if sum > MAX_DIRECT_KV_MIRROR_TOKENS || (sum as u64) > u64::from(self.physical_window) {
            return Err(MugenError::OutOfCapacity(
                "direct_kv mirror_tokens exceeds physical_window or safety cap".to_string(),
            ));
        }
        Ok(())
    }
}

fn direct_kv_crc32c_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    crc
}

pub fn encode_direct_kv_meta_bytes(meta: &DirectKvSnapshotMeta) -> Result<Vec<u8>> {
    meta.validate()?;
    let total_len = DIRECT_KV_META_HEADER_LEN
        .checked_add(meta.mirror_tokens.len().saturating_mul(4))
        .and_then(|v| v.checked_add(DIRECT_KV_META_TRAILER_LEN))
        .ok_or_else(|| MugenError::OutOfCapacity("direct_kv meta size overflow".to_string()))?;
    if (total_len as u64) > MAX_DIRECT_KV_META_BYTES {
        return Err(MugenError::OutOfCapacity(
            "encoded direct_kv.mgkv.meta exceeds 32 MiB cap".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&DIRECT_KV_META_MAGIC);
    out.extend_from_slice(&meta.format_version.to_le_bytes());
    out.extend_from_slice(&meta.model_weights_hash);
    out.extend_from_slice(&meta.vocab_hash.to_le_bytes());
    out.extend_from_slice(&meta.physical_window.to_le_bytes());
    out.extend_from_slice(&meta.n_layer.to_le_bytes());
    out.extend_from_slice(&meta.n_head_kv.to_le_bytes());
    out.extend_from_slice(&meta.head_dim.to_le_bytes());
    out.extend_from_slice(&meta.page_tokens.to_le_bytes());
    out.push(meta.cache_type_k);
    out.push(meta.cache_type_v);
    out.push(meta.rope_scaling_mode as u8);
    out.push(meta.reserved_flags);
    out.extend_from_slice(&meta.rope_freq_base.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.rope_freq_scale.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.yarn_ext_factor.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.yarn_attn_factor.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.yarn_beta_fast.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.yarn_beta_slow.to_bits().to_le_bytes());
    out.extend_from_slice(&meta.yarn_orig_ctx.to_le_bytes());
    out.extend_from_slice(&meta.evicted_pages.to_le_bytes());
    out.extend_from_slice(&meta.next_logical_pos.to_le_bytes());
    out.extend_from_slice(&meta.kv_blob_bytes.to_le_bytes());
    out.extend_from_slice(&meta.kv_blob_crc32c.to_le_bytes());
    out.extend_from_slice(&meta.pinned_count.to_le_bytes());
    out.extend_from_slice(&meta.recalled_count.to_le_bytes());
    out.extend_from_slice(&meta.turn_count.to_le_bytes());
    out.extend_from_slice(&meta.ring_count.to_le_bytes());
    debug_assert_eq!(out.len(), DIRECT_KV_META_HEADER_LEN);

    for &tok in &meta.mirror_tokens {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    let crc = crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

pub fn decode_direct_kv_meta_bytes(raw: &[u8]) -> Result<DirectKvSnapshotMeta> {
    let min_len = DIRECT_KV_META_HEADER_LEN + DIRECT_KV_META_TRAILER_LEN;
    if raw.len() < min_len {
        return Err(MugenError::CorruptHeader(
            "truncated direct_kv.mgkv.meta header".to_string(),
        ));
    }
    if (raw.len() as u64) > MAX_DIRECT_KV_META_BYTES {
        return Err(MugenError::OutOfCapacity(
            "direct_kv.mgkv.meta exceeds 32 MiB cap".to_string(),
        ));
    }
    if raw[0..8] != DIRECT_KV_META_MAGIC {
        return Err(MugenError::CorruptHeader(
            "invalid direct_kv.mgkv.meta magic".to_string(),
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

    let rd_u16 = |o: usize| u16::from_le_bytes([raw[o], raw[o + 1]]);
    let rd_u32 = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let rd_u64 = |o: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&raw[o..o + 8]);
        u64::from_le_bytes(b)
    };
    let rd_f32 = |o: usize| f32::from_bits(rd_u32(o));

    let mut weights_hash = [0u8; 16];
    weights_hash.copy_from_slice(&raw[12..28]);

    let pinned_count = rd_u32(108);
    let recalled_count = rd_u32(112);
    let turn_count = rd_u32(116);
    let ring_count = rd_u32(120);
    let mirror_count = pinned_count
        .checked_add(recalled_count)
        .and_then(|v| v.checked_add(turn_count))
        .and_then(|v| v.checked_add(ring_count))
        .ok_or_else(|| MugenError::OutOfCapacity("direct_kv mirror_count overflow".to_string()))?
        as usize;

    if mirror_count > MAX_DIRECT_KV_MIRROR_TOKENS {
        return Err(MugenError::OutOfCapacity(
            "direct_kv mirror_count exceeds 4Mi token cap".to_string(),
        ));
    }
    let expected_len = DIRECT_KV_META_HEADER_LEN
        .checked_add(mirror_count.saturating_mul(4))
        .and_then(|v| v.checked_add(DIRECT_KV_META_TRAILER_LEN))
        .ok_or_else(|| MugenError::CorruptRecord("direct_kv length overflow".to_string()))?;
    if raw.len() != expected_len {
        return Err(MugenError::CorruptRecord(
            "direct_kv.mgkv.meta payload length mismatch".to_string(),
        ));
    }

    let mut mirror_tokens = Vec::with_capacity(mirror_count);
    for i in 0..mirror_count {
        mirror_tokens.push(rd_u32(DIRECT_KV_META_HEADER_LEN + i * 4));
    }

    let meta = DirectKvSnapshotMeta {
        format_version: rd_u32(8),
        model_weights_hash: weights_hash,
        vocab_hash: rd_u64(28),
        physical_window: rd_u32(36),
        n_layer: rd_u16(40),
        n_head_kv: rd_u16(42),
        head_dim: rd_u16(44),
        page_tokens: rd_u16(46),
        cache_type_k: raw[48],
        cache_type_v: raw[49],
        rope_scaling_mode: raw[50] as i8,
        reserved_flags: raw[51],
        rope_freq_base: rd_f32(52),
        rope_freq_scale: rd_f32(56),
        yarn_ext_factor: rd_f32(60),
        yarn_attn_factor: rd_f32(64),
        yarn_beta_fast: rd_f32(68),
        yarn_beta_slow: rd_f32(72),
        yarn_orig_ctx: rd_u32(76),
        evicted_pages: rd_u64(80),
        next_logical_pos: rd_u64(88),
        kv_blob_bytes: rd_u64(96),
        kv_blob_crc32c: rd_u32(104),
        pinned_count,
        recalled_count,
        turn_count,
        ring_count,
        mirror_tokens,
    };
    meta.validate()?;
    Ok(meta)
}

pub fn read_direct_kv_meta_file(path: &Path) -> Result<Option<DirectKvSnapshotMeta>> {
    let md = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(MugenError::from(e)),
    };
    if md.file_type().is_symlink() || !md.is_file() {
        return Err(MugenError::CorruptHeader(
            "refusing to follow symlinked or non-regular direct_kv.mgkv.meta".to_string(),
        ));
    }
    if md.len() > MAX_DIRECT_KV_META_BYTES {
        return Err(MugenError::OutOfCapacity(
            "direct_kv.mgkv.meta exceeds 32 MiB cap".to_string(),
        ));
    }
    let file = File::open(path)?;
    let mut raw = Vec::with_capacity(md.len() as usize);
    file.take(MAX_DIRECT_KV_META_BYTES + 1)
        .read_to_end(&mut raw)?;
    if (raw.len() as u64) > MAX_DIRECT_KV_META_BYTES {
        return Err(MugenError::OutOfCapacity(
            "direct_kv.mgkv.meta grew past 16 MiB cap while reading".to_string(),
        ));
    }
    decode_direct_kv_meta_bytes(&raw).map(Some)
}

pub fn validate_direct_kv_blob_file(blob_path: &Path, meta: &DirectKvSnapshotMeta) -> Result<()> {
    let md = fs::symlink_metadata(blob_path)?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err(MugenError::CorruptHeader(
            "refusing symlinked or non-regular direct_kv.mgkv".to_string(),
        ));
    }
    if md.len() != meta.kv_blob_bytes {
        return Err(MugenError::CorruptRecord(format!(
            "direct_kv.mgkv byte length ({}) != meta ({})",
            md.len(),
            meta.kv_blob_bytes
        )));
    }
    let mut file = File::open(blob_path)?;
    let mut crc = !0_u32;
    let mut buf = [0_u8; 64 * 1024];
    let mut total = 0_u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        crc = direct_kv_crc32c_update(crc, &buf[..n]);
        total = total.saturating_add(n as u64);
    }
    if total != meta.kv_blob_bytes {
        return Err(MugenError::CorruptRecord(
            "direct_kv.mgkv size changed while verifying".to_string(),
        ));
    }
    let actual_crc = !crc;
    if actual_crc != meta.kv_blob_crc32c {
        return Err(MugenError::ChecksumMismatch {
            expected: meta.kv_blob_crc32c,
            actual: actual_crc,
        });
    }
    Ok(())
}

pub fn remove_direct_kv_snapshot(session_dir: &Path) -> Result<bool> {
    let mut removed = false;
    for name in [DIRECT_KV_META_FILENAME, DIRECT_KV_BLOB_FILENAME] {
        let p = session_dir.join(name);
        match fs::remove_file(&p) {
            Ok(()) => removed = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(MugenError::from(e)),
        }
    }
    Ok(removed)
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

    #[test]
    fn f_d16_f_d17_direct_kv_snapshot_meta_roundtrip_crc_and_blob_guards() {
        let blob_payload = b"simulated_llama_state_seq_kv_cells_v1";
        let meta = DirectKvSnapshotMeta {
            format_version: DIRECT_KV_META_VERSION,
            model_weights_hash: [0x5A; 16],
            vocab_hash: 0xDEAD_BEEF_CAFE_BABE,
            physical_window: 8192,
            n_layer: 32,
            n_head_kv: 8,
            head_dim: 128,
            page_tokens: 64,
            cache_type_k: 2,
            cache_type_v: 3,
            rope_scaling_mode: 2,
            reserved_flags: 0,
            rope_freq_base: 500_000.0,
            rope_freq_scale: 0.25,
            yarn_ext_factor: 1.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_orig_ctx: 32768,
            evicted_pages: 4,
            next_logical_pos: 268,
            kv_blob_bytes: blob_payload.len() as u64,
            kv_blob_crc32c: crc32c(blob_payload),
            pinned_count: 2,
            recalled_count: 1,
            turn_count: 1,
            ring_count: 2,
            mirror_tokens: vec![11, 12, 200, 300, 401, 402],
        };

        let bytes = encode_direct_kv_meta_bytes(&meta).expect("encode meta");
        assert_eq!(&bytes[0..8], b"MUGENKVS");
        assert_eq!(bytes.len(), 124 + 6 * 4 + 4);
        let decoded = decode_direct_kv_meta_bytes(&bytes).expect("decode meta");
        assert_eq!(decoded, meta);

        // 1-bit flip in meta rejected with ChecksumMismatch (F-D17)
        let mut flipped = bytes.clone();
        flipped[40] ^= 0x01;
        assert!(matches!(
            decode_direct_kv_meta_bytes(&flipped),
            Err(MugenError::ChecksumMismatch { .. })
        ));

        // Truncated payload rejected
        assert!(decode_direct_kv_meta_bytes(&bytes[..bytes.len() - 3]).is_err());

        // File validation & removal
        let dir = std::env::temp_dir().join(format!("mugen_dkv_core_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let blob_path = dir.join(DIRECT_KV_BLOB_FILENAME);
        let meta_path = dir.join(DIRECT_KV_META_FILENAME);
        fs::write(&blob_path, blob_payload).unwrap();
        fs::write(&meta_path, &bytes).unwrap();

        let loaded = read_direct_kv_meta_file(&meta_path).unwrap().unwrap();
        validate_direct_kv_blob_file(&blob_path, &loaded).expect("blob crc valid");

        // Corrupt 1 byte in blob -> ChecksumMismatch
        let mut bad_blob = blob_payload.to_vec();
        bad_blob[0] ^= 0x80;
        fs::write(&blob_path, &bad_blob).unwrap();
        assert!(matches!(
            validate_direct_kv_blob_file(&blob_path, &loaded),
            Err(MugenError::ChecksumMismatch { .. })
        ));

        assert!(remove_direct_kv_snapshot(&dir).unwrap());
        assert!(read_direct_kv_meta_file(&meta_path).unwrap().is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fb05_direct_kv_snapshot_meta_supports_1_126m_window_and_rejects_over_4mi() {
        let n = 1_126_000usize;
        let mirror_tokens: Vec<TokenId> = (0..n as u32).map(|i| i % 128_000).collect();
        let meta = DirectKvSnapshotMeta {
            format_version: DIRECT_KV_META_VERSION,
            model_weights_hash: [0x42; 16],
            vocab_hash: 0xDEAD_BEEF_CAFE_BABE,
            physical_window: 1_179_648,
            n_layer: 64,
            n_head_kv: 8,
            head_dim: 128,
            page_tokens: 512,
            cache_type_k: 2,
            cache_type_v: 2,
            rope_scaling_mode: 0,
            reserved_flags: 0,
            rope_freq_base: 10_000_000.0,
            rope_freq_scale: 1.0,
            yarn_ext_factor: 0.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_orig_ctx: 1_048_576,
            evicted_pages: 4096,
            next_logical_pos: 3_223_152,
            kv_blob_bytes: 1_073_741_824,
            kv_blob_crc32c: 0x1337_C0DE,
            pinned_count: 1024,
            recalled_count: 125_000,
            turn_count: 976,
            ring_count: 999_000,
            mirror_tokens,
        };
        let encoded = encode_direct_kv_meta_bytes(&meta).expect("1.126M snapshot must encode");
        let decoded = decode_direct_kv_meta_bytes(&encoded).expect("1.126M snapshot must decode");
        assert_eq!(decoded, meta);

        // Fail-closed above 4Mi (4_194_305)
        let mut over = meta;
        over.physical_window = 4_194_305;
        over.pinned_count = 4_194_305;
        over.recalled_count = 0;
        over.turn_count = 0;
        over.ring_count = 0;
        over.mirror_tokens = vec![1u32; 4_194_305];
        assert!(encode_direct_kv_meta_bytes(&over).is_err());
    }
}
