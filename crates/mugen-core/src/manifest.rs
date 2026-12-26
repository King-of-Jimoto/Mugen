#![forbid(unsafe_code)]

//! Phase 2-1 & 2-2: 64-byte `MugenModelSignature`, `manifest.mgidx` directory,
//! and pure-Rust Slice-by-8 CRC32C (Castagnoli).

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{MugenError, Result};
use crate::types::{
    LogicalPos, ModelGeometry, PageId, QuantType, RopeStyle, TierState, MUGEN_MAGIC,
};

const CRC32C_POLY: u32 = 0x82F6_3B78;
pub const SIGNATURE_LEN: usize = 64;
pub const DIR_HEADER_LEN: usize = 16;
pub const PAGE_ENTRY_LEN: usize = 64;

/// Signature flag bit 0: `0` = `RopeStyle::NeoXHalfSplit`, `1` = `RopeStyle::InterleavedPairs`.
pub const SIG_FLAG_ROPE_INTERLEAVED: u8 = 0x01;
const SIG_KNOWN_FLAGS_MASK: u8 = SIG_FLAG_ROPE_INTERLEAVED;

pub const DIR_MAGIC: [u8; 4] = *b"MIDX";
pub const DIR_MAGIC_WITH_QUOTA: [u8; 4] = *b"MIDQ";
pub const DIR_MAGIC_WITH_SKETCHES: [u8; 4] = *b"MIDS";
pub const DIR_MAGIC_WITH_QUOTA_AND_SKETCHES: [u8; 4] = *b"MID2";
/// Manifest v3 segmented directory magic (`#125`, `F-B03`, `F-B04`) supporting up to `16,777,216` pages.
pub const DIR_MAGIC_V3: [u8; 4] = *b"MID3";
pub const DIR_V3_HEADER_LEN: usize = 24;
pub const DIR_V3_FLAG_QUOTA: u32 = 1 << 0;
pub const DIR_V3_FLAG_SKETCHES: u32 = 1 << 1;
const DIR_V3_KNOWN_FLAGS_MASK: u32 = DIR_V3_FLAG_QUOTA | DIR_V3_FLAG_SKETCHES;
pub const MANIFEST_V3_SEGMENT_ENTRIES: usize = 65_536;
pub const MANIFEST_V2_MAX_ENTRIES: usize = 2_900_000;
pub const QUOTA_FOOTER_LEN: usize = 8;
pub const SKETCH_TRAILER_MAGIC: [u8; 8] = *b"MGKSKCH1";
pub const SKETCH_TRAILER_HEADER_LEN: usize = 16;
pub const SKETCH_RECORD_LEN: usize = 24;
pub const MAX_PAGE_ENTRIES: usize = 16_777_216;
pub const MAX_MANIFEST_BYTES: usize = 1536 * 1024 * 1024;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

const CRC32C_TABLES: [[u32; 256]; 8] = build_crc32c_tables();

const fn build_crc32c_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
}

/// Computes the CRC32C (Castagnoli) checksum of `data` using Slice-by-8.
#[must_use]
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    let chunks = data.chunks_exact(8);
    let remainder = chunks.remainder();

    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);

        crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }

    for &byte in remainder {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLES[0][idx];
    }

    !crc
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompatibilityVerdict {
    ExactDirectMount,
    FallbackModeBTokenOnly,
    IncompatibleVocab,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MugenModelSignature {
    pub model_weights_hash: [u8; 16],
    pub vocab_hash: u64,
    pub n_layer: u16,
    pub n_head_kv: u16,
    pub head_dim: u16,
    pub page_tokens: u16,
    pub quant_type: QuantType,
    pub flags: u8,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
}

impl MugenModelSignature {
    #[must_use]
    pub fn from_geometry(
        geom: &ModelGeometry,
        model_weights_hash: [u8; 16],
        vocab_hash: u64,
    ) -> Self {
        let flags = match geom.rope_style {
            RopeStyle::NeoXHalfSplit => 0,
            RopeStyle::InterleavedPairs => SIG_FLAG_ROPE_INTERLEAVED,
        };
        Self {
            model_weights_hash,
            vocab_hash,
            n_layer: geom.n_layer,
            n_head_kv: geom.n_head_kv,
            head_dim: geom.head_dim,
            page_tokens: geom.page_tokens,
            quant_type: geom.quant_type,
            flags,
            rope_freq_base: geom.rope_freq_base,
            rope_freq_scale: geom.rope_freq_scale,
        }
    }

    #[must_use]
    pub fn rope_style(&self) -> RopeStyle {
        if (self.flags & SIG_FLAG_ROPE_INTERLEAVED) != 0 {
            RopeStyle::InterleavedPairs
        } else {
            RopeStyle::NeoXHalfSplit
        }
    }

    #[must_use]
    pub fn encode(&self) -> [u8; SIGNATURE_LEN] {
        let mut buf = [0u8; SIGNATURE_LEN];
        buf[0..8].copy_from_slice(&MUGEN_MAGIC);
        buf[8..24].copy_from_slice(&self.model_weights_hash);
        buf[24..32].copy_from_slice(&self.vocab_hash.to_le_bytes());
        buf[32..34].copy_from_slice(&self.n_layer.to_le_bytes());
        buf[34..36].copy_from_slice(&self.n_head_kv.to_le_bytes());
        buf[36..38].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[38..40].copy_from_slice(&self.page_tokens.to_le_bytes());
        buf[40] = self.quant_type as u8;
        buf[41] = self.flags;
        buf[44..48].copy_from_slice(&self.rope_freq_base.to_le_bytes());
        buf[48..52].copy_from_slice(&self.rope_freq_scale.to_le_bytes());
        let header_crc = crc32c(&buf[0..52]);
        buf[52..56].copy_from_slice(&header_crc.to_le_bytes());
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != SIGNATURE_LEN {
            return Err(MugenError::CorruptHeader(format!(
                "expected {SIGNATURE_LEN}-byte signature, got {} bytes",
                bytes.len()
            )));
        }
        if bytes[0..8] != MUGEN_MAGIC {
            return Err(MugenError::CorruptHeader(
                "invalid MUGEN_MAGIC in signature".to_string(),
            ));
        }
        if bytes[56..64] != [0u8; 8] {
            return Err(MugenError::CorruptHeader(
                "non-zero trailing padding in signature".to_string(),
            ));
        }
        let stored_crc = u32::from_le_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]);
        let computed_crc = crc32c(&bytes[0..52]);
        if stored_crc != computed_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }
        let reserved = u16::from_le_bytes([bytes[42], bytes[43]]);
        if reserved != 0 {
            return Err(MugenError::CorruptHeader(format!(
                "non-zero reserved field in signature: {reserved:#06x}"
            )));
        }

        let mut model_weights_hash = [0u8; 16];
        model_weights_hash.copy_from_slice(&bytes[8..24]);
        let vocab_hash = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let n_layer = u16::from_le_bytes([bytes[32], bytes[33]]);
        let n_head_kv = u16::from_le_bytes([bytes[34], bytes[35]]);
        let head_dim = u16::from_le_bytes([bytes[36], bytes[37]]);
        let page_tokens = u16::from_le_bytes([bytes[38], bytes[39]]);
        let quant_type = QuantType::try_from(bytes[40]).map_err(|()| {
            MugenError::CorruptHeader(format!("invalid quant_type tag: {}", bytes[40]))
        })?;
        let flags = bytes[41];
        if (flags & !SIG_KNOWN_FLAGS_MASK) != 0 {
            return Err(MugenError::CorruptHeader(format!(
                "unknown signature flags: {flags:#04x}"
            )));
        }
        let rope_freq_base = f32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
        if !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
            return Err(MugenError::CorruptHeader(format!(
                "invalid rope_freq_base: {rope_freq_base}"
            )));
        }
        let rope_freq_scale = f32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]);
        if !rope_freq_scale.is_finite() || rope_freq_scale <= 0.0 {
            return Err(MugenError::CorruptHeader(format!(
                "invalid rope_freq_scale: {rope_freq_scale}"
            )));
        }

        Ok(Self {
            model_weights_hash,
            vocab_hash,
            n_layer,
            n_head_kv,
            head_dim,
            page_tokens,
            quant_type,
            flags,
            rope_freq_base,
            rope_freq_scale,
        })
    }

    #[must_use]
    pub fn check_compatibility(&self, expected: &Self) -> CompatibilityVerdict {
        if self.vocab_hash != expected.vocab_hash
            || self.page_tokens == 0
            || expected.page_tokens == 0
        {
            return CompatibilityVerdict::IncompatibleVocab;
        }
        let exact_match = self.model_weights_hash == expected.model_weights_hash
            && self.n_layer == expected.n_layer
            && self.n_head_kv == expected.n_head_kv
            && self.head_dim == expected.head_dim
            && self.page_tokens == expected.page_tokens
            && self.quant_type == expected.quant_type
            && self.flags == expected.flags
            && self.rope_freq_base.to_bits() == expected.rope_freq_base.to_bits()
            && self.rope_freq_scale.to_bits() == expected.rope_freq_scale.to_bits();

        if exact_match {
            CompatibilityVerdict::ExactDirectMount
        } else {
            CompatibilityVerdict::FallbackModeBTokenOnly
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageEntry {
    pub page_id: PageId,
    pub logical_pos_start: LogicalPos,
    pub kvpage_offset: u64,
    pub kvpage_len: u32,
    pub tok_offset: u64,
    pub tok_count: u32,
    pub tier: TierState,
    pub unix_ts: i64,
    pub minhash64: u64,
    pub payload_crc32c: u32,
}

impl PageEntry {
    fn encode(&self) -> [u8; PAGE_ENTRY_LEN] {
        let mut buf = [0u8; PAGE_ENTRY_LEN];
        buf[0..8].copy_from_slice(&self.page_id.to_le_bytes());
        buf[8..16].copy_from_slice(&self.logical_pos_start.to_le_bytes());
        buf[16..24].copy_from_slice(&self.kvpage_offset.to_le_bytes());
        buf[24..28].copy_from_slice(&self.kvpage_len.to_le_bytes());
        buf[28..32].copy_from_slice(&self.tok_count.to_le_bytes());
        buf[32..40].copy_from_slice(&self.tok_offset.to_le_bytes());
        buf[40] = self.tier as u8;
        buf[44..48].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[48..56].copy_from_slice(&self.unix_ts.to_le_bytes());
        buf[56..64].copy_from_slice(&self.minhash64.to_le_bytes());
        buf
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != PAGE_ENTRY_LEN {
            return Err(MugenError::CorruptRecord(format!(
                "expected {PAGE_ENTRY_LEN}-byte PageEntry, got {} bytes",
                bytes.len()
            )));
        }
        if bytes[41..44] != [0u8; 3] {
            return Err(MugenError::CorruptRecord(
                "non-zero reserved bytes in PageEntry".to_string(),
            ));
        }
        let page_id = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let logical_pos_start = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let kvpage_offset = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let kvpage_len = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let tok_count = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let tok_offset = u64::from_le_bytes([
            bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
        ]);
        let tier = TierState::try_from(bytes[40])
            .map_err(|()| MugenError::CorruptRecord(format!("invalid tier tag: {}", bytes[40])))?;
        let payload_crc32c = u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]);
        let unix_ts = i64::from_le_bytes([
            bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
        ]);
        let minhash64 = u64::from_le_bytes([
            bytes[56], bytes[57], bytes[58], bytes[59], bytes[60], bytes[61], bytes[62], bytes[63],
        ]);

        Ok(Self {
            page_id,
            logical_pos_start,
            kvpage_offset,
            kvpage_len,
            tok_offset,
            tok_count,
            tier,
            unix_ts,
            minhash64,
            payload_crc32c,
        })
    }
}

/// Creates a unique exclusive (`O_CREAT | O_EXCL`) temporary sibling file in `parent_dir`
/// without following symlinks, inheriting file permissions from `perm_source` (or `target_path`
/// when present) prior to writing any payload bytes.
pub fn open_unique_sibling_temp_inheriting_perms(
    target_path: &Path,
    perm_source: Option<&Path>,
) -> Result<(File, PathBuf)> {
    let parent = resolve_parent_dir(target_path);
    let stem = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("manifest.mgidx");
    let pid = std::process::id();

    let source_perms = perm_source
        .and_then(|p| fs::metadata(p).ok())
        .or_else(|| fs::metadata(target_path).ok())
        .map(|m| m.permissions());

    for attempt in 0..1024u32 {
        let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.tmp.{pid}.{seq}.{attempt}"));
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let mode = source_perms.as_ref().map_or(0o666, |p| p.mode() & 0o777);
            opts.mode(mode);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                if let Some(ref perms) = source_perms {
                    let _ = file.set_permissions(perms.clone());
                }
                return Ok((file, candidate));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(MugenError::from(e)),
        }
    }
    Err(MugenError::IoError(
        "exhausted retries creating exclusive sibling temp file".to_string(),
    ))
}

/// Creates a unique exclusive temporary sibling file in `parent_dir` using `create_new(true)`.
pub fn open_unique_sibling_temp(target_path: &Path) -> Result<(File, PathBuf)> {
    open_unique_sibling_temp_inheriting_perms(target_path, Some(target_path))
}

/// Resolves parent directory of `path`, mapping empty bare-filename parents (`""`) to `"."`.
#[must_use]
pub fn resolve_parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Synchronizes directory metadata after atomic `rename`.
///
/// On Unix platforms, opens the directory handle and calls `sync_all()`, propagating
/// any filesystem error. On Windows (where directory handles cannot be opened via `File::open`),
/// file data durability relies on the preceding `file.sync_all()`.
pub fn sync_parent_dir(target_path: &Path) -> Result<()> {
    let parent = resolve_parent_dir(target_path);
    #[cfg(unix)]
    {
        let dir = File::open(parent)?;
        dir.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let _ = fs::metadata(parent)?;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ManifestIndex {
    sig: MugenModelSignature,
    entries: HashMap<PageId, PageEntry>,
    max_entries_cap: usize,
    persisted_max_warm_bytes: Option<u64>,
    key_sketches: HashMap<PageId, [u64; 2]>,
}

impl ManifestIndex {
    #[must_use]
    pub fn new(sig: MugenModelSignature) -> Self {
        Self {
            sig,
            entries: HashMap::new(),
            max_entries_cap: MAX_PAGE_ENTRIES,
            persisted_max_warm_bytes: None,
            key_sketches: HashMap::new(),
        }
    }

    #[must_use]
    pub fn with_max_entries_cap(sig: MugenModelSignature, max_entries_cap: usize) -> Self {
        Self {
            sig,
            entries: HashMap::new(),
            max_entries_cap: max_entries_cap.min(MAX_PAGE_ENTRIES),
            persisted_max_warm_bytes: None,
            key_sketches: HashMap::new(),
        }
    }

    #[must_use]
    pub fn signature(&self) -> &MugenModelSignature {
        &self.sig
    }

    pub fn set_signature(&mut self, sig: MugenModelSignature) {
        self.sig = sig;
    }

    /// Optional Warm KV quota persisted atomically in the same `manifest.mgidx` commit as page demotions (`D52-R6-1`).
    #[must_use]
    pub fn persisted_max_warm_bytes(&self) -> Option<u64> {
        self.persisted_max_warm_bytes
    }

    pub fn set_persisted_max_warm_bytes(&mut self, quota: Option<u64>) {
        self.persisted_max_warm_bytes = quota;
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn try_upsert(&mut self, entry: PageEntry) -> Result<()> {
        if !self.entries.contains_key(&entry.page_id) && self.entries.len() >= self.max_entries_cap
        {
            return Err(MugenError::OutOfCapacity(format!(
                "manifest entry count would exceed cap {}",
                self.max_entries_cap
            )));
        }
        self.entries.insert(entry.page_id, entry);
        Ok(())
    }

    pub fn upsert(&mut self, entry: PageEntry) {
        self.entries.insert(entry.page_id, entry);
    }

    #[must_use]
    pub fn get(&self, page_id: PageId) -> Option<&PageEntry> {
        self.entries.get(&page_id)
    }

    pub fn get_mut(&mut self, page_id: PageId) -> Option<&mut PageEntry> {
        self.entries.get_mut(&page_id)
    }

    #[must_use]
    pub fn entries(&self) -> Vec<&PageEntry> {
        let mut list: Vec<&PageEntry> = self.entries.values().collect();
        list.sort_by_key(|e| e.page_id);
        list
    }

    /// Sets or updates a 128-bit Pre-RoPE Key SimHash sketch for `page_id` (`#73`).
    /// Passing `[0, 0]` removes any existing sketch. Only sketches whose `page_id`
    /// is present in `self.entries` are retained/persisted.
    pub fn set_key_sketch(&mut self, page_id: PageId, sketch: [u64; 2]) {
        if sketch == [0, 0] {
            self.key_sketches.remove(&page_id);
        } else if self.entries.contains_key(&page_id) {
            self.key_sketches.insert(page_id, sketch);
        }
    }

    pub fn remove_key_sketch(&mut self, page_id: PageId) {
        self.key_sketches.remove(&page_id);
    }

    #[must_use]
    pub fn get_key_sketch(&self, page_id: PageId) -> Option<[u64; 2]> {
        self.key_sketches.get(&page_id).copied()
    }

    #[must_use]
    pub fn key_sketches(&self) -> &HashMap<PageId, [u64; 2]> {
        &self.key_sketches
    }

    #[must_use]
    pub fn key_sketch_count(&self) -> usize {
        self.key_sketches
            .iter()
            .filter(|(&pid, &sk)| sk != [0, 0] && self.entries.contains_key(&pid))
            .count()
    }

    /// Checked serializer enforcing `MAX_PAGE_ENTRIES` so any written manifest
    /// is guaranteed to be decodable by `from_bytes` / `read_from_path`.
    /// Serializes using Manifest v3 (`MID3`) segmented format (`#125`, `F-B03`), supporting up to
    /// `MAX_PAGE_ENTRIES = 16,777,216` pages with per-segment CRC32C trailers for streaming verification.
    pub fn try_to_bytes_v3(&self) -> Result<Vec<u8>> {
        if self.entries.len() > self.max_entries_cap || self.entries.len() > MAX_PAGE_ENTRIES {
            return Err(MugenError::OutOfCapacity(format!(
                "manifest entry count ({}) exceeds maximum serializable limit ({})",
                self.entries.len(),
                self.max_entries_cap.min(MAX_PAGE_ENTRIES)
            )));
        }

        let sorted = self.entries();
        let entry_count = u32::try_from(sorted.len())
            .map_err(|_| MugenError::OutOfCapacity("manifest entry count exceeds u32".into()))?;
        let segment_count = if sorted.is_empty() {
            1usize
        } else {
            sorted.len().div_ceil(MANIFEST_V3_SEGMENT_ENTRIES)
        };
        let segment_count_u32 = u32::try_from(segment_count).map_err(|_| {
            MugenError::OutOfCapacity("manifest v3 segment count exceeds u32".into())
        })?;

        let mut sorted_sketches: Vec<(PageId, [u64; 2])> = self
            .key_sketches
            .iter()
            .filter_map(|(&pid, &sk)| {
                if sk != [0, 0] && self.entries.contains_key(&pid) {
                    Some((pid, sk))
                } else {
                    None
                }
            })
            .collect();
        sorted_sketches.sort_unstable_by_key(|&(pid, _)| pid);

        let has_quota = self.persisted_max_warm_bytes.is_some();
        let has_sketches = !sorted_sketches.is_empty();
        let mut flags = 0u32;
        if has_quota {
            flags |= DIR_V3_FLAG_QUOTA;
        }
        if has_sketches {
            flags |= DIR_V3_FLAG_SKETCHES;
        }

        let table_len = sorted
            .len()
            .checked_mul(PAGE_ENTRY_LEN)
            .ok_or_else(|| MugenError::OutOfCapacity("manifest v3 table size overflow".into()))?;
        let seg_overhead = segment_count.checked_mul(8).ok_or_else(|| {
            MugenError::OutOfCapacity("manifest v3 segment overhead overflow".into())
        })?;
        let extra_len = if has_quota { QUOTA_FOOTER_LEN } else { 0 };
        let sketch_trailer_len = if has_sketches {
            sorted_sketches
                .len()
                .checked_mul(SKETCH_RECORD_LEN)
                .and_then(|n| n.checked_add(SKETCH_TRAILER_HEADER_LEN))
                .ok_or_else(|| MugenError::OutOfCapacity("sketch trailer size overflow".into()))?
        } else {
            0
        };

        let total_len = SIGNATURE_LEN
            .checked_add(DIR_V3_HEADER_LEN)
            .and_then(|v| v.checked_add(table_len))
            .and_then(|v| v.checked_add(seg_overhead))
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(sketch_trailer_len))
            .ok_or_else(|| MugenError::OutOfCapacity("manifest v3 total size overflow".into()))?;
        if total_len > MAX_MANIFEST_BYTES {
            return Err(MugenError::OutOfCapacity(
                "manifest v3 total size exceeds MAX_MANIFEST_BYTES".into(),
            ));
        }

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&self.sig.encode());
        out.extend_from_slice(&[0u8; DIR_V3_HEADER_LEN]);

        let payload_start = out.len();
        if sorted.is_empty() {
            out.extend_from_slice(&0u32.to_le_bytes());
            let seg_crc = crc32c(&0u32.to_le_bytes());
            out.extend_from_slice(&seg_crc.to_le_bytes());
        } else {
            for seg in sorted.chunks(MANIFEST_V3_SEGMENT_ENTRIES) {
                let seg_start = out.len();
                let seg_cnt = seg.len() as u32;
                out.extend_from_slice(&seg_cnt.to_le_bytes());
                for entry in seg {
                    out.extend_from_slice(&entry.encode());
                }
                let seg_crc = crc32c(&out[seg_start..]);
                out.extend_from_slice(&seg_crc.to_le_bytes());
            }
        }
        if let Some(quota) = self.persisted_max_warm_bytes {
            out.extend_from_slice(&quota.to_le_bytes());
        }
        if has_sketches {
            let sketch_count_u32 = u32::try_from(sorted_sketches.len())
                .map_err(|_| MugenError::OutOfCapacity("sketch count exceeds u32".into()))?;
            out.extend_from_slice(&SKETCH_TRAILER_MAGIC);
            out.extend_from_slice(&sketch_count_u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for (pid, [s0, s1]) in sorted_sketches {
                out.extend_from_slice(&pid.to_le_bytes());
                out.extend_from_slice(&s0.to_le_bytes());
                out.extend_from_slice(&s1.to_le_bytes());
            }
        }
        let payload_crc = crc32c(&out[payload_start..]);

        let mut dir_hdr = [0u8; DIR_V3_HEADER_LEN];
        dir_hdr[0..4].copy_from_slice(&DIR_MAGIC_V3);
        dir_hdr[4..8].copy_from_slice(&entry_count.to_le_bytes());
        dir_hdr[8..12].copy_from_slice(&flags.to_le_bytes());
        dir_hdr[12..16].copy_from_slice(&segment_count_u32.to_le_bytes());
        dir_hdr[16..20].copy_from_slice(&payload_crc.to_le_bytes());
        let dir_crc = crc32c(&dir_hdr[0..20]);
        dir_hdr[20..24].copy_from_slice(&dir_crc.to_le_bytes());

        out[SIGNATURE_LEN..SIGNATURE_LEN + DIR_V3_HEADER_LEN].copy_from_slice(&dir_hdr);
        Ok(out)
    }

    /// Validates a Manifest v3 (`MID3`) header and total byte length without allocating
    /// entry tables, returning `(entry_count, segment_count, has_quota, has_sketches)` (`F-B03`, `F-B04`).
    pub fn validate_v3_header_len(bytes: &[u8]) -> Result<(usize, usize, bool, bool)> {
        let min_len = SIGNATURE_LEN + DIR_V3_HEADER_LEN;
        if bytes.len() < min_len {
            return Err(MugenError::CorruptHeader(format!(
                "manifest v3 too short: {} bytes (minimum {min_len})",
                bytes.len()
            )));
        }
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(MugenError::CorruptHeader(format!(
                "manifest v3 exceeds maximum allowed size: {} bytes",
                bytes.len()
            )));
        }
        let _sig = MugenModelSignature::decode(&bytes[0..SIGNATURE_LEN])?;
        let hdr = &bytes[SIGNATURE_LEN..min_len];
        if hdr[0..4] != DIR_MAGIC_V3 {
            return Err(MugenError::CorruptHeader(
                "invalid MID3 magic in manifest v3 header".to_string(),
            ));
        }
        let stored_hdr_crc = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
        let computed_hdr_crc = crc32c(&hdr[0..20]);
        if stored_hdr_crc != computed_hdr_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: stored_hdr_crc,
                actual: computed_hdr_crc,
            });
        }
        let entry_count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if entry_count > MAX_PAGE_ENTRIES {
            return Err(MugenError::CorruptHeader(format!(
                "manifest v3 entry count {entry_count} exceeds cap {MAX_PAGE_ENTRIES}"
            )));
        }
        let flags = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        if (flags & !DIR_V3_KNOWN_FLAGS_MASK) != 0 {
            return Err(MugenError::CorruptHeader(format!(
                "unknown manifest v3 flags: {flags:#010x}"
            )));
        }
        let segment_count = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
        let expected_segs = if entry_count == 0 {
            1usize
        } else {
            entry_count.div_ceil(MANIFEST_V3_SEGMENT_ENTRIES)
        };
        if segment_count != expected_segs {
            return Err(MugenError::CorruptHeader(format!(
                "manifest v3 segment_count ({segment_count}) != expected ({expected_segs})"
            )));
        }
        let has_quota = (flags & DIR_V3_FLAG_QUOTA) != 0;
        let has_sketches = (flags & DIR_V3_FLAG_SKETCHES) != 0;
        let min_payload = entry_count
            .checked_mul(PAGE_ENTRY_LEN)
            .and_then(|v| v.checked_add(segment_count.checked_mul(8)?))
            .and_then(|v| v.checked_add(if has_quota { QUOTA_FOOTER_LEN } else { 0 }))
            .and_then(|v| {
                v.checked_add(if has_sketches {
                    SKETCH_TRAILER_HEADER_LEN
                } else {
                    0
                })
            })
            .and_then(|v| v.checked_add(min_len))
            .ok_or_else(|| {
                MugenError::CorruptHeader("manifest v3 length calculation overflow".to_string())
            })?;
        if bytes.len() < min_payload {
            return Err(MugenError::CorruptRecord(format!(
                "manifest v3 truncated: need at least {min_payload} bytes, got {}",
                bytes.len()
            )));
        }
        Ok((entry_count, segment_count, has_quota, has_sketches))
    }

    fn from_bytes_v3(bytes: &[u8]) -> Result<Self> {
        let min_len = SIGNATURE_LEN + DIR_V3_HEADER_LEN;
        let (entry_count, segment_count, has_quota, has_sketches) =
            Self::validate_v3_header_len(bytes)?;
        let sig = MugenModelSignature::decode(&bytes[0..SIGNATURE_LEN])?;
        let hdr = &bytes[SIGNATURE_LEN..min_len];

        let stored_payload_crc = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
        let computed_payload_crc = crc32c(&bytes[min_len..]);
        if stored_payload_crc != computed_payload_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: stored_payload_crc,
                actual: computed_payload_crc,
            });
        }

        let mut pos = min_len;
        let mut entries = HashMap::with_capacity(entry_count);
        let mut decoded_entries = 0usize;
        for seg_idx in 0..segment_count {
            if pos + 8 > bytes.len() {
                return Err(MugenError::CorruptRecord(
                    "truncated manifest v3 segment header".to_string(),
                ));
            }
            let seg_start = pos;
            let seg_cnt =
                u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            if seg_cnt > MANIFEST_V3_SEGMENT_ENTRIES {
                return Err(MugenError::CorruptRecord(format!(
                    "manifest v3 segment {seg_idx} entry count {seg_cnt} exceeds segment cap"
                )));
            }
            if entry_count > 0 && seg_cnt == 0 {
                return Err(MugenError::CorruptRecord(format!(
                    "manifest v3 segment {seg_idx} has zero entries"
                )));
            }
            let seg_body_bytes = seg_cnt.checked_mul(PAGE_ENTRY_LEN).ok_or_else(|| {
                MugenError::CorruptRecord("manifest v3 segment byte length overflow".to_string())
            })?;
            let seg_crc_off = pos
                .checked_add(4)
                .and_then(|v| v.checked_add(seg_body_bytes))
                .ok_or_else(|| {
                    MugenError::CorruptRecord("manifest v3 segment offset overflow".to_string())
                })?;
            let seg_end = seg_crc_off.checked_add(4).ok_or_else(|| {
                MugenError::CorruptRecord("manifest v3 segment end overflow".to_string())
            })?;
            if seg_end > bytes.len() {
                return Err(MugenError::CorruptRecord(
                    "truncated manifest v3 segment payload".to_string(),
                ));
            }
            let stored_seg_crc = u32::from_le_bytes([
                bytes[seg_crc_off],
                bytes[seg_crc_off + 1],
                bytes[seg_crc_off + 2],
                bytes[seg_crc_off + 3],
            ]);
            let computed_seg_crc = crc32c(&bytes[seg_start..seg_crc_off]);
            if stored_seg_crc != computed_seg_crc {
                return Err(MugenError::ChecksumMismatch {
                    expected: stored_seg_crc,
                    actual: computed_seg_crc,
                });
            }
            let mut epos = pos + 4;
            for _ in 0..seg_cnt {
                let entry = PageEntry::decode(&bytes[epos..epos + PAGE_ENTRY_LEN])?;
                let pid = entry.page_id;
                if entries.insert(pid, entry).is_some() {
                    return Err(MugenError::CorruptRecord(format!(
                        "duplicate page_id {pid} in manifest v3"
                    )));
                }
                epos += PAGE_ENTRY_LEN;
                decoded_entries += 1;
            }
            pos = seg_end;
        }
        if decoded_entries != entry_count {
            return Err(MugenError::CorruptRecord(format!(
                "manifest v3 decoded entry count ({decoded_entries}) != header ({entry_count})"
            )));
        }

        let persisted_max_warm_bytes = if has_quota {
            if pos + QUOTA_FOOTER_LEN > bytes.len() {
                return Err(MugenError::CorruptRecord(
                    "truncated quota footer in manifest v3".to_string(),
                ));
            }
            let qb = &bytes[pos..pos + QUOTA_FOOTER_LEN];
            pos += QUOTA_FOOTER_LEN;
            Some(u64::from_le_bytes([
                qb[0], qb[1], qb[2], qb[3], qb[4], qb[5], qb[6], qb[7],
            ]))
        } else {
            None
        };

        let mut key_sketches = HashMap::new();
        if has_sketches {
            if pos + SKETCH_TRAILER_HEADER_LEN > bytes.len() {
                return Err(MugenError::CorruptRecord(
                    "truncated sketch trailer header in manifest v3".to_string(),
                ));
            }
            let sh = &bytes[pos..pos + SKETCH_TRAILER_HEADER_LEN];
            if sh[0..8] != SKETCH_TRAILER_MAGIC {
                return Err(MugenError::CorruptHeader(
                    "invalid MGKSKCH1 magic in manifest v3 sketch trailer".to_string(),
                ));
            }
            let count = u32::from_le_bytes([sh[8], sh[9], sh[10], sh[11]]) as usize;
            let reserved = u32::from_le_bytes([sh[12], sh[13], sh[14], sh[15]]);
            if reserved != 0 {
                return Err(MugenError::CorruptHeader(
                    "non-zero reserved field in manifest v3 sketch trailer".to_string(),
                ));
            }
            if count > entry_count {
                return Err(MugenError::CorruptHeader(format!(
                    "manifest v3 sketch count ({count}) exceeds entry count ({entry_count})"
                )));
            }
            pos += SKETCH_TRAILER_HEADER_LEN;
            let rec_bytes = count.checked_mul(SKETCH_RECORD_LEN).ok_or_else(|| {
                MugenError::CorruptHeader("sketch record size overflow".to_string())
            })?;
            let end = pos.checked_add(rec_bytes).ok_or_else(|| {
                MugenError::CorruptHeader("sketch trailer end overflow".to_string())
            })?;
            if end != bytes.len() {
                return Err(MugenError::CorruptRecord(
                    "manifest v3 sketch trailer length mismatch".to_string(),
                ));
            }
            key_sketches.reserve(count);
            let mut prev_pid: Option<PageId> = None;
            for i in 0..count {
                let off = pos + i * SKETCH_RECORD_LEN;
                let r = &bytes[off..off + SKETCH_RECORD_LEN];
                let pid = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let s0 = u64::from_le_bytes([r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]]);
                let s1 =
                    u64::from_le_bytes([r[16], r[17], r[18], r[19], r[20], r[21], r[22], r[23]]);
                if let Some(prev) = prev_pid {
                    if pid <= prev {
                        return Err(MugenError::CorruptRecord(
                            "manifest v3 sketch records not strictly sorted by page_id".to_string(),
                        ));
                    }
                }
                prev_pid = Some(pid);
                if !entries.contains_key(&pid) {
                    return Err(MugenError::CorruptRecord(format!(
                        "orphan key sketch for unknown page_id {pid}"
                    )));
                }
                if [s0, s1] == [0, 0] {
                    return Err(MugenError::CorruptRecord(
                        "zero sentinel key sketch record in manifest v3".to_string(),
                    ));
                }
                key_sketches.insert(pid, [s0, s1]);
            }
            pos = end;
        }

        if pos != bytes.len() {
            return Err(MugenError::CorruptRecord(format!(
                "manifest v3 trailing bytes: parsed {pos} of {}",
                bytes.len()
            )));
        }

        Ok(Self {
            sig,
            entries,
            max_entries_cap: MAX_PAGE_ENTRIES,
            persisted_max_warm_bytes,
            key_sketches,
        })
    }

    pub fn try_to_bytes(&self) -> Result<Vec<u8>> {
        if self.entries.len() > self.max_entries_cap || self.entries.len() > MAX_PAGE_ENTRIES {
            return Err(MugenError::OutOfCapacity(format!(
                "manifest entry count ({}) exceeds maximum serializable limit ({})",
                self.entries.len(),
                self.max_entries_cap.min(MAX_PAGE_ENTRIES)
            )));
        }
        if self.entries.len() > MANIFEST_V2_MAX_ENTRIES {
            return self.try_to_bytes_v3();
        }

        let sorted = self.entries();
        let entry_count = u32::try_from(sorted.len())
            .map_err(|_| MugenError::OutOfCapacity("manifest entry count exceeds u32".into()))?;
        let table_len = sorted
            .len()
            .checked_mul(PAGE_ENTRY_LEN)
            .ok_or_else(|| MugenError::OutOfCapacity("manifest table size overflow".into()))?;

        let mut sorted_sketches: Vec<(PageId, [u64; 2])> = self
            .key_sketches
            .iter()
            .filter_map(|(&pid, &sk)| {
                if sk != [0, 0] && self.entries.contains_key(&pid) {
                    Some((pid, sk))
                } else {
                    None
                }
            })
            .collect();
        sorted_sketches.sort_unstable_by_key(|&(pid, _)| pid);

        let has_quota = self.persisted_max_warm_bytes.is_some();
        let has_sketches = !sorted_sketches.is_empty();
        let extra_len = if has_quota { QUOTA_FOOTER_LEN } else { 0 };
        let sketch_trailer_len = if has_sketches {
            sorted_sketches
                .len()
                .checked_mul(SKETCH_RECORD_LEN)
                .and_then(|n| n.checked_add(SKETCH_TRAILER_HEADER_LEN))
                .ok_or_else(|| MugenError::OutOfCapacity("sketch trailer size overflow".into()))?
        } else {
            0
        };

        let total_len = SIGNATURE_LEN
            .checked_add(DIR_HEADER_LEN)
            .and_then(|v| v.checked_add(table_len))
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(sketch_trailer_len))
            .ok_or_else(|| MugenError::OutOfCapacity("manifest total size overflow".into()))?;
        if total_len > MAX_MANIFEST_BYTES {
            return Err(MugenError::OutOfCapacity(
                "manifest total size exceeds MAX_MANIFEST_BYTES".into(),
            ));
        }

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&self.sig.encode());
        out.extend_from_slice(&[0u8; DIR_HEADER_LEN]);

        let table_start = out.len();
        for entry in sorted {
            out.extend_from_slice(&entry.encode());
        }
        if let Some(quota) = self.persisted_max_warm_bytes {
            out.extend_from_slice(&quota.to_le_bytes());
        }
        if has_sketches {
            let sketch_count_u32 = u32::try_from(sorted_sketches.len())
                .map_err(|_| MugenError::OutOfCapacity("sketch count exceeds u32".into()))?;
            out.extend_from_slice(&SKETCH_TRAILER_MAGIC);
            out.extend_from_slice(&sketch_count_u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for (pid, [s0, s1]) in sorted_sketches {
                out.extend_from_slice(&pid.to_le_bytes());
                out.extend_from_slice(&s0.to_le_bytes());
                out.extend_from_slice(&s1.to_le_bytes());
            }
        }
        let table_crc = crc32c(&out[table_start..]);

        let mut dir_hdr = [0u8; DIR_HEADER_LEN];
        let dir_magic = match (has_quota, has_sketches) {
            (false, false) => &DIR_MAGIC,
            (true, false) => &DIR_MAGIC_WITH_QUOTA,
            (false, true) => &DIR_MAGIC_WITH_SKETCHES,
            (true, true) => &DIR_MAGIC_WITH_QUOTA_AND_SKETCHES,
        };
        dir_hdr[0..4].copy_from_slice(dir_magic);
        dir_hdr[4..8].copy_from_slice(&entry_count.to_le_bytes());
        dir_hdr[8..12].copy_from_slice(&table_crc.to_le_bytes());
        let dir_crc = crc32c(&dir_hdr[0..12]);
        dir_hdr[12..16].copy_from_slice(&dir_crc.to_le_bytes());

        out[SIGNATURE_LEN..SIGNATURE_LEN + DIR_HEADER_LEN].copy_from_slice(&dir_hdr);
        Ok(out)
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes()
            .expect("manifest entry count exceeds MAX_PAGE_ENTRIES")
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let min_len = SIGNATURE_LEN + DIR_HEADER_LEN;
        if bytes.len() < min_len {
            return Err(MugenError::CorruptHeader(format!(
                "manifest too short: {} bytes (minimum {min_len})",
                bytes.len()
            )));
        }
        if bytes.len() > MAX_MANIFEST_BYTES {
            return Err(MugenError::CorruptHeader(format!(
                "manifest exceeds maximum allowed size: {} bytes",
                bytes.len()
            )));
        }

        if bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4] == DIR_MAGIC_V3 {
            return Self::from_bytes_v3(bytes);
        }
        let sig = MugenModelSignature::decode(&bytes[0..SIGNATURE_LEN])?;
        let dir_hdr = &bytes[SIGNATURE_LEN..min_len];
        let (has_quota_footer, has_sketches) = if dir_hdr[0..4] == DIR_MAGIC {
            (false, false)
        } else if dir_hdr[0..4] == DIR_MAGIC_WITH_QUOTA {
            (true, false)
        } else if dir_hdr[0..4] == DIR_MAGIC_WITH_SKETCHES {
            (false, true)
        } else if dir_hdr[0..4] == DIR_MAGIC_WITH_QUOTA_AND_SKETCHES {
            (true, true)
        } else {
            return Err(MugenError::CorruptHeader(
                "invalid directory magic in manifest.mgidx".to_string(),
            ));
        };

        let stored_dir_crc =
            u32::from_le_bytes([dir_hdr[12], dir_hdr[13], dir_hdr[14], dir_hdr[15]]);
        let computed_dir_crc = crc32c(&dir_hdr[0..12]);
        if stored_dir_crc != computed_dir_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: stored_dir_crc,
                actual: computed_dir_crc,
            });
        }

        let entry_count =
            u32::from_le_bytes([dir_hdr[4], dir_hdr[5], dir_hdr[6], dir_hdr[7]]) as usize;
        if entry_count > MAX_PAGE_ENTRIES {
            return Err(MugenError::CorruptHeader(format!(
                "manifest entry count {entry_count} exceeds cap {MAX_PAGE_ENTRIES}"
            )));
        }

        let expected_table_len = entry_count.checked_mul(PAGE_ENTRY_LEN).ok_or_else(|| {
            MugenError::CorruptHeader("manifest table byte length overflow".to_string())
        })?;
        let extra_len = if has_quota_footer {
            QUOTA_FOOTER_LEN
        } else {
            0
        };
        let table_end = min_len.checked_add(expected_table_len).ok_or_else(|| {
            MugenError::CorruptHeader("manifest total byte length overflow".to_string())
        })?;
        let quota_end = table_end.checked_add(extra_len).ok_or_else(|| {
            MugenError::CorruptHeader("manifest total byte length overflow".to_string())
        })?;

        let (expected_total_len, sketch_count) = if has_sketches {
            let sketch_hdr_end = quota_end
                .checked_add(SKETCH_TRAILER_HEADER_LEN)
                .ok_or_else(|| {
                    MugenError::CorruptHeader("sketch trailer header overflow".to_string())
                })?;
            if bytes.len() < sketch_hdr_end {
                return Err(MugenError::CorruptRecord(
                    "truncated sketch trailer header in manifest.mgidx".to_string(),
                ));
            }
            let sh = &bytes[quota_end..sketch_hdr_end];
            if sh[0..8] != SKETCH_TRAILER_MAGIC {
                return Err(MugenError::CorruptHeader(
                    "invalid MGKSKCH1 magic in manifest sketch trailer".to_string(),
                ));
            }
            let count = u32::from_le_bytes([sh[8], sh[9], sh[10], sh[11]]) as usize;
            let reserved = u32::from_le_bytes([sh[12], sh[13], sh[14], sh[15]]);
            if reserved != 0 {
                return Err(MugenError::CorruptHeader(
                    "non-zero reserved field in manifest sketch trailer".to_string(),
                ));
            }
            if count > entry_count {
                return Err(MugenError::CorruptHeader(format!(
                    "manifest sketch count ({count}) exceeds entry count ({entry_count})"
                )));
            }
            let rec_bytes = count.checked_mul(SKETCH_RECORD_LEN).ok_or_else(|| {
                MugenError::CorruptHeader("sketch record size overflow".to_string())
            })?;
            let total = sketch_hdr_end.checked_add(rec_bytes).ok_or_else(|| {
                MugenError::CorruptHeader("sketch trailer total overflow".to_string())
            })?;
            if total > MAX_MANIFEST_BYTES {
                return Err(MugenError::CorruptHeader(
                    "manifest sketch trailer exceeds MAX_MANIFEST_BYTES".to_string(),
                ));
            }
            (total, count)
        } else {
            (quota_end, 0)
        };

        if bytes.len() != expected_total_len {
            return Err(MugenError::CorruptRecord(format!(
                "manifest length mismatch: expected {expected_total_len} bytes, got {}",
                bytes.len()
            )));
        }

        let crc_region = &bytes[min_len..expected_total_len];
        let stored_table_crc =
            u32::from_le_bytes([dir_hdr[8], dir_hdr[9], dir_hdr[10], dir_hdr[11]]);
        let computed_table_crc = crc32c(crc_region);
        if stored_table_crc != computed_table_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: stored_table_crc,
                actual: computed_table_crc,
            });
        }

        let table = &bytes[min_len..table_end];
        let mut entries = HashMap::with_capacity(entry_count);
        for chunk in table.chunks_exact(PAGE_ENTRY_LEN) {
            let entry = PageEntry::decode(chunk)?;
            let pid = entry.page_id;
            if entries.insert(pid, entry).is_some() {
                return Err(MugenError::CorruptRecord(format!(
                    "duplicate page_id {pid} in manifest.mgidx"
                )));
            }
        }

        let persisted_max_warm_bytes = if has_quota_footer {
            let qb = &bytes[table_end..quota_end];
            Some(u64::from_le_bytes([
                qb[0], qb[1], qb[2], qb[3], qb[4], qb[5], qb[6], qb[7],
            ]))
        } else {
            None
        };

        let mut key_sketches = HashMap::with_capacity(sketch_count);
        if has_sketches {
            let rec_start = quota_end + SKETCH_TRAILER_HEADER_LEN;
            let mut prev_pid: Option<PageId> = None;
            for i in 0..sketch_count {
                let off = rec_start + i * SKETCH_RECORD_LEN;
                let r = &bytes[off..off + SKETCH_RECORD_LEN];
                let pid = u64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]);
                let s0 = u64::from_le_bytes([r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]]);
                let s1 =
                    u64::from_le_bytes([r[16], r[17], r[18], r[19], r[20], r[21], r[22], r[23]]);
                if let Some(prev) = prev_pid {
                    if pid <= prev {
                        return Err(MugenError::CorruptRecord(
                            "manifest sketch records not strictly sorted by page_id".to_string(),
                        ));
                    }
                }
                prev_pid = Some(pid);
                if !entries.contains_key(&pid) {
                    return Err(MugenError::CorruptRecord(format!(
                        "orphan key sketch for unknown page_id {pid}"
                    )));
                }
                if [s0, s1] == [0, 0] {
                    return Err(MugenError::CorruptRecord(
                        "zero sentinel key sketch record in manifest.mgidx".to_string(),
                    ));
                }
                key_sketches.insert(pid, [s0, s1]);
            }
        }

        Ok(Self {
            sig,
            entries,
            max_entries_cap: MAX_PAGE_ENTRIES,
            persisted_max_warm_bytes,
            key_sketches,
        })
    }

    /// Writes and `sync_all()`s a unique sibling temporary manifest file without renaming yet (`D52-R2-1`).
    pub fn stage_to_sibling_temp(&self, target_path: &Path) -> Result<PathBuf> {
        if let Ok(meta) = fs::symlink_metadata(target_path) {
            if meta.file_type().is_symlink() {
                return Err(MugenError::InvalidConfig(format!(
                    "refusing to stage manifest over symlink target: {}",
                    target_path.display()
                )));
            }
        }
        let bytes = self.try_to_bytes()?;
        let (mut tmp_file, tmp_path) =
            open_unique_sibling_temp_inheriting_perms(target_path, Some(target_path))?;
        let res = (|| -> std::io::Result<()> {
            tmp_file.write_all(&bytes)?;
            tmp_file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = res {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(MugenError::from(err));
        }
        Ok(tmp_path)
    }

    /// Atomically persists the manifest:
    /// 1. Validates `MAX_PAGE_ENTRIES` before touching disk (`D07`).
    /// 2. Creates a unique `create_new(true)` sibling temp file so concurrent saves never race (`D05`).
    /// 3. Syncs file data, renames over `path`, and syncs the parent directory (resolving `""` to `"."`, `D08`).
    pub fn write_atomic(&self, path: &Path) -> Result<()> {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(MugenError::InvalidConfig(format!(
                    "refusing to write manifest over symlink target: {}",
                    path.display()
                )));
            }
        }
        let bytes = self.try_to_bytes()?;
        let (mut tmp_file, tmp_path) = open_unique_sibling_temp(path)?;

        let write_result = (|| -> std::io::Result<()> {
            tmp_file.write_all(&bytes)?;
            tmp_file.sync_all()?;
            drop(tmp_file);
            fs::rename(&tmp_path, path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(MugenError::from(err));
        }

        sync_parent_dir(path)?;
        Ok(())
    }

    pub fn read_from_path(path: &Path) -> Result<Self> {
        let bytes = read_bounded_manifest_bytes(path)?;
        Self::from_bytes(&bytes)
    }
}

/// Reads up to `MAX_MANIFEST_BYTES` from `path`, rejecting oversized files prior to allocation (`D40`).
pub fn read_bounded_manifest_bytes(path: &Path) -> Result<Vec<u8>> {
    let sym_meta = fs::symlink_metadata(path)?;
    if sym_meta.file_type().is_symlink() || !sym_meta.is_file() {
        return Err(MugenError::CorruptHeader(format!(
            "refusing to open non-regular or symlinked manifest at {}",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_MANIFEST_BYTES as u64 {
        return Err(MugenError::CorruptHeader(format!(
            "manifest file exceeds maximum allowed size: {len} bytes (max {MAX_MANIFEST_BYTES})"
        )));
    }
    let cap = usize::try_from(len).unwrap_or(0);
    let mut buf = Vec::with_capacity(cap);
    let limit = (MAX_MANIFEST_BYTES as u64) + 1;
    file.take(limit).read_to_end(&mut buf)?;
    if buf.len() > MAX_MANIFEST_BYTES {
        return Err(MugenError::CorruptHeader(format!(
            "manifest file grew past maximum allowed size ({MAX_MANIFEST_BYTES} bytes)"
        )));
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn sample_geom(style: RopeStyle) -> ModelGeometry {
        ModelGeometry {
            n_layer: 32,
            n_head_kv: 8,
            head_dim: 128,
            page_tokens: 64,
            quant_type: QuantType::Q4_0,
            rope_freq_base: 500_000.0,
            rope_freq_scale: 1.0,
            rope_style: style,
        }
    }

    fn sample_sig() -> MugenModelSignature {
        MugenModelSignature::from_geometry(
            &sample_geom(RopeStyle::NeoXHalfSplit),
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            0xDEAD_BEEF_CAFE_BABEu64,
        )
    }

    #[test]
    fn crc32c_standard_check_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    #[test]
    fn signature_detects_rope_style_difference_after_roundtrip() {
        // Devin D06 regression test
        let neox = MugenModelSignature::from_geometry(
            &sample_geom(RopeStyle::NeoXHalfSplit),
            [7u8; 16],
            0x1122_3344,
        );
        let inter = MugenModelSignature::from_geometry(
            &sample_geom(RopeStyle::InterleavedPairs),
            [7u8; 16],
            0x1122_3344,
        );

        let dec_neox = MugenModelSignature::decode(&neox.encode()).unwrap();
        let dec_inter = MugenModelSignature::decode(&inter.encode()).unwrap();
        assert_eq!(dec_neox.rope_style(), RopeStyle::NeoXHalfSplit);
        assert_eq!(dec_inter.rope_style(), RopeStyle::InterleavedPairs);
        assert_eq!(
            dec_neox.check_compatibility(&dec_inter),
            CompatibilityVerdict::FallbackModeBTokenOnly
        );
    }

    #[test]
    fn manifest_cap_overflow_preserves_existing_file() {
        // Devin D07 regression test
        let sig = sample_sig();
        let dir = std::env::temp_dir().join(format!("mugen_d07_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("manifest.mgidx");

        let mut valid = ManifestIndex::with_max_entries_cap(sig, 2);
        for id in 0..2u64 {
            valid
                .try_upsert(PageEntry {
                    page_id: id,
                    logical_pos_start: id * 64,
                    kvpage_offset: 4096,
                    kvpage_len: 4096,
                    tok_offset: 0,
                    tok_count: 64,
                    tier: TierState::WarmKv,
                    unix_ts: 100,
                    minhash64: id,
                    payload_crc32c: 0,
                })
                .unwrap();
        }
        valid.write_atomic(&path).unwrap();

        // Force 3rd entry past cap via raw upsert -> write_atomic must fail BEFORE overwriting path!
        let mut over = valid.clone();
        over.upsert(PageEntry {
            page_id: 2,
            logical_pos_start: 128,
            kvpage_offset: 8192,
            kvpage_len: 4096,
            tok_offset: 0,
            tok_count: 64,
            tier: TierState::WarmKv,
            unix_ts: 100,
            minhash64: 2,
            payload_crc32c: 0,
        });
        assert!(matches!(
            over.write_atomic(&path),
            Err(MugenError::OutOfCapacity(_))
        ));

        // Existing valid manifest remains intact and readable
        let reloaded = ManifestIndex::read_from_path(&path).unwrap();
        assert_eq!(reloaded.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_atomic_saves_and_bare_filename_parent_resolution() {
        // Devin D05 & D08 regression test
        assert_eq!(
            resolve_parent_dir(Path::new("manifest.mgidx")),
            Path::new(".")
        );

        let dir = Arc::new(
            std::env::temp_dir().join(format!("mugen_d05_concurrent_{}", std::process::id())),
        );
        let _ = fs::create_dir_all(&*dir);
        let target = Arc::new(dir.join("manifest.mgidx"));

        let mut handles = Vec::new();
        for t in 0..8u64 {
            let p = Arc::clone(&target);
            let sig = sample_sig();
            handles.push(thread::spawn(move || {
                let mut idx = ManifestIndex::new(sig);
                for k in 0..16u64 {
                    idx.upsert(PageEntry {
                        page_id: t * 100 + k,
                        logical_pos_start: k * 64,
                        kvpage_offset: 4096,
                        kvpage_len: 4096,
                        tok_offset: 0,
                        tok_count: 64,
                        tier: TierState::WarmKv,
                        unix_ts: 1_700_000_000,
                        minhash64: k,
                        payload_crc32c: 123,
                    });
                }
                for _ in 0..10 {
                    idx.write_atomic(&p).unwrap();
                    let read_back = ManifestIndex::read_from_path(&p).unwrap();
                    assert_eq!(read_back.len(), 16);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let _ = fs::remove_dir_all(&*dir);
    }

    #[test]
    fn duplicate_page_id_and_symlink_manifest_rejected() {
        let geom = ModelGeometry {
            n_layer: 4,
            n_head_kv: 2,
            head_dim: 64,
            page_tokens: 64,
            quant_type: QuantType::Q4_0,
            rope_freq_base: 10_000.0,
            rope_freq_scale: 1.0,
            rope_style: RopeStyle::NeoXHalfSplit,
        };
        let sig = MugenModelSignature::from_geometry(&geom, [7u8; 16], 42);
        let mut idx = ManifestIndex::new(sig);
        idx.upsert(PageEntry {
            page_id: 0,
            logical_pos_start: 0,
            kvpage_offset: 4096,
            kvpage_len: 4096,
            tok_offset: 8,
            tok_count: 64,
            tier: TierState::WarmKv,
            unix_ts: 100,
            minhash64: 11,
            payload_crc32c: 22,
        });
        let single_bytes = idx.try_to_bytes().unwrap();
        let entry_raw = single_bytes[SIGNATURE_LEN + DIR_HEADER_LEN..].to_vec();

        // Forge a 2-entry manifest containing two identical page_id=0 entries with valid CRCs
        let mut forged = Vec::new();
        forged.extend_from_slice(&sig.encode());
        let mut table = Vec::new();
        table.extend_from_slice(&entry_raw);
        table.extend_from_slice(&entry_raw);
        let table_crc = crc32c(&table);
        let mut dir_hdr = [0u8; DIR_HEADER_LEN];
        dir_hdr[0..4].copy_from_slice(&DIR_MAGIC);
        dir_hdr[4..8].copy_from_slice(&2u32.to_le_bytes());
        dir_hdr[8..12].copy_from_slice(&table_crc.to_le_bytes());
        let dir_crc = crc32c(&dir_hdr[0..12]);
        dir_hdr[12..16].copy_from_slice(&dir_crc.to_le_bytes());
        forged.extend_from_slice(&dir_hdr);
        forged.extend_from_slice(&table);
        assert!(ManifestIndex::from_bytes(&forged).is_err());

        #[cfg(unix)]
        {
            let tmp_dir =
                std::env::temp_dir().join(format!("mugen_man_sym_{}_{}", std::process::id(), 9123));
            let _ = fs::remove_dir_all(&tmp_dir);
            fs::create_dir_all(&tmp_dir).unwrap();
            let real_p = tmp_dir.join("real.mgidx");
            let sym_p = tmp_dir.join("sym.mgidx");
            idx.write_atomic(&real_p).unwrap();
            std::os::unix::fs::symlink(&real_p, &sym_p).unwrap();
            assert!(read_bounded_manifest_bytes(&sym_p).is_err());
            assert!(ManifestIndex::read_from_path(&sym_p).is_err());
            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }

    #[test]
    fn fw15_fw16_key_sketch_manifest_trailer_backward_compat_and_spoof_guards() {
        let mut idx = ManifestIndex::new(sample_sig());
        for pid in [1u64, 2u64] {
            idx.upsert(PageEntry {
                page_id: pid,
                logical_pos_start: pid * 64,
                kvpage_offset: 0,
                kvpage_len: 0,
                tok_offset: pid * 32,
                tok_count: 64,
                tier: TierState::ColdTok,
                unix_ts: 1_700_000_000,
                minhash64: pid,
                payload_crc32c: 0,
            });
        }
        let v1_bytes = idx.to_bytes();
        assert_eq!(&v1_bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4], &DIR_MAGIC);
        assert_eq!(
            ManifestIndex::from_bytes(&v1_bytes)
                .unwrap()
                .key_sketch_count(),
            0
        );

        idx.set_key_sketch(1, [0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF]);
        idx.set_key_sketch(2, [0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
        let mids_bytes = idx.to_bytes();
        assert_eq!(
            &mids_bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4],
            &DIR_MAGIC_WITH_SKETCHES
        );
        let dec_mids = ManifestIndex::from_bytes(&mids_bytes).unwrap();
        assert_eq!(dec_mids.key_sketch_count(), 2);
        assert_eq!(
            dec_mids.get_key_sketch(1),
            Some([0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF])
        );

        idx.set_persisted_max_warm_bytes(Some(64 << 20));
        let mid2_bytes = idx.to_bytes();
        assert_eq!(
            &mid2_bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4],
            &DIR_MAGIC_WITH_QUOTA_AND_SKETCHES
        );
        let dec_mid2 = ManifestIndex::from_bytes(&mid2_bytes).unwrap();
        assert_eq!(dec_mid2.persisted_max_warm_bytes(), Some(64 << 20));
        assert_eq!(dec_mid2.key_sketch_count(), 2);

        // Clearing sketches downgrades cleanly back to MIDQ / MIDX
        idx.set_key_sketch(1, [0, 0]);
        idx.remove_key_sketch(2);
        idx.set_persisted_max_warm_bytes(None);
        assert_eq!(idx.to_bytes(), v1_bytes);

        // Spoofed u32::MAX sketch_count with recomputed CRCs fails closed with zero OOM
        let table_start = SIGNATURE_LEN + DIR_HEADER_LEN;
        let sh_start = table_start + 2 * PAGE_ENTRY_LEN;
        let mut spoofed = mids_bytes.clone();
        spoofed[sh_start + 8..sh_start + 12].copy_from_slice(&u32::MAX.to_le_bytes());
        let tcrc = crc32c(&spoofed[table_start..]);
        spoofed[SIGNATURE_LEN + 8..SIGNATURE_LEN + 12].copy_from_slice(&tcrc.to_le_bytes());
        let dcrc = crc32c(&spoofed[SIGNATURE_LEN..SIGNATURE_LEN + 12]);
        spoofed[SIGNATURE_LEN + 12..SIGNATURE_LEN + 16].copy_from_slice(&dcrc.to_le_bytes());
        assert!(ManifestIndex::from_bytes(&spoofed).is_err());

        // Orphan page_id = 999 fails closed
        let rec0 = sh_start + SKETCH_TRAILER_HEADER_LEN;
        let mut orphan = mids_bytes;
        orphan[rec0..rec0 + 8].copy_from_slice(&999u64.to_le_bytes());
        let tcrc = crc32c(&orphan[table_start..]);
        orphan[SIGNATURE_LEN + 8..SIGNATURE_LEN + 12].copy_from_slice(&tcrc.to_le_bytes());
        let dcrc = crc32c(&orphan[SIGNATURE_LEN..SIGNATURE_LEN + 12]);
        orphan[SIGNATURE_LEN + 12..SIGNATURE_LEN + 16].copy_from_slice(&dcrc.to_le_bytes());
        assert!(ManifestIndex::from_bytes(&orphan).is_err());
    }

    #[test]
    fn fb03_manifest_v1_v2_v3_roundtrip_and_3m_boundary() {
        let cfg = crate::config::MugenConfig::default_8b_8k();
        let sig = MugenModelSignature::from_geometry(&cfg.geometry, [0x77; 16], 0xCAFE_BABE);
        let mut idx = ManifestIndex::new(sig);
        for i in 0..10u64 {
            idx.upsert(PageEntry {
                page_id: i,
                logical_pos_start: i * 64,
                kvpage_offset: 4096 + i * 256,
                kvpage_len: 256,
                tok_offset: 8 + i * 100,
                tok_count: 64,
                tier: TierState::WarmKv,
                unix_ts: 1_700_000_000 + i as i64,
                minhash64: i * 17 + 1,
                payload_crc32c: i as u32 + 10,
            });
        }
        idx.set_persisted_max_warm_bytes(Some(128 << 20));
        idx.set_key_sketch(3, [0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);

        // Small manifest still emits v2 (MID2) with identical binary size
        let v2_bytes = idx.try_to_bytes().unwrap();
        assert_eq!(
            &v2_bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4],
            &DIR_MAGIC_WITH_QUOTA_AND_SKETCHES
        );
        let decoded_v2 = ManifestIndex::from_bytes(&v2_bytes).unwrap();
        assert_eq!(decoded_v2.len(), 10);
        assert_eq!(decoded_v2.persisted_max_warm_bytes(), Some(128 << 20));
        assert_eq!(
            decoded_v2.get_key_sketch(3),
            Some([0x1111_2222_3333_4444, 0x5555_6666_7777_8888])
        );

        // Explicit v3 segmented manifest roundtrip
        let v3_bytes = idx.try_to_bytes_v3().unwrap();
        assert_eq!(&v3_bytes[SIGNATURE_LEN..SIGNATURE_LEN + 4], &DIR_MAGIC_V3);
        let decoded_v3 = ManifestIndex::from_bytes(&v3_bytes).unwrap();
        assert_eq!(decoded_v3.len(), 10);
        assert_eq!(decoded_v3.persisted_max_warm_bytes(), Some(128 << 20));
        assert_eq!(
            decoded_v3.get_key_sketch(3),
            Some([0x1111_2222_3333_4444, 0x5555_6666_7777_8888])
        );

        // Boundary check: > 3,000,000 entries header is accepted up to 16,777,216 (fail-closed if truncated)
        assert_eq!(MAX_PAGE_ENTRIES, 16_777_216);
        let mut fake_3m = Vec::with_capacity(SIGNATURE_LEN + DIR_V3_HEADER_LEN);
        fake_3m.extend_from_slice(&sig.encode());
        let mut hdr = [0u8; DIR_V3_HEADER_LEN];
        hdr[0..4].copy_from_slice(&DIR_MAGIC_V3);
        hdr[4..8].copy_from_slice(&3_000_001u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&0u32.to_le_bytes());
        let segs = 3_000_001u32.div_ceil(MANIFEST_V3_SEGMENT_ENTRIES as u32);
        hdr[12..16].copy_from_slice(&segs.to_le_bytes());
        hdr[16..20].copy_from_slice(&0u32.to_le_bytes());
        let hcrc = crc32c(&hdr[0..20]);
        hdr[20..24].copy_from_slice(&hcrc.to_le_bytes());
        fake_3m.extend_from_slice(&hdr);
        // Truncated payload must fail-closed with zero OOM (F-B04)
        assert!(ManifestIndex::from_bytes(&fake_3m).is_err());
    }

    #[test]
    fn fb04_manifest_v3_forged_count_and_bitflip_fail_closed() {
        let cfg = crate::config::MugenConfig::default_8b_8k();
        let sig = MugenModelSignature::from_geometry(&cfg.geometry, [0x99; 16], 0xBEEF);
        let mut idx = ManifestIndex::new(sig);
        idx.upsert(PageEntry {
            page_id: 7,
            logical_pos_start: 448,
            kvpage_offset: 4096,
            kvpage_len: 128,
            tok_offset: 8,
            tok_count: 64,
            tier: TierState::ColdTok,
            unix_ts: 1_700_000_007,
            minhash64: 77,
            payload_crc32c: 0,
        });
        let v3 = idx.try_to_bytes_v3().unwrap();
        // 1-bit flip across header, segment, and payload
        for pos in [0, 64, 72, 87, 92, v3.len() - 1] {
            let mut corrupted = v3.clone();
            corrupted[pos] ^= 0x01;
            assert!(ManifestIndex::from_bytes(&corrupted).is_err());
        }
        // Forged entry_count > MAX_PAGE_ENTRIES fails closed
        let mut forged = v3.clone();
        let bad_cnt = (MAX_PAGE_ENTRIES as u32) + 1;
        forged[SIGNATURE_LEN + 4..SIGNATURE_LEN + 8].copy_from_slice(&bad_cnt.to_le_bytes());
        let hcrc = crc32c(&forged[SIGNATURE_LEN..SIGNATURE_LEN + 20]);
        forged[SIGNATURE_LEN + 20..SIGNATURE_LEN + 24].copy_from_slice(&hcrc.to_le_bytes());
        assert!(ManifestIndex::from_bytes(&forged).is_err());
    }
}
