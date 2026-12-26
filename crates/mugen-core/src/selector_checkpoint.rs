//! CRC32C-protected binary checkpoint codec (`selector.mgidx`) for sub-second cold resume
//! of `BuiltinMinHashSelector` state (`#140`, `F-B21`, `F-B22`).
//!
//! Pure `std`, `#![forbid(unsafe_code)]`, atomic sibling-temp publish + symlink rejection.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crate::error::{MugenError, Result};
use crate::hierarchical::{
    AnchorPostingEntry, MacroBlockDescriptor, SalientAnchorPostings, MACRO_BLOCK_PAGES,
    MACRO_KEY_MEDOIDS, MACRO_MINHASH_LANES, MACRO_WIDE_BLOOM_WORDS, MAX_ANCHOR_POSTING_LEN,
};
use crate::manifest::{
    crc32c, open_unique_sibling_temp, sync_parent_dir, CompatibilityVerdict, MugenModelSignature,
    SIGNATURE_LEN,
};
use crate::selector::{
    BuiltinMinHashSelector, DfTable, PageDescriptor, SelectorCheckpointSnapshot, SelectorConfig,
    CM_256K_WIDTH, CM_512K_WIDTH, DF_BUCKETS, MINHASH_SKETCHES,
};
use crate::types::{PageId, TierState};

pub const SELECTOR_CHECKPOINT_MAGIC: &[u8; 8] = b"MUGENSL1";
pub const SELECTOR_CHECKPOINT_VERSION: u32 = 1;
/// Maximum encoded `selector.mgidx` size (1 GiB: covers 1B tokens @ 512 tok/page = ~1.95M pages
/// at 348 B/page (~680 MiB) plus macro-block & anchor postings overhead).
pub const MAX_SELECTOR_CHECKPOINT_BYTES: usize = 1024 * 1024 * 1024;
/// Consistent upper bound on pages fitting within `MAX_SELECTOR_CHECKPOINT_BYTES` (348 B/page).
pub const MAX_CHECKPOINT_PAGES: usize = 2_621_440;
pub const MAX_CHECKPOINT_MACRO_BLOCKS: usize = 262_144;
pub const MAX_CHECKPOINT_ANCHOR_KEYS: usize = 4_194_304;
pub const SELECTOR_CHECKPOINT_FILENAME: &str = "selector.mgidx";

const FLAG_HAS_ANY_KEY_SKETCH: u32 = 1 << 0;
const FLAG_ON_DISK_BACKED: u32 = 1 << 1;

const HEADER_LEN: usize = 8 + 4 + 4 + SIGNATURE_LEN + 8 + 8 + 4 + 4; // 104 bytes

/// Serializable binary checkpoint of `BuiltinMinHashSelector` + WAL offset cursor.
#[derive(Clone, Debug)]
pub struct SelectorCheckpoint {
    pub signature: MugenModelSignature,
    pub checkpoint_wal_offset: u64,
    pub checkpoint_page_count: u64,
    pub snapshot: SelectorCheckpointSnapshot,
}

impl SelectorCheckpoint {
    /// Captures a checkpoint snapshot directly from a live `BuiltinMinHashSelector`.
    #[must_use]
    pub fn from_selector(
        selector: &BuiltinMinHashSelector,
        signature: MugenModelSignature,
        checkpoint_wal_offset: u64,
    ) -> Self {
        let snapshot = selector.export_checkpoint_snapshot();
        let checkpoint_page_count = snapshot.page_ids.len() as u64;
        Self {
            signature,
            checkpoint_wal_offset,
            checkpoint_page_count,
            snapshot,
        }
    }

    /// Reconstructs a `BuiltinMinHashSelector` from this checkpoint using `config`.
    pub fn into_selector(self, config: SelectorConfig) -> Result<BuiltinMinHashSelector> {
        BuiltinMinHashSelector::from_checkpoint_snapshot(config, self.snapshot)
    }

    /// Encodes this checkpoint into a CRC32C-protected byte buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let snap = &self.snapshot;
        let n_pages = snap.page_ids.len();
        if n_pages != snap.descriptors.len()
            || n_pages != snap.wides.len()
            || n_pages != snap.key_sketches.len()
            || n_pages != snap.wal_offsets.len()
            || n_pages != snap.wal_frame_lens.len()
        {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint SoA arrays have mismatched lengths".into(),
            ));
        }
        if n_pages > MAX_CHECKPOINT_PAGES {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint page count exceeds safety cap".into(),
            ));
        }
        if snap.macro_blocks.len() > MAX_CHECKPOINT_MACRO_BLOCKS {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint macro block count exceeds safety cap".into(),
            ));
        }

        let sorted_anchors = snap.anchor_postings.export_sorted_entries();
        if sorted_anchors.len() > MAX_CHECKPOINT_ANCHOR_KEYS {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint anchor posting count exceeds safety cap".into(),
            ));
        }

        let df_bytes = match &snap.df_table {
            DfTable::Compact16K(_) => DF_BUCKETS * 2,
            DfTable::CountMin256K { .. } => CM_256K_WIDTH * 4 * 2,
            DfTable::CountMin512K { .. } => CM_512K_WIDTH * 4 * 2,
        };
        let anchor_bytes: usize = sorted_anchors
            .iter()
            .map(|(_, entry)| match entry {
                AnchorPostingEntry::Saturated => 9,
                AnchorPostingEntry::Blocks(blocks) => {
                    13usize.saturating_add(blocks.len().saturating_mul(4))
                }
            })
            .fold(0usize, usize::saturating_add);
        let approx_cap = HEADER_LEN
            + df_bytes
            + 4
            + n_pages.saturating_mul(348)
            + 4
            + snap.macro_blocks.len().saturating_mul(672)
            + 8
            + anchor_bytes
            + 4;
        if approx_cap > MAX_SELECTOR_CHECKPOINT_BYTES {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint exceeds MAX_SELECTOR_CHECKPOINT_BYTES".into(),
            ));
        }

        let mut out = Vec::with_capacity(approx_cap);
        out.extend_from_slice(SELECTOR_CHECKPOINT_MAGIC);
        out.extend_from_slice(&SELECTOR_CHECKPOINT_VERSION.to_le_bytes());

        let mut flags = 0u32;
        if snap.has_any_key_sketch {
            flags |= FLAG_HAS_ANY_KEY_SKETCH;
        }
        if snap.on_disk_backed {
            flags |= FLAG_ON_DISK_BACKED;
        }
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&self.signature.encode());
        out.extend_from_slice(&self.checkpoint_wal_offset.to_le_bytes());
        out.extend_from_slice(&(n_pages as u64).to_le_bytes());
        out.extend_from_slice(&(snap.hierarchical_threshold as u32).to_le_bytes());

        match &snap.df_table {
            DfTable::Compact16K(tbl) => {
                out.extend_from_slice(&[0u8, 0, 0, 0]);
                for &v in tbl.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            DfTable::CountMin256K { row0, row1 } => {
                out.extend_from_slice(&[1u8, 0, 0, 0]);
                for &v in row0.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in row1.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            DfTable::CountMin512K { row0, row1 } => {
                out.extend_from_slice(&[2u8, 0, 0, 0]);
                for &v in row0.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in row1.iter() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        out.extend_from_slice(&(n_pages as u32).to_le_bytes());
        for i in 0..n_pages {
            out.extend_from_slice(&snap.page_ids[i].to_le_bytes());
            let d = &snap.descriptors[i];
            for &mh in &d.minhash {
                out.extend_from_slice(&mh.to_le_bytes());
            }
            out.extend_from_slice(&d.bloom64.to_le_bytes());
            out.extend_from_slice(&d.unix_ts.to_le_bytes());
            out.extend_from_slice(&d.attention_score.to_bits().to_le_bytes());
            let tier_b = d.tier as u8;
            out.extend_from_slice(&[tier_b, 0, 0, 0]);
            for &w in &snap.wides[i] {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out.extend_from_slice(&snap.key_sketches[i][0].to_le_bytes());
            out.extend_from_slice(&snap.key_sketches[i][1].to_le_bytes());
            out.extend_from_slice(&snap.wal_offsets[i].to_le_bytes());
            out.extend_from_slice(&snap.wal_frame_lens[i].to_le_bytes());
        }

        out.extend_from_slice(&(snap.macro_blocks.len() as u32).to_le_bytes());
        for mb in &snap.macro_blocks {
            for &w in &mb.wide_bloom {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for &mh in &mb.minhash {
                out.extend_from_slice(&mh.to_le_bytes());
            }
            for med in &mb.key_medoids {
                out.extend_from_slice(&med[0].to_le_bytes());
                out.extend_from_slice(&med[1].to_le_bytes());
            }
            out.extend_from_slice(&mb.max_unix_ts.to_le_bytes());
            out.extend_from_slice(&mb.max_attention_score.to_bits().to_le_bytes());
            out.extend_from_slice(&[mb.medoid_count, 0, 0, 0]);
        }

        let max_posting_len = snap.anchor_postings.max_posting_len() as u32;
        out.extend_from_slice(&max_posting_len.to_le_bytes());
        out.extend_from_slice(&(sorted_anchors.len() as u32).to_le_bytes());
        for (hash, entry) in sorted_anchors {
            out.extend_from_slice(&hash.to_le_bytes());
            match entry {
                AnchorPostingEntry::Saturated => {
                    out.push(0u8);
                }
                AnchorPostingEntry::Blocks(blocks) => {
                    out.push(1u8);
                    out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
                    for b in blocks {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                }
            }
        }

        if out.len() + 4 > MAX_SELECTOR_CHECKPOINT_BYTES {
            return Err(MugenError::CorruptRecord(
                "encoded selector checkpoint exceeds MAX_SELECTOR_CHECKPOINT_BYTES".into(),
            ));
        }

        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Decodes and validates a CRC32C-protected checkpoint byte buffer (zero panics on any input).
    pub fn from_bytes(bytes: &[u8], expected_sig: Option<&MugenModelSignature>) -> Result<Self> {
        if bytes.len() < HEADER_LEN + 4 || bytes.len() > MAX_SELECTOR_CHECKPOINT_BYTES {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint length out of bounds".into(),
            ));
        }
        if &bytes[0..8] != SELECTOR_CHECKPOINT_MAGIC {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint magic mismatch".into(),
            ));
        }

        let payload_len = bytes.len() - 4;
        let stored_crc = u32::from_le_bytes(
            bytes[payload_len..]
                .try_into()
                .map_err(|_| MugenError::CorruptRecord("truncated crc".into()))?,
        );
        let computed_crc = crc32c(&bytes[..payload_len]);
        if stored_crc != computed_crc {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint CRC32C mismatch".into(),
            ));
        }

        let payload = &bytes[..payload_len];
        let mut c = Cursor::new(payload);
        let _magic = c.read_exact(8)?;
        let version = c.read_u32()?;
        if version != SELECTOR_CHECKPOINT_VERSION {
            return Err(MugenError::CorruptRecord(format!(
                "unsupported selector checkpoint version {version}"
            )));
        }
        let flags = c.read_u32()?;
        if (flags & !(FLAG_HAS_ANY_KEY_SKETCH | FLAG_ON_DISK_BACKED)) != 0 {
            return Err(MugenError::CorruptRecord(
                "unknown selector checkpoint flags".into(),
            ));
        }
        let has_any_key_sketch = (flags & FLAG_HAS_ANY_KEY_SKETCH) != 0;
        let on_disk_backed = (flags & FLAG_ON_DISK_BACKED) != 0;

        let sig_bytes = c.read_exact(SIGNATURE_LEN)?;
        let signature = MugenModelSignature::decode(sig_bytes)?;
        if let Some(exp) = expected_sig {
            match signature.check_compatibility(exp) {
                CompatibilityVerdict::ExactDirectMount => {}
                other => {
                    return Err(MugenError::CorruptRecord(format!(
                        "selector checkpoint signature incompatible: {other:?}"
                    )));
                }
            }
        }

        let checkpoint_wal_offset = c.read_u64()?;
        let checkpoint_page_count = c.read_u64()?;
        let hierarchical_threshold = c.read_u32()? as usize;
        let df_hdr = c.read_exact(4)?;
        if df_hdr[1] != 0 || df_hdr[2] != 0 || df_hdr[3] != 0 {
            return Err(MugenError::CorruptRecord(
                "non-zero reserved padding in df header".into(),
            ));
        }

        let df_table = match df_hdr[0] {
            0 => {
                let raw = c.read_exact(DF_BUCKETS * 2)?;
                let v: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
                    .collect();
                DfTable::Compact16K(
                    v.into_boxed_slice()
                        .try_into()
                        .map_err(|_| MugenError::CorruptRecord("df compact len".into()))?,
                )
            }
            1 => {
                let raw0 = c.read_exact(CM_256K_WIDTH * 4)?;
                let r0: Vec<u32> = raw0
                    .chunks_exact(4)
                    .map(|ch| u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                let raw1 = c.read_exact(CM_256K_WIDTH * 4)?;
                let r1: Vec<u32> = raw1
                    .chunks_exact(4)
                    .map(|ch| u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                DfTable::CountMin256K {
                    row0: r0
                        .into_boxed_slice()
                        .try_into()
                        .map_err(|_| MugenError::CorruptRecord("cm256 r0 len".into()))?,
                    row1: r1
                        .into_boxed_slice()
                        .try_into()
                        .map_err(|_| MugenError::CorruptRecord("cm256 r1 len".into()))?,
                }
            }
            2 => {
                let raw0 = c.read_exact(CM_512K_WIDTH * 4)?;
                let r0: Vec<u32> = raw0
                    .chunks_exact(4)
                    .map(|ch| u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                let raw1 = c.read_exact(CM_512K_WIDTH * 4)?;
                let r1: Vec<u32> = raw1
                    .chunks_exact(4)
                    .map(|ch| u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                DfTable::CountMin512K {
                    row0: r0
                        .into_boxed_slice()
                        .try_into()
                        .map_err(|_| MugenError::CorruptRecord("cm512 r0 len".into()))?,
                    row1: r1
                        .into_boxed_slice()
                        .try_into()
                        .map_err(|_| MugenError::CorruptRecord("cm512 r1 len".into()))?,
                }
            }
            other => {
                return Err(MugenError::CorruptRecord(format!(
                    "unknown df_table tag {other}"
                )));
            }
        };

        let n_pages = c.read_u32()? as usize;
        if n_pages as u64 != checkpoint_page_count || n_pages > MAX_CHECKPOINT_PAGES {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint page count mismatch or cap exceeded".into(),
            ));
        }
        // Check remaining bytes before pre-allocating so forged counts cannot OOM
        let per_page_bytes = 8 + MINHASH_SKETCHES * 8 + 8 + 8 + 4 + 4 + 32 * 8 + 16 + 8 + 4;
        if c.remaining() < n_pages.saturating_mul(per_page_bytes) {
            return Err(MugenError::CorruptRecord(
                "truncated selector checkpoint page table".into(),
            ));
        }

        let mut page_ids = Vec::with_capacity(n_pages);
        let mut descriptors = Vec::with_capacity(n_pages);
        let mut wides = Vec::with_capacity(n_pages);
        let mut key_sketches = Vec::with_capacity(n_pages);
        let mut wal_offsets = Vec::with_capacity(n_pages);
        let mut wal_frame_lens = Vec::with_capacity(n_pages);

        for _ in 0..n_pages {
            let pid: PageId = c.read_u64()?;
            let mut minhash = [0u64; MINHASH_SKETCHES];
            for mh in &mut minhash {
                *mh = c.read_u64()?;
            }
            let bloom64 = c.read_u64()?;
            let unix_ts = c.read_i64()?;
            let attention_score = f32::from_bits(c.read_u32()?);
            if !attention_score.is_finite() {
                return Err(MugenError::CorruptRecord(
                    "non-finite attention_score in selector checkpoint".into(),
                ));
            }
            let tier_hdr = c.read_exact(4)?;
            if tier_hdr[1] != 0 || tier_hdr[2] != 0 || tier_hdr[3] != 0 {
                return Err(MugenError::CorruptRecord(
                    "non-zero tier padding in selector checkpoint".into(),
                ));
            }
            let tier = TierState::from_u8(tier_hdr[0]).ok_or_else(|| {
                MugenError::CorruptRecord(format!(
                    "invalid tier tag {} in selector checkpoint",
                    tier_hdr[0]
                ))
            })?;
            let mut wide = [0u64; 32];
            for w in &mut wide {
                *w = c.read_u64()?;
            }
            let ks0 = c.read_u64()?;
            let ks1 = c.read_u64()?;
            let woff = c.read_u64()?;
            let wlen = c.read_u32()?;

            page_ids.push(pid);
            descriptors.push(PageDescriptor {
                minhash,
                bloom64,
                unix_ts,
                attention_score,
                tier,
            });
            wides.push(wide);
            key_sketches.push([ks0, ks1]);
            wal_offsets.push(woff);
            wal_frame_lens.push(wlen);
        }

        let n_macro = c.read_u32()? as usize;
        if n_macro > MAX_CHECKPOINT_MACRO_BLOCKS {
            return Err(MugenError::CorruptRecord(
                "macro block count exceeds cap".into(),
            ));
        }
        if n_macro > 0 && n_pages > 0 && n_macro < n_pages.div_ceil(MACRO_BLOCK_PAGES) {
            return Err(MugenError::CorruptRecord(
                "macro block count smaller than required for page count".into(),
            ));
        }
        let per_macro_bytes = MACRO_WIDE_BLOOM_WORDS * 8
            + MACRO_MINHASH_LANES * 8
            + MACRO_KEY_MEDOIDS * 16
            + 8
            + 4
            + 4;
        if c.remaining() < n_macro.saturating_mul(per_macro_bytes) {
            return Err(MugenError::CorruptRecord(
                "truncated selector checkpoint macro blocks".into(),
            ));
        }
        let mut macro_blocks = Vec::with_capacity(n_macro);
        for _ in 0..n_macro {
            let mut wide_bloom = [0u64; MACRO_WIDE_BLOOM_WORDS];
            for w in &mut wide_bloom {
                *w = c.read_u64()?;
            }
            let mut minhash = [0u64; MACRO_MINHASH_LANES];
            for mh in &mut minhash {
                *mh = c.read_u64()?;
            }
            let mut key_medoids = [[0u64; 2]; MACRO_KEY_MEDOIDS];
            for med in &mut key_medoids {
                med[0] = c.read_u64()?;
                med[1] = c.read_u64()?;
            }
            let max_unix_ts = c.read_i64()?;
            let max_attention_score = f32::from_bits(c.read_u32()?);
            if !max_attention_score.is_finite() {
                return Err(MugenError::CorruptRecord(
                    "non-finite max_attention_score in macro block".into(),
                ));
            }
            let mhdr = c.read_exact(4)?;
            if mhdr[1] != 0 || mhdr[2] != 0 || mhdr[3] != 0 {
                return Err(MugenError::CorruptRecord(
                    "non-zero padding in macro block".into(),
                ));
            }
            let medoid_count = mhdr[0];
            if (medoid_count as usize) > MACRO_KEY_MEDOIDS {
                return Err(MugenError::CorruptRecord(
                    "medoid_count exceeds MACRO_KEY_MEDOIDS".into(),
                ));
            }
            macro_blocks.push(MacroBlockDescriptor {
                wide_bloom,
                minhash,
                key_medoids,
                max_unix_ts,
                max_attention_score,
                medoid_count,
            });
        }

        let max_posting_len = c.read_u32()? as usize;
        if max_posting_len == 0 || max_posting_len > MAX_ANCHOR_POSTING_LEN * 16 {
            return Err(MugenError::CorruptRecord(
                "invalid anchor max_posting_len".into(),
            ));
        }
        let n_anchors = c.read_u32()? as usize;
        if n_anchors > MAX_CHECKPOINT_ANCHOR_KEYS {
            return Err(MugenError::CorruptRecord(
                "anchor posting count exceeds cap".into(),
            ));
        }
        if c.remaining() < n_anchors.saturating_mul(9) {
            return Err(MugenError::CorruptRecord(
                "truncated selector checkpoint anchor postings".into(),
            ));
        }
        let mut raw_entries = Vec::with_capacity(n_anchors);
        for _ in 0..n_anchors {
            let hash = c.read_u64()?;
            let tag = c.read_u8()?;
            let entry = match tag {
                0 => AnchorPostingEntry::Saturated,
                1 => {
                    let blen = c.read_u32()? as usize;
                    if blen > max_posting_len || c.remaining() < blen.saturating_mul(4) {
                        return Err(MugenError::CorruptRecord(
                            "invalid or truncated anchor posting block list".into(),
                        ));
                    }
                    let mut blocks = Vec::with_capacity(blen);
                    for _ in 0..blen {
                        let mb_id = c.read_u32()?;
                        if (mb_id as usize) >= n_macro {
                            return Err(MugenError::CorruptRecord(
                                "anchor posting references out-of-bounds macro block".into(),
                            ));
                        }
                        blocks.push(mb_id);
                    }
                    AnchorPostingEntry::Blocks(blocks)
                }
                other => {
                    return Err(MugenError::CorruptRecord(format!(
                        "invalid anchor posting tag {other}"
                    )));
                }
            };
            raw_entries.push((hash, entry));
        }

        if c.remaining() != 0 {
            return Err(MugenError::CorruptRecord(
                "trailing bytes in selector checkpoint".into(),
            ));
        }

        let anchor_postings = SalientAnchorPostings::from_entries(max_posting_len, raw_entries);

        Ok(Self {
            signature,
            checkpoint_wal_offset,
            checkpoint_page_count,
            snapshot: SelectorCheckpointSnapshot {
                descriptors,
                wides,
                key_sketches,
                has_any_key_sketch,
                page_ids,
                df_table,
                macro_blocks,
                anchor_postings,
                hierarchical_threshold,
                wal_offsets,
                wal_frame_lens,
                on_disk_backed,
            },
        })
    }

    /// Atomically writes `selector.mgidx` using sibling temp + `sync_all` + `rename` + `sync_parent_dir`,
    /// rejecting symlink targets (`F-B22`).
    pub fn write_atomic(&self, path: &Path) -> Result<()> {
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(MugenError::InvalidConfig(
                    "refusing to write selector checkpoint to symlink".into(),
                ));
            }
        }
        let bytes = self.to_bytes()?;
        let (mut tmp_file, tmp_path) = open_unique_sibling_temp(path)?;
        let write_res = (|| -> Result<()> {
            tmp_file.write_all(&bytes)?;
            tmp_file.sync_all()?;
            drop(tmp_file);
            fs::rename(&tmp_path, path)?;
            sync_parent_dir(path)?;
            Ok(())
        })();
        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_res
    }

    /// Reads and verifies `selector.mgidx` from disk, rejecting symlinks and oversized files (`F-B22`).
    pub fn read_from_path(path: &Path, expected_sig: Option<&MugenModelSignature>) -> Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(MugenError::CorruptRecord(
                "refusing to read selector checkpoint from symlink".into(),
            ));
        }
        if !meta.file_type().is_file() {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint path is not a regular file".into(),
            ));
        }
        if meta.len() > MAX_SELECTOR_CHECKPOINT_BYTES as u64 {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint file exceeds MAX_SELECTOR_CHECKPOINT_BYTES".into(),
            ));
        }
        let file = File::open(path)?;
        let mut buf = Vec::with_capacity(meta.len() as usize);
        file.take((MAX_SELECTOR_CHECKPOINT_BYTES + 1) as u64)
            .read_to_end(&mut buf)?;
        if buf.len() > MAX_SELECTOR_CHECKPOINT_BYTES {
            return Err(MugenError::CorruptRecord(
                "selector checkpoint grew past MAX_SELECTOR_CHECKPOINT_BYTES".into(),
            ));
        }
        Self::from_bytes(&buf, expected_sig)
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| MugenError::CorruptRecord("cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(MugenError::CorruptRecord(
                "unexpected EOF in selector checkpoint".into(),
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self
            .read_exact(4)?
            .try_into()
            .map_err(|_| MugenError::CorruptRecord("u32 read".into()))?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self
            .read_exact(8)?
            .try_into()
            .map_err(|_| MugenError::CorruptRecord("u64 read".into()))?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b: [u8; 8] = self
            .read_exact(8)?
            .try_into()
            .map_err(|_| MugenError::CorruptRecord("i64 read".into()))?;
        Ok(i64::from_le_bytes(b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MugenConfig;
    use crate::selector::{DfProfile, PageSelector, SelectorConfig};
    use crate::types::MountCandidate;

    #[test]
    fn fb21_selector_checkpoint_bit_exact_roundtrip_and_query_score_parity() {
        let cfg = MugenConfig::default_8b_8k();
        let sig = MugenModelSignature::from_geometry(&cfg.geometry, [0x42; 16], 0xCAFE_BABE);

        let scfg = SelectorConfig {
            df_profile: DfProfile::CountMin256K,
            ..SelectorConfig::default()
        };
        let mut sel = BuiltinMinHashSelector::with_config(scfg.clone());
        sel.set_on_disk_backed(true);
        sel.set_hierarchical_threshold(64);

        for pid in 0..160u64 {
            let mut toks = Vec::with_capacity(64);
            for k in 0..64u32 {
                if pid == 73 && k < 4 {
                    toks.push(980_000 + k);
                } else {
                    toks.push(500 + ((pid as u32 * 13 + k) % 200));
                }
            }
            let text = if pid == 73 {
                "secret protocol code 77449911".to_string()
            } else {
                format!("background boilerplate page {pid}")
            };
            sel.on_page_evicted_with_text(
                pid,
                &toks,
                Some(&text),
                0.5 + (pid as f32) * 0.001,
                TierState::WarmKv,
                1700 + pid as i64,
            );
            sel.attach_key_sketch(pid, [pid.wrapping_mul(0x9E37_79B9_7F4A_7C15), pid ^ 0xA5A5]);
            sel.set_wal_location(pid, pid * 512, 384);
        }

        let ckpt = SelectorCheckpoint::from_selector(&sel, sig, 160 * 512);
        let dir = std::env::temp_dir().join(format!("mugen_fb21_ckpt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(SELECTOR_CHECKPOINT_FILENAME);
        ckpt.write_atomic(&path).unwrap();

        let loaded = SelectorCheckpoint::read_from_path(&path, Some(&sig)).unwrap();
        assert_eq!(loaded.checkpoint_wal_offset, 160 * 512);
        assert_eq!(loaded.checkpoint_page_count, 160);
        let restored = loaded.into_selector(scfg).unwrap();

        let q_toks = [980_000u32, 980_001, 980_002, 980_003];
        let orig_cands = sel.select(&q_toks, 10, 2000);
        let rest_cands = restored.select(&q_toks, 10, 2000);
        assert_eq!(orig_cands.len(), rest_cands.len());
        assert!(!orig_cands.is_empty());
        for (a, b) in orig_cands.iter().zip(rest_cands.iter()) {
            match (a, b) {
                (
                    MountCandidate::RawPage {
                        page_id: pa,
                        score: sa,
                    },
                    MountCandidate::RawPage {
                        page_id: pb,
                        score: sb,
                    },
                ) => {
                    assert_eq!(pa, pb);
                    assert_eq!(
                        sa.to_bits(),
                        sb.to_bits(),
                        "F-B21: ranking scores must match bit-for-bit after checkpoint roundtrip"
                    );
                }
                _ => panic!("expected RawPage candidates"),
            }
        }
        assert!(matches!(
            orig_cands[0],
            MountCandidate::RawPage { page_id: 73, .. }
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fb22_selector_checkpoint_bitflip_truncation_sig_mismatch_and_symlink_fail_closed() {
        let cfg = MugenConfig::default_8b_8k();
        let sig_a = MugenModelSignature::from_geometry(&cfg.geometry, [0x11; 16], 0x1111);
        let sig_b = MugenModelSignature::from_geometry(&cfg.geometry, [0x22; 16], 0x2222);

        let mut sel = BuiltinMinHashSelector::with_config(SelectorConfig::default());
        sel.set_on_disk_backed(true);
        sel.on_page_evicted_with_text(
            0,
            &[1, 2, 3, 4],
            Some("hello 12345"),
            1.0,
            TierState::ColdTok,
            1700,
        );
        sel.set_wal_location(0, 0, 128);
        let ckpt = SelectorCheckpoint::from_selector(&sel, sig_a, 128);
        let raw = ckpt.to_bytes().unwrap();

        // 1. Mismatched signature rejected
        assert!(SelectorCheckpoint::from_bytes(&raw, Some(&sig_b)).is_err());

        // 2. 1-bit flip at header, body, and CRC rejected
        for &pos in &[0usize, 12, raw.len() / 2, raw.len() - 1] {
            let mut mutated = raw.clone();
            mutated[pos] ^= 0x01;
            assert!(
                SelectorCheckpoint::from_bytes(&mutated, Some(&sig_a)).is_err(),
                "F-B22: 1-bit flip at byte {pos} must fail closed"
            );
        }

        // 3. Truncation rejected
        for &cut in &[0usize, 8, HEADER_LEN, raw.len() - 1] {
            assert!(
                SelectorCheckpoint::from_bytes(&raw[..cut], Some(&sig_a)).is_err(),
                "F-B22: truncation to {cut} bytes must fail closed"
            );
        }

        // 4. Symlink rejected on read and write (Unix)
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let dir = std::env::temp_dir().join(format!("mugen_fb22_sym_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let real_path = dir.join("real.mgidx");
            let sym_path = dir.join(SELECTOR_CHECKPOINT_FILENAME);
            ckpt.write_atomic(&real_path).unwrap();
            symlink(&real_path, &sym_path).unwrap();
            assert!(SelectorCheckpoint::read_from_path(&sym_path, Some(&sig_a)).is_err());
            assert!(ckpt.write_atomic(&sym_path).is_err());
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
