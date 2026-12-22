#![forbid(unsafe_code)]

//! Exclusive OS-locked SSD session store (`DiskSessionStore`) and atomic session forking (`fork_session_dir`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use mugen_core::config::{FallbackPolicy, MugenConfig};
use mugen_core::error::{MugenError, Result};
use mugen_core::manifest::{
    open_unique_sibling_temp_inheriting_perms, read_bounded_manifest_bytes, sync_parent_dir,
    CompatibilityVerdict, ManifestIndex, MugenModelSignature, PageEntry,
};
use mugen_core::selector::minhash64;
use mugen_core::selector::{BuiltinMinHashSelector, SelectorConfig};
use mugen_core::selector_checkpoint::{SelectorCheckpoint, SELECTOR_CHECKPOINT_FILENAME};
use mugen_core::session::{
    assemble_valid_utf8_with_carry, encode_ring_tail_bytes, read_ring_tail_file,
    read_session_config_file, RestoredRingTail, RestoredSessionPage,
};
use mugen_core::storage::{
    CoalescedReadStats, PageBlockFile, TokenWal, TokenWalRecord, WAL_FILE_MAGIC,
};
use mugen_core::tier_gc::WarmColdTierManager;
use mugen_core::types::{LogicalPos, ModelGeometry, PageId, TierState, TokenId, DISK_PAGE_ALIGN};

use crate::os_lock::{LockAcquireError, OsFileLock};

static FORK_STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

pub type RingTailCheckpoint<'a> = (LogicalPos, &'a [u8], &'a [(TokenId, Vec<u8>)]);
pub type CoalescedWarmPages = (Vec<(PageId, Box<[u8]>)>, CoalescedReadStats);

/// Input descriptor for one evicted page inside an atomic ring-step eviction batch.
pub struct EvictedPageInput<'a> {
    pub page_id: PageId,
    pub logical_pos_start: LogicalPos,
    pub tokens: &'a [TokenId],
    pub utf8_text: &'a str,
    pub quantized_full_page: Option<&'a [u8]>,
    pub importance_score: f32,
    pub key_sketch: Option<[u64; 2]>,
}

/// Result for one committed page in `persist_evicted_batch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedPageOutcome {
    pub page_id: PageId,
    pub tier: TierState,
    pub demoted_warm_page_ids: Vec<PageId>,
}

/// Batch commit result distinguishing committed eviction outcomes from deferred post-commit sync flags (`D52-R2-2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPersistReport {
    pub pages: Vec<CommittedPageOutcome>,
    pub ring_tail_persisted: bool,
}

pub const DEFAULT_WAL_CACHE_MAX_ENTRIES: usize = 4_096;
pub const DEFAULT_WAL_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Bounded LRU cache for decoded `TokenWalRecord` frames (`#137`, `F-B19`).
#[derive(Debug)]
pub struct WalFrameCache {
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
    tick: u64,
    entries: HashMap<PageId, (u64, usize, TokenWalRecord)>,
    pub cache_hits: u64,
    pub disk_reads: u64,
}

impl WalFrameCache {
    #[must_use]
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            cache_hits: 0,
            disk_reads: 0,
        }
    }

    #[inline]
    fn record_bytes(rec: &TokenWalRecord) -> usize {
        64 + rec.tokens.len() * 4 + rec.utf8_text.len()
    }

    pub fn get(&mut self, page_id: PageId) -> Option<TokenWalRecord> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((last_used, _, rec)) = self.entries.get_mut(&page_id) {
            *last_used = t;
            self.cache_hits = self.cache_hits.saturating_add(1);
            Some(rec.clone())
        } else {
            None
        }
    }

    pub fn insert(&mut self, page_id: PageId, rec: TokenWalRecord) {
        let bytes = Self::record_bytes(&rec);
        if bytes > self.max_bytes {
            return;
        }
        if let Some((_, old_bytes, _)) = self.entries.remove(&page_id) {
            self.current_bytes = self.current_bytes.saturating_sub(old_bytes);
        }
        while self.entries.len() >= self.max_entries
            || self.current_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some((&lru_pid, _)) = self.entries.iter().min_by_key(|(_, (lu, _, _))| *lu) else {
                break;
            };
            if let Some((_, eb, _)) = self.entries.remove(&lru_pid) {
                self.current_bytes = self.current_bytes.saturating_sub(eb);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.entries.insert(page_id, (self.tick, bytes, rec));
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }
}

/// Persistent out-of-core SSD session store holding an exclusive OS file lock for its entire lifetime.
pub struct DiskSessionStore {
    _session_lock: OsFileLock,
    session_dir: PathBuf,
    manifest_path: PathBuf,
    ring_tail_path: PathBuf,
    geometry: ModelGeometry,
    max_warm_bytes: u64,
    aligned_page_bytes: u64,
    quantized_page_bytes: usize,
    layer_tensor_q_bytes: usize,
    manifest: ManifestIndex,
    page_file: PageBlockFile,
    wal_file: File,
    wal_read_handle: Mutex<File>,
    wal_frame_lens: HashMap<PageId, u32>,
    wal_cache: Mutex<WalFrameCache>,
    wal_write_cursor: u64,
    tier_mgr: Option<WarmColdTierManager>,
    restored_pages: Vec<RestoredSessionPage>,
    restored_ring_tail: Option<RestoredRingTail>,
    next_page_id: PageId,
    next_logical_pos: LogicalPos,
    manifest_dirty: bool,
    pending_dir_sync: bool,
    pending_compaction: bool,
    unconfirmed_protected_slots: HashSet<u64>,
    #[cfg(test)]
    fail_dir_sync_remaining: usize,
    #[cfg(test)]
    fail_manifest_rename_remaining: usize,
}

impl DiskSessionStore {
    /// Acquires `.mugen_session.lock` exclusively and opens or initializes `session_dir`.
    pub fn open_or_create(
        session_dir: &Path,
        config: &MugenConfig,
        model_weights_hash: [u8; 16],
        vocab_hash: u64,
    ) -> Result<Self> {
        config.validate()?;
        fs::create_dir_all(session_dir)?;
        let lock_path = session_dir.join(".mugen_session.lock");
        let lock = OsFileLock::acquire_with_timeout(&lock_path, 50, Duration::from_millis(20))
            .map_err(|e| match e {
                LockAcquireError::TimedOut => MugenError::OutOfCapacity(format!(
                    "session directory is locked by another handle: {}",
                    session_dir.display()
                )),
                LockAcquireError::ReadOnlyOrPermissionDenied(ioe) | LockAcquireError::Io(ioe) => {
                    MugenError::from(ioe)
                }
            })?;
        Self::open_or_create_with_lock_and_init_quota(
            lock,
            session_dir,
            config,
            model_weights_hash,
            vocab_hash,
            None,
        )
    }

    pub fn open_or_create_with_lock(
        session_lock: OsFileLock,
        session_dir: &Path,
        config: &MugenConfig,
        model_weights_hash: [u8; 16],
        vocab_hash: u64,
    ) -> Result<Self> {
        Self::open_or_create_with_lock_and_init_quota(
            session_lock,
            session_dir,
            config,
            model_weights_hash,
            vocab_hash,
            None,
        )
    }

    /// Opens or initializes `session_dir` with an existing `OsFileLock` and optional initial
    /// persisted `max_warm_bytes` written atomically BEFORE `manifest.mgidx` publication (`D54-R2-1`).
    pub fn open_or_create_with_lock_and_init_quota(
        session_lock: OsFileLock,
        session_dir: &Path,
        config: &MugenConfig,
        model_weights_hash: [u8; 16],
        vocab_hash: u64,
        init_persisted_max_warm_bytes: Option<u64>,
    ) -> Result<Self> {
        config.validate()?;
        fs::create_dir_all(session_dir)?;

        if fs::symlink_metadata(session_dir.join(".mugen_gc_journal")).is_ok() {
            return Err(MugenError::CorruptHeader(format!(
                "pending .mugen_gc_journal detected in {}; run `mugen verify` or `mugen gc` to complete interrupted GC recovery first",
                session_dir.display()
            )));
        }

        let manifest_path = session_dir.join("manifest.mgidx");
        let pages_path = session_dir.join("pages.mgpage");
        let wal_path = session_dir.join("tokens.mgtok");
        let ring_tail_path = session_dir.join("ring_tail.mgring");
        let session_cfg_path = session_dir.join("session_config.mgcfg");

        let geom = config.geometry;
        let expected_sig =
            MugenModelSignature::from_geometry(&geom, model_weights_hash, vocab_hash);
        let aligned_page_bytes = geom.aligned_page_bytes();
        let quantized_page_bytes = geom.quantized_page_bytes();
        let n_layer_usize = usize::from(geom.n_layer);
        let layer_tensor_q_bytes = quantized_page_bytes / (n_layer_usize * 2);

        if !manifest_path.exists() {
            // Clean up uncommitted 0-record stubs (including uncommitted session_config.mgcfg!)
            // left by an interrupted initial creation (`D52-5`, `D54-R2-1`).
            cleanup_interrupted_empty_init_or_reject(
                session_dir,
                &pages_path,
                &wal_path,
                &ring_tail_path,
                &session_cfg_path,
            )?;

            let effective_init_warm_bytes =
                init_persisted_max_warm_bytes.unwrap_or(config.max_warm_bytes);

            let mut wal_file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&wal_path)?;
            wal_file.write_all(&TokenWal::header_bytes())?;
            wal_file.sync_all()?;

            recreate_empty_pages_file(&pages_path, None, expected_sig, aligned_page_bytes)?;

            // Devin D54-R2-1 & D52-R6-1: Embed initial `max_warm_bytes` directly inside `manifest.mgidx`
            // so session publication and quota persistence happen in ONE single atomic rename!
            let mut manifest = ManifestIndex::new(expected_sig);
            manifest.set_persisted_max_warm_bytes(init_persisted_max_warm_bytes);
            manifest.write_atomic(&manifest_path)?;

            let page_file = PageBlockFile::open_rw(&pages_path)?;
            let tier_mgr =
                build_tier_manager_for_quota(effective_init_warm_bytes, aligned_page_bytes)?;

            return Ok(Self {
                _session_lock: session_lock,
                session_dir: session_dir.to_path_buf(),
                manifest_path,
                ring_tail_path,
                geometry: geom,
                max_warm_bytes: effective_init_warm_bytes,
                aligned_page_bytes,
                quantized_page_bytes,
                layer_tensor_q_bytes,
                manifest,
                page_file,
                wal_read_handle: Mutex::new(wal_file.try_clone()?),
                wal_frame_lens: HashMap::new(),
                wal_cache: Mutex::new(WalFrameCache::new(
                    DEFAULT_WAL_CACHE_MAX_ENTRIES,
                    DEFAULT_WAL_CACHE_MAX_BYTES,
                )),
                wal_file,
                wal_write_cursor: WAL_FILE_MAGIC.len() as u64,
                tier_mgr,
                restored_pages: Vec::new(),
                restored_ring_tail: None,
                next_page_id: 0,
                next_logical_pos: 0,
                manifest_dirty: false,
                pending_dir_sync: false,
                pending_compaction: false,
                unconfirmed_protected_slots: HashSet::new(),
                #[cfg(test)]
                fail_dir_sync_remaining: 0,
                #[cfg(test)]
                fail_manifest_rename_remaining: 0,
            });
        }

        // Devin D52-R7-2: Under session lock, migrate any interrupted legacy `.mugen_quota_journal`
        // into a single `MIDQ` `manifest.mgidx` commit before reading `manifest.mgidx`!
        migrate_legacy_quota_journal_locked(&session_lock, session_dir)?;

        let manifest_raw = read_bounded_manifest_bytes(&manifest_path)?;
        let mut manifest = ManifestIndex::from_bytes(&manifest_raw)?;
        // Durably pin the observed `manifest.mgidx` directory entry before any reopen WAL or Warm KV
        // truncation can shrink files below a not-yet-synced manifest replacement (`D52-R2-1`, `D52-R3-1`).
        sync_parent_dir(&manifest_path)?;

        // Devin D52-R2-6, D52-R6-1 & D52-R7-1: Only read legacy `session_config.mgcfg` when
        // `manifest.mgidx` does NOT already carry an authoritative `MIDQ` quota, so a truncated
        // leftover `session_config.mgcfg` never blocks opening a valid `MIDQ` session!
        if manifest.persisted_max_warm_bytes().is_none() {
            if let Some(lq) =
                read_session_config_file(&session_cfg_path)?.and_then(|c| c.max_warm_bytes)
            {
                manifest.set_persisted_max_warm_bytes(Some(lq));
            }
        }
        let effective_max_warm_bytes = manifest
            .persisted_max_warm_bytes()
            .unwrap_or(config.max_warm_bytes);
        let raw_ring_tail = read_ring_tail_file(&ring_tail_path)?;
        let ring_tail_has_tokens = raw_ring_tail
            .as_ref()
            .is_some_and(|t| !t.entries.is_empty() || !t.utf8_carry.is_empty());
        let wal_has_frames =
            fs::metadata(&wal_path).is_ok_and(|m| m.len() > WAL_FILE_MAGIC.len() as u64);

        let mut bound_unbound_init = false;
        if manifest.is_empty()
            && !ring_tail_has_tokens
            && !wal_has_frames
            && manifest.signature().vocab_hash == 0
        {
            let cur = manifest.signature();
            if cur.n_layer != expected_sig.n_layer
                || cur.n_head_kv != expected_sig.n_head_kv
                || cur.head_dim != expected_sig.head_dim
                || cur.page_tokens != expected_sig.page_tokens
                || cur.quant_type != expected_sig.quant_type
                || cur.rope_style() != expected_sig.rope_style()
            {
                return Err(MugenError::SignatureMismatch(
                    "pre-initialized session geometry mismatches model geometry".to_string(),
                ));
            }
            if *cur != expected_sig {
                manifest.set_signature(expected_sig);
                manifest.write_atomic(&manifest_path)?;
                recreate_empty_pages_file(
                    &pages_path,
                    Some(&manifest_path),
                    expected_sig,
                    aligned_page_bytes,
                )?;
                bound_unbound_init = true;
            }
        }

        let verdict = if bound_unbound_init {
            CompatibilityVerdict::ExactDirectMount
        } else {
            manifest.signature().check_compatibility(&expected_sig)
        };

        match verdict {
            CompatibilityVerdict::IncompatibleVocab => {
                return Err(MugenError::SignatureMismatch(
                    "incompatible model vocabulary hash or page_tokens".to_string(),
                ));
            }
            CompatibilityVerdict::FallbackModeBTokenOnly
                if config.fallback_policy != FallbackPolicy::AutoDemoteModeB =>
            {
                return Err(MugenError::SignatureMismatch(
                    "model signature changed under FallbackPolicy::StrictReject".to_string(),
                ));
            }
            _ => {}
        }

        if !wal_path.exists() {
            if !manifest.is_empty() {
                return Err(MugenError::CorruptHeader(format!(
                    "missing tokens.mgtok in {}",
                    session_dir.display()
                )));
            }
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&wal_path)?;
            f.write_all(&TokenWal::header_bytes())?;
            f.sync_all()?;
        }

        let wal_raw = fs::read(&wal_path)?;
        let (frames, valid_prefix) = TokenWal::recover_frames_with_offsets(&wal_raw)?;
        let mut wal_by_offset: HashMap<u64, (usize, TokenWalRecord)> =
            HashMap::with_capacity(frames.len());
        for (start_off, end_off, rec) in frames {
            wal_by_offset.insert(start_off, (end_off, rec));
        }

        let entries_snapshot = manifest.entries().into_iter().cloned().collect::<Vec<_>>();
        let mut restored_pages = Vec::with_capacity(entries_snapshot.len());
        let mut wal_frame_lens: HashMap<PageId, u32> =
            HashMap::with_capacity(entries_snapshot.len());
        let mut committed_wal_end = WAL_FILE_MAGIC.len();
        let mut next_page_id: PageId = 0;
        let mut next_logical_pos: LogicalPos = 0;

        for entry in &entries_snapshot {
            let Some((frame_end, rec)) = wal_by_offset.get(&entry.tok_offset) else {
                return Err(MugenError::CorruptRecord(format!(
                    "manifest page_id={} tok_offset={} missing from tokens.mgtok",
                    entry.page_id, entry.tok_offset
                )));
            };
            if rec.page_id != entry.page_id
                || rec.logical_pos_start != entry.logical_pos_start
                || rec.tokens.len() != entry.tok_count as usize
            {
                return Err(MugenError::CorruptRecord(format!(
                    "tokens.mgtok record mismatch for page_id={} at offset={}",
                    entry.page_id, entry.tok_offset
                )));
            }
            committed_wal_end = committed_wal_end.max(*frame_end);
            next_page_id = next_page_id.max(
                entry
                    .page_id
                    .checked_add(1)
                    .ok_or_else(|| MugenError::OutOfCapacity("page_id overflow".into()))?,
            );
            let end_pos = entry
                .logical_pos_start
                .checked_add(u64::from(entry.tok_count))
                .ok_or_else(|| MugenError::OutOfCapacity("logical_pos overflow".into()))?;
            next_logical_pos = next_logical_pos.max(end_pos);

            if let Some(flen) = frame_end.checked_sub(entry.tok_offset as usize) {
                if let Ok(flen_u32) = u32::try_from(flen) {
                    wal_frame_lens.insert(entry.page_id, flen_u32);
                }
            }
            restored_pages.push(RestoredSessionPage {
                page_id: entry.page_id,
                logical_pos_start: entry.logical_pos_start,
                tier: entry.tier,
                unix_ts: entry.unix_ts,
                tokens: rec.tokens.clone(),
                utf8_text: rec.utf8_text.clone(),
                key_sketch: manifest.get_key_sketch(entry.page_id),
            });
        }

        let target_wal_len = committed_wal_end.min(valid_prefix);
        let mut wal_file = OpenOptions::new().read(true).write(true).open(&wal_path)?;
        if wal_raw.len() != target_wal_len {
            wal_file.set_len(target_wal_len as u64)?;
            wal_file.sync_all()?;
        }
        wal_file.seek(SeekFrom::Start(target_wal_len as u64))?;

        // Devin D52-R2-3: Recompute `utf8_carry` across any drained already-evicted prefix tokens so
        // multi-byte characters straddling the page boundary (e.g. `E3 81` | `82`) remain intact!
        let restored_ring_tail = match raw_ring_tail {
            Some(mut tail) => {
                if next_page_id > 0 && tail.logical_start < next_logical_pos {
                    let overlap = next_logical_pos - tail.logical_start;
                    if overlap > tail.entries.len() as u64 {
                        // Devin D52-R3-2: Strictly exceeding `tail.entries.len()` means unrecorded tokens
                        // were evicted past the end of this stale `ring_tail.mgring`, so any partial UTF-8
                        // prefix from the old tail must be discarded rather than carried across the gap!
                        tail.entries.clear();
                        tail.utf8_carry.clear();
                    } else if overlap == tail.entries.len() as u64 {
                        let drained_all: Vec<Vec<u8>> =
                            tail.entries.drain(..).map(|(_, b)| b).collect();
                        let _ = assemble_valid_utf8_with_carry(&drained_all, &mut tail.utf8_carry);
                    } else {
                        let drained_prefix: Vec<Vec<u8>> = tail
                            .entries
                            .drain(..(overlap as usize))
                            .map(|(_, b)| b)
                            .collect();
                        let _ =
                            assemble_valid_utf8_with_carry(&drained_prefix, &mut tail.utf8_carry);
                    }
                    tail.logical_start = next_logical_pos;
                }
                if tail.entries.is_empty()
                    && tail.utf8_carry.is_empty()
                    && tail.logical_start <= next_logical_pos
                {
                    None
                } else {
                    Some(tail)
                }
            }
            None => None,
        };

        if verdict == CompatibilityVerdict::FallbackModeBTokenOnly {
            for entry in &entries_snapshot {
                if let Some(m) = manifest.get_mut(entry.page_id) {
                    m.tier = TierState::ColdTok;
                    m.kvpage_offset = 0;
                    m.kvpage_len = 0;
                    m.payload_crc32c = 0;
                }
            }
            for rp in &mut restored_pages {
                rp.tier = TierState::ColdTok;
            }
            manifest.set_signature(expected_sig);
            manifest.write_atomic(&manifest_path)?;
            recreate_empty_pages_file(
                &pages_path,
                Some(&manifest_path),
                expected_sig,
                aligned_page_bytes,
            )?;
        }

        let has_warm_in_manifest = manifest
            .entries()
            .iter()
            .any(|e| e.tier == TierState::WarmKv);
        if !pages_path.exists() {
            if has_warm_in_manifest {
                return Err(MugenError::CorruptHeader(format!(
                    "missing pages.mgpage while manifest lists WarmKv pages in {}",
                    session_dir.display()
                )));
            }
            recreate_empty_pages_file(
                &pages_path,
                Some(&manifest_path),
                expected_sig,
                aligned_page_bytes,
            )?;
        }

        let mut page_file = match PageBlockFile::open_rw(&pages_path) {
            Ok(pf)
                if pf.signature().check_compatibility(&expected_sig)
                    == CompatibilityVerdict::ExactDirectMount
                    && pf.aligned_page_bytes() == aligned_page_bytes =>
            {
                pf
            }
            _ if !has_warm_in_manifest => {
                recreate_empty_pages_file(
                    &pages_path,
                    Some(&manifest_path),
                    expected_sig,
                    aligned_page_bytes,
                )?;
                PageBlockFile::open_rw(&pages_path)?
            }
            _ => {
                return Err(MugenError::CorruptHeader(
                    "pages.mgpage header signature or aligned_page_bytes mismatches session geometry"
                        .to_string(),
                ));
            }
        };

        let page_file_len = fs::metadata(&pages_path)?.len();
        let mut occupied_slots: HashMap<u64, PageId> = HashMap::new();
        for entry in manifest.entries() {
            if entry.tier == TierState::WarmKv {
                if entry.kvpage_offset < DISK_PAGE_ALIGN
                    || (entry.kvpage_offset - DISK_PAGE_ALIGN) % aligned_page_bytes != 0
                {
                    return Err(MugenError::CorruptRecord(format!(
                        "misaligned WarmKv offset {} for page_id={}",
                        entry.kvpage_offset, entry.page_id
                    )));
                }
                let slot_idx = (entry.kvpage_offset - DISK_PAGE_ALIGN) / aligned_page_bytes;
                let slot_end = entry
                    .kvpage_offset
                    .checked_add(aligned_page_bytes)
                    .ok_or_else(|| MugenError::CorruptRecord("WarmKv slot end overflow".into()))?;
                if slot_end > page_file_len {
                    return Err(MugenError::CorruptRecord(format!(
                        "WarmKv slot {slot_idx} exceeds pages.mgpage length ({page_file_len})"
                    )));
                }
                if occupied_slots.insert(slot_idx, entry.page_id).is_some() {
                    return Err(MugenError::CorruptRecord(format!(
                        "duplicate WarmKv slot {slot_idx} in manifest.mgidx"
                    )));
                }
                let _ = page_file.read_slot(
                    entry.kvpage_offset,
                    entry.kvpage_len as usize,
                    entry.payload_crc32c,
                )?;
            }
        }

        let mut manifest_changed = false;
        let tier_mgr =
            if effective_max_warm_bytes < DISK_PAGE_ALIGN.saturating_add(aligned_page_bytes) {
                for entry in manifest.entries().into_iter().cloned().collect::<Vec<_>>() {
                    if entry.tier == TierState::WarmKv {
                        if let Some(m) = manifest.get_mut(entry.page_id) {
                            m.tier = TierState::ColdTok;
                            m.kvpage_offset = 0;
                            m.kvpage_len = 0;
                            m.payload_crc32c = 0;
                            manifest_changed = true;
                        }
                    }
                }
                for rp in &mut restored_pages {
                    rp.tier = TierState::ColdTok;
                }
                None
            } else {
                let mut mgr = WarmColdTierManager::from_restored_entries(
                    effective_max_warm_bytes,
                    aligned_page_bytes,
                    &manifest.entries(),
                )?;
                let demoted = mgr.compact_to_quota(effective_max_warm_bytes)?;
                if !demoted.is_empty() {
                    let demoted_set: HashSet<PageId> = demoted.into_iter().collect();
                    for pid in &demoted_set {
                        if let Some(m) = manifest.get_mut(*pid) {
                            m.tier = TierState::ColdTok;
                            m.kvpage_offset = 0;
                            m.kvpage_len = 0;
                            m.payload_crc32c = 0;
                            manifest_changed = true;
                        }
                    }
                    for rp in &mut restored_pages {
                        if demoted_set.contains(&rp.page_id) {
                            rp.tier = TierState::ColdTok;
                        }
                    }
                }
                Some(mgr)
            };

        if manifest_changed {
            manifest.write_atomic(&manifest_path)?;
        }

        let mut store = Self {
            _session_lock: session_lock,
            session_dir: session_dir.to_path_buf(),
            manifest_path,
            ring_tail_path,
            geometry: geom,
            max_warm_bytes: effective_max_warm_bytes,
            aligned_page_bytes,
            quantized_page_bytes,
            layer_tensor_q_bytes,
            manifest,
            page_file,
            wal_read_handle: Mutex::new(wal_file.try_clone()?),
            wal_frame_lens,
            wal_cache: Mutex::new(WalFrameCache::new(
                DEFAULT_WAL_CACHE_MAX_ENTRIES,
                DEFAULT_WAL_CACHE_MAX_BYTES,
            )),
            wal_file,
            wal_write_cursor: target_wal_len as u64,
            tier_mgr,
            restored_pages,
            restored_ring_tail,
            next_page_id,
            next_logical_pos,
            manifest_dirty: false,
            pending_dir_sync: false,
            pending_compaction: false,
            unconfirmed_protected_slots: HashSet::new(),
            #[cfg(test)]
            fail_dir_sync_remaining: 0,
            #[cfg(test)]
            fail_manifest_rename_remaining: 0,
        };
        store.compact_and_truncate_warm_file()?;
        Ok(store)
    }

    #[must_use]
    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    #[must_use]
    pub fn max_warm_bytes(&self) -> u64 {
        self.max_warm_bytes
    }

    #[must_use]
    pub fn initial_step_tick(&self) -> u64 {
        self.tier_mgr
            .as_ref()
            .map_or(0, WarmColdTierManager::latest_tick)
    }

    #[must_use]
    pub fn restored_pages(&self) -> &[RestoredSessionPage] {
        &self.restored_pages
    }

    #[must_use]
    pub fn wal_write_cursor(&self) -> u64 {
        self.wal_write_cursor
    }

    #[must_use]
    pub fn selector_checkpoint_path(&self) -> PathBuf {
        self.session_dir.join(SELECTOR_CHECKPOINT_FILENAME)
    }

    /// Atomically persists `selector.mgidx` at the current WAL write cursor (`#141`).
    pub fn write_selector_checkpoint(&self, selector: &BuiltinMinHashSelector) -> Result<()> {
        let ckpt = SelectorCheckpoint::from_selector(
            selector,
            *self.manifest.signature(),
            self.wal_write_cursor,
        );
        ckpt.write_atomic(&self.selector_checkpoint_path())
    }

    /// Attempts to load and validate `selector.mgidx` for fast cold resume (`#141`).
    /// Returns `None` on missing, corrupt, signature-mismatched, or WAL-truncated checkpoints
    /// so `open_session` can safely fall back to full WAL rebuild.
    pub fn try_load_selector_checkpoint(
        &self,
        config: SelectorConfig,
    ) -> Option<(BuiltinMinHashSelector, u64)> {
        let path = self.selector_checkpoint_path();
        let ckpt =
            SelectorCheckpoint::read_from_path(&path, Some(self.manifest.signature())).ok()?;
        let wal_off = ckpt.checkpoint_wal_offset;
        if wal_off > self.wal_write_cursor
            || ckpt.checkpoint_page_count > self.restored_pages.len() as u64
        {
            return None;
        }
        let sel = ckpt.into_selector(config).ok()?;
        Some((sel, wal_off))
    }

    #[must_use]
    pub fn wal_location_of(&self, page_id: PageId) -> Option<(u64, u32)> {
        let entry = self.manifest.get(page_id)?;
        let flen = *self.wal_frame_lens.get(&page_id)?;
        if flen == 0 {
            None
        } else {
            Some((entry.tok_offset, flen))
        }
    }

    #[must_use]
    pub fn wal_cache_stats(&self) -> (usize, usize, u64, u64) {
        let guard = self.wal_cache.lock().expect("wal_cache mutex poisoned");
        (
            guard.len(),
            guard.current_bytes(),
            guard.cache_hits,
            guard.disk_reads,
        )
    }

    /// Fetches `TokenWalRecord`s for `page_ids` using the bounded LRU `WalFrameCache` and
    /// ascending-offset coalesced `.mgtok` reads (`#137`, `F-B18`, `F-B19`).
    pub fn read_wal_records_cached(&self, page_ids: &[PageId]) -> Result<Vec<TokenWalRecord>> {
        if page_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<TokenWalRecord>> = vec![None; page_ids.len()];
        let mut misses: Vec<(usize, PageId, u64, usize)> = Vec::new();
        {
            let mut cache = self.wal_cache.lock().expect("wal_cache mutex poisoned");
            for (i, &pid) in page_ids.iter().enumerate() {
                if let Some(rec) = cache.get(pid) {
                    results[i] = Some(rec);
                } else {
                    let Some((off, flen)) = self.wal_location_of(pid) else {
                        return Err(MugenError::CorruptRecord(format!(
                            "missing WAL location for page_id {pid}"
                        )));
                    };
                    misses.push((i, pid, off, flen as usize));
                }
            }
        }

        if !misses.is_empty() {
            let locs: Vec<(u64, usize)> = misses
                .iter()
                .map(|&(_, _, off, flen)| (off, flen))
                .collect();
            {
                let mut reader = self
                    .wal_read_handle
                    .lock()
                    .expect("wal_read_handle mutex poisoned");
                let (recs, stats) = TokenWal::read_frames_coalesced_from_file(&mut reader, &locs)?;
                let mut cache = self.wal_cache.lock().expect("wal_cache mutex poisoned");
                cache.disk_reads = cache
                    .disk_reads
                    .saturating_add(stats.io_spans_issued as u64);
                for ((orig_i, pid, _, _), rec) in misses.into_iter().zip(recs) {
                    cache.insert(pid, rec.clone());
                    results[orig_i] = Some(rec);
                }
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("all requested WAL records resolved"))
            .collect())
    }

    pub fn get_page_tokens_cached(&self, page_id: PageId) -> Result<Vec<TokenId>> {
        let mut recs = self.read_wal_records_cached(&[page_id])?;
        Ok(recs.pop().map(|r| r.tokens).unwrap_or_default())
    }

    #[must_use]
    pub fn peek_restored_ring_tail(&self) -> Option<&RestoredRingTail> {
        self.restored_ring_tail.as_ref()
    }

    pub fn take_restored_ring_tail(&mut self) -> Option<RestoredRingTail> {
        self.restored_ring_tail.take()
    }

    #[must_use]
    pub fn resume_ring_logical_start(&self) -> LogicalPos {
        match &self.restored_ring_tail {
            Some(tail) => tail.logical_start.max(self.next_logical_pos),
            None => self.next_logical_pos,
        }
    }

    pub fn write_ring_tail(
        &self,
        logical_start: LogicalPos,
        utf8_carry: &[u8],
        entries: &[(TokenId, Vec<u8>)],
    ) -> Result<()> {
        let encoded = encode_ring_tail_bytes(logical_start, utf8_carry, entries)?;
        write_atomic_sibling(&self.ring_tail_path, Some(&self.manifest_path), &encoded)
    }

    pub fn persist_max_warm_bytes_config(&mut self, max_warm_bytes: Option<u64>) -> Result<()> {
        let mut staged = self.manifest.clone();
        staged.set_persisted_max_warm_bytes(max_warm_bytes);
        staged.write_atomic(&self.manifest_path)?;
        self.manifest = staged;
        self.manifest_dirty = false;
        self.pending_dir_sync = false;
        self.unconfirmed_protected_slots.clear();
        Ok(())
    }

    #[must_use]
    pub fn next_page_id(&self) -> PageId {
        self.next_page_id
    }

    #[must_use]
    pub fn next_logical_pos(&self) -> LogicalPos {
        self.next_logical_pos
    }

    #[must_use]
    pub fn quantized_page_bytes(&self) -> usize {
        self.quantized_page_bytes
    }

    #[must_use]
    pub fn layer_tensor_q_bytes(&self) -> usize {
        self.layer_tensor_q_bytes
    }

    #[must_use]
    pub fn tier_of(&self, page_id: PageId) -> Option<TierState> {
        self.manifest.get(page_id).map(|e| e.tier)
    }

    fn warm_slots_of(manifest: &ManifestIndex, aligned_page_bytes: u64) -> HashSet<u64> {
        manifest
            .entries()
            .into_iter()
            .filter_map(|e| {
                if e.tier == TierState::WarmKv && e.kvpage_offset >= DISK_PAGE_ALIGN {
                    Some((e.kvpage_offset - DISK_PAGE_ALIGN) / aligned_page_bytes)
                } else {
                    None
                }
            })
            .collect()
    }

    fn protected_min_slots(&self) -> u64 {
        self.unconfirmed_protected_slots
            .iter()
            .copied()
            .map(|s| s.saturating_add(1))
            .max()
            .unwrap_or(0)
    }

    fn try_confirm_parent_dir_sync(&mut self) -> Result<()> {
        #[cfg(test)]
        if self.fail_dir_sync_remaining > 0 {
            self.fail_dir_sync_remaining -= 1;
            self.pending_dir_sync = true;
            return Err(MugenError::from(std::io::Error::other(
                "injected parent directory sync failure",
            )));
        }

        match sync_parent_dir(&self.manifest_path) {
            Ok(()) => {
                self.pending_dir_sync = false;
                self.unconfirmed_protected_slots.clear();
                Ok(())
            }
            Err(e) => {
                self.pending_dir_sync = true;
                Err(e)
            }
        }
    }

    pub fn set_max_warm_bytes(&mut self, new_max_warm_bytes: u64) -> Result<Vec<PageId>> {
        if self.pending_dir_sync {
            let _ = self.try_confirm_parent_dir_sync();
        }

        let mut staged_manifest = self.manifest.clone();
        staged_manifest.set_persisted_max_warm_bytes(Some(new_max_warm_bytes));
        let mut demoted_ids = Vec::new();
        let staged_mgr =
            if new_max_warm_bytes < DISK_PAGE_ALIGN.saturating_add(self.aligned_page_bytes) {
                for entry in staged_manifest
                    .entries()
                    .into_iter()
                    .cloned()
                    .collect::<Vec<_>>()
                {
                    if entry.tier == TierState::WarmKv {
                        demoted_ids.push(entry.page_id);
                        if let Some(m) = staged_manifest.get_mut(entry.page_id) {
                            m.tier = TierState::ColdTok;
                            m.kvpage_offset = 0;
                            m.kvpage_len = 0;
                            m.payload_crc32c = 0;
                        }
                    }
                }
                None
            } else if let Some(ref cur_mgr) = self.tier_mgr {
                let mut mgr = cur_mgr.clone();
                demoted_ids = mgr.compact_to_quota(new_max_warm_bytes)?;
                for &pid in &demoted_ids {
                    if let Some(m) = staged_manifest.get_mut(pid) {
                        m.tier = TierState::ColdTok;
                        m.kvpage_offset = 0;
                        m.kvpage_len = 0;
                        m.payload_crc32c = 0;
                    }
                }
                Some(mgr)
            } else {
                Some(WarmColdTierManager::from_restored_entries(
                    new_max_warm_bytes,
                    self.aligned_page_bytes,
                    &staged_manifest.entries(),
                )?)
            };

        // Devin D52-R6-1 & D52-R6-2: Publish BOTH `persisted_max_warm_bytes` AND any demoted page
        // entries together in ONE single atomic `manifest.mgidx` rename (`MIDQ`)!
        // - Pre-rename failure: remove `tmp_man`, leave disk & memory untouched, and return `Err`.
        // - Post-rename `sync_parent_dir` failure: `manifest.mgidx` IS already live on disk, so commit
        //   memory in lockstep, protect prior Warm KV slots via `unconfirmed_protected_slots`, defer
        //   directory sync & file truncation to `flush()`, and return `Ok(demoted_ids)`!
        let prev_warm_slots = Self::warm_slots_of(&self.manifest, self.aligned_page_bytes);
        let tmp_man = staged_manifest.stage_to_sibling_temp(&self.manifest_path)?;

        #[cfg(test)]
        if self.fail_manifest_rename_remaining > 0 {
            self.fail_manifest_rename_remaining -= 1;
            let _ = fs::remove_file(&tmp_man);
            return Err(MugenError::from(std::io::Error::other(
                "injected pre-publish manifest rename failure",
            )));
        }

        if let Err(e) = fs::rename(&tmp_man, &self.manifest_path) {
            let _ = fs::remove_file(&tmp_man);
            return Err(MugenError::from(e));
        }

        self.manifest = staged_manifest;
        self.tier_mgr = staged_mgr;
        self.max_warm_bytes = new_max_warm_bytes;
        self.manifest_dirty = false;
        self.unconfirmed_protected_slots.extend(prev_warm_slots);

        if self.try_confirm_parent_dir_sync().is_ok() {
            if self.compact_and_truncate_warm_file().is_err() {
                self.pending_compaction = true;
            }
        } else {
            self.pending_compaction = true;
        }
        Ok(demoted_ids)
    }

    fn compact_and_truncate_warm_file(&mut self) -> Result<()> {
        // Devin D52-R3-1: NEVER relocate or truncate Warm KV slots referenced by a previously
        // durable manifest until `sync_parent_dir` has confirmed the new manifest directory entry!
        if self.pending_dir_sync && self.try_confirm_parent_dir_sync().is_err() {
            self.pending_compaction = true;
            return Ok(());
        }

        let Some(ref mut mgr) = self.tier_mgr else {
            self.page_file.truncate_to_slots(0)?;
            self.pending_compaction = false;
            return Ok(());
        };
        if mgr.warm_page_count() == 0 {
            self.page_file.truncate_to_slots(0)?;
            self.pending_compaction = false;
            return Ok(());
        }

        let max_slots = mgr.max_warm_slots();
        let assignments = mgr.warm_slot_assignments();
        let mut committed_live: HashSet<u64> = assignments.iter().map(|&(_, s)| s).collect();
        committed_live.extend(self.unconfirmed_protected_slots.iter().copied());
        let mut staged_manifest = self.manifest.clone();
        let mut staged_mgr = mgr.clone();
        let mut relocated_any = false;

        for (pid, old_slot) in assignments {
            if old_slot < max_slots {
                continue;
            }
            let Some(new_slot) = staged_mgr.pop_low_free_slot(max_slots, &committed_live) else {
                break;
            };
            let Some(entry) = staged_manifest.get(pid).cloned() else {
                continue;
            };
            let payload = self.page_file.read_slot(
                entry.kvpage_offset,
                entry.kvpage_len as usize,
                entry.payload_crc32c,
            )?;
            let (new_offset, new_crc) = self.page_file.write_slot(new_slot, &payload)?;
            let _ = staged_mgr.relocate_warm_slot(pid, new_slot)?;
            committed_live.insert(new_slot);
            if let Some(m) = staged_manifest.get_mut(pid) {
                m.kvpage_offset = new_offset;
                m.payload_crc32c = new_crc;
                relocated_any = true;
            }
        }

        if relocated_any {
            let prev_warm_slots = Self::warm_slots_of(&self.manifest, self.aligned_page_bytes);
            self.page_file.sync_all()?;
            let tmp_man = staged_manifest.stage_to_sibling_temp(&self.manifest_path)?;
            if let Err(e) = fs::rename(&tmp_man, &self.manifest_path) {
                let _ = fs::remove_file(&tmp_man);
                return Err(MugenError::from(e));
            }
            self.manifest = staged_manifest;
            self.tier_mgr = Some(staged_mgr);
            self.manifest_dirty = false;
            self.unconfirmed_protected_slots.extend(prev_warm_slots);
            // Only proceed to physical truncation once the relocated manifest directory entry is durable!
            if self.try_confirm_parent_dir_sync().is_err() {
                self.pending_compaction = true;
                return Ok(());
            }
        }

        if let Some(ref cur_mgr) = self.tier_mgr {
            let target_slots = cur_mgr.high_water_slots().max(self.protected_min_slots());
            let expected_len = DISK_PAGE_ALIGN
                .saturating_add(target_slots.saturating_mul(self.aligned_page_bytes));
            let actual_len = fs::metadata(self.session_dir.join("pages.mgpage"))?.len();
            if actual_len > expected_len {
                self.page_file.truncate_to_slots(target_slots)?;
            }
        }
        self.pending_compaction = false;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn persist_evicted_page(
        &mut self,
        page_id: PageId,
        logical_pos_start: LogicalPos,
        tokens: &[TokenId],
        utf8_text: &str,
        quantized_full_page: Option<&[u8]>,
        importance_score: f32,
        step_tick: u64,
        unix_ts: i64,
    ) -> Result<(TierState, Vec<PageId>)> {
        let single = [EvictedPageInput {
            page_id,
            logical_pos_start,
            tokens,
            utf8_text,
            quantized_full_page,
            importance_score,
            key_sketch: None,
        }];
        let mut report = self.persist_evicted_batch(&single, None, step_tick, unix_ts)?;
        let out = report.pages.pop().expect("single batch element");
        Ok((out.tier, out.demoted_warm_page_ids))
    }

    /// Two-phase batch-atomic eviction persistence (`D52-3`, `D52-R2-1`, `D52-R2-2`, `D52-R3-1`):
    /// - **Pre-Commit**: Appends WAL frames, writes disjoint Warm slots (avoiding both current live
    ///   slots and any `unconfirmed_protected_slots` from an earlier unconfirmed directory sync), and
    ///   stages + `sync_all()`s `tmp_ring_tail` and `tmp_manifest`. Any failure before or during
    ///   `fs::rename(&tmp_manifest, &self.manifest_path)` rolls back WAL and leaves SSD & memory untouched.
    /// - **Post-Commit**: Once `fs::rename(&tmp_manifest, &self.manifest_path)` succeeds, WAL and
    ///   prior Warm KV slots are NEVER rolled back or truncated until `sync_parent_dir` confirms
    ///   the new manifest directory entry is durable on SSD.
    pub fn persist_evicted_batch(
        &mut self,
        batch: &[EvictedPageInput<'_>],
        ring_tail_checkpoint: Option<RingTailCheckpoint<'_>>,
        step_tick: u64,
        unix_ts: i64,
    ) -> Result<BatchPersistReport> {
        if self.pending_dir_sync {
            let _ = self.try_confirm_parent_dir_sync();
        }

        if batch.is_empty() {
            if let Some((ls, carry, entries)) = ring_tail_checkpoint {
                self.write_ring_tail(ls, carry, entries)?;
            }
            return Ok(BatchPersistReport {
                pages: Vec::new(),
                ring_tail_persisted: true,
            });
        }

        struct PreparedFrame {
            tok_count: u32,
            frame: Vec<u8>,
            mh64: u64,
        }
        let mut prepared = Vec::with_capacity(batch.len());
        for item in batch {
            let tok_count = u32::try_from(item.tokens.len())
                .map_err(|_| MugenError::OutOfCapacity("page token count overflows u32".into()))?;
            if let Some(qbytes) = item.quantized_full_page {
                if qbytes.len() != self.quantized_page_bytes {
                    return Err(MugenError::InvalidDimension(format!(
                        "expected quantized_full_page of {} bytes, got {}",
                        self.quantized_page_bytes,
                        qbytes.len()
                    )));
                }
            }
            let frame = TokenWal::try_encode_frame(&TokenWalRecord {
                page_id: item.page_id,
                logical_pos_start: item.logical_pos_start,
                tokens: item.tokens.to_vec(),
                utf8_text: item.utf8_text.to_string(),
                unix_ts,
            })?;
            prepared.push(PreparedFrame {
                tok_count,
                frame,
                mh64: minhash64(item.tokens),
            });
        }

        let encoded_ring_tail = match ring_tail_checkpoint {
            Some((ls, carry, entries)) => Some(encode_ring_tail_bytes(ls, carry, entries)?),
            None => None,
        };

        let orig_wal_cursor = self.wal_write_cursor;
        let mut staged_wal_cursor = orig_wal_cursor;
        let mut staged_manifest = self.manifest.clone();
        let mut staged_mgr = self.tier_mgr.clone();

        let prev_warm_slots = Self::warm_slots_of(&self.manifest, self.aligned_page_bytes);
        let mut forbidden_slots = prev_warm_slots.clone();
        forbidden_slots.extend(self.unconfirmed_protected_slots.iter().copied());

        let mut outcomes = Vec::with_capacity(batch.len());
        let mut next_pid = self.next_page_id;
        let mut next_lpos = self.next_logical_pos;
        let mut staged_ring_tail_tmp: Option<PathBuf> = None;
        let mut staged_manifest_tmp: Option<PathBuf> = None;

        let pre_commit_res = (|| -> Result<()> {
            self.wal_file.seek(SeekFrom::Start(orig_wal_cursor))?;
            let mut tok_offsets = Vec::with_capacity(batch.len());
            for pf in &prepared {
                let off = staged_wal_cursor;
                staged_wal_cursor = off.checked_add(pf.frame.len() as u64).ok_or_else(|| {
                    MugenError::OutOfCapacity("tokens.mgtok offset overflow".into())
                })?;
                self.wal_file.write_all(&pf.frame)?;
                tok_offsets.push(off);
            }
            self.wal_file.sync_data()?;

            for (idx, item) in batch.iter().enumerate() {
                let pf = &prepared[idx];
                let tok_offset = tok_offsets[idx];
                let item_tick = step_tick.saturating_add(idx as u64);

                let (tier, demoted_ids) = match (item.quantized_full_page, staged_mgr.as_mut()) {
                    (Some(qbytes), Some(mgr)) => {
                        let alloc = mgr.allocate_warm_slot_avoiding(
                            item.page_id,
                            item.importance_score,
                            item_tick,
                            &forbidden_slots,
                        )?;
                        forbidden_slots.insert(alloc.slot_idx);
                        for &victim_id in &alloc.demoted_page_ids {
                            if let Some(m) = staged_manifest.get_mut(victim_id) {
                                m.tier = TierState::ColdTok;
                                m.kvpage_offset = 0;
                                m.kvpage_len = 0;
                                m.payload_crc32c = 0;
                            }
                        }
                        let (byte_offset, payload_crc) =
                            self.page_file.write_slot(alloc.slot_idx, qbytes)?;
                        let kv_len = u32::try_from(qbytes.len()).map_err(|_| {
                            MugenError::OutOfCapacity("kvpage_len exceeds u32".into())
                        })?;
                        staged_manifest.try_upsert(PageEntry {
                            page_id: item.page_id,
                            logical_pos_start: item.logical_pos_start,
                            kvpage_offset: byte_offset,
                            kvpage_len: kv_len,
                            tok_offset,
                            tok_count: pf.tok_count,
                            tier: TierState::WarmKv,
                            unix_ts,
                            minhash64: pf.mh64,
                            payload_crc32c: payload_crc,
                        })?;
                        (TierState::WarmKv, alloc.demoted_page_ids)
                    }
                    _ => {
                        staged_manifest.try_upsert(PageEntry {
                            page_id: item.page_id,
                            logical_pos_start: item.logical_pos_start,
                            kvpage_offset: 0,
                            kvpage_len: 0,
                            tok_offset,
                            tok_count: pf.tok_count,
                            tier: TierState::ColdTok,
                            unix_ts,
                            minhash64: pf.mh64,
                            payload_crc32c: 0,
                        })?;
                        (TierState::ColdTok, Vec::new())
                    }
                };

                if let Some(sk) = item.key_sketch {
                    staged_manifest.set_key_sketch(item.page_id, sk);
                }
                next_pid = next_pid.max(item.page_id.saturating_add(1));
                next_lpos = next_lpos.max(
                    item.logical_pos_start
                        .saturating_add(u64::from(pf.tok_count)),
                );
                outcomes.push(CommittedPageOutcome {
                    page_id: item.page_id,
                    tier,
                    demoted_warm_page_ids: demoted_ids,
                });
            }

            self.page_file.sync_all()?;

            if let Some(ref rt_bytes) = encoded_ring_tail {
                let (mut rt_tmp_file, rt_tmp_path) = open_unique_sibling_temp_inheriting_perms(
                    &self.ring_tail_path,
                    Some(&self.manifest_path),
                )?;
                let rt_write = (|| -> std::io::Result<()> {
                    rt_tmp_file.write_all(rt_bytes)?;
                    rt_tmp_file.sync_all()?;
                    Ok(())
                })();
                drop(rt_tmp_file);
                if let Err(ioe) = rt_write {
                    let _ = fs::remove_file(&rt_tmp_path);
                    return Err(MugenError::from(ioe));
                }
                staged_ring_tail_tmp = Some(rt_tmp_path);
            }

            let man_tmp = staged_manifest.stage_to_sibling_temp(&self.manifest_path)?;
            staged_manifest_tmp = Some(man_tmp.clone());

            // COMMIT POINT: Once this rename succeeds, the new manifest IS live on SSD (`D52-R2-1`)!
            fs::rename(&man_tmp, &self.manifest_path)?;
            staged_manifest_tmp = None;
            Ok(())
        })();

        if let Err(e) = pre_commit_res {
            if let Some(p) = staged_manifest_tmp {
                let _ = fs::remove_file(p);
            }
            if let Some(p) = staged_ring_tail_tmp {
                let _ = fs::remove_file(p);
            }
            let _ = self.wal_file.set_len(orig_wal_cursor);
            let _ = self.wal_file.seek(SeekFrom::Start(orig_wal_cursor));
            let floor_slots = self
                .tier_mgr
                .as_ref()
                .map_or(0, WarmColdTierManager::high_water_slots)
                .max(self.protected_min_slots());
            let floor_bytes =
                DISK_PAGE_ALIGN.saturating_add(floor_slots.saturating_mul(self.aligned_page_bytes));
            if fs::metadata(self.session_dir.join("pages.mgpage"))
                .is_ok_and(|m| m.len() > floor_bytes)
            {
                let _ = self.page_file.truncate_to_slots(floor_slots);
            }
            return Err(e);
        }

        // Post-Commit Phase: NEVER roll back WAL or fail the ring step now that manifest is published!
        for (idx, pf) in prepared.iter().enumerate() {
            if let Ok(flen) = u32::try_from(pf.frame.len()) {
                self.wal_frame_lens.insert(batch[idx].page_id, flen);
            }
        }
        self.wal_write_cursor = staged_wal_cursor;
        self.manifest = staged_manifest;
        self.tier_mgr = staged_mgr;
        self.next_page_id = next_pid;
        self.next_logical_pos = next_lpos;
        self.manifest_dirty = false;
        self.unconfirmed_protected_slots.extend(prev_warm_slots);

        let mut ring_tail_persisted = true;
        if let Some(rt_tmp) = staged_ring_tail_tmp {
            if fs::rename(&rt_tmp, &self.ring_tail_path).is_err() {
                let _ = fs::remove_file(&rt_tmp);
                ring_tail_persisted = false;
            }
        }
        if self.try_confirm_parent_dir_sync().is_ok() {
            if self.compact_and_truncate_warm_file().is_err() {
                self.pending_compaction = true;
            }
        } else {
            self.pending_compaction = true;
        }

        Ok(BatchPersistReport {
            pages: outcomes,
            ring_tail_persisted,
        })
    }

    fn collect_warm_coalesced_requests(
        &self,
        page_ids: &[PageId],
    ) -> Result<Vec<(u64, usize, u32)>> {
        let mut reqs = Vec::with_capacity(page_ids.len());
        for &pid in page_ids {
            let Some(entry) = self.manifest.get(pid) else {
                return Err(MugenError::PageNotFound(pid));
            };
            if entry.tier != TierState::WarmKv {
                return Err(MugenError::CorruptRecord(format!(
                    "page_id={pid} is in ColdTok tier, not WarmKv"
                )));
            }
            if entry.kvpage_len as usize != self.quantized_page_bytes {
                return Err(MugenError::CorruptRecord(format!(
                    "page_id={pid} kvpage_len ({}) != expected ({})",
                    entry.kvpage_len, self.quantized_page_bytes
                )));
            }
            reqs.push((
                entry.kvpage_offset,
                entry.kvpage_len as usize,
                entry.payload_crc32c,
            ));
        }
        Ok(reqs)
    }

    /// Touches already-cached mounted WarmKv pages in the LRU tier manager without re-reading SSD.
    pub fn touch_warm_pages(&mut self, page_ids: &[PageId], step_tick: u64) {
        if let Some(ref mut mgr) = self.tier_mgr {
            for &pid in page_ids {
                let _ = mgr.touch(pid, step_tick, 0.25);
            }
        }
    }

    /// Batch-reads full quantized WarmKv pages via coalesced `.mgpage` spans without mutating
    /// LRU tier state (`#111`, used for fast cold-restart `RunningKeyCenter` calibration).
    pub fn peek_warm_pages_coalesced(&mut self, page_ids: &[PageId]) -> Result<CoalescedWarmPages> {
        if page_ids.is_empty() {
            return Ok((
                Vec::new(),
                CoalescedReadStats {
                    requested_slots: 0,
                    io_spans_issued: 0,
                    bytes_read: 0,
                },
            ));
        }
        let reqs = self.collect_warm_coalesced_requests(page_ids)?;
        let (payloads, stats) = self.page_file.read_slots_coalesced_with_stats(&reqs)?;
        let out = page_ids
            .iter()
            .copied()
            .zip(payloads.into_iter().map(Vec::into_boxed_slice))
            .collect();
        Ok((out, stats))
    }

    /// Batch-reads full quantized WarmKv pages for Zone 1 DMA mount in a single coalesced I/O pass,
    /// verifying each page's CRC32C once instead of `n_layer` (`32x`) times (`#111`, `F-D23`).
    pub fn read_warm_pages_coalesced(
        &mut self,
        page_ids: &[PageId],
        step_tick: u64,
    ) -> Result<CoalescedWarmPages> {
        if page_ids.is_empty() {
            return Ok((
                Vec::new(),
                CoalescedReadStats {
                    requested_slots: 0,
                    io_spans_issued: 0,
                    bytes_read: 0,
                },
            ));
        }
        let reqs = self.collect_warm_coalesced_requests(page_ids)?;
        let (payloads, stats) = self.page_file.read_slots_coalesced_with_stats(&reqs)?;
        self.touch_warm_pages(page_ids, step_tick);
        let out = page_ids
            .iter()
            .copied()
            .zip(payloads.into_iter().map(Vec::into_boxed_slice))
            .collect();
        Ok((out, stats))
    }

    /// Reads quantized Pre-RoPE `K` bytes for `layer_idx` without mutating LRU tier state.
    pub fn peek_warm_layer_k(&mut self, page_id: PageId, layer_idx: u16) -> Result<Vec<u8>> {
        if layer_idx >= self.geometry.n_layer {
            return Err(MugenError::InvalidConfig(format!(
                "layer_idx ({layer_idx}) >= n_layer ({})",
                self.geometry.n_layer
            )));
        }
        let Some(entry) = self.manifest.get(page_id).cloned() else {
            return Err(MugenError::PageNotFound(page_id));
        };
        if entry.tier != TierState::WarmKv || entry.kvpage_len as usize != self.quantized_page_bytes
        {
            return Err(MugenError::CorruptRecord("not a valid WarmKv page".into()));
        }
        let full_page = self.page_file.read_slot(
            entry.kvpage_offset,
            entry.kvpage_len as usize,
            entry.payload_crc32c,
        )?;
        let l = usize::from(layer_idx);
        let k_start = l * (self.layer_tensor_q_bytes * 2);
        let k_end = k_start + self.layer_tensor_q_bytes;
        Ok(full_page[k_start..k_end].to_vec())
    }

    pub fn read_warm_layer_kv(
        &mut self,
        page_id: PageId,
        layer_idx: u16,
        step_tick: u64,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        if layer_idx >= self.geometry.n_layer {
            return Err(MugenError::InvalidConfig(format!(
                "layer_idx ({layer_idx}) >= n_layer ({})",
                self.geometry.n_layer
            )));
        }
        let Some(entry) = self.manifest.get(page_id).cloned() else {
            return Err(MugenError::PageNotFound(page_id));
        };
        if entry.tier != TierState::WarmKv {
            return Err(MugenError::CorruptRecord(format!(
                "page_id={page_id} is in ColdTok tier, not WarmKv"
            )));
        }
        if entry.kvpage_len as usize != self.quantized_page_bytes {
            return Err(MugenError::CorruptRecord(format!(
                "page_id={page_id} kvpage_len ({}) != expected ({})",
                entry.kvpage_len, self.quantized_page_bytes
            )));
        }

        let full_page = self.page_file.read_slot(
            entry.kvpage_offset,
            entry.kvpage_len as usize,
            entry.payload_crc32c,
        )?;
        if let Some(ref mut mgr) = self.tier_mgr {
            let _ = mgr.touch(page_id, step_tick, 0.25);
        }

        let l = usize::from(layer_idx);
        let l_span = self.layer_tensor_q_bytes * 2;
        let k_start = l * l_span;
        let k_end = k_start + self.layer_tensor_q_bytes;
        let v_end = k_end + self.layer_tensor_q_bytes;

        Ok((
            full_page[k_start..k_end].to_vec(),
            full_page[k_end..v_end].to_vec(),
        ))
    }

    pub fn flush(&mut self) -> Result<()> {
        self.wal_file.sync_all()?;
        self.page_file.sync_all()?;
        if self.manifest_dirty {
            let prev_warm_slots = Self::warm_slots_of(&self.manifest, self.aligned_page_bytes);
            let tmp_man = self.manifest.stage_to_sibling_temp(&self.manifest_path)?;
            if let Err(e) = fs::rename(&tmp_man, &self.manifest_path) {
                let _ = fs::remove_file(&tmp_man);
                return Err(MugenError::from(e));
            }
            self.manifest_dirty = false;
            self.unconfirmed_protected_slots.extend(prev_warm_slots);
            self.try_confirm_parent_dir_sync()?;
        } else if self.pending_dir_sync {
            self.try_confirm_parent_dir_sync()?;
        }
        if self.pending_compaction {
            self.compact_and_truncate_warm_file()?;
            if self.pending_dir_sync {
                self.try_confirm_parent_dir_sync()?;
                self.compact_and_truncate_warm_file()?;
            }
        }
        Ok(())
    }
}

const LEGACY_QUOTA_JOURNAL_FILENAME: &str = ".mugen_quota_journal";
const LEGACY_QUOTA_JOURNAL_MAGIC: [u8; 8] = *b"MUGENQJ\x01";

/// Resolves an interrupted legacy `.mugen_quota_journal` into a single atomic `MIDQ`
/// `manifest.mgidx` under `_lock` before any reader, `mugen gc`, or `mugen fork` inspects or
/// rewrites `manifest.mgidx` / `pages.mgpage` (`D52-R7-2`, `D52-R8-1`, `D54-R8-1`).
///
/// Fails closed without modifying `manifest.mgidx`, `pages.mgpage`, or `.mugen_quota_journal` if
/// the journal is corrupt, if a concurrent `.mugen_gc_journal` is also pending, if `manifest.mgidx`
/// entries are incompatible with the journal, or if `tokens.mgtok` is missing/invalid for any
/// `WarmKv -> ColdTok` demoted page.
pub fn migrate_legacy_quota_journal_locked(_lock: &OsFileLock, session_dir: &Path) -> Result<()> {
    let qj_path = session_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME);
    let meta = match fs::symlink_metadata(&qj_path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(MugenError::from(e)),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(MugenError::CorruptHeader(format!(
            "refusing to follow non-regular {} in {}",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            session_dir.display()
        )));
    }
    if fs::symlink_metadata(session_dir.join(".mugen_gc_journal")).is_ok() {
        return Err(MugenError::CorruptHeader(format!(
            "both .mugen_gc_journal and {} exist in {}; refusing ambiguous recovery",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            session_dir.display()
        )));
    }
    if meta.len() > (mugen_core::manifest::MAX_MANIFEST_BYTES as u64) + 4096 {
        return Err(MugenError::CorruptHeader(format!(
            "oversized {} ({} bytes) in {}",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            meta.len(),
            session_dir.display()
        )));
    }

    let manifest_path = session_dir.join("manifest.mgidx");
    let session_cfg_path = session_dir.join("session_config.mgcfg");
    let wal_path = session_dir.join("tokens.mgtok");
    let raw = fs::read(&qj_path)?;
    if raw.len() < 24 || raw[..8] != LEGACY_QUOTA_JOURNAL_MAGIC {
        return Err(MugenError::CorruptHeader(format!(
            "corrupt magic or truncated {} in {}",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            session_dir.display()
        )));
    }
    let crc_off = raw.len() - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    if mugen_core::manifest::crc32c(&raw[..crc_off]) != expected_crc {
        return Err(MugenError::CorruptHeader(format!(
            "CRC32C mismatch in {} in {}",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            session_dir.display()
        )));
    }
    let mut q_arr = [0u8; 8];
    q_arr.copy_from_slice(&raw[8..16]);
    let target_quota = u64::from_le_bytes(q_arr);
    let man_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    if 20usize.saturating_add(man_len) != crc_off {
        return Err(MugenError::CorruptHeader(format!(
            "length mismatch in {} in {}",
            LEGACY_QUOTA_JOURNAL_FILENAME,
            session_dir.display()
        )));
    }
    let mut j_idx = ManifestIndex::from_bytes(&raw[20..crc_off])?;

    if !manifest_path.exists() {
        fs::remove_file(&qj_path)?;
        sync_parent_dir(&qj_path)?;
        return Ok(());
    }

    let cur_idx = ManifestIndex::from_bytes(&read_bounded_manifest_bytes(&manifest_path)?)?;
    if cur_idx.persisted_max_warm_bytes().is_none() {
        // Devin D52-R10-1: If the interrupted legacy quota update had ALREADY replaced both
        // `session_config.mgcfg` (`Some(target_quota)`) and `manifest.mgidx` (`cur_idx == j_idx`)
        // right before crashing prior to unlinking `.mugen_quota_journal`, `manifest.mgidx` will
        // naturally have an `mtime` newer than `.mugen_quota_journal`. Upgrade directly to `MIDQ`
        // without rejecting on `mtime` or re-running demotion!
        let already_applied_legacy = cur_idx.signature() == j_idx.signature()
            && cur_idx.entries() == j_idx.entries()
            && read_session_config_file(&session_cfg_path)?.and_then(|c| c.max_warm_bytes)
                == Some(target_quota);

        if already_applied_legacy {
            let mut upgraded = cur_idx;
            upgraded.set_persisted_max_warm_bytes(Some(target_quota));
            upgraded.write_atomic(&manifest_path)?;
        } else {
            if let Ok(qj_mtime) = meta.modified() {
                let man_newer = fs::metadata(&manifest_path)
                    .and_then(|m| m.modified())
                    .is_ok_and(|mt| mt > qj_mtime);
                let pages_newer = fs::metadata(session_dir.join("pages.mgpage"))
                    .and_then(|m| m.modified())
                    .is_ok_and(|mt| mt > qj_mtime);
                if man_newer || pages_newer {
                    return Err(MugenError::CorruptHeader(format!(
                        "manifest.mgidx or pages.mgpage in {} was modified after legacy {}; refusing to overwrite newer state",
                        session_dir.display(),
                        LEGACY_QUOTA_JOURNAL_FILENAME
                    )));
                }
            }
            if cur_idx.signature() != j_idx.signature() || cur_idx.len() != j_idx.len() {
                return Err(MugenError::CorruptHeader(format!(
                    "legacy {} does not match manifest.mgidx signature or page count in {}",
                    LEGACY_QUOTA_JOURNAL_FILENAME,
                    session_dir.display()
                )));
            }
            let mut demoted_entries = Vec::new();
            for je in j_idx.entries() {
                let Some(ce) = cur_idx.get(je.page_id) else {
                    return Err(MugenError::CorruptHeader(format!(
                        "legacy {} references unknown page_id={} in {}",
                        LEGACY_QUOTA_JOURNAL_FILENAME,
                        je.page_id,
                        session_dir.display()
                    )));
                };
                let immutable_meta_ok = ce.logical_pos_start == je.logical_pos_start
                    && ce.tok_offset == je.tok_offset
                    && ce.tok_count == je.tok_count
                    && ce.minhash64 == je.minhash64
                    && ce.unix_ts == je.unix_ts;
                let tier_transition_ok = match je.tier {
                    TierState::WarmKv => {
                        ce.tier == TierState::WarmKv
                            && ce.kvpage_offset == je.kvpage_offset
                            && ce.kvpage_len == je.kvpage_len
                            && ce.payload_crc32c == je.payload_crc32c
                    }
                    TierState::ColdTok => {
                        (ce.tier == TierState::WarmKv || ce.tier == TierState::ColdTok)
                            && je.kvpage_offset == 0
                            && je.kvpage_len == 0
                            && je.payload_crc32c == 0
                    }
                    _ => false,
                };
                if !immutable_meta_ok || !tier_transition_ok {
                    return Err(MugenError::CorruptHeader(format!(
                        "legacy {} conflicts with current manifest entry page_id={} in {}",
                        LEGACY_QUOTA_JOURNAL_FILENAME,
                        je.page_id,
                        session_dir.display()
                    )));
                }
                if ce.tier == TierState::WarmKv && je.tier == TierState::ColdTok {
                    demoted_entries.push(ce.clone());
                }
            }

            if !demoted_entries.is_empty() {
                let wal_meta = fs::symlink_metadata(&wal_path).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        MugenError::CorruptHeader(format!(
                            "refusing to apply legacy quota demotion without tokens.mgtok at {}",
                            wal_path.display()
                        ))
                    } else {
                        MugenError::from(e)
                    }
                })?;
                if wal_meta.file_type().is_symlink() || !wal_meta.is_file() {
                    return Err(MugenError::CorruptHeader(format!(
                        "invalid tokens.mgtok file type at {}",
                        wal_path.display()
                    )));
                }
                let wal_raw = fs::read(&wal_path)?;
                let frames = TokenWal::decode_strict_with_offsets(&wal_raw)?;
                let wal_by_offset: HashMap<u64, TokenWalRecord> = frames.into_iter().collect();
                for ce in &demoted_entries {
                    let Some(rec) = wal_by_offset.get(&ce.tok_offset) else {
                        return Err(MugenError::CorruptRecord(format!(
                            "missing WAL frame at tok_offset={} for demoted page_id={}",
                            ce.tok_offset, ce.page_id
                        )));
                    };
                    if rec.page_id != ce.page_id
                        || rec.logical_pos_start != ce.logical_pos_start
                        || rec.tokens.len() != ce.tok_count as usize
                    {
                        return Err(MugenError::CorruptRecord(format!(
                            "WAL record mismatch at tok_offset={} for demoted page_id={}",
                            ce.tok_offset, ce.page_id
                        )));
                    }
                }
            }

            j_idx.set_persisted_max_warm_bytes(Some(target_quota));
            j_idx.write_atomic(&manifest_path)?;
        }
    }

    let _ = fs::remove_file(&session_cfg_path);
    fs::remove_file(&qj_path)?;
    sync_parent_dir(&manifest_path)?;
    Ok(())
}

fn cleanup_interrupted_empty_init_or_reject(
    session_dir: &Path,
    pages_path: &Path,
    wal_path: &Path,
    ring_tail_path: &Path,
    session_cfg_path: &Path,
) -> Result<()> {
    if fs::symlink_metadata(ring_tail_path).is_ok() {
        match read_ring_tail_file(ring_tail_path)? {
            Some(t) if t.entries.is_empty() && t.utf8_carry.is_empty() => {}
            _ => {
                return Err(MugenError::CorruptHeader(format!(
                    "orphan ring_tail.mgring without manifest.mgidx in {}",
                    session_dir.display()
                )));
            }
        }
    }

    if let Ok(wmeta) = fs::symlink_metadata(wal_path) {
        if wmeta.file_type().is_symlink() || wmeta.len() > WAL_FILE_MAGIC.len() as u64 {
            return Err(MugenError::CorruptHeader(format!(
                "orphan tokens.mgtok with committed history without manifest.mgidx in {}",
                session_dir.display()
            )));
        }
        if wmeta.len() == WAL_FILE_MAGIC.len() as u64 {
            let mut hdr = [0u8; 8];
            File::open(wal_path)?.read_exact(&mut hdr)?;
            if hdr != WAL_FILE_MAGIC {
                return Err(MugenError::CorruptHeader(format!(
                    "corrupt orphan tokens.mgtok header in {}",
                    session_dir.display()
                )));
            }
        }
    }

    if let Ok(pmeta) = fs::symlink_metadata(pages_path) {
        if pmeta.file_type().is_symlink() || pmeta.len() > DISK_PAGE_ALIGN {
            return Err(MugenError::CorruptHeader(format!(
                "orphan pages.mgpage with page slots without manifest.mgidx in {}",
                session_dir.display()
            )));
        }
    }

    if let Ok(cmeta) = fs::symlink_metadata(session_cfg_path) {
        if cmeta.file_type().is_symlink() {
            return Err(MugenError::CorruptHeader(
                "refusing to remove symlinked uncommitted session_config.mgcfg".to_string(),
            ));
        }
    }

    let _ = fs::remove_file(session_cfg_path);
    let _ = fs::remove_file(ring_tail_path);
    let _ = fs::remove_file(wal_path);
    let _ = fs::remove_file(pages_path);
    Ok(())
}

fn recreate_empty_pages_file(
    pages_path: &Path,
    perm_source: Option<&Path>,
    sig: MugenModelSignature,
    aligned_page_bytes: u64,
) -> Result<()> {
    let (excl_pf, tmp_pf_path) =
        open_unique_sibling_temp_inheriting_perms(pages_path, perm_source)?;
    let pf_res = PageBlockFile::from_exclusive_file(excl_pf, sig, aligned_page_bytes);
    let pf_tmp = match pf_res {
        Ok(pf) => pf,
        Err(e) => {
            let _ = fs::remove_file(&tmp_pf_path);
            return Err(e);
        }
    };
    pf_tmp.sync_all()?;
    drop(pf_tmp);
    fs::rename(&tmp_pf_path, pages_path)?;
    sync_parent_dir(pages_path)?;
    Ok(())
}

fn write_atomic_sibling(target: &Path, perm_source: Option<&Path>, bytes: &[u8]) -> Result<()> {
    let (mut tmp_file, tmp_path) = open_unique_sibling_temp_inheriting_perms(target, perm_source)?;
    let res = (|| -> std::io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, target)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(MugenError::from(e));
    }
    sync_parent_dir(target)?;
    Ok(())
}

fn build_tier_manager_for_quota(
    max_warm_bytes: u64,
    aligned_page_bytes: u64,
) -> Result<Option<WarmColdTierManager>> {
    if max_warm_bytes < DISK_PAGE_ALIGN.saturating_add(aligned_page_bytes) {
        Ok(None)
    } else {
        Ok(Some(WarmColdTierManager::new(
            max_warm_bytes,
            aligned_page_bytes,
        )?))
    }
}

/// Acquires `src_dir/.mugen_session.lock` (when `src_dir` is writable, falling back to lockless
/// read-only mode only on `0555` immutable snapshots without a pending GC journal) and forks
/// `src_dir` into `dst_dir` (`D52-R2-5`, `D54-2`, `D54-3`).
pub fn fork_session_dir(src_dir: &Path, dst_dir: &Path) -> Result<usize> {
    let src_lock_path = src_dir.join(".mugen_session.lock");
    let maybe_src_lock =
        match OsFileLock::acquire_with_timeout(&src_lock_path, 50, Duration::from_millis(20)) {
            Ok(lock) => Some(lock),
            Err(LockAcquireError::ReadOnlyOrPermissionDenied(_)) => None,
            Err(LockAcquireError::TimedOut) => {
                return Err(MugenError::OutOfCapacity(format!(
                    "source session directory {} is locked by another active writer",
                    src_dir.display()
                )))
            }
            Err(LockAcquireError::Io(ioe)) => return Err(MugenError::from(ioe)),
        };
    fork_session_dir_with_src_lock(maybe_src_lock.as_ref(), src_dir, dst_dir)
}

/// Forks `src_dir` into `dst_dir` when the caller (e.g. `mugen fork` CLI) has already acquired
/// `src_dir`'s lock and completed any pending GC journal roll-forward (`D52-R2-5`).
pub fn fork_session_dir_with_src_lock(
    _src_lock: Option<&OsFileLock>,
    src_dir: &Path,
    dst_dir: &Path,
) -> Result<usize> {
    let src_manifest = src_dir.join("manifest.mgidx");
    let src_pages = src_dir.join("pages.mgpage");
    let src_wal = src_dir.join("tokens.mgtok");
    let src_tail = src_dir.join("ring_tail.mgring");
    let src_cfg = src_dir.join("session_config.mgcfg");

    if !src_manifest.exists() {
        return Err(MugenError::CorruptHeader(format!(
            "source session missing manifest.mgidx at {}",
            src_manifest.display()
        )));
    }
    if fs::symlink_metadata(src_dir.join(".mugen_gc_journal")).is_ok() {
        return Err(MugenError::CorruptHeader(format!(
            "source session has pending .mugen_gc_journal in {}; run `mugen verify` first",
            src_dir.display()
        )));
    }
    if fs::symlink_metadata(src_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME)).is_ok() {
        if let Some(lock) = _src_lock {
            migrate_legacy_quota_journal_locked(lock, src_dir)?;
        } else {
            return Err(MugenError::CorruptHeader(format!(
                "read-only source session has pending {} in {}",
                LEGACY_QUOTA_JOURNAL_FILENAME,
                src_dir.display()
            )));
        }
    }

    let man_bytes = read_bounded_manifest_bytes(&src_manifest)?;
    let idx = ManifestIndex::from_bytes(&man_bytes)?;
    let has_tail = read_ring_tail_file(&src_tail)?.is_some();
    // Devin D52-R7-1: Skip validating or copying legacy `session_config.mgcfg` when `manifest.mgidx`
    // already carries an authoritative `MIDQ` Warm KV quota!
    let has_cfg = if idx.persisted_max_warm_bytes().is_some() {
        false
    } else {
        read_session_config_file(&src_cfg)?.is_some()
    };

    if !src_wal.exists() && !idx.is_empty() {
        return Err(MugenError::CorruptHeader(
            "source session missing tokens.mgtok".to_string(),
        ));
    }
    if !src_pages.exists() && idx.entries().iter().any(|e| e.tier == TierState::WarmKv) {
        return Err(MugenError::CorruptHeader(
            "source session missing pages.mgpage".to_string(),
        ));
    }

    let src_canon = fs::canonicalize(src_dir)?;

    if !dst_dir.exists() {
        let parent = match dst_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        fs::create_dir_all(&parent)?;
        let parent_canon = fs::canonicalize(&parent)?;
        if parent_canon == src_canon || parent_canon.starts_with(&src_canon) {
            return Err(MugenError::InvalidConfig(format!(
                "destination directory {} cannot be inside source directory {}",
                dst_dir.display(),
                src_dir.display()
            )));
        }

        let seq = FORK_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let stage_dir = parent.join(format!(".mugen_fork_stage.{}.{}", std::process::id(), seq));
        fs::create_dir(&stage_dir)?;
        apply_working_dir_permissions(src_dir, &stage_dir)?;

        let populate_and_publish = (|| -> Result<usize> {
            populate_fork_files(
                &man_bytes,
                &src_manifest,
                &src_pages,
                &src_wal,
                if has_tail { Some(&src_tail) } else { None },
                if has_cfg { Some(&src_cfg) } else { None },
                &stage_dir,
            )?;
            sync_parent_dir(&stage_dir.join("manifest.mgidx"))?;
            fs::rename(&stage_dir, dst_dir).map_err(|e| {
                MugenError::InvalidConfig(format!(
                    "cannot publish fork into {} (concurrently populated or non-empty): {e}",
                    dst_dir.display()
                ))
            })?;
            sync_parent_dir(dst_dir)?;
            Ok(idx.len())
        })();

        if populate_and_publish.is_err() {
            let _ = fs::remove_dir_all(&stage_dir);
        }
        return populate_and_publish;
    }

    let dst_canon = fs::canonicalize(dst_dir)?;
    if dst_canon == src_canon || dst_canon.starts_with(&src_canon) {
        return Err(MugenError::InvalidConfig(format!(
            "destination directory {} cannot be equal to or inside source directory {}",
            dst_dir.display(),
            src_dir.display()
        )));
    }

    for entry_res in fs::read_dir(dst_dir)? {
        let entry = entry_res?;
        if entry.file_name() != ".mugen_session.lock" {
            return Err(MugenError::InvalidConfig(format!(
                "destination directory {} already exists and is not empty",
                dst_dir.display()
            )));
        }
    }

    let dst_lock_path = dst_dir.join(".mugen_session.lock");
    let _dst_lock = OsFileLock::acquire_with_timeout(&dst_lock_path, 1, Duration::from_millis(1))
        .map_err(|e| match e {
        LockAcquireError::TimedOut => MugenError::OutOfCapacity(format!(
            "destination directory {} is locked by another concurrent operation",
            dst_dir.display()
        )),
        LockAcquireError::ReadOnlyOrPermissionDenied(ioe) | LockAcquireError::Io(ioe) => {
            MugenError::from(ioe)
        }
    })?;

    for entry_res in fs::read_dir(dst_dir)? {
        let entry = entry_res?;
        if entry.file_name() != ".mugen_session.lock" {
            return Err(MugenError::InvalidConfig(format!(
                "destination directory {} was concurrently populated",
                dst_dir.display()
            )));
        }
    }

    let copy_res = populate_fork_files(
        &man_bytes,
        &src_manifest,
        &src_pages,
        &src_wal,
        if has_tail { Some(&src_tail) } else { None },
        if has_cfg { Some(&src_cfg) } else { None },
        dst_dir,
    );
    if let Err(e) = copy_res {
        let _ = fs::remove_file(dst_dir.join("manifest.mgidx"));
        let _ = fs::remove_file(dst_dir.join("session_config.mgcfg"));
        let _ = fs::remove_file(dst_dir.join("ring_tail.mgring"));
        let _ = fs::remove_file(dst_dir.join("pages.mgpage"));
        let _ = fs::remove_file(dst_dir.join("tokens.mgtok"));
        return Err(e);
    }
    sync_parent_dir(&dst_dir.join("manifest.mgidx"))?;
    Ok(idx.len())
}

fn populate_fork_files(
    validated_manifest_bytes: &[u8],
    src_manifest: &Path,
    src_pages: &Path,
    src_wal: &Path,
    src_tail: Option<&Path>,
    src_cfg: Option<&Path>,
    target_dir: &Path,
) -> Result<()> {
    if src_wal.exists() {
        copy_file_for_working_fork(src_wal, &target_dir.join("tokens.mgtok"))?;
    }
    if src_pages.exists() {
        copy_file_for_working_fork(src_pages, &target_dir.join("pages.mgpage"))?;
    }
    if let Some(st) = src_tail {
        copy_file_for_working_fork(st, &target_dir.join("ring_tail.mgring"))?;
    }
    if let Some(sc) = src_cfg {
        copy_file_for_working_fork(sc, &target_dir.join("session_config.mgcfg"))?;
    }
    // Write the exact validated manifest bytes rather than re-reading from disk (`D52-R2-5`)!
    write_bytes_for_working_fork(
        validated_manifest_bytes,
        src_manifest,
        &target_dir.join("manifest.mgidx"),
    )?;
    Ok(())
}

fn write_bytes_for_working_fork(bytes: &[u8], perm_source: &Path, dst: &Path) -> Result<()> {
    let (mut tmp_file, tmp_path) =
        open_unique_sibling_temp_inheriting_perms(dst, Some(perm_source))?;
    let res = (|| -> std::io::Result<()> {
        tmp_file.write_all(bytes)?;
        ensure_owner_writable_file_perms(perm_source, &tmp_path)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, dst)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(MugenError::from(e));
    }
    Ok(())
}

fn copy_file_for_working_fork(src: &Path, dst: &Path) -> Result<()> {
    let mut reader = File::open(src)?;
    let (mut tmp_file, tmp_path) = open_unique_sibling_temp_inheriting_perms(dst, Some(src))?;
    let copy_res = (|| -> std::io::Result<()> {
        std::io::copy(&mut reader, &mut tmp_file)?;
        ensure_owner_writable_file_perms(src, &tmp_path)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, dst)?;
        Ok(())
    })();
    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(MugenError::from(e));
    }
    Ok(())
}

fn ensure_owner_writable_file_perms(src: &Path, dst_tmp: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let src_mode = fs::metadata(src)?.permissions().mode() & 0o777;
        let working_mode = src_mode | 0o600;
        fs::set_permissions(dst_tmp, fs::Permissions::from_mode(working_mode))?;
    }
    #[cfg(not(unix))]
    {
        let _ = src;
        let mut perms = fs::metadata(dst_tmp)?.permissions();
        if perms.readonly() {
            // Non-Unix only: the lint's world-writable concern applies to Unix targets.
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            fs::set_permissions(dst_tmp, perms)?;
        }
    }
    Ok(())
}

fn apply_working_dir_permissions(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let src_mode = fs::metadata(src_dir)?.permissions().mode() & 0o777;
        let working_mode = src_mode | 0o700;
        fs::set_permissions(dst_dir, fs::Permissions::from_mode(working_mode))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (src_dir, dst_dir);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mugen_core::quant::{cosine_similarity, dequantize_tensor, quantize_tensor};
    use mugen_core::session::{encode_session_config_bytes, PersistedSessionConfig};
    use mugen_core::types::{QuantType, RopeStyle, ShiftPolicy};

    fn compact_test_config(max_warm_bytes: u64) -> MugenConfig {
        MugenConfig {
            w_pin: 32,
            w_swap: 64,
            w_ring: 32,
            sink_tokens: 4,
            evict_batch_pages: 1,
            max_warm_bytes,
            max_host_staging_bytes: 16 << 20,
            shift_policy: ShiftPolicy::ShadowPreRopeRing,
            fallback_policy: FallbackPolicy::AutoDemoteModeB,
            defer_shadow_staging_check: false,
            geometry: ModelGeometry {
                n_layer: 2,
                n_head_kv: 2,
                head_dim: 32,
                page_tokens: 32,
                quant_type: QuantType::Q8_0,
                rope_freq_base: 10_000.0,
                rope_freq_scale: 1.0,
                rope_style: RopeStyle::NeoXHalfSplit,
            },
        }
    }

    #[test]
    fn disk_session_exclusive_lock_batch_atomicity_utf8_carry_dedup_and_24gib_quota() {
        let dir = std::env::temp_dir().join(format!("mugen_ffi_sess_{}", std::process::id()));
        let fork_dir = std::env::temp_dir().join(format!("mugen_ffi_fork_{}", std::process::id()));
        let ro_fork_dir =
            std::env::temp_dir().join(format!("mugen_ffi_ro_fork_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&fork_dir);
        let _ = fs::remove_dir_all(&ro_fork_dir);

        // Devin D52-5 + D54-R2-1: Interrupted initial creation with uncommitted stubs recovers cleanly!
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokens.mgtok"), TokenWal::header_bytes()).unwrap();
        fs::write(dir.join("pages.mgpage"), vec![0u8; 4096]).unwrap();
        fs::write(
            dir.join("session_config.mgcfg"),
            encode_session_config_bytes(PersistedSessionConfig {
                max_warm_bytes: Some(0),
            }),
        )
        .unwrap();

        let cfg = compact_test_config(28_672); // max 2 Warm slots
        let layer_elems =
            usize::from(cfg.geometry.page_tokens) * cfg.geometry.elements_per_token_per_tensor();

        let make_full_page_q = |seed: usize| -> (Vec<u8>, Vec<f32>, Vec<f32>) {
            let mut full = Vec::new();
            let mut l0_k = Vec::new();
            let mut l0_v = Vec::new();
            for l in 0..usize::from(cfg.geometry.n_layer) {
                let kf: Vec<f32> = (0..layer_elems)
                    .map(|i| (((seed * 17 + l * 7 + i) as f32) * 0.03).sin())
                    .collect();
                let vf: Vec<f32> = (0..layer_elems)
                    .map(|i| (((seed * 23 + l * 11 + i) as f32) * 0.02).cos())
                    .collect();
                if l == 0 {
                    l0_k = kf.clone();
                    l0_v = vf.clone();
                }
                full.extend_from_slice(&quantize_tensor(&kf, QuantType::Q8_0).unwrap());
                full.extend_from_slice(&quantize_tensor(&vf, QuantType::Q8_0).unwrap());
            }
            (full, l0_k, l0_v)
        };

        let (_, p2_k_ref, p2_v_ref) = {
            let mut store = DiskSessionStore::open_or_create(&dir, &cfg, [0x11; 16], 777).unwrap();

            // Devin D52-2 + D52-R2-5: Both concurrent DiskSessionStore::open_or_create AND
            // concurrent fork_session_dir on an active writable session MUST fail closed!
            assert!(matches!(
                DiskSessionStore::open_or_create(&dir, &cfg, [0x11; 16], 777),
                Err(MugenError::OutOfCapacity(_))
            ));
            assert!(matches!(
                fork_session_dir(&dir, &fork_dir),
                Err(MugenError::OutOfCapacity(_))
            ));

            let (q0, _, _) = make_full_page_q(0);
            let (q1, _, _) = make_full_page_q(1);
            let (q2, k2, v2) = make_full_page_q(2);

            let good_batch = [
                EvictedPageInput {
                    page_id: 0,
                    logical_pos_start: 0,
                    tokens: &[10; 32],
                    utf8_text: "page-zero",
                    quantized_full_page: Some(&q0),
                    importance_score: 1.0,
                    key_sketch: None,
                },
                EvictedPageInput {
                    page_id: 1,
                    logical_pos_start: 32,
                    tokens: &[20; 32],
                    utf8_text: "page-one",
                    quantized_full_page: Some(&q1),
                    importance_score: 1.0,
                    key_sketch: None,
                },
                EvictedPageInput {
                    page_id: 2,
                    logical_pos_start: 64,
                    tokens: &[30; 32],
                    utf8_text: "page-two",
                    quantized_full_page: Some(&q2),
                    importance_score: 1.0,
                    key_sketch: None,
                },
            ];
            let res = store
                .persist_evicted_batch(&good_batch, None, 2, 1001)
                .unwrap();
            assert_eq!(res.pages.len(), 3);

            // Devin D52-R2-3: Simulate crash between manifest commit (next_logical_pos=96) and
            // ring_tail update where token 95 ended with `E3 81` and token 96 starts with `82` ('あ')!
            let mut stale_entries: Vec<(u32, Vec<u8>)> =
                (0..31).map(|_| (30u32, Vec::new())).collect();
            stale_entries.push((30u32, vec![0xE3, 0x81])); // pos 95 (evicted in page 2!)
            stale_entries.push((9001u32, vec![0x82])); // pos 96 (un-evicted!)
            store.write_ring_tail(64, &[], &stale_entries).unwrap();
            store.flush().unwrap();
            (q2, k2, v2)
        };

        // Reopen -> D52-R2-3 recomputes utf8_carry = [0xE3, 0x81] across the drained 32-token overlap!
        {
            let mut reopened =
                DiskSessionStore::open_or_create(&dir, &cfg, [0x11; 16], 777).unwrap();
            let tail = reopened.take_restored_ring_tail().unwrap();
            assert_eq!(tail.logical_start, 96);
            assert_eq!(tail.utf8_carry, vec![0xE3, 0x81]);
            assert_eq!(tail.entries, vec![(9001u32, vec![0x82])]);
            let mut carry_chk = tail.utf8_carry.clone();
            assert_eq!(
                assemble_valid_utf8_with_carry(&[tail.entries[0].1.clone()], &mut carry_chk),
                "あ"
            );

            let (kq, vq) = reopened.read_warm_layer_kv(2, 0, 10).unwrap();
            let mut k_out = vec![0.0_f32; layer_elems];
            let mut v_out = vec![0.0_f32; layer_elems];
            dequantize_tensor(&kq, layer_elems, QuantType::Q8_0, &mut k_out).unwrap();
            dequantize_tensor(&vq, layer_elems, QuantType::Q8_0, &mut v_out).unwrap();
            assert!(cosine_similarity(&k_out, &p2_k_ref) > 0.999);
            assert!(cosine_similarity(&v_out, &p2_v_ref) > 0.999);

            // Devin D52-R2-6: Raise quota above 16 GiB (e.g. 24 GiB) -> reopening with a 16 GiB
            // startup default MUST preserve the persisted 24 GiB quota without clamping!
            let _ = reopened.set_max_warm_bytes(24 << 30).unwrap();
        }
        {
            let cfg_16g = compact_test_config(16 << 30);
            let mut reopened_24g =
                DiskSessionStore::open_or_create(&dir, &cfg_16g, [0x11; 16], 777).unwrap();
            assert_eq!(reopened_24g.max_warm_bytes(), 24 << 30);

            // Shrink to 0 -> physically truncates pages.mgpage to 4096B (`D52-7`)
            let _ = reopened_24g.set_max_warm_bytes(0).unwrap();
            assert_eq!(fs::metadata(dir.join("pages.mgpage")).unwrap().len(), 4096);
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for f in [
                "manifest.mgidx",
                "pages.mgpage",
                "tokens.mgtok",
                "ring_tail.mgring",
                "session_config.mgcfg",
            ] {
                let fp = dir.join(f);
                if fp.exists() {
                    fs::set_permissions(&fp, fs::Permissions::from_mode(0o444)).unwrap();
                }
            }
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        }

        let forked_pages = fork_session_dir(&dir, &ro_fork_dir).unwrap();
        assert_eq!(forked_pages, 3);
        {
            let mut ro_reopened =
                DiskSessionStore::open_or_create(&ro_fork_dir, &cfg, [0x11; 16], 777).unwrap();
            assert_eq!(ro_reopened.max_warm_bytes(), 0);
            let (t3, _) = ro_reopened
                .persist_evicted_page(3, 96, &[40; 32], "page-three", None, 1.0, 20, 1005)
                .unwrap();
            assert_eq!(t3, TierState::ColdTok);
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
            for f in [
                "manifest.mgidx",
                "pages.mgpage",
                "tokens.mgtok",
                "ring_tail.mgring",
                "session_config.mgcfg",
            ] {
                let fp = dir.join(f);
                if fp.exists() {
                    let _ = fs::set_permissions(&fp, fs::Permissions::from_mode(0o644));
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&fork_dir);
        let _ = fs::remove_dir_all(&ro_fork_dir);
    }

    #[test]
    fn dir_sync_failure_preserves_old_warm_slots_and_stale_gap_discards_utf8_carry() {
        let dir = std::env::temp_dir().join(format!(
            "mugen_r3_dirsync_and_gap_{}_{}",
            std::process::id(),
            8812
        ));
        let _ = fs::remove_dir_all(&dir);

        // 1-slot Warm KV quota (`4096 + 12288 = 16384` bytes)
        let cfg = compact_test_config(16384);
        let layer_elems = 32 * 64;
        let q_bytes = quantize_tensor(&vec![0.25_f32; layer_elems], QuantType::Q8_0).unwrap();
        let full_page = q_bytes.repeat(4);

        {
            let mut store = DiskSessionStore::open_or_create(&dir, &cfg, [0x22; 16], 333).unwrap();
            let (t0, _) = store
                .persist_evicted_page(0, 0, &[1; 32], "p0", Some(&full_page), 1.0, 1, 100)
                .unwrap();
            assert_eq!(t0, TierState::WarmKv);
            let old_manifest_snapshot = fs::read(dir.join("manifest.mgidx")).unwrap();
            let old_pages_len = fs::metadata(dir.join("pages.mgpage")).unwrap().len();
            assert_eq!(old_pages_len, 16384);

            // Inject 2 consecutive parent-dir sync failures:
            // (1) Batch eviction of page 1 demoting page 0 -> slot 0 MUST remain protected (page 1 spills to slot 1!)
            // (2) set_max_warm_bytes(0) -> pages.mgpage MUST NOT be truncated while dir sync is unconfirmed!
            store.fail_dir_sync_remaining = 3;
            let (t1, dem) = store
                .persist_evicted_page(1, 32, &[2; 32], "p1", Some(&full_page), 2.0, 2, 101)
                .unwrap();
            assert_eq!(t1, TierState::WarmKv);
            assert_eq!(dem, vec![0]);
            assert!(store.pending_dir_sync);
            assert!(store.unconfirmed_protected_slots.contains(&0));
            // Both slot 0 (old durable manifest) and slot 1 (new unconfirmed manifest) exist intact on disk!
            assert_eq!(
                fs::metadata(dir.join("pages.mgpage")).unwrap().len(),
                4096 + 2 * 12288
            );

            let dem2 = store.set_max_warm_bytes(0).unwrap();
            assert_eq!(dem2, vec![1]);
            assert!(store.pending_dir_sync);
            assert!(store.pending_compaction);
            // Still NOT truncated because sync_parent_dir failed! Old manifest snapshot's slot 0 is still valid!
            assert_eq!(
                fs::metadata(dir.join("pages.mgpage")).unwrap().len(),
                4096 + 2 * 12288
            );
            let old_idx = ManifestIndex::from_bytes(&old_manifest_snapshot).unwrap();
            let old_e0 = old_idx.get(0).unwrap();
            let mut pf_ro = PageBlockFile::open_rw(dir.join("pages.mgpage")).unwrap();
            let slot0_payload = pf_ro
                .read_slot(
                    old_e0.kvpage_offset,
                    old_e0.kvpage_len as usize,
                    old_e0.payload_crc32c,
                )
                .unwrap();
            assert_eq!(slot0_payload, full_page);

            // Now dir sync recovers on flush() -> confirms manifest AND truncates pages.mgpage to 4096B!
            store.flush().unwrap();
            assert!(!store.pending_dir_sync);
            assert!(!store.pending_compaction);
            assert!(store.unconfirmed_protected_slots.is_empty());
            assert_eq!(fs::metadata(dir.join("pages.mgpage")).unwrap().len(), 4096);

            // Also write a stale ring_tail covering only [32..64) ending in split UTF-8 `E3 81`,
            // then evict page 2 covering [64..96) WITHOUT updating ring_tail (so overlap = 96 - 32 = 64 > 32)!
            let mut stale_entries: Vec<(u32, Vec<u8>)> =
                (0..31).map(|i| (500 + i, b"x".to_vec())).collect();
            stale_entries.push((531, vec![0xE3, 0x81]));
            store.write_ring_tail(32, &[], &stale_entries).unwrap();

            // Directly persist page 2 [64..96) without ring_tail checkpoint so ring_tail stays at [32..64)
            let _ = store
                .persist_evicted_page(2, 64, &[3; 32], "completed-gap", None, 1.0, 3, 102)
                .unwrap();
            store.flush().unwrap();
        }

        // Reopen: overlap (96 - 32 = 64) > tail.entries.len() (32) -> stale UTF-8 carry MUST be discarded!
        // Also verify D52-R6-2: pre-publish rename failure leaves memory & disk untouched on reopen!
        {
            let mut reopened =
                DiskSessionStore::open_or_create(&dir, &cfg, [0x22; 16], 333).unwrap();
            assert!(reopened.take_restored_ring_tail().is_none());
            assert_eq!(reopened.max_warm_bytes(), 0);
            reopened.fail_manifest_rename_remaining = 1;
            assert!(reopened.set_max_warm_bytes(32768).is_err());
            assert_eq!(reopened.max_warm_bytes(), 0);
        }

        // Devin D52-R6-1 & D52-R6-2: Single-commit `MIDQ` manifest quota + recency demotion!
        // (a) Pre-rename failure when shrinking 2 Warm pages -> 0 returns `Err` and reopening keeps BOTH Warm pages!
        // (b) Post-rename `sync_parent_dir` failure when shrinking 2 Warm pages -> 1 after touching older Page 0
        //     commits atomically in `manifest.mgidx` (preserving Page 0 as WarmKv and protecting Page 1's slot
        //     from truncation until `flush()`), with zero external quota journal that could go stale across GC!
        let qj_dir = std::env::temp_dir().join(format!(
            "mugen_r6_atomic_midq_{}_{}",
            std::process::id(),
            8813
        ));
        let _ = fs::remove_dir_all(&qj_dir);
        let cfg_2slots = compact_test_config(4096 + 2 * 12288);
        {
            let mut st =
                DiskSessionStore::open_or_create(&qj_dir, &cfg_2slots, [0x33; 16], 444).unwrap();
            let _ = st
                .persist_evicted_page(0, 0, &[10; 32], "page-A", Some(&full_page), 1.0, 1, 200)
                .unwrap();
            let _ = st
                .persist_evicted_page(1, 32, &[20; 32], "page-B", Some(&full_page), 1.0, 2, 201)
                .unwrap();

            // (a) Pre-rename failure shrinking to 0 -> returns Err, and reopen STILL has 2 Warm pages!
            st.fail_manifest_rename_remaining = 1;
            assert!(st.set_max_warm_bytes(0).is_err());
            assert_eq!(st.max_warm_bytes(), 4096 + 2 * 12288);
        }
        {
            let mut st_reopen1 =
                DiskSessionStore::open_or_create(&qj_dir, &cfg_2slots, [0x33; 16], 444).unwrap();
            assert_eq!(st_reopen1.max_warm_bytes(), 4096 + 2 * 12288);
            assert_eq!(st_reopen1.tier_of(0), Some(TierState::WarmKv));
            assert_eq!(st_reopen1.tier_of(1), Some(TierState::WarmKv));

            // Touch older Page 0 at tick 100 so Page 0 has higher recency than Page 1,
            // then inject post-rename dir-sync failure on shrink to 1 slot (`16384` bytes)!
            let _ = st_reopen1.read_warm_layer_kv(0, 0, 100).unwrap();
            st_reopen1.fail_dir_sync_remaining = 2;
            let dem = st_reopen1.set_max_warm_bytes(16384).unwrap();
            assert_eq!(dem, vec![1]);
            assert!(st_reopen1.pending_dir_sync);
            // Physical truncation deferred while dir sync is unconfirmed (`pages.mgpage` still holds 2 slots)
            assert_eq!(
                fs::metadata(qj_dir.join("pages.mgpage")).unwrap().len(),
                4096 + 2 * 12288
            );
        }
        {
            // Reopen after normal close: single-file `manifest.mgidx` (`MIDQ`) preserved BOTH quota=16384
            // AND recency-selected Page 0 as WarmKv (with Page 1 ColdTok), and compacts `pages.mgpage` to 1 slot!
            let mut recovered =
                DiskSessionStore::open_or_create(&qj_dir, &cfg_2slots, [0x33; 16], 444).unwrap();
            assert_eq!(recovered.max_warm_bytes(), 16384);
            assert_eq!(recovered.tier_of(0), Some(TierState::WarmKv));
            assert_eq!(recovered.tier_of(1), Some(TierState::ColdTok));
            assert_eq!(
                fs::metadata(qj_dir.join("pages.mgpage")).unwrap().len(),
                16384
            );
            let (kq0, _) = recovered.read_warm_layer_kv(0, 0, 101).unwrap();
            assert!(!kq0.is_empty());
        }

        // Devin D52-R7-1: Leave a truncated/corrupt legacy `session_config.mgcfg` inside `qj_dir`
        // (whose `manifest.mgidx` is already `MIDQ` with quota=16384): BOTH reopen AND fork MUST
        // succeed and ignore the corrupt legacy file!
        fs::write(qj_dir.join("session_config.mgcfg"), b"BAD").unwrap();
        let qj_fork_dir = std::env::temp_dir().join(format!(
            "mugen_r7_midq_fork_{}_{}",
            std::process::id(),
            8814
        ));
        let _ = fs::remove_dir_all(&qj_fork_dir);
        {
            let reopened_with_bad_legacy =
                DiskSessionStore::open_or_create(&qj_dir, &cfg_2slots, [0x33; 16], 444).unwrap();
            assert_eq!(reopened_with_bad_legacy.max_warm_bytes(), 16384);
        }
        assert_eq!(fork_session_dir(&qj_dir, &qj_fork_dir).unwrap(), 2);
        assert!(!qj_fork_dir.join("session_config.mgcfg").exists());
        let _ = fs::remove_dir_all(&qj_fork_dir);

        // Devin D52-R7-2: Simulate an interrupted legacy `.mugen_quota_journal` on a `MIDX` session
        // (2 Warm pages where older Page 0 was touched, `session_config.mgcfg` updated to 16384,
        // `manifest.mgidx` still `MIDX` with 2 Warm pages) -> reopen consolidates into `MIDQ` keeping Page 0!
        let leg_dir = std::env::temp_dir().join(format!(
            "mugen_r7_legacy_qj_{}_{}",
            std::process::id(),
            8815
        ));
        let _ = fs::remove_dir_all(&leg_dir);
        let midx_two_warm_bytes;
        let midx_demoted_p1_bytes;
        {
            let mut st =
                DiskSessionStore::open_or_create(&leg_dir, &cfg_2slots, [0x44; 16], 555).unwrap();
            let _ = st
                .persist_evicted_page(0, 0, &[10; 32], "pA", Some(&full_page), 1.0, 1, 300)
                .unwrap();
            let _ = st
                .persist_evicted_page(1, 32, &[20; 32], "pB", Some(&full_page), 1.0, 2, 301)
                .unwrap();
            midx_two_warm_bytes = fs::read(leg_dir.join("manifest.mgidx")).unwrap();
            let mut j_idx = ManifestIndex::from_bytes(&midx_two_warm_bytes).unwrap();
            assert!(j_idx.persisted_max_warm_bytes().is_none());
            if let Some(m1) = j_idx.get_mut(1) {
                m1.tier = TierState::ColdTok;
                m1.kvpage_offset = 0;
                m1.kvpage_len = 0;
                m1.payload_crc32c = 0;
            }
            midx_demoted_p1_bytes = j_idx.try_to_bytes().unwrap();
        }
        {
            let mut qj_buf = Vec::new();
            qj_buf.extend_from_slice(b"MUGENQJ\x01");
            qj_buf.extend_from_slice(&16384u64.to_le_bytes());
            qj_buf.extend_from_slice(&(midx_demoted_p1_bytes.len() as u32).to_le_bytes());
            qj_buf.extend_from_slice(&midx_demoted_p1_bytes);
            let crc = mugen_core::manifest::crc32c(&qj_buf);
            qj_buf.extend_from_slice(&crc.to_le_bytes());
            fs::write(leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME), &qj_buf).unwrap();
            fs::write(
                leg_dir.join("session_config.mgcfg"),
                encode_session_config_bytes(PersistedSessionConfig {
                    max_warm_bytes: Some(16384),
                }),
            )
            .unwrap();
        }
        // Devin D54-R8-1: Temporarily rename `tokens.mgtok` away -> migration MUST fail closed
        // without touching `manifest.mgidx`, `pages.mgpage`, or `.mugen_quota_journal`!
        {
            let wal_bak = leg_dir.join("tokens.mgtok.bak");
            fs::rename(leg_dir.join("tokens.mgtok"), &wal_bak).unwrap();
            assert!(
                DiskSessionStore::open_or_create(&leg_dir, &cfg_2slots, [0x44; 16], 555).is_err()
            );
            assert!(leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME).exists());
            assert_eq!(
                fs::metadata(leg_dir.join("pages.mgpage")).unwrap().len(),
                4096 + 2 * 12288
            );
            fs::rename(&wal_bak, leg_dir.join("tokens.mgtok")).unwrap();
        }
        {
            let mut migrated =
                DiskSessionStore::open_or_create(&leg_dir, &cfg_2slots, [0x44; 16], 555).unwrap();
            assert!(!leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME).exists());
            assert!(!leg_dir.join("session_config.mgcfg").exists());
            assert_eq!(migrated.max_warm_bytes(), 16384);
            assert_eq!(migrated.tier_of(0), Some(TierState::WarmKv));
            assert_eq!(migrated.tier_of(1), Some(TierState::ColdTok));
            let (kq0, _) = migrated.read_warm_layer_kv(0, 0, 102).unwrap();
            assert!(!kq0.is_empty());
        }
        // Devin D52-R10-1: Simulate crash AFTER legacy quota shrink already replaced both
        // `session_config.mgcfg` (`Some(16384)`) and `manifest.mgidx` (`MIDX` matching `j_idx`,
        // with `manifest.mgidx` mtime strictly newer than `.mugen_quota_journal`), right before
        // `.mugen_quota_journal` was deleted -> reopen MUST upgrade cleanly to `MIDQ(16384)`!
        {
            let mut qj_buf2 = Vec::new();
            qj_buf2.extend_from_slice(b"MUGENQJ\x01");
            qj_buf2.extend_from_slice(&16384u64.to_le_bytes());
            qj_buf2.extend_from_slice(&(midx_demoted_p1_bytes.len() as u32).to_le_bytes());
            qj_buf2.extend_from_slice(&midx_demoted_p1_bytes);
            let crc2 = mugen_core::manifest::crc32c(&qj_buf2);
            qj_buf2.extend_from_slice(&crc2.to_le_bytes());
            fs::write(leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME), &qj_buf2).unwrap();
            fs::write(
                leg_dir.join("session_config.mgcfg"),
                encode_session_config_bytes(PersistedSessionConfig {
                    max_warm_bytes: Some(16384),
                }),
            )
            .unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            let post_demote_midx = ManifestIndex::from_bytes(&midx_demoted_p1_bytes).unwrap();
            assert!(post_demote_midx.persisted_max_warm_bytes().is_none());
            post_demote_midx
                .write_atomic(&leg_dir.join("manifest.mgidx"))
                .unwrap();
            let qj_mt = fs::metadata(leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME))
                .unwrap()
                .modified()
                .unwrap();
            let man_mt = fs::metadata(leg_dir.join("manifest.mgidx"))
                .unwrap()
                .modified()
                .unwrap();
            assert!(man_mt > qj_mt);

            let mut reopened_post_man =
                DiskSessionStore::open_or_create(&leg_dir, &cfg_2slots, [0x44; 16], 555).unwrap();
            assert!(!leg_dir.join(LEGACY_QUOTA_JOURNAL_FILENAME).exists());
            assert!(!leg_dir.join("session_config.mgcfg").exists());
            assert_eq!(reopened_post_man.max_warm_bytes(), 16384);
            assert_eq!(reopened_post_man.tier_of(0), Some(TierState::WarmKv));
            assert_eq!(reopened_post_man.tier_of(1), Some(TierState::ColdTok));
            let (kq0_again, _) = reopened_post_man.read_warm_layer_kv(0, 0, 103).unwrap();
            assert!(!kq0_again.is_empty());
        }
        let _ = fs::remove_dir_all(&leg_dir);
        let _ = fs::remove_dir_all(&qj_dir);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fb19_wal_frame_cache_bounded_lru_and_zero_extra_disk_io_on_same_turn_reuse() {
        let mut cache = WalFrameCache::new(4, 4096);
        for pid in 0..10u64 {
            cache.insert(
                pid,
                TokenWalRecord {
                    page_id: pid,
                    logical_pos_start: pid * 64,
                    tokens: vec![pid as u32; 16],
                    utf8_text: format!("p{pid}"),
                    unix_ts: 1000 + pid as i64,
                },
            );
            assert!(cache.len() <= 4, "F-B19: LRU entry cap exceeded");
            assert!(
                cache.current_bytes() <= 4096,
                "F-B19: LRU byte cap exceeded"
            );
        }
        assert!(cache.get(9).is_some());
        assert!(cache.get(0).is_none());

        // Live DiskSessionStore test: same-turn rescore -> micro-anchor -> cold re-prefill = 0 extra disk reads
        let dir = std::env::temp_dir().join(format!("mugen_fb19_sess_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg = MugenConfig::default_8b_8k();
        let mut store = DiskSessionStore::open_or_create(&dir, &cfg, [0x21; 16], 0xABCD).unwrap();
        let owned: Vec<(Vec<u32>, String)> = (0..6u64)
            .map(|pid| {
                (
                    vec![100 + pid as u32; 64],
                    format!("page {pid} needle 999888"),
                )
            })
            .collect();
        let batch: Vec<EvictedPageInput<'_>> = owned
            .iter()
            .enumerate()
            .map(|(i, (toks, txt))| EvictedPageInput {
                page_id: i as u64,
                logical_pos_start: (i as u64) * 64,
                tokens: toks.as_slice(),
                utf8_text: txt.as_str(),
                quantized_full_page: None,
                importance_score: 1.0,
                key_sketch: None,
            })
            .collect();
        store.persist_evicted_batch(&batch, None, 1, 1700).unwrap();

        let first = store.read_wal_records_cached(&[1, 3, 5]).unwrap();
        assert_eq!(first.len(), 3);
        let (_, _, hits1, reads1) = store.wal_cache_stats();
        assert_eq!(
            reads1, 1,
            "F-B19: initial coalesced fetch should issue 1 disk span"
        );
        assert_eq!(hits1, 0);

        // Same-turn re-references (micro-anchor + cold re-prefill) must incur 0 extra disk reads
        let _t1 = store.get_page_tokens_cached(1).unwrap();
        let _t3 = store.get_page_tokens_cached(3).unwrap();
        let _t5 = store.get_page_tokens_cached(5).unwrap();
        let (_, _, hits2, reads2) = store.wal_cache_stats();
        assert_eq!(
            reads2, reads1,
            "F-B19: same-turn re-reference must incur 0 extra disk reads"
        );
        assert_eq!(hits2, 3);

        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
