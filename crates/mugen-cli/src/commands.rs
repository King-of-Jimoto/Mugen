#![forbid(unsafe_code)]

//! Subcommand implementation for the `mugen` session management, diagnostics, GC, and benchmark CLI.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use mugen_core::config::MugenConfig;
use mugen_core::eval::{
    evaluate_attention_kl, run_billion_scale_suite, run_direct_read_suite, run_needle_benchmark,
    run_sota_suite,
};
use mugen_core::manifest::{
    crc32c, open_unique_sibling_temp_inheriting_perms, read_bounded_manifest_bytes,
    sync_parent_dir, CompatibilityVerdict, ManifestIndex,
};
use mugen_core::session::{
    read_direct_kv_meta_file, read_ring_tail_file, read_session_config_file,
    remove_direct_kv_snapshot, validate_direct_kv_blob_file, DIRECT_KV_BLOB_FILENAME,
    DIRECT_KV_META_FILENAME,
};
use mugen_core::storage::{PageBlockFile, TokenWal, TokenWalRecord};
use mugen_core::types::{QuantType, TierState};
use mugen_ffi::os_lock::{LockAcquireError, OsFileLock};
use mugen_ffi::session::{
    fork_session_dir_with_src_lock, migrate_legacy_quota_journal_locked, DiskSessionStore,
};

const GC_JOURNAL_MAGIC: [u8; 8] = *b"MUGENGC\x03";

/// Pure-Rust zero-dependency FIPS 180-4 SHA-256 digest used for GC journal CAS verification
/// independent of internal CRC32C algebraic residues (`D39`).
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn acquire_exclusive_lock(session_dir: &Path) -> Result<OsFileLock, String> {
    let lock_path = session_dir.join(".mugen_session.lock");
    OsFileLock::acquire_with_timeout(&lock_path, 50, Duration::from_millis(20)).map_err(|e| match e
    {
        LockAcquireError::TimedOut => format!(
            "session directory is locked by another mugen process ({})",
            lock_path.display()
        ),
        LockAcquireError::ReadOnlyOrPermissionDenied(ioe) | LockAcquireError::Io(ioe) => {
            format!(
                "failed to acquire session lock at {}: {ioe}",
                lock_path.display()
            )
        }
    })
}

/// Acquires an OS-managed lock when `session_dir` is writable (and recovers any pending GC journal),
/// or falls back cleanly to lockless read-only inspection when `session_dir` is a read-only backup
/// snapshot without a pending GC journal (`D38`, `D42`).
fn prepare_readonly_diagnostic_session(
    session_dir: &Path,
    pages_path: &Path,
) -> Result<Option<OsFileLock>, String> {
    let lock_path = session_dir.join(".mugen_session.lock");
    match OsFileLock::acquire_with_timeout(&lock_path, 50, Duration::from_millis(20)) {
        Ok(lock) => {
            if fs::symlink_metadata(gc_journal_path(session_dir)).is_ok()
                && fs::symlink_metadata(session_dir.join(".mugen_quota_journal")).is_ok()
            {
                return Err(format!(
                    "both .mugen_gc_journal and .mugen_quota_journal exist in {}; refusing ambiguous recovery",
                    session_dir.display()
                ));
            }
            recover_pending_gc_locked(&lock, session_dir, pages_path)?;
            migrate_legacy_quota_journal_locked(&lock, session_dir).map_err(|e| e.to_string())?;
            Ok(Some(lock))
        }
        Err(LockAcquireError::ReadOnlyOrPermissionDenied(_)) => {
            if fs::symlink_metadata(gc_journal_path(session_dir)).is_ok()
                || fs::symlink_metadata(session_dir.join(".mugen_quota_journal")).is_ok()
            {
                Err(format!(
                    "pending interrupted journal exists in read-only session directory {}",
                    session_dir.display()
                ))
            } else {
                Ok(None)
            }
        }
        Err(LockAcquireError::TimedOut) => Err(format!(
            "session directory is locked by another mugen process ({})",
            lock_path.display()
        )),
        Err(LockAcquireError::Io(ioe)) => Err(format!(
            "failed to acquire session lock at {}: {ioe}",
            lock_path.display()
        )),
    }
}

struct DecodedGcJournal {
    target_manifest_filename: String,
    staged_pages_filename: String,
    expected_pages_len: u64,
    pre_manifest_sha256: [u8; 32],
    manifest_bytes: Vec<u8>,
    manifest_idx: ManifestIndex,
}

pub fn run_cli(args: &[String]) -> Result<String, String> {
    if args.len() < 2 {
        return Err(
            "usage: mugen <init|inspect|verify|gc|fork|stats|bench> [args...] [--json]".to_string(),
        );
    }

    match args[1].as_str() {
        "init" => run_init(&args[2..]),
        "inspect" | "stats" => run_inspect(&args[2..]),
        "verify" => run_verify(&args[2..]),
        "gc" => run_gc(&args[2..]),
        "fork" => run_fork(&args[2..]),
        "bench" => run_bench(&args[2..]),
        other => Err(format!("unknown subcommand: {other}")),
    }
}

fn resolve_session_paths(dir_or_file: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let p = Path::new(dir_or_file);
    if p.is_dir() {
        (
            p.to_path_buf(),
            p.join("manifest.mgidx"),
            p.join("pages.mgpage"),
            p.join("tokens.mgtok"),
        )
    } else {
        let base_dir = match p.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        (
            base_dir.clone(),
            p.to_path_buf(),
            base_dir.join("pages.mgpage"),
            base_dir.join("tokens.mgtok"),
        )
    }
}

fn gc_journal_path(session_dir: &Path) -> PathBuf {
    session_dir.join(".mugen_gc_journal")
}

fn validate_plain_filename(name: &str, label: &str) -> Result<(), String> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return Err(format!("invalid {label} in GC journal: '{name}'"));
    }
    Ok(())
}

fn encode_gc_journal(
    target_manifest_filename: &str,
    staged_pages_filename: &str,
    expected_pages_len: u64,
    pre_manifest_sha256: &[u8; 32],
    manifest_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    validate_plain_filename(target_manifest_filename, "target_manifest_filename")?;
    if !staged_pages_filename.is_empty() {
        validate_plain_filename(staged_pages_filename, "staged_pages_filename")?;
    }
    let mname_bytes = target_manifest_filename.as_bytes();
    let pname_bytes = staged_pages_filename.as_bytes();
    let mname_len = u32::try_from(mname_bytes.len()).map_err(|_| "manifest filename too long")?;
    let pname_len = u32::try_from(pname_bytes.len()).map_err(|_| "staged filename too long")?;
    let manifest_len =
        u32::try_from(manifest_bytes.len()).map_err(|_| "manifest bytes too large")?;

    let mut payload = Vec::with_capacity(
        8 + 4 + mname_bytes.len() + 4 + pname_bytes.len() + 8 + 32 + 4 + manifest_bytes.len() + 4,
    );
    payload.extend_from_slice(&GC_JOURNAL_MAGIC);
    payload.extend_from_slice(&mname_len.to_le_bytes());
    payload.extend_from_slice(mname_bytes);
    payload.extend_from_slice(&pname_len.to_le_bytes());
    payload.extend_from_slice(pname_bytes);
    payload.extend_from_slice(&expected_pages_len.to_le_bytes());
    payload.extend_from_slice(pre_manifest_sha256);
    payload.extend_from_slice(&manifest_len.to_le_bytes());
    payload.extend_from_slice(manifest_bytes);
    let crc = crc32c(&payload);
    payload.extend_from_slice(&crc.to_le_bytes());
    Ok(payload)
}

fn decode_gc_journal(raw: &[u8]) -> Result<DecodedGcJournal, String> {
    if raw.len() < 64 || raw[0..8] != GC_JOURNAL_MAGIC {
        return Err("corrupt GC journal magic or length".to_string());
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
        return Err("corrupt GC journal checksum".to_string());
    }

    let mut pos = 8usize;
    let mname_len =
        u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
    pos += 4;
    let mname_end = pos
        .checked_add(mname_len)
        .ok_or_else(|| "GC journal mname overflow".to_string())?;
    if mname_end + 4 > crc_off {
        return Err("GC journal truncated at manifest filename".to_string());
    }
    let target_manifest_filename = std::str::from_utf8(&raw[pos..mname_end])
        .map_err(|e| format!("GC journal invalid UTF-8: {e}"))?
        .to_string();
    validate_plain_filename(&target_manifest_filename, "target_manifest_filename")?;
    pos = mname_end;

    let pname_len =
        u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
    pos += 4;
    let pname_end = pos
        .checked_add(pname_len)
        .ok_or_else(|| "GC journal pname overflow".to_string())?;
    if pname_end + 44 > crc_off {
        return Err("GC journal truncated at staged filename".to_string());
    }
    let staged_pages_filename = std::str::from_utf8(&raw[pos..pname_end])
        .map_err(|e| format!("GC journal invalid UTF-8: {e}"))?
        .to_string();
    if !staged_pages_filename.is_empty() {
        validate_plain_filename(&staged_pages_filename, "staged_pages_filename")?;
    }
    pos = pname_end;

    let expected_pages_len = u64::from_le_bytes([
        raw[pos],
        raw[pos + 1],
        raw[pos + 2],
        raw[pos + 3],
        raw[pos + 4],
        raw[pos + 5],
        raw[pos + 6],
        raw[pos + 7],
    ]);
    pos += 8;

    let mut pre_manifest_sha256 = [0u8; 32];
    pre_manifest_sha256.copy_from_slice(&raw[pos..pos + 32]);
    pos += 32;

    let man_len = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
    pos += 4;
    if pos.checked_add(man_len) != Some(crc_off) {
        return Err("GC journal manifest length mismatch".to_string());
    }
    let manifest_bytes = raw[pos..crc_off].to_vec();
    let manifest_idx = ManifestIndex::from_bytes(&manifest_bytes).map_err(|e| e.to_string())?;

    Ok(DecodedGcJournal {
        target_manifest_filename,
        staged_pages_filename,
        expected_pages_len,
        pre_manifest_sha256,
        manifest_bytes,
        manifest_idx,
    })
}

enum JournalPublishError {
    BeforePublish(String),
    AfterPublishDirSync(String),
}

fn publish_atomic_file_two_stage(
    target_path: &Path,
    perm_source: Option<&Path>,
    bytes: &[u8],
) -> Result<(), JournalPublishError> {
    let (mut tmp_file, tmp_path) =
        open_unique_sibling_temp_inheriting_perms(target_path, perm_source)
            .map_err(|e| JournalPublishError::BeforePublish(e.to_string()))?;
    let rename_res = (|| -> std::io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        fs::rename(&tmp_path, target_path)?;
        Ok(())
    })();
    if let Err(e) = rename_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(JournalPublishError::BeforePublish(e.to_string()));
    }
    sync_parent_dir(target_path)
        .map_err(|e| JournalPublishError::AfterPublishDirSync(e.to_string()))
}

fn write_bytes_atomic_inheriting_perms(
    target_path: &Path,
    perm_source: Option<&Path>,
    bytes: &[u8],
) -> Result<(), String> {
    publish_atomic_file_two_stage(target_path, perm_source, bytes).map_err(|e| match e {
        JournalPublishError::BeforePublish(s) | JournalPublishError::AfterPublishDirSync(s) => s,
    })
}

fn verify_pages_file_matches_manifest(
    pages_path: &Path,
    idx: &ManifestIndex,
) -> Result<(), String> {
    let warm_entries: Vec<_> = idx
        .entries()
        .into_iter()
        .filter(|e| e.tier == TierState::WarmKv)
        .collect();
    if warm_entries.is_empty() && !pages_path.exists() {
        return Ok(());
    }
    if !pages_path.exists() {
        return Err(format!(
            "missing pages.mgpage at {} required by journaled manifest",
            pages_path.display()
        ));
    }
    let mut page_file = PageBlockFile::open(pages_path).map_err(|e| e.to_string())?;
    if page_file.signature().check_compatibility(idx.signature())
        != CompatibilityVerdict::ExactDirectMount
    {
        return Err("pages.mgpage model signature mismatches manifest".to_string());
    }
    for entry in warm_entries {
        page_file
            .read_slot(
                entry.kvpage_offset,
                entry.kvpage_len as usize,
                entry.payload_crc32c,
            )
            .map_err(|e| {
                format!(
                    "pages.mgpage slot mismatch for page_id={} at offset={}: {e}",
                    entry.page_id, entry.kvpage_offset
                )
            })?;
    }
    Ok(())
}

/// Rolls forward an interrupted `mugen gc` commit under an active `OsFileLock` (`D28`, `D35`–`D41`).
fn recover_pending_gc_locked(
    _lock: &OsFileLock,
    session_dir: &Path,
    pages_path: &Path,
) -> Result<(), String> {
    let journal_path = gc_journal_path(session_dir);
    let Ok(jmeta) = fs::symlink_metadata(&journal_path) else {
        return Ok(());
    };
    if jmeta.file_type().is_symlink() || !jmeta.is_file() {
        return Err("refusing to follow non-regular or symlinked .mugen_gc_journal".to_string());
    }
    let max_gc_journal_bytes = (mugen_core::manifest::MAX_MANIFEST_BYTES as u64) + 4096;
    if jmeta.len() > max_gc_journal_bytes {
        return Err(format!(
            "oversized .mugen_gc_journal ({} bytes > max {})",
            jmeta.len(),
            max_gc_journal_bytes
        ));
    }
    let raw = fs::read(&journal_path).map_err(|e| e.to_string())?;
    let journal = decode_gc_journal(&raw)?;

    let target_manifest_path = session_dir.join(&journal.target_manifest_filename);

    // Bounded manifest read prevents OOM on huge mis-specified files (`D40`)
    let current_man_raw = read_bounded_manifest_bytes(&target_manifest_path).map_err(|e| {
        format!(
            "cannot read target manifest {} for GC recovery: {e}",
            target_manifest_path.display()
        )
    })?;

    // SHA-256 CAS + exact byte equality prevents CRC32C signature residue collisions (`D39`)
    let already_applied = current_man_raw == journal.manifest_bytes;
    if !already_applied && sha256(&current_man_raw) != journal.pre_manifest_sha256 {
        return Err(format!(
            "refusing to replay stale GC journal onto modified manifest {}",
            target_manifest_path.display()
        ));
    }

    if !journal.staged_pages_filename.is_empty() {
        let staged_pages_path = session_dir.join(&journal.staged_pages_filename);
        match fs::symlink_metadata(&staged_pages_path) {
            Ok(smeta) => {
                if smeta.file_type().is_symlink() {
                    return Err("refusing to promote symlinked staged pages file".to_string());
                }
                if smeta.len() != journal.expected_pages_len {
                    return Err("staged pages file length mismatches GC journal".to_string());
                }
                verify_pages_file_matches_manifest(&staged_pages_path, &journal.manifest_idx)?;
                fs::rename(&staged_pages_path, pages_path).map_err(|e| e.to_string())?;
                sync_parent_dir(pages_path).map_err(|e| e.to_string())?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let live_len = fs::metadata(pages_path).map_err(|e| e.to_string())?.len();
                if live_len != journal.expected_pages_len {
                    return Err(format!(
                        "staged pages file missing and live pages.mgpage length ({live_len}) != journaled length ({})",
                        journal.expected_pages_len
                    ));
                }
                verify_pages_file_matches_manifest(pages_path, &journal.manifest_idx)?;
            }
            Err(e) => return Err(e.to_string()),
        }
    }

    if !already_applied {
        write_bytes_atomic_inheriting_perms(
            &target_manifest_path,
            Some(&target_manifest_path),
            &journal.manifest_bytes,
        )?;
    }

    fs::remove_file(&journal_path).map_err(|e| e.to_string())?;
    sync_parent_dir(&journal_path).map_err(|e| e.to_string())
}

fn validate_wal_offset_index(wal_path: &Path) -> Result<HashMap<u64, TokenWalRecord>, String> {
    let wal_raw = fs::read(wal_path).map_err(|e| e.to_string())?;
    let frames = TokenWal::decode_strict_with_offsets(&wal_raw)
        .map_err(|e| format!("corrupt tokens.mgtok WAL: {e}"))?;
    let mut by_offset = HashMap::with_capacity(frames.len());
    for (offset, rec) in frames {
        by_offset.insert(offset, rec);
    }
    Ok(by_offset)
}

fn verify_entry_against_wal(
    page_id: u64,
    logical_pos_start: u64,
    tok_offset: u64,
    tok_count: u32,
    wal_by_offset: &HashMap<u64, TokenWalRecord>,
) -> Result<(), String> {
    let Some(rec) = wal_by_offset.get(&tok_offset) else {
        return Err(format!(
            "page_id={page_id} tok_offset={tok_offset} does not point to a valid frame in tokens.mgtok"
        ));
    };
    if rec.page_id != page_id {
        return Err(format!(
            "page_id={page_id} tok_offset={tok_offset} points to WAL frame for page_id={}",
            rec.page_id
        ));
    }
    if rec.logical_pos_start != logical_pos_start {
        return Err(format!(
            "page_id={page_id} logical_pos_start mismatch at tok_offset={tok_offset}: manifest={} vs wal={}",
            logical_pos_start, rec.logical_pos_start
        ));
    }
    if rec.tokens.len() != tok_count as usize {
        return Err(format!(
            "page_id={page_id} tok_count mismatch at tok_offset={tok_offset}: manifest={} vs wal={}",
            tok_count,
            rec.tokens.len()
        ));
    }
    Ok(())
}

fn verify_full_session_files(
    session_dir: &Path,
    manifest_path: &Path,
    pages_path: &Path,
    wal_path: &Path,
) -> Result<(ManifestIndex, usize, usize, usize), String> {
    let idx = ManifestIndex::read_from_path(manifest_path).map_err(|e| e.to_string())?;
    let entries = idx.entries();
    let warm_entries: Vec<_> = entries
        .iter()
        .copied()
        .filter(|e| e.tier == TierState::WarmKv)
        .collect();

    let mut warm_verified = 0usize;
    if !warm_entries.is_empty() || pages_path.exists() {
        verify_pages_file_matches_manifest(pages_path, &idx)?;
        warm_verified = warm_entries.len();
    }

    let mut wal_records_count = 0usize;
    if !entries.is_empty() || wal_path.exists() {
        if !wal_path.exists() {
            return Err(format!(
                "missing tokens.mgtok at {} while manifest lists {} page(s)",
                wal_path.display(),
                entries.len()
            ));
        }
        let wal_by_offset = validate_wal_offset_index(wal_path)?;
        wal_records_count = wal_by_offset.len();

        for entry in &entries {
            verify_entry_against_wal(
                entry.page_id,
                entry.logical_pos_start,
                entry.tok_offset,
                entry.tok_count,
                &wal_by_offset,
            )?;
        }
    }

    if idx.persisted_max_warm_bytes().is_none() {
        let _ = read_session_config_file(&session_dir.join("session_config.mgcfg"))
            .map_err(|e| format!("corrupt session_config.mgcfg: {e}"))?;
    }
    let ring_tail_tokens = read_ring_tail_file(&session_dir.join("ring_tail.mgring"))
        .map_err(|e| format!("corrupt ring_tail.mgring: {e}"))?
        .map_or(0, |t| t.entries.len());

    if let Some(dkv_meta) = read_direct_kv_meta_file(&session_dir.join(DIRECT_KV_META_FILENAME))
        .map_err(|e| format!("corrupt {DIRECT_KV_META_FILENAME}: {e}"))?
    {
        validate_direct_kv_blob_file(&session_dir.join(DIRECT_KV_BLOB_FILENAME), &dkv_meta)
            .map_err(|e| format!("corrupt {DIRECT_KV_BLOB_FILENAME}: {e}"))?;
    }

    Ok((idx, warm_verified, wal_records_count, ring_tail_tokens))
}

fn parse_quant_flag(raw: &str) -> Result<(QuantType, &'static str), String> {
    match raw.to_ascii_lowercase().as_str() {
        "fp16" | "f16" => Ok((QuantType::Fp16, "fp16")),
        "bf16" => Ok((QuantType::Bf16, "bf16")),
        "q8_0" | "q8" => Ok((QuantType::Q8_0, "q8_0")),
        "q4_0" | "q4" => Ok((QuantType::Q4_0, "q4_0")),
        other => Err(format!(
            "unsupported --quant '{other}' (expected fp16, bf16, q8_0, or q4_0)"
        )),
    }
}

fn run_init(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut target: Option<&str> = None;
    let mut cfg = MugenConfig::default_8b_8k();
    let mut explicit_max_warm_bytes: Option<u64> = None;
    let mut quant_label = "q8_0";
    let mut vocab_hash: u64 = 0;

    let mut i = 0usize;
    while i < tail.len() {
        let arg = tail[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--layers" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --layers".to_string())?;
            cfg.geometry.n_layer = v
                .parse::<u16>()
                .map_err(|e| format!("invalid --layers '{v}': {e}"))?;
            i += 2;
        } else if arg == "--kv-heads" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --kv-heads".to_string())?;
            cfg.geometry.n_head_kv = v
                .parse::<u16>()
                .map_err(|e| format!("invalid --kv-heads '{v}': {e}"))?;
            i += 2;
        } else if arg == "--head-dim" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --head-dim".to_string())?;
            cfg.geometry.head_dim = v
                .parse::<u16>()
                .map_err(|e| format!("invalid --head-dim '{v}': {e}"))?;
            i += 2;
        } else if arg == "--page-tokens" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --page-tokens".to_string())?;
            cfg.geometry.page_tokens = v
                .parse::<u16>()
                .map_err(|e| format!("invalid --page-tokens '{v}': {e}"))?;
            i += 2;
        } else if arg == "--quant" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --quant".to_string())?;
            let (qt, ql) = parse_quant_flag(v)?;
            cfg.geometry.quant_type = qt;
            quant_label = ql;
            i += 2;
        } else if arg == "--rope-freq-base" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --rope-freq-base".to_string())?;
            cfg.geometry.rope_freq_base = v
                .parse::<f32>()
                .map_err(|e| format!("invalid --rope-freq-base '{v}': {e}"))?;
            i += 2;
        } else if arg == "--rope-freq-scale" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --rope-freq-scale".to_string())?;
            cfg.geometry.rope_freq_scale = v
                .parse::<f32>()
                .map_err(|e| format!("invalid --rope-freq-scale '{v}': {e}"))?;
            i += 2;
        } else if arg == "--max-warm-bytes" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --max-warm-bytes".to_string())?;
            let parsed_q = v
                .parse::<u64>()
                .map_err(|e| format!("invalid --max-warm-bytes '{v}': {e}"))?;
            cfg.max_warm_bytes = parsed_q;
            explicit_max_warm_bytes = Some(parsed_q);
            i += 2;
        } else if arg == "--vocab-hash" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --vocab-hash".to_string())?;
            vocab_hash = v
                .parse::<u64>()
                .map_err(|e| format!("invalid --vocab-hash '{v}': {e}"))?;
            i += 2;
        } else if arg.starts_with('-') {
            return Err(format!("unknown option for init: {arg}"));
        } else if target.is_none() {
            target = Some(arg);
            i += 1;
        } else {
            return Err(format!("unexpected extra argument: {arg}"));
        }
    }

    let dir_raw = target.ok_or_else(|| "missing <session_dir>".to_string())?;
    let session_dir = Path::new(dir_raw);

    if cfg.geometry.page_tokens > 0 {
        let p = u32::from(cfg.geometry.page_tokens);
        cfg.w_swap = cfg.w_swap.max(p).div_ceil(p).saturating_mul(p);
        let min_ring = p.saturating_mul(cfg.evict_batch_pages.max(1));
        cfg.w_ring = cfg.w_ring.max(min_ring).div_ceil(p).saturating_mul(p);
    }
    cfg.validate().map_err(|e| e.to_string())?;

    fs::create_dir_all(session_dir).map_err(|e| e.to_string())?;
    let lock = acquire_exclusive_lock(session_dir)?;

    if session_dir.join("manifest.mgidx").exists() {
        return Err(format!(
            "session already initialized at {}",
            session_dir.display()
        ));
    }

    let mut store = DiskSessionStore::open_or_create_with_lock_and_init_quota(
        lock,
        session_dir,
        &cfg,
        [0u8; 16],
        vocab_hash,
        explicit_max_warm_bytes,
    )
    .map_err(|e| e.to_string())?;
    store.flush().map_err(|e| e.to_string())?;

    if json {
        Ok(format!(
            "{{\"initialized\":true,\"n_layer\":{},\"n_head_kv\":{},\"head_dim\":{},\"page_tokens\":{},\"quant_type\":\"{}\"}}",
            cfg.geometry.n_layer,
            cfg.geometry.n_head_kv,
            cfg.geometry.head_dim,
            cfg.geometry.page_tokens,
            quant_label
        ))
    } else {
        Ok(format!(
            "initialized session at {}: layers={} kv_heads={} head_dim={} page_tokens={} quant={}",
            session_dir.display(),
            cfg.geometry.n_layer,
            cfg.geometry.n_head_kv,
            cfg.geometry.head_dim,
            cfg.geometry.page_tokens,
            quant_label
        ))
    }
}

fn run_fork(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut src_arg: Option<&str> = None;
    let mut dst_arg: Option<&str> = None;

    for arg in tail {
        if arg == "--json" {
            json = true;
        } else if arg.starts_with('-') {
            return Err(format!("unknown option for fork: {arg}"));
        } else if src_arg.is_none() {
            src_arg = Some(arg.as_str());
        } else if dst_arg.is_none() {
            dst_arg = Some(arg.as_str());
        } else {
            return Err(format!("unexpected extra argument: {arg}"));
        }
    }

    let src_raw = src_arg.ok_or_else(|| "missing <src_session_dir>".to_string())?;
    let dst_raw = dst_arg.ok_or_else(|| "missing <dst_session_dir>".to_string())?;
    let src_dir = Path::new(src_raw);
    let dst_dir = Path::new(dst_raw);

    if !src_dir.is_dir() {
        return Err(format!(
            "source session directory does not exist: {}",
            src_dir.display()
        ));
    }

    let src_manifest = src_dir.join("manifest.mgidx");
    let src_pages = src_dir.join("pages.mgpage");
    let src_wal = src_dir.join("tokens.mgtok");

    let maybe_src_lock = prepare_readonly_diagnostic_session(src_dir, &src_pages)?;
    let (_, _, _, ring_tail_tokens) =
        verify_full_session_files(src_dir, &src_manifest, &src_pages, &src_wal)?;

    let pages_copied = fork_session_dir_with_src_lock(maybe_src_lock.as_ref(), src_dir, dst_dir)
        .map_err(|e| e.to_string())?;

    if json {
        Ok(format!(
            "{{\"forked\":true,\"pages\":{},\"ring_tail_tokens\":{}}}",
            pages_copied, ring_tail_tokens
        ))
    } else {
        Ok(format!(
            "forked session {} -> {}: pages={} ring_tail_tokens={}",
            src_dir.display(),
            dst_dir.display(),
            pages_copied,
            ring_tail_tokens
        ))
    }
}

fn run_inspect(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut target: Option<&str> = None;

    for arg in tail {
        if arg == "--json" {
            json = true;
        } else if arg.starts_with('-') {
            return Err(format!("unknown option for inspect/stats: {arg}"));
        } else if target.is_none() {
            target = Some(arg.as_str());
        } else {
            return Err(format!("unexpected extra argument: {arg}"));
        }
    }

    let dir = target.ok_or_else(|| "missing <session_dir>".to_string())?;
    let (session_dir, manifest_path, pages_path, _) = resolve_session_paths(dir);
    let _maybe_lock = prepare_readonly_diagnostic_session(&session_dir, &pages_path)?;

    let idx = ManifestIndex::read_from_path(&manifest_path).map_err(|e| e.to_string())?;
    let entries = idx.entries();
    let warm = entries
        .iter()
        .filter(|e| e.tier == TierState::WarmKv)
        .count();
    let cold = entries
        .iter()
        .filter(|e| e.tier == TierState::ColdTok)
        .count();
    let ring_tail_tokens = read_ring_tail_file(&session_dir.join("ring_tail.mgring"))
        .map_err(|e| e.to_string())?
        .map_or(0, |t| t.entries.len());
    let sig = idx.signature();

    if json {
        Ok(format!(
            "{{\"total_pages\":{},\"warm_pages\":{},\"cold_pages\":{},\"ring_tail_tokens\":{},\"n_layer\":{},\"page_tokens\":{}}}",
            idx.len(),
            warm,
            cold,
            ring_tail_tokens,
            sig.n_layer,
            sig.page_tokens
        ))
    } else {
        Ok(format!(
            "Mugen Session: total_pages={} warm={} cold={} ring_tail_tokens={} layers={} page_tokens={}",
            idx.len(),
            warm,
            cold,
            ring_tail_tokens,
            sig.n_layer,
            sig.page_tokens
        ))
    }
}

fn run_verify(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut manifest_only = false;
    let mut target: Option<&str> = None;

    for arg in tail {
        if arg == "--json" {
            json = true;
        } else if arg == "--manifest-only" {
            manifest_only = true;
        } else if arg.starts_with('-') {
            return Err(format!("unknown option for verify: {arg}"));
        } else if target.is_none() {
            target = Some(arg.as_str());
        } else {
            return Err(format!("unexpected extra argument: {arg}"));
        }
    }

    let dir = target.ok_or_else(|| "missing <session_dir>".to_string())?;
    let (session_dir, manifest_path, pages_path, wal_path) = resolve_session_paths(dir);
    let _maybe_lock = prepare_readonly_diagnostic_session(&session_dir, &pages_path)?;

    if manifest_only {
        let idx = ManifestIndex::read_from_path(&manifest_path).map_err(|e| e.to_string())?;
        return if json {
            Ok(format!(
                "{{\"verified\":true,\"scope\":\"manifest_only\",\"entries\":{}}}",
                idx.len()
            ))
        } else {
            Ok(format!(
                "verified ok (scope=manifest_only): {} entries",
                idx.len()
            ))
        };
    }

    let (idx, warm_verified, wal_records_count, ring_tail_tokens) =
        verify_full_session_files(&session_dir, &manifest_path, &pages_path, &wal_path)?;

    if json {
        Ok(format!(
            "{{\"verified\":true,\"scope\":\"full\",\"entries\":{},\"warm_verified\":{},\"wal_records\":{},\"ring_tail_tokens\":{}}}",
            idx.len(),
            warm_verified,
            wal_records_count,
            ring_tail_tokens
        ))
    } else {
        Ok(format!(
            "verified ok (scope=full): entries={} warm_verified={} wal_records={} ring_tail_tokens={}",
            idx.len(),
            warm_verified,
            wal_records_count,
            ring_tail_tokens
        ))
    }
}

fn run_gc(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut max_warm_bytes: Option<u64> = None;
    let mut target: Option<&str> = None;

    let mut i = 0usize;
    while i < tail.len() {
        let arg = tail[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--max-warm-bytes" {
            let val = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --max-warm-bytes".to_string())?;
            max_warm_bytes = Some(
                val.parse::<u64>()
                    .map_err(|e| format!("invalid --max-warm-bytes value '{val}': {e}"))?,
            );
            i += 2;
        } else if arg.starts_with('-') {
            return Err(format!("unknown option for gc: {arg}"));
        } else if target.is_none() {
            target = Some(arg);
            i += 1;
        } else {
            return Err(format!("unexpected extra argument: {arg}"));
        }
    }

    let dir = target.ok_or_else(|| "missing <session_dir>".to_string())?;
    let quota_bytes = max_warm_bytes
        .ok_or_else(|| "missing required option: --max-warm-bytes <bytes>".to_string())?;

    let (session_dir, manifest_path, pages_path, wal_path) = resolve_session_paths(dir);
    let target_manifest_filename = manifest_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid manifest filename".to_string())?
        .to_string();
    validate_plain_filename(&target_manifest_filename, "target_manifest_filename")?;

    let lock = acquire_exclusive_lock(&session_dir)?;
    if fs::symlink_metadata(gc_journal_path(&session_dir)).is_ok()
        && fs::symlink_metadata(session_dir.join(".mugen_quota_journal")).is_ok()
    {
        return Err(format!(
            "both .mugen_gc_journal and .mugen_quota_journal exist in {}; refusing ambiguous recovery",
            session_dir.display()
        ));
    }
    recover_pending_gc_locked(&lock, &session_dir, &pages_path)?;
    migrate_legacy_quota_journal_locked(&lock, &session_dir).map_err(|e| e.to_string())?;

    // Bounded manifest read rejects oversized mis-specified files (e.g. pages.mgpage) before OOM (`D40`)
    let pre_manifest_raw =
        read_bounded_manifest_bytes(&manifest_path).map_err(|e| e.to_string())?;
    let pre_manifest_sha256 = sha256(&pre_manifest_raw);
    let mut idx = ManifestIndex::from_bytes(&pre_manifest_raw).map_err(|e| e.to_string())?;

    let mut warm_ids: Vec<(u64, i64, u64)> = idx
        .entries()
        .into_iter()
        .filter(|e| e.tier == TierState::WarmKv)
        .map(|e| (e.page_id, e.unix_ts, u64::from(e.kvpage_len)))
        .collect();
    warm_ids.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    let mut used = 0u64;
    let mut surviving_ids = Vec::new();
    let mut demoted_ids = Vec::new();
    for (pid, _, bytes) in warm_ids {
        if used.saturating_add(bytes) <= quota_bytes {
            used = used.saturating_add(bytes);
            surviving_ids.push(pid);
        } else {
            demoted_ids.push(pid);
        }
    }
    surviving_ids.sort_unstable();

    if !demoted_ids.is_empty() {
        if !wal_path.exists() {
            return Err(format!(
                "refusing to demote {} WarmKv page(s): missing tokens.mgtok at {}",
                demoted_ids.len(),
                wal_path.display()
            ));
        }
        let wal_by_offset = validate_wal_offset_index(&wal_path)
            .map_err(|e| format!("refusing to demote WarmKv pages; {e}"))?;
        for &pid in &demoted_ids {
            let entry = idx
                .get(pid)
                .ok_or_else(|| format!("missing manifest entry for page_id={pid}"))?;
            verify_entry_against_wal(
                entry.page_id,
                entry.logical_pos_start,
                entry.tok_offset,
                entry.tok_count,
                &wal_by_offset,
            )
            .map_err(|e| format!("refusing to demote WarmKv page: {e}"))?;
        }
    }

    let mut old_len = 0u64;
    let mut expected_pages_len = 0u64;
    let mut staged_pages_path: Option<PathBuf> = None;

    if !surviving_ids.is_empty() || pages_path.exists() {
        if !pages_path.exists() {
            return Err(format!(
                "missing pages.mgpage at {} required for WarmKv compaction",
                pages_path.display()
            ));
        }
        old_len = fs::metadata(&pages_path).map_err(|e| e.to_string())?.len();
        let mut old_pages = PageBlockFile::open(&pages_path).map_err(|e| e.to_string())?;
        // Devin D41: Verify model signature compatibility BEFORE staging or journaling!
        if old_pages.signature().check_compatibility(idx.signature())
            != CompatibilityVerdict::ExactDirectMount
        {
            return Err("pages.mgpage model signature mismatches manifest.mgidx".to_string());
        }
        let aligned_page_bytes = old_pages.aligned_page_bytes();
        let sig = *old_pages.signature();

        let (excl_file, tmp_pages_path) =
            open_unique_sibling_temp_inheriting_perms(&pages_path, Some(&pages_path))
                .map_err(|e| e.to_string())?;

        let stage_res: Result<u64, String> = (|| {
            let mut new_pages =
                PageBlockFile::from_exclusive_file(excl_file, sig, aligned_page_bytes)
                    .map_err(|e| e.to_string())?;

            for (new_slot, &pid) in surviving_ids.iter().enumerate() {
                let entry = idx
                    .get(pid)
                    .cloned()
                    .ok_or_else(|| format!("missing manifest entry for page_id={pid}"))?;
                let payload = old_pages
                    .read_slot(
                        entry.kvpage_offset,
                        entry.kvpage_len as usize,
                        entry.payload_crc32c,
                    )
                    .map_err(|e| format!("failed reading page_id={pid} during GC: {e}"))?;
                let (new_offset, new_crc) = new_pages
                    .write_slot(new_slot as u64, &payload)
                    .map_err(|e| e.to_string())?;
                if let Some(m_entry) = idx.get_mut(pid) {
                    m_entry.kvpage_offset = new_offset;
                    m_entry.payload_crc32c = new_crc;
                }
            }
            new_pages.sync_all().map_err(|e| e.to_string())?;
            drop(new_pages);
            let staged_len = fs::metadata(&tmp_pages_path)
                .map_err(|e| e.to_string())?
                .len();
            Ok(staged_len)
        })();

        match stage_res {
            Ok(slen) => {
                expected_pages_len = slen;
                staged_pages_path = Some(tmp_pages_path);
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_pages_path);
                return Err(e);
            }
        }
    }

    let demoted = demoted_ids.len();
    for pid in demoted_ids {
        if let Some(entry) = idx.get_mut(pid) {
            entry.tier = TierState::ColdTok;
            entry.kvpage_offset = 0;
            entry.kvpage_len = 0;
            entry.payload_crc32c = 0;
        }
    }

    // Devin D41: Pre-validate staged pages + new manifest BEFORE publishing journal!
    if let Some(ref p) = staged_pages_path {
        if let Err(e) = verify_pages_file_matches_manifest(p, &idx) {
            let _ = fs::remove_file(p);
            return Err(e);
        }
    }

    let new_manifest_bytes = match idx.try_to_bytes() {
        Ok(b) => b,
        Err(e) => {
            if let Some(ref p) = staged_pages_path {
                let _ = fs::remove_file(p);
            }
            return Err(e.to_string());
        }
    };

    let staged_filename = match &staged_pages_path {
        Some(p) => p
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| "invalid staged pages filename".to_string())?
            .to_string(),
        None => String::new(),
    };

    let journal_bytes = encode_gc_journal(
        &target_manifest_filename,
        &staged_filename,
        expected_pages_len,
        &pre_manifest_sha256,
        &new_manifest_bytes,
    )?;
    let journal_path = gc_journal_path(&session_dir);

    match publish_atomic_file_two_stage(&journal_path, Some(&manifest_path), &journal_bytes) {
        Ok(()) => {}
        Err(JournalPublishError::BeforePublish(e)) => {
            if let Some(ref p) = staged_pages_path {
                let _ = fs::remove_file(p);
            }
            return Err(e);
        }
        Err(JournalPublishError::AfterPublishDirSync(e)) => {
            return Err(e);
        }
    }

    recover_pending_gc_locked(&lock, &session_dir, &pages_path)?;
    if demoted > 0 {
        remove_direct_kv_snapshot(&session_dir).map_err(|e| {
            format!("failed to invalidate direct_kv snapshot after GC demotion: {e}")
        })?;
    }

    let reclaimed_bytes = if pages_path.exists() {
        let new_len = fs::metadata(&pages_path).map_err(|e| e.to_string())?.len();
        old_len.saturating_sub(new_len)
    } else {
        0
    };

    if json {
        Ok(format!(
            "{{\"demoted_pages\":{},\"remaining_warm_bytes\":{},\"reclaimed_disk_bytes\":{}}}",
            demoted, used, reclaimed_bytes
        ))
    } else {
        Ok(format!(
            "gc complete: demoted_pages={} remaining_warm_bytes={} reclaimed_disk_bytes={}",
            demoted, used, reclaimed_bytes
        ))
    }
}

fn run_bench(tail: &[String]) -> Result<String, String> {
    let mut json = false;
    let mut explicit_tokens: Option<u64> = None;
    let mut explicit_pages: Option<usize> = None;
    let mut suite = "needle";

    let mut i = 0usize;
    while i < tail.len() {
        let arg = tail[i].as_str();
        if arg == "--json" {
            json = true;
            i += 1;
        } else if arg == "--tokens" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --tokens".to_string())?;
            let parsed = v
                .parse::<u64>()
                .map_err(|e| format!("invalid --tokens value '{v}': {e}"))?;
            explicit_tokens = Some(parsed);
            i += 2;
        } else if arg == "--pages" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --pages".to_string())?;
            let parsed = v
                .parse::<usize>()
                .map_err(|e| format!("invalid --pages value '{v}': {e}"))?;
            explicit_pages = Some(parsed);
            i += 2;
        } else if arg == "--suite" {
            let v = tail
                .get(i + 1)
                .ok_or_else(|| "missing value for --suite".to_string())?;
            if v != "needle" && v != "sota" && v != "direct" && v != "billion" {
                return Err(format!(
                    "unsupported --suite '{v}' (expected 'needle', 'sota', 'direct', or 'billion')"
                ));
            }
            suite = v.as_str();
            i += 2;
        } else {
            return Err(format!("unknown option or argument for bench: {arg}"));
        }
    }

    let cfg = MugenConfig::default_8b_8k();
    if suite == "billion" {
        let pages = explicit_pages.unwrap_or(16_384);
        let billion = run_billion_scale_suite(&cfg, pages).map_err(|e| e.to_string())?;
        return if json {
            Ok(billion.to_json())
        } else {
            Ok(billion.to_human_summary())
        };
    }
    if suite == "direct" {
        let tokens = explicit_tokens.unwrap_or(65_536);
        let direct = run_direct_read_suite(&cfg, tokens).map_err(|e| e.to_string())?;
        return if json {
            Ok(direct.to_json())
        } else {
            Ok(direct.to_human_summary())
        };
    }
    if suite == "sota" {
        let tokens = explicit_tokens.unwrap_or(65_536);
        let sota = run_sota_suite(&cfg, tokens).map_err(|e| e.to_string())?;
        return if json {
            Ok(sota.to_json())
        } else {
            Ok(sota.to_human_summary())
        };
    }

    let tokens = explicit_tokens.unwrap_or(262_144);
    let needle = run_needle_benchmark(&cfg, tokens, 16, 5).map_err(|e| e.to_string())?;
    let kl_q4 = evaluate_attention_kl(64, 128, QuantType::Q4_0).map_err(|e| e.to_string())?;

    if json {
        let recall_json = match needle.recall_rate {
            Some(r) => format!("{r:.4}"),
            None => "null".to_string(),
        };
        Ok(format!(
            "{{\"logical_tokens\":{},\"window\":{},\"peak_vram_slots\":{},\"evaluated_needles\":{},\"recall_rate\":{},\"q4_kl\":{:.6},\"q4_cosine\":{:.6}}}",
            needle.total_logical_tokens,
            needle.configured_window,
            needle.peak_vram_slots,
            needle.planted_needles,
            recall_json,
            kl_q4.kl_divergence,
            kl_q4.output_cosine_sim
        ))
    } else {
        let recall_str = match needle.recall_rate {
            Some(r) => format!("{:.2}%", r * 100.0),
            None => "N/A".to_string(),
        };
        Ok(format!(
            "Mugen Bench: tokens={} peak_slots={}/{} evaluated_needles={} recall={} Q4_0_KL={:.6}",
            needle.total_logical_tokens,
            needle.peak_vram_slots,
            needle.configured_window,
            needle.planted_needles,
            recall_str,
            kl_q4.kl_divergence
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mugen_core::manifest::{MugenModelSignature, PageEntry};

    #[test]
    fn cli_sha256_cas_os_lock_readonly_backup_and_mismatched_signature_guards() {
        // FIPS 180-4 SHA-256 test vector ("abc")
        assert_eq!(
            sha256(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad
            ]
        );

        let dir = std::env::temp_dir().join(format!("mugen_cli_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cfg = MugenConfig::default_8b_8k();
        let sig = MugenModelSignature::from_geometry(&cfg.geometry, [7u8; 16], 42);
        let mut idx = ManifestIndex::new(sig);
        let manifest_path = dir.join("manifest.mgidx");
        let pages_path = dir.join("pages.mgpage");
        let wal_path = dir.join("tokens.mgtok");

        let mut page_file = PageBlockFile::create(&pages_path, sig, 4096).unwrap();
        let mut wal_bytes = TokenWal::header_bytes().to_vec();

        for p in 0..4u64 {
            let payload = vec![(p as u8) + 1; 4096];
            let (off, crc) = page_file.write_slot(p, &payload).unwrap();
            let tok_off = wal_bytes.len() as u64;
            let toks: Vec<u32> = (0..64).map(|k| (p as u32) * 100 + k).collect();
            wal_bytes.extend_from_slice(&TokenWal::encode_frame(&TokenWalRecord {
                page_id: p,
                logical_pos_start: p * 64,
                tokens: toks,
                utf8_text: format!("page-{p}"),
                unix_ts: 100 + p as i64,
            }));

            idx.upsert(PageEntry {
                page_id: p,
                logical_pos_start: p * 64,
                kvpage_offset: off,
                kvpage_len: 4096,
                tok_offset: tok_off,
                tok_count: 64,
                tier: TierState::WarmKv,
                unix_ts: 100 + p as i64,
                minhash64: p,
                payload_crc32c: crc,
            });
        }
        page_file.sync_all().unwrap();
        drop(page_file);
        fs::write(&wal_path, &wal_bytes).unwrap();
        idx.write_atomic(&manifest_path).unwrap();

        let dir_str = dir.to_string_lossy().to_string();

        // 1. Devin D38 + D43: Existing `.mugen_session.lock` left behind on disk with read-only `0444` mode
        let lock_sentinel = dir.join(".mugen_session.lock");
        fs::write(&lock_sentinel, b"").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&lock_sentinel, fs::Permissions::from_mode(0o444)).unwrap();
        }
        let gc = run_cli(&[
            "mugen".into(),
            "gc".into(),
            dir_str.clone(),
            "--max-warm-bytes".into(),
            "8192".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(gc.contains("\"demoted_pages\":2"));

        // 2. Devin D39: SHA-256 CAS rejects stale GC journal replay on CRC32C signature collision
        let post_gc_raw = fs::read(&manifest_path).unwrap();
        let post_gc_sha = sha256(&post_gc_raw);
        let post_gc_idx = ManifestIndex::from_bytes(&post_gc_raw).unwrap();

        let alt_sig = MugenModelSignature::from_geometry(&cfg.geometry, [0x99; 16], 42);
        let mut alt_model_idx = ManifestIndex::new(alt_sig);
        for e in post_gc_idx.entries() {
            alt_model_idx.upsert(e.clone());
        }
        let alt_raw = alt_model_idx.to_bytes();
        assert_eq!(crc32c(&post_gc_raw), crc32c(&alt_raw));
        assert_ne!(post_gc_sha, sha256(&alt_raw));

        alt_model_idx.write_atomic(&manifest_path).unwrap();
        let stale_journal =
            encode_gc_journal("manifest.mgidx", "", 12288, &post_gc_sha, &post_gc_raw).unwrap();
        fs::write(gc_journal_path(&dir), &stale_journal).unwrap();
        assert!(run_cli(&[
            "mugen".into(),
            "verify".into(),
            "--manifest-only".into(),
            dir_str.clone()
        ])
        .is_err());
        fs::remove_file(gc_journal_path(&dir)).unwrap();
        fs::write(&manifest_path, &post_gc_raw).unwrap();

        // 3. Devin D40: Oversized file fails closed before OOM
        let huge_path = dir.join("oversized.bin");
        let hf = fs::File::create(&huge_path).unwrap();
        hf.set_len(300 * 1024 * 1024).unwrap();
        drop(hf);
        assert!(run_cli(&[
            "mugen".into(),
            "gc".into(),
            huge_path.to_string_lossy().to_string(),
            "--max-warm-bytes".into(),
            "8192".into(),
        ])
        .is_err());
        fs::remove_file(&huge_path).unwrap();

        // 4. Devin D41: Mismatched pages.mgpage signature aborts GC before publishing journal
        let mut cold_only_idx = ManifestIndex::new(alt_sig);
        for e in post_gc_idx.entries() {
            let mut ce = e.clone();
            ce.tier = TierState::ColdTok;
            ce.kvpage_offset = 0;
            ce.kvpage_len = 0;
            ce.payload_crc32c = 0;
            cold_only_idx.upsert(ce);
        }
        let cold_man_path = dir.join("cold_alt.mgidx");
        cold_only_idx.write_atomic(&cold_man_path).unwrap();
        assert!(run_cli(&[
            "mugen".into(),
            "gc".into(),
            cold_man_path.to_string_lossy().to_string(),
            "--max-warm-bytes".into(),
            "0".into(),
        ])
        .is_err());
        assert!(!gc_journal_path(&dir).exists());
        assert!(run_cli(&[
            "mugen".into(),
            "verify".into(),
            "--manifest-only".into(),
            cold_man_path.to_string_lossy().to_string(),
        ])
        .is_ok());
        fs::remove_file(&cold_man_path).unwrap();

        // 5. Devin D42: Read-only backup directory (chmod 0555) supports inspect/verify
        let _ = fs::remove_file(dir.join(".mugen_session.lock"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if unsafe_geteuid_is_non_root() {
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
                let ro_ver = run_cli(&[
                    "mugen".into(),
                    "verify".into(),
                    dir_str.clone(),
                    "--json".into(),
                ])
                .unwrap();
                assert!(ro_ver.contains("\"verified\":true"));
                fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_init_fork_and_ring_tail_verification_workflow() {
        let init_dir = std::env::temp_dir().join(format!("mugen_cli_init_{}", std::process::id()));
        let fork_dir = std::env::temp_dir().join(format!("mugen_cli_fork_{}", std::process::id()));
        let _ = fs::remove_dir_all(&init_dir);
        let _ = fs::remove_dir_all(&fork_dir);

        let init_str = init_dir.to_string_lossy().to_string();
        let fork_str = fork_dir.to_string_lossy().to_string();

        // 1. Initialize a custom 512-token-per-page Q4_0 session with explicit --max-warm-bytes (`D54-1`, `D54-4`)
        let init_out = run_cli(&[
            "mugen".into(),
            "init".into(),
            init_str.clone(),
            "--layers".into(),
            "4".into(),
            "--kv-heads".into(),
            "4".into(),
            "--head-dim".into(),
            "64".into(),
            "--page-tokens".into(),
            "512".into(),
            "--quant".into(),
            "q4_0".into(),
            "--max-warm-bytes".into(),
            "1048576".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(init_out.contains("\"initialized\":true"));
        assert!(init_out.contains("\"page_tokens\":512"));

        // Re-initializing an existing session MUST fail closed
        assert!(run_cli(&["mugen".into(), "init".into(), init_str.clone()]).is_err());

        // Devin D54-1 + D54-4: Reopen pre-initialized empty session (`vocab_hash == 0`) with a REAL
        // non-zero model `vocab_hash = 0x9988_7766_5544_3322` and default 16 GiB runtime config ->
        // binds to real model AND enforces persisted `1,048,576` max_warm_bytes!
        {
            let mut cfg = MugenConfig::default_8b_8k();
            cfg.geometry.n_layer = 4;
            cfg.geometry.n_head_kv = 4;
            cfg.geometry.head_dim = 64;
            cfg.geometry.page_tokens = 512;
            cfg.geometry.quant_type = QuantType::Q4_0;
            cfg.w_swap = 6144;
            cfg.w_ring = 4096;
            let mut store = DiskSessionStore::open_or_create(
                &init_dir,
                &cfg,
                [0x5A; 16],
                0x9988_7766_5544_3322,
            )
            .unwrap();
            assert_eq!(store.max_warm_bytes(), 1_048_576);
            let _ = store
                .persist_evicted_page(0, 0, &[42; 512], "chapter-1", None, 1.0, 1, 2000)
                .unwrap();
            store
                .write_ring_tail(
                    512,
                    &[],
                    &[
                        (991, "未退避A".as_bytes().to_vec()),
                        (992, "未退避B".as_bytes().to_vec()),
                    ],
                )
                .unwrap();
            store.flush().unwrap();

            // Once bound and non-empty, opening with a different vocab_hash MUST fail closed!
            drop(store);
            assert!(DiskSessionStore::open_or_create(&init_dir, &cfg, [0x5A; 16], 0x1111).is_err());
        }

        // 2. Inspect & Verify report both total_pages=1 and ring_tail_tokens=2
        let insp = run_cli(&[
            "mugen".into(),
            "inspect".into(),
            init_str.clone(),
            "--json".into(),
        ])
        .unwrap();
        assert!(insp.contains("\"total_pages\":1"));
        assert!(insp.contains("\"ring_tail_tokens\":2"));

        let ver = run_cli(&[
            "mugen".into(),
            "verify".into(),
            init_str.clone(),
            "--json".into(),
        ])
        .unwrap();
        assert!(ver.contains("\"verified\":true"));
        assert!(ver.contains("\"ring_tail_tokens\":2"));

        // 3. Fork into fork_dir and verify forked session
        let fk = run_cli(&[
            "mugen".into(),
            "fork".into(),
            init_str.clone(),
            fork_str.clone(),
            "--json".into(),
        ])
        .unwrap();
        assert!(fk.contains("\"forked\":true"));
        assert!(fk.contains("\"pages\":1"));
        assert!(fk.contains("\"ring_tail_tokens\":2"));

        // Forking into an already-populated destination directory MUST fail closed
        assert!(run_cli(&[
            "mugen".into(),
            "fork".into(),
            init_str.clone(),
            fork_str.clone()
        ])
        .is_err());

        // Corrupting ring_tail.mgring in fork_dir MUST be caught by `mugen verify`
        let mut corrupted_tail = fs::read(fork_dir.join("ring_tail.mgring")).unwrap();
        corrupted_tail[22] ^= 0xFF;
        fs::write(fork_dir.join("ring_tail.mgring"), &corrupted_tail).unwrap();
        assert!(run_cli(&["mugen".into(), "verify".into(), fork_str]).is_err());

        // Devin D52-R6-1: Verify `mugen gc --max-warm-bytes 0` after `set_max_warm_bytes` Shrink
        // leaves a 100% reopenable session (zero stale quota journal collision!)
        let gc_out = run_cli(&[
            "mugen".into(),
            "gc".into(),
            init_str.clone(),
            "--max-warm-bytes".into(),
            "0".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(gc_out.contains(r#""remaining_warm_bytes":0"#));
        {
            let mut cfg = MugenConfig::default_8b_8k();
            cfg.geometry.n_layer = 4;
            cfg.geometry.n_head_kv = 4;
            cfg.geometry.head_dim = 64;
            cfg.geometry.page_tokens = 512;
            cfg.geometry.quant_type = QuantType::Q4_0;
            cfg.w_swap = 6144;
            cfg.w_ring = 4096;
            let reopened_after_gc = DiskSessionStore::open_or_create(
                &init_dir,
                &cfg,
                [0x5A; 16],
                0x9988_7766_5544_3322,
            )
            .unwrap();
            assert_eq!(reopened_after_gc.max_warm_bytes(), 1_048_576);
            assert_eq!(reopened_after_gc.restored_pages().len(), 1);
        }

        // Devin D54-R8-1: Verify `mugen gc` on a session with an interrupted legacy `.mugen_quota_journal`
        // demoting a WarmKv page FAILS CLOSED and preserves `pages.mgpage` when `tokens.mgtok` is missing!
        let miss_dir = std::env::temp_dir().join(format!(
            "mugen_cli_missing_wal_qj_{}_{}",
            std::process::id(),
            7781
        ));
        let _ = fs::remove_dir_all(&miss_dir);
        {
            let mut cfg = MugenConfig::default_8b_8k();
            cfg.geometry.n_layer = 2;
            cfg.geometry.n_head_kv = 2;
            cfg.geometry.head_dim = 32;
            cfg.geometry.page_tokens = 32;
            cfg.evict_batch_pages = 1;
            cfg.w_swap = 64;
            cfg.w_ring = 32;
            let qpage = vec![0u8; cfg.geometry.quantized_page_bytes()];
            let mut st =
                DiskSessionStore::open_or_create(&miss_dir, &cfg, [0x77; 16], 12345).unwrap();
            let _ = st
                .persist_evicted_page(0, 0, &[9; 32], "warm-only", Some(&qpage), 1.0, 1, 500)
                .unwrap();
            st.flush().unwrap();
            drop(st);

            let orig_man_bytes = fs::read(miss_dir.join("manifest.mgidx")).unwrap();
            let mut midx_before = ManifestIndex::from_bytes(&orig_man_bytes).unwrap();
            midx_before.set_persisted_max_warm_bytes(None);
            midx_before
                .write_atomic(&miss_dir.join("manifest.mgidx"))
                .unwrap();

            let mut j_idx = midx_before.clone();
            if let Some(e0) = j_idx.get_mut(0) {
                e0.tier = TierState::ColdTok;
                e0.kvpage_offset = 0;
                e0.kvpage_len = 0;
                e0.payload_crc32c = 0;
            }
            let j_man_bytes = j_idx.try_to_bytes().unwrap();
            let mut qj_buf = Vec::new();
            qj_buf.extend_from_slice(b"MUGENQJ\x01");
            qj_buf.extend_from_slice(&0u64.to_le_bytes());
            qj_buf.extend_from_slice(&(j_man_bytes.len() as u32).to_le_bytes());
            qj_buf.extend_from_slice(&j_man_bytes);
            let crc = crc32c(&qj_buf);
            qj_buf.extend_from_slice(&crc.to_le_bytes());
            fs::write(miss_dir.join(".mugen_quota_journal"), &qj_buf).unwrap();
            fs::write(
                miss_dir.join("session_config.mgcfg"),
                mugen_core::session::encode_session_config_bytes(
                    mugen_core::session::PersistedSessionConfig {
                        max_warm_bytes: Some(0),
                    },
                ),
            )
            .unwrap();

            // Delete `tokens.mgtok` to simulate incomplete backup -> `mugen gc` MUST fail closed
            // and keep `pages.mgpage` Warm KV slot intact (> 4096 bytes)!
            let pages_len_before = fs::metadata(miss_dir.join("pages.mgpage")).unwrap().len();
            assert!(pages_len_before > 4096);
            fs::remove_file(miss_dir.join("tokens.mgtok")).unwrap();
            let gc_err = run_cli(&[
                "mugen".into(),
                "gc".into(),
                miss_dir.to_str().unwrap().to_string(),
                "--max-warm-bytes".into(),
                "0".into(),
            ]);
            assert!(gc_err.is_err());
            assert_eq!(
                fs::metadata(miss_dir.join("pages.mgpage")).unwrap().len(),
                pages_len_before
            );
        }
        let _ = fs::remove_dir_all(&miss_dir);

        let _ = fs::remove_dir_all(&init_dir);
        let _ = fs::remove_dir_all(&fork_dir);
    }

    #[test]
    fn legacy_quota_journal_resolved_before_gc_preserves_surviving_warm_kv() {
        let dir = std::env::temp_dir().join(format!(
            "mugen_cli_qj_gc_preserve_{}_{}",
            std::process::id(),
            9912
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut cfg = mugen_core::config::MugenConfig::default_8b_8k();
        cfg.geometry.n_layer = 2;
        cfg.geometry.n_head_kv = 2;
        cfg.geometry.head_dim = 32;
        cfg.geometry.page_tokens = 32;
        cfg.evict_batch_pages = 1;
        cfg.w_swap = 64;
        cfg.w_ring = 32;
        let qpage_bytes = cfg.geometry.quantized_page_bytes();
        let aligned_bytes = cfg.geometry.aligned_page_bytes();
        let qpage = vec![0x2Au8; qpage_bytes];
        {
            let mut st =
                mugen_ffi::session::DiskSessionStore::open_or_create(&dir, &cfg, [0x51; 16], 909)
                    .unwrap();
            let _ = st
                .persist_evicted_page(0, 0, &[1; 32], "p0", Some(&qpage), 1.0, 1, 100)
                .unwrap();
            let _ = st
                .persist_evicted_page(1, 32, &[2; 32], "p1", Some(&qpage), 1.0, 2, 101)
                .unwrap();
            st.flush().unwrap();
        }
        // (a) Interrupted legacy quota journal shrinking to 1 slot (keeping recency-selected Page 0,
        //     demoting Page 1) written right before crash (no session_config.mgcfg update yet):
        //     `mugen gc` resolves the journal under lock first (failing closed if WAL is missing),
        //     and reopen preserves Page 0's Warm KV and the 1-slot quota!
        let one_slot_quota = 4096 + aligned_bytes;
        {
            let orig_raw = fs::read(dir.join("manifest.mgidx")).unwrap();
            let mut midx = ManifestIndex::from_bytes(&orig_raw).unwrap();
            midx.set_persisted_max_warm_bytes(None);
            midx.write_atomic(&dir.join("manifest.mgidx")).unwrap();

            let mut j_idx = midx.clone();
            if let Some(e1) = j_idx.get_mut(1) {
                e1.tier = TierState::ColdTok;
                e1.kvpage_offset = 0;
                e1.kvpage_len = 0;
                e1.payload_crc32c = 0;
            }
            let j_bytes = j_idx.try_to_bytes().unwrap();
            let mut qj = Vec::new();
            qj.extend_from_slice(b"MUGENQJ\x01");
            qj.extend_from_slice(&one_slot_quota.to_le_bytes());
            qj.extend_from_slice(&(j_bytes.len() as u32).to_le_bytes());
            qj.extend_from_slice(&j_bytes);
            let crc = mugen_core::manifest::crc32c(&qj);
            qj.extend_from_slice(&crc.to_le_bytes());
            fs::write(dir.join(".mugen_quota_journal"), &qj).unwrap();

            let wal_bak = dir.join("tokens.mgtok.bak");
            fs::rename(dir.join("tokens.mgtok"), &wal_bak).unwrap();
            assert!(run_cli(&[
                "mugen".into(),
                "gc".into(),
                dir.to_string_lossy().to_string(),
                "--max-warm-bytes".into(),
                qpage_bytes.to_string(),
            ])
            .is_err());
            assert!(dir.join(".mugen_quota_journal").exists());
            fs::rename(&wal_bak, dir.join("tokens.mgtok")).unwrap();

            run_cli(&[
                "mugen".into(),
                "gc".into(),
                dir.to_string_lossy().to_string(),
                "--max-warm-bytes".into(),
                qpage_bytes.to_string(),
            ])
            .unwrap();
            assert!(!dir.join(".mugen_quota_journal").exists());
        }
        {
            let mut reopened =
                mugen_ffi::session::DiskSessionStore::open_or_create(&dir, &cfg, [0x51; 16], 909)
                    .unwrap();
            assert_eq!(reopened.max_warm_bytes(), one_slot_quota);
            assert_eq!(reopened.tier_of(0), Some(TierState::WarmKv));
            assert_eq!(reopened.tier_of(1), Some(TierState::ColdTok));
            let (k0, _) = reopened.read_warm_layer_kv(0, 0, 200).unwrap();
            assert!(!k0.is_empty());
        }

        // (b) Interrupted legacy quota=0 journal written right before crash, followed by
        //     `mugen gc --max-warm-bytes <1_page>`: `mugen gc` resolves the quota=0 journal under
        //     lock BEFORE GC reads the manifest or rewrites pages, so GC does not leave a stale
        //     journal behind and GC + reopen remain 100% consistent!
        {
            let orig_raw = fs::read(dir.join("manifest.mgidx")).unwrap();
            let mut midx = ManifestIndex::from_bytes(&orig_raw).unwrap();
            midx.set_persisted_max_warm_bytes(None);
            midx.write_atomic(&dir.join("manifest.mgidx")).unwrap();

            let mut j0 = midx.clone();
            if let Some(e0) = j0.get_mut(0) {
                e0.tier = TierState::ColdTok;
                e0.kvpage_offset = 0;
                e0.kvpage_len = 0;
                e0.payload_crc32c = 0;
            }
            let j0_bytes = j0.try_to_bytes().unwrap();
            let mut qj0 = Vec::new();
            qj0.extend_from_slice(b"MUGENQJ\x01");
            qj0.extend_from_slice(&0u64.to_le_bytes());
            qj0.extend_from_slice(&(j0_bytes.len() as u32).to_le_bytes());
            qj0.extend_from_slice(&j0_bytes);
            let crc0 = mugen_core::manifest::crc32c(&qj0);
            qj0.extend_from_slice(&crc0.to_le_bytes());
            fs::write(dir.join(".mugen_quota_journal"), &qj0).unwrap();

            let gc_out = run_cli(&[
                "mugen".into(),
                "gc".into(),
                dir.to_string_lossy().to_string(),
                "--max-warm-bytes".into(),
                qpage_bytes.to_string(),
            ])
            .unwrap();
            assert!(gc_out.contains("remaining_warm_bytes=0"));
            assert!(!dir.join(".mugen_quota_journal").exists());
        }
        {
            let reopened0 =
                mugen_ffi::session::DiskSessionStore::open_or_create(&dir, &cfg, [0x51; 16], 909)
                    .unwrap();
            assert_eq!(reopened0.max_warm_bytes(), 0);
            assert_eq!(reopened0.tier_of(0), Some(TierState::ColdTok));
            assert_eq!(reopened0.tier_of(1), Some(TierState::ColdTok));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_bench_sota_suite_and_needle_backward_compat() {
        let needle_json = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--tokens".into(),
            "32768".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(needle_json.contains("\"logical_tokens\":32768"));
        assert!(needle_json.contains("\"recall_rate\":1.0000"));

        let sota_json = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "sota".into(),
            "--tokens".into(),
            "32768".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(sota_json.contains("\"suite\":\"sota\""));
        assert!(sota_json.contains("\"name\":\"mugen_v02\""));
        assert!(sota_json.contains("\"kv_diagnosis\":"));

        let sota_human = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "sota".into(),
            "--tokens".into(),
            "32768".into(),
        ])
        .unwrap();
        assert!(sota_human.contains("Mugen SOTA 4-Axis Suite"));
        assert!(sota_human.contains("mugen_v02"));

        let direct_json = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "direct".into(),
            "--tokens".into(),
            "32768".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(direct_json.contains("\"suite\":\"direct\""));
        assert!(direct_json.contains("\"elastic_evictions_within_window\":0"));

        let direct_human = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "direct".into(),
            "--tokens".into(),
            "32768".into(),
        ])
        .unwrap();
        assert!(direct_human.contains("Mugen Direct-Read Suite (v0.3)"));

        let billion_json = run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "billion".into(),
            "--pages".into(),
            "8192".into(),
            "--json".into(),
        ])
        .unwrap();
        assert!(billion_json.contains("\"suite\":\"billion\""));
        assert!(billion_json.contains("\"page_tokens_1m_window\":512"));
        assert!(billion_json.contains("\"df_non_saturated\":true"));

        assert!(run_cli(&[
            "mugen".into(),
            "bench".into(),
            "--suite".into(),
            "invalid".into(),
        ])
        .is_err());
    }

    #[cfg(unix)]
    fn unsafe_geteuid_is_non_root() -> bool {
        std::env::var("USER").map_or(true, |u| u != "root")
    }
}
