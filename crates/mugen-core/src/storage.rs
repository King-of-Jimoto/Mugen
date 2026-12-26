#![forbid(unsafe_code)]

//! Phase 2-3 & 2-4: 4KiB-aligned `.mgpage` block store (with 64-byte `MugenModelSignature`
//! at bytes `[0..64]` per SPEC Section 5.1) and crash-safe `.mgtok` WAL.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{MugenError, Result};
use crate::manifest::{crc32c, MugenModelSignature, SIGNATURE_LEN};
use crate::types::{LogicalPos, PageId, TokenId, DISK_PAGE_ALIGN};

/// Secondary magic at bytes `[64..72]` inside the 4KiB `.mgpage` header slot.
pub const PAGE_CONTAINER_MAGIC: [u8; 8] = *b"MUGENPG\x01";
pub const PAGE_HEADER_BYTES: usize = DISK_PAGE_ALIGN as usize;
pub const WAL_FILE_MAGIC: [u8; 8] = *b"MUGENTK\x01";
pub const MAX_WAL_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Maximum contiguous byte span issued in a single coalesced `.mgpage` read (`16 MiB`, `#110`).
pub const MAX_COALESCED_READ_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum unused inter-slot byte gap merged into a single coalesced read (`256 KiB`, `#110`).
pub const MAX_COALESCED_GAP_BYTES: u64 = 256 * 1024;

/// I/O span statistics returned by [`PageBlockFile::read_slots_coalesced_with_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedReadStats {
    pub requested_slots: usize,
    pub io_spans_issued: usize,
    pub bytes_read: u64,
}

const PAGE_HEADER_USED_BYTES: usize = SIGNATURE_LEN + 8 + 8 + 4; // 64 + 20 = 84 bytes
const WAL_FRAME_HEADER_BYTES: usize = 8;
const WAL_PAYLOAD_FIXED_BYTES: usize = 8 + 8 + 8 + 4 + 4;

fn validate_aligned_page_bytes(aligned_page_bytes: u64) -> Result<()> {
    if aligned_page_bytes < DISK_PAGE_ALIGN || aligned_page_bytes % DISK_PAGE_ALIGN != 0 {
        return Err(MugenError::InvalidConfig(format!(
            "aligned_page_bytes ({aligned_page_bytes}) must be a positive multiple of {DISK_PAGE_ALIGN}"
        )));
    }
    Ok(())
}

/// Encodes the 4096-byte `.mgpage` header:
/// - `[0..64]`: `MugenModelSignature` (`"MUGENKV\x01"`, SPEC 5.1)
/// - `[64..72]`: `PAGE_CONTAINER_MAGIC` (`"MUGENPG\x01"`)
/// - `[72..80]`: `aligned_page_bytes` (`u64` LE)
/// - `[80..84]`: `container_crc32c` over bytes `[0..80]`
/// - `[84..4096]`: zero padding
fn encode_page_header(
    sig: &MugenModelSignature,
    aligned_page_bytes: u64,
) -> [u8; PAGE_HEADER_BYTES] {
    let mut header = [0u8; PAGE_HEADER_BYTES];
    header[0..SIGNATURE_LEN].copy_from_slice(&sig.encode());
    header[64..72].copy_from_slice(&PAGE_CONTAINER_MAGIC);
    header[72..80].copy_from_slice(&aligned_page_bytes.to_le_bytes());
    let crc = crc32c(&header[0..80]);
    header[80..84].copy_from_slice(&crc.to_le_bytes());
    header
}

fn decode_and_validate_page_header(header: &[u8]) -> Result<(MugenModelSignature, u64)> {
    if header.len() < PAGE_HEADER_BYTES {
        return Err(MugenError::CorruptHeader(format!(
            "mgpage header too short: {} < {PAGE_HEADER_BYTES}",
            header.len()
        )));
    }
    // Decode & validate 64-byte MugenModelSignature at [0..64] (SPEC 5.1, Devin D09)
    let sig = MugenModelSignature::decode(&header[0..SIGNATURE_LEN])?;

    if header[64..72] != PAGE_CONTAINER_MAGIC {
        return Err(MugenError::CorruptHeader(
            "mgpage container magic mismatch at [64..72]".to_string(),
        ));
    }
    let mut page_bytes_raw = [0u8; 8];
    page_bytes_raw.copy_from_slice(&header[72..80]);
    let aligned_page_bytes = u64::from_le_bytes(page_bytes_raw);
    validate_aligned_page_bytes(aligned_page_bytes)?;

    let expected_crc = u32::from_le_bytes([header[80], header[81], header[82], header[83]]);
    let actual_crc = crc32c(&header[0..80]);
    if actual_crc != expected_crc {
        return Err(MugenError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }
    if header[PAGE_HEADER_USED_BYTES..PAGE_HEADER_BYTES]
        .iter()
        .any(|&b| b != 0)
    {
        return Err(MugenError::CorruptHeader(
            "mgpage header padding contains non-zero bytes".to_string(),
        ));
    }
    Ok((sig, aligned_page_bytes))
}

fn compute_slot_offset(slot_idx: u64, aligned_page_bytes: u64) -> Result<u64> {
    let slot_bytes = slot_idx
        .checked_mul(aligned_page_bytes)
        .ok_or_else(|| MugenError::CorruptRecord("slot offset multiplication overflow".into()))?;
    (PAGE_HEADER_BYTES as u64)
        .checked_add(slot_bytes)
        .ok_or_else(|| MugenError::CorruptRecord("slot offset addition overflow".into()))
}

fn validate_read_request(
    byte_offset: u64,
    payload_len: usize,
    aligned_page_bytes: u64,
) -> Result<u64> {
    if byte_offset < PAGE_HEADER_BYTES as u64 {
        return Err(MugenError::CorruptRecord(format!(
            "byte_offset ({byte_offset}) points into mgpage header"
        )));
    }
    if byte_offset % DISK_PAGE_ALIGN != 0 {
        return Err(MugenError::CorruptRecord(format!(
            "byte_offset ({byte_offset}) is not {DISK_PAGE_ALIGN}-byte aligned"
        )));
    }
    let payload_len_u64 = u64::try_from(payload_len)
        .map_err(|_| MugenError::CorruptRecord("payload_len overflows u64".into()))?;
    if payload_len_u64 > aligned_page_bytes {
        return Err(MugenError::CorruptRecord(format!(
            "payload_len ({payload_len}) exceeds aligned_page_bytes ({aligned_page_bytes})"
        )));
    }
    byte_offset
        .checked_add(payload_len_u64)
        .ok_or_else(|| MugenError::CorruptRecord("read range overflow".into()))
}

#[derive(Debug, Clone)]
pub struct PageBlockBuffer {
    sig: MugenModelSignature,
    data: Vec<u8>,
    aligned_page_bytes: u64,
}

impl PageBlockBuffer {
    pub fn new(sig: MugenModelSignature, aligned_page_bytes: u64) -> Result<Self> {
        validate_aligned_page_bytes(aligned_page_bytes)?;
        let header = encode_page_header(&sig, aligned_page_bytes);
        Ok(Self {
            sig,
            data: header.to_vec(),
            aligned_page_bytes,
        })
    }

    #[must_use]
    pub fn signature(&self) -> &MugenModelSignature {
        &self.sig
    }

    #[must_use]
    pub fn aligned_page_bytes(&self) -> u64 {
        self.aligned_page_bytes
    }

    pub fn write_slot(&mut self, slot_idx: u64, payload: &[u8]) -> Result<(u64, u32)> {
        let payload_len_u64 = u64::try_from(payload.len())
            .map_err(|_| MugenError::CorruptRecord("payload length overflows u64".into()))?;
        if payload_len_u64 > self.aligned_page_bytes {
            return Err(MugenError::InvalidConfig(format!(
                "payload length ({}) exceeds aligned_page_bytes ({})",
                payload.len(),
                self.aligned_page_bytes
            )));
        }

        let byte_offset = compute_slot_offset(slot_idx, self.aligned_page_bytes)?;
        let slot_end = byte_offset
            .checked_add(self.aligned_page_bytes)
            .ok_or_else(|| MugenError::CorruptRecord("slot end offset overflow".into()))?;

        let start_idx = usize::try_from(byte_offset)
            .map_err(|_| MugenError::CorruptRecord("slot offset exceeds usize".into()))?;
        let end_idx = usize::try_from(slot_end)
            .map_err(|_| MugenError::CorruptRecord("slot end exceeds usize".into()))?;

        if end_idx > self.data.len() {
            self.data.resize(end_idx, 0);
        }

        let payload_end = start_idx + payload.len();
        self.data[start_idx..payload_end].copy_from_slice(payload);
        self.data[payload_end..end_idx].fill(0);

        Ok((byte_offset, crc32c(payload)))
    }

    pub fn read_slot(
        &self,
        byte_offset: u64,
        payload_len: usize,
        expected_crc: u32,
    ) -> Result<&[u8]> {
        let end_u64 = validate_read_request(byte_offset, payload_len, self.aligned_page_bytes)?;
        let start = usize::try_from(byte_offset)
            .map_err(|_| MugenError::CorruptRecord("byte_offset exceeds usize".into()))?;
        let end = usize::try_from(end_u64)
            .map_err(|_| MugenError::CorruptRecord("read end exceeds usize".into()))?;

        if end > self.data.len() {
            return Err(MugenError::CorruptRecord(format!(
                "read range {start}..{end} out of bounds for buffer len {}",
                self.data.len()
            )));
        }

        let slice = &self.data[start..end];
        let actual_crc = crc32c(slice);
        if actual_crc != expected_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        Ok(slice)
    }

    #[must_use]
    pub fn read_batch(&self, requests: &[(u64, usize, u32)]) -> Vec<Result<&[u8]>> {
        requests
            .iter()
            .map(|&(offset, len, crc)| self.read_slot(offset, len, crc))
            .collect()
    }

    #[must_use]
    pub fn to_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn from_bytes(bytes: Vec<u8>, aligned_page_bytes: u64) -> Result<Self> {
        validate_aligned_page_bytes(aligned_page_bytes)?;
        let (sig, header_page_bytes) = decode_and_validate_page_header(&bytes)?;
        if header_page_bytes != aligned_page_bytes {
            return Err(MugenError::CorruptHeader(format!(
                "aligned_page_bytes mismatch: header has {header_page_bytes}, expected {aligned_page_bytes}"
            )));
        }
        Ok(Self {
            sig,
            data: bytes,
            aligned_page_bytes,
        })
    }
}

#[derive(Debug)]
pub struct PageBlockFile {
    sig: MugenModelSignature,
    file: File,
    aligned_page_bytes: u64,
}

impl PageBlockFile {
    pub fn create<P: AsRef<Path>>(
        path: P,
        sig: MugenModelSignature,
        aligned_page_bytes: u64,
    ) -> Result<Self> {
        validate_aligned_page_bytes(aligned_page_bytes)?;
        let path_ref = path.as_ref();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path_ref)?;

        let header = encode_page_header(&sig, aligned_page_bytes);
        file.write_all(&header)?;
        file.sync_all()?;
        crate::manifest::sync_parent_dir(path_ref)?;

        Ok(Self {
            sig,
            file,
            aligned_page_bytes,
        })
    }

    /// Initializes a `.mgpage` container on an already exclusively opened (`create_new(true)`),
    /// permission-locked `File` handle (`D30`, `D31`).
    pub fn from_exclusive_file(
        mut file: File,
        sig: MugenModelSignature,
        aligned_page_bytes: u64,
    ) -> Result<Self> {
        validate_aligned_page_bytes(aligned_page_bytes)?;
        let header = encode_page_header(&sig, aligned_page_bytes);
        file.seek(SeekFrom::Start(0))?;
        file.set_len(0)?;
        file.write_all(&header)?;
        file.sync_all()?;
        Ok(Self {
            sig,
            file,
            aligned_page_bytes,
        })
    }

    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = OpenOptions::new().read(true).open(path)?;
        let mut header = [0u8; PAGE_HEADER_BYTES];
        file.read_exact(&mut header)?;
        let (sig, aligned_page_bytes) = decode_and_validate_page_header(&header)?;
        Ok(Self {
            sig,
            file,
            aligned_page_bytes,
        })
    }

    pub fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut header = [0u8; PAGE_HEADER_BYTES];
        file.read_exact(&mut header)?;
        let (sig, aligned_page_bytes) = decode_and_validate_page_header(&header)?;
        Ok(Self {
            sig,
            file,
            aligned_page_bytes,
        })
    }

    #[must_use]
    pub fn signature(&self) -> &MugenModelSignature {
        &self.sig
    }

    #[must_use]
    pub fn aligned_page_bytes(&self) -> u64 {
        self.aligned_page_bytes
    }

    pub fn write_slot(&mut self, slot_idx: u64, payload: &[u8]) -> Result<(u64, u32)> {
        let payload_len_u64 = u64::try_from(payload.len())
            .map_err(|_| MugenError::CorruptRecord("payload length overflows u64".into()))?;
        if payload_len_u64 > self.aligned_page_bytes {
            return Err(MugenError::InvalidConfig(format!(
                "payload length ({}) exceeds aligned_page_bytes ({})",
                payload.len(),
                self.aligned_page_bytes
            )));
        }

        let byte_offset = compute_slot_offset(slot_idx, self.aligned_page_bytes)?;
        let slot_size = usize::try_from(self.aligned_page_bytes)
            .map_err(|_| MugenError::CorruptRecord("aligned_page_bytes exceeds usize".into()))?;

        let mut slot_buf = vec![0u8; slot_size];
        slot_buf[..payload.len()].copy_from_slice(payload);

        self.file.seek(SeekFrom::Start(byte_offset))?;
        self.file.write_all(&slot_buf)?;
        self.file.sync_data()?;

        Ok((byte_offset, crc32c(payload)))
    }

    pub fn read_slot(
        &mut self,
        byte_offset: u64,
        payload_len: usize,
        expected_crc: u32,
    ) -> Result<Vec<u8>> {
        let end_u64 = validate_read_request(byte_offset, payload_len, self.aligned_page_bytes)?;
        let file_len = self.file.metadata()?.len();
        if end_u64 > file_len {
            return Err(MugenError::CorruptRecord(format!(
                "read range {byte_offset}..{end_u64} out of bounds for file len {file_len}"
            )));
        }

        let mut buf = vec![0u8; payload_len];
        self.file.seek(SeekFrom::Start(byte_offset))?;
        self.file.read_exact(&mut buf)?;

        let actual_crc = crc32c(&buf);
        if actual_crc != expected_crc {
            return Err(MugenError::ChecksumMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        Ok(buf)
    }

    /// Reads multiple `(byte_offset, payload_len, expected_crc)` page slots by sorting offsets,
    /// coalescing adjacent or near-adjacent slots within [`MAX_COALESCED_GAP_BYTES`] up to
    /// [`MAX_COALESCED_READ_BYTES`] (`16 MiB`), verifying per-slot CRC32C, and returning payloads
    /// in the caller's original request order (`#110`, `F-D21`, `F-D22`).
    pub fn read_slots_coalesced_with_stats(
        &mut self,
        requests: &[(u64, usize, u32)],
    ) -> Result<(Vec<Vec<u8>>, CoalescedReadStats)> {
        if requests.is_empty() {
            return Ok((
                Vec::new(),
                CoalescedReadStats {
                    requested_slots: 0,
                    io_spans_issued: 0,
                    bytes_read: 0,
                },
            ));
        }

        let file_len = self.file.metadata()?.len();
        #[derive(Clone, Copy)]
        struct IndexedReq {
            orig_idx: usize,
            start: u64,
            end: u64,
            expected_crc: u32,
        }

        let mut indexed = Vec::with_capacity(requests.len());
        for (orig_idx, &(byte_offset, payload_len, expected_crc)) in requests.iter().enumerate() {
            let end_u64 = validate_read_request(byte_offset, payload_len, self.aligned_page_bytes)?;
            if end_u64 > file_len {
                return Err(MugenError::CorruptRecord(format!(
                    "read range {byte_offset}..{end_u64} out of bounds for file len {file_len}"
                )));
            }
            indexed.push(IndexedReq {
                orig_idx,
                start: byte_offset,
                end: end_u64,
                expected_crc,
            });
        }

        indexed.sort_unstable_by_key(|r| (r.start, r.end));

        struct CoalescedSpan {
            start: u64,
            end: u64,
            req_start_idx: usize,
            req_end_idx: usize,
        }

        let mut spans = Vec::new();
        let mut cur_start = indexed[0].start;
        let mut cur_end = indexed[0].end;
        let mut range_start = 0usize;
        let mut max_span_bytes = (cur_end - cur_start) as usize;

        for (i, req) in indexed.iter().enumerate().skip(1) {
            let cand_end = cur_end.max(req.end);
            let within_gap = req.start <= cur_end.saturating_add(MAX_COALESCED_GAP_BYTES);
            let within_cap = cand_end.saturating_sub(cur_start) <= MAX_COALESCED_READ_BYTES;
            if within_gap && within_cap {
                cur_end = cand_end;
            } else {
                let span_len = (cur_end - cur_start) as usize;
                max_span_bytes = max_span_bytes.max(span_len);
                spans.push(CoalescedSpan {
                    start: cur_start,
                    end: cur_end,
                    req_start_idx: range_start,
                    req_end_idx: i,
                });
                cur_start = req.start;
                cur_end = req.end;
                range_start = i;
            }
        }
        max_span_bytes = max_span_bytes.max((cur_end - cur_start) as usize);
        spans.push(CoalescedSpan {
            start: cur_start,
            end: cur_end,
            req_start_idx: range_start,
            req_end_idx: indexed.len(),
        });

        let mut span_buf = vec![0u8; max_span_bytes];
        let mut results = vec![Vec::new(); requests.len()];
        let mut io_spans_issued = 0usize;
        let mut bytes_read = 0u64;

        for sp in spans {
            let span_len = (sp.end - sp.start) as usize;
            self.file.seek(SeekFrom::Start(sp.start))?;
            self.file.read_exact(&mut span_buf[..span_len])?;
            io_spans_issued += 1;
            bytes_read = bytes_read.saturating_add(span_len as u64);

            for req in &indexed[sp.req_start_idx..sp.req_end_idx] {
                let rel_s = (req.start - sp.start) as usize;
                let rel_e = (req.end - sp.start) as usize;
                let slice = &span_buf[rel_s..rel_e];
                let actual_crc = crc32c(slice);
                if actual_crc != req.expected_crc {
                    return Err(MugenError::ChecksumMismatch {
                        expected: req.expected_crc,
                        actual: actual_crc,
                    });
                }
                results[req.orig_idx] = slice.to_vec();
            }
        }

        Ok((
            results,
            CoalescedReadStats {
                requested_slots: requests.len(),
                io_spans_issued,
                bytes_read,
            },
        ))
    }

    pub fn read_slots_coalesced(&mut self, requests: &[(u64, usize, u32)]) -> Result<Vec<Vec<u8>>> {
        self.read_slots_coalesced_with_stats(requests)
            .map(|(v, _)| v)
    }

    pub fn sync_all(&self) -> Result<()> {
        self.file.sync_all()?;
        Ok(())
    }

    pub fn truncate_to_slots(&mut self, slot_count: u64) -> Result<()> {
        let new_len = compute_slot_offset(slot_count, self.aligned_page_bytes)?;
        self.file.set_len(new_len)?;
        self.file.sync_all()?;
        Ok(())
    }
}

pub type RecoveredWalFrames = (Vec<(u64, usize, TokenWalRecord)>, usize);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenWalRecord {
    pub page_id: PageId,
    pub logical_pos_start: LogicalPos,
    pub tokens: Vec<TokenId>,
    pub utf8_text: String,
    pub unix_ts: i64,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct TokenWal;

impl TokenWal {
    #[must_use]
    pub fn header_bytes() -> [u8; 8] {
        WAL_FILE_MAGIC
    }

    /// Fallible frame encoder failing closed without panicking on >16 MiB frames (`F08`).
    pub fn try_encode_frame(rec: &TokenWalRecord) -> Result<Vec<u8>> {
        let tokens_bytes_len = rec
            .tokens
            .len()
            .checked_mul(4)
            .ok_or_else(|| MugenError::OutOfCapacity("token length overflow".into()))?;
        let utf8_bytes = rec.utf8_text.as_bytes();
        let payload_len = WAL_PAYLOAD_FIXED_BYTES
            .checked_add(tokens_bytes_len)
            .and_then(|n| n.checked_add(utf8_bytes.len()))
            .ok_or_else(|| MugenError::OutOfCapacity("wal payload length overflow".into()))?;

        if payload_len > MAX_WAL_FRAME_BYTES {
            return Err(MugenError::OutOfCapacity(format!(
                "WAL frame payload ({payload_len}) exceeds MAX_WAL_FRAME_BYTES ({MAX_WAL_FRAME_BYTES})"
            )));
        }

        let n_tokens = u32::try_from(rec.tokens.len())
            .map_err(|_| MugenError::OutOfCapacity("n_tokens exceeds u32".into()))?;
        let utf8_len = u32::try_from(utf8_bytes.len())
            .map_err(|_| MugenError::OutOfCapacity("utf8_len exceeds u32".into()))?;
        let payload_len_u32 = u32::try_from(payload_len)
            .map_err(|_| MugenError::OutOfCapacity("payload_len exceeds u32".into()))?;

        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&rec.page_id.to_le_bytes());
        payload.extend_from_slice(&rec.logical_pos_start.to_le_bytes());
        payload.extend_from_slice(&rec.unix_ts.to_le_bytes());
        payload.extend_from_slice(&n_tokens.to_le_bytes());
        payload.extend_from_slice(&utf8_len.to_le_bytes());
        for &tok in &rec.tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        payload.extend_from_slice(utf8_bytes);

        let crc = crc32c(&payload);

        let mut frame = Vec::with_capacity(WAL_FRAME_HEADER_BYTES + payload_len);
        frame.extend_from_slice(&payload_len_u32.to_le_bytes());
        frame.extend_from_slice(&crc.to_le_bytes());
        frame.extend_from_slice(&payload);
        Ok(frame)
    }

    #[must_use]
    pub fn encode_frame(rec: &TokenWalRecord) -> Vec<u8> {
        Self::try_encode_frame(rec).expect("WAL frame exceeds MAX_WAL_FRAME_BYTES")
    }

    pub fn recover_frames_with_offsets(raw: &[u8]) -> Result<RecoveredWalFrames> {
        validate_wal_header(raw)?;
        let mut cursor = WAL_FILE_MAGIC.len();
        let mut records = Vec::new();

        while cursor < raw.len() {
            match decode_wal_frame_at(raw, cursor) {
                Ok((record, next_cursor)) => {
                    records.push((cursor as u64, next_cursor, record));
                    cursor = next_cursor;
                }
                Err(_) => break,
            }
        }

        Ok((records, cursor))
    }

    pub fn recover_frames(raw: &[u8]) -> Result<(Vec<TokenWalRecord>, usize)> {
        let (frames, cursor) = Self::recover_frames_with_offsets(raw)?;
        Ok((frames.into_iter().map(|(_, _, r)| r).collect(), cursor))
    }

    pub fn decode_strict_with_offsets(raw: &[u8]) -> Result<Vec<(u64, TokenWalRecord)>> {
        validate_wal_header(raw)?;
        let mut cursor = WAL_FILE_MAGIC.len();
        let mut records = Vec::new();

        while cursor < raw.len() {
            let start_off = cursor as u64;
            let (record, next_cursor) = decode_wal_frame_at(raw, cursor)?;
            records.push((start_off, record));
            cursor = next_cursor;
        }

        Ok(records)
    }

    pub fn decode_strict(raw: &[u8]) -> Result<Vec<TokenWalRecord>> {
        Ok(Self::decode_strict_with_offsets(raw)?
            .into_iter()
            .map(|(_, r)| r)
            .collect())
    }
}

/// Coalesced ascending-offset batch reader for `tokens.mgtok` WAL files (`#137`, `F-B18`).
#[derive(Debug)]
pub struct TokenWalFile {
    file: File,
}

impl TokenWalFile {
    pub fn from_file(file: File) -> Self {
        Self { file }
    }

    pub fn open_readonly(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Ok(Self { file })
    }

    /// Reads and CRC32C-verifies multiple WAL frames at `(offset, frame_len)` in minimal
    /// ascending-offset coalesced spans (`<= 16 MiB`, gap `<= 256 KiB`), returning records in
    /// the caller's original request order (`#137`, `F-B18`).
    pub fn read_frames_coalesced_with_stats(
        &mut self,
        locs: &[(u64, usize)],
    ) -> Result<(Vec<TokenWalRecord>, CoalescedReadStats)> {
        TokenWal::read_frames_coalesced_from_file(&mut self.file, locs)
    }

    pub fn read_frames_coalesced(&mut self, locs: &[(u64, usize)]) -> Result<Vec<TokenWalRecord>> {
        Ok(self.read_frames_coalesced_with_stats(locs)?.0)
    }
}

impl TokenWal {
    /// Reads and CRC32C-verifies multiple WAL frames from `file` using ascending-offset
    /// coalesced I/O spans (`MAX_COALESCED_READ_BYTES = 16 MiB`, `MAX_COALESCED_GAP_BYTES = 256 KiB`),
    /// preserving original caller request order and failing closed on any 1-bit corruption (`F-B18`).
    pub fn read_frames_coalesced_from_file(
        file: &mut File,
        locs: &[(u64, usize)],
    ) -> Result<(Vec<TokenWalRecord>, CoalescedReadStats)> {
        if locs.is_empty() {
            return Ok((
                Vec::new(),
                CoalescedReadStats {
                    requested_slots: 0,
                    io_spans_issued: 0,
                    bytes_read: 0,
                },
            ));
        }
        let file_len = file.metadata()?.len();
        let mut sorted: Vec<(usize, u64, usize)> = Vec::with_capacity(locs.len());
        for (orig_idx, &(off, flen)) in locs.iter().enumerate() {
            if off < WAL_FILE_MAGIC.len() as u64 {
                return Err(MugenError::CorruptRecord(format!(
                    "WAL frame offset {off} overlaps header"
                )));
            }
            if !(WAL_FRAME_HEADER_BYTES + WAL_PAYLOAD_FIXED_BYTES
                ..=WAL_FRAME_HEADER_BYTES + MAX_WAL_FRAME_BYTES)
                .contains(&flen)
            {
                return Err(MugenError::CorruptRecord(format!(
                    "WAL frame_len {flen} out of bounds"
                )));
            }
            let end = off
                .checked_add(flen as u64)
                .ok_or_else(|| MugenError::CorruptRecord("WAL frame end overflow".into()))?;
            if end > file_len {
                return Err(MugenError::CorruptRecord(format!(
                    "WAL frame [{off}..{end}) exceeds file length {file_len}"
                )));
            }
            sorted.push((orig_idx, off, flen));
        }
        sorted.sort_unstable_by_key(|&(_, off, flen)| (off, flen));

        let mut out: Vec<Option<TokenWalRecord>> = vec![None; locs.len()];
        let mut stats = CoalescedReadStats {
            requested_slots: locs.len(),
            io_spans_issued: 0,
            bytes_read: 0,
        };

        let mut i = 0usize;
        while i < sorted.len() {
            let span_start = sorted[i].1;
            let mut span_end = sorted[i].1 + sorted[i].2 as u64;
            let mut j = i + 1;
            while j < sorted.len() {
                let (_, next_off, next_len) = sorted[j];
                let next_end = next_off + next_len as u64;
                let candidate_span = next_end.max(span_end).saturating_sub(span_start);
                if next_off <= span_end {
                    if candidate_span <= MAX_COALESCED_READ_BYTES {
                        span_end = span_end.max(next_end);
                        j += 1;
                        continue;
                    }
                    break;
                }
                let gap = next_off - span_end;
                if gap <= MAX_COALESCED_GAP_BYTES && candidate_span <= MAX_COALESCED_READ_BYTES {
                    span_end = next_end;
                    j += 1;
                } else {
                    break;
                }
            }

            let span_len = (span_end - span_start) as usize;
            let mut buf = vec![0u8; span_len];
            file.seek(SeekFrom::Start(span_start))?;
            file.read_exact(&mut buf)?;
            stats.io_spans_issued += 1;
            stats.bytes_read = stats.bytes_read.saturating_add(span_len as u64);

            // Decode each unique (off, flen) once and scatter to duplicates in original order
            let mut k = i;
            while k < j {
                let (orig_idx, off, flen) = sorted[k];
                let rel = (off - span_start) as usize;
                let (rec, next_rel) = decode_wal_frame_at(&buf, rel)?;
                if next_rel - rel != flen {
                    return Err(MugenError::CorruptRecord(format!(
                        "WAL frame length mismatch at offset {off}: expected {flen}, decoded {}",
                        next_rel - rel
                    )));
                }
                out[orig_idx] = Some(rec.clone());
                let mut m = k + 1;
                while m < j && sorted[m].1 == off && sorted[m].2 == flen {
                    out[sorted[m].0] = Some(rec.clone());
                    m += 1;
                }
                k = m;
            }
            i = j;
        }

        let results: Vec<TokenWalRecord> = out
            .into_iter()
            .map(|r| r.expect("all requested WAL frames populated"))
            .collect();
        Ok((results, stats))
    }
}

fn validate_wal_header(raw: &[u8]) -> Result<()> {
    if raw.len() < WAL_FILE_MAGIC.len() {
        return Err(MugenError::CorruptHeader(format!(
            "mgtok header too short: {} < {}",
            raw.len(),
            WAL_FILE_MAGIC.len()
        )));
    }
    if raw[0..WAL_FILE_MAGIC.len()] != WAL_FILE_MAGIC {
        return Err(MugenError::CorruptHeader(
            "mgtok header magic mismatch".to_string(),
        ));
    }
    Ok(())
}

fn decode_wal_frame_at(raw: &[u8], offset: usize) -> Result<(TokenWalRecord, usize)> {
    let header_end = offset
        .checked_add(WAL_FRAME_HEADER_BYTES)
        .ok_or_else(|| MugenError::CorruptRecord("wal frame header offset overflow".into()))?;
    if header_end > raw.len() {
        return Err(MugenError::CorruptRecord(format!(
            "truncated wal frame header at offset {offset}"
        )));
    }

    let payload_len = u32::from_le_bytes([
        raw[offset],
        raw[offset + 1],
        raw[offset + 2],
        raw[offset + 3],
    ]) as usize;
    let expected_crc = u32::from_le_bytes([
        raw[offset + 4],
        raw[offset + 5],
        raw[offset + 6],
        raw[offset + 7],
    ]);

    if !(WAL_PAYLOAD_FIXED_BYTES..=MAX_WAL_FRAME_BYTES).contains(&payload_len) {
        return Err(MugenError::CorruptRecord(format!(
            "invalid wal frame_payload_len ({payload_len}) at offset {offset}"
        )));
    }

    let frame_end = header_end
        .checked_add(payload_len)
        .ok_or_else(|| MugenError::CorruptRecord("wal frame end offset overflow".into()))?;
    if frame_end > raw.len() {
        return Err(MugenError::CorruptRecord(format!(
            "truncated wal frame body at offset {offset}"
        )));
    }

    let payload = &raw[header_end..frame_end];
    let actual_crc = crc32c(payload);
    if actual_crc != expected_crc {
        return Err(MugenError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let page_id = u64::from_le_bytes([
        payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
        payload[7],
    ]);
    let logical_pos_start = u64::from_le_bytes([
        payload[8],
        payload[9],
        payload[10],
        payload[11],
        payload[12],
        payload[13],
        payload[14],
        payload[15],
    ]);
    let unix_ts = i64::from_le_bytes([
        payload[16],
        payload[17],
        payload[18],
        payload[19],
        payload[20],
        payload[21],
        payload[22],
        payload[23],
    ]);
    let n_tokens =
        u32::from_le_bytes([payload[24], payload[25], payload[26], payload[27]]) as usize;
    let utf8_len =
        u32::from_le_bytes([payload[28], payload[29], payload[30], payload[31]]) as usize;

    let tokens_bytes_len = n_tokens
        .checked_mul(4)
        .ok_or_else(|| MugenError::CorruptRecord("wal n_tokens byte length overflow".into()))?;
    let expected_payload_len = WAL_PAYLOAD_FIXED_BYTES
        .checked_add(tokens_bytes_len)
        .and_then(|n| n.checked_add(utf8_len))
        .ok_or_else(|| MugenError::CorruptRecord("wal decoded payload length overflow".into()))?;

    if expected_payload_len != payload_len {
        return Err(MugenError::CorruptRecord(format!(
            "wal payload length mismatch: expected {expected_payload_len}, frame has {payload_len}"
        )));
    }

    let tokens_start = WAL_PAYLOAD_FIXED_BYTES;
    let tokens_end = tokens_start + tokens_bytes_len;
    let mut tokens = Vec::with_capacity(n_tokens);
    for chunk in payload[tokens_start..tokens_end].chunks_exact(4) {
        tokens.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let utf8_slice = &payload[tokens_end..tokens_end + utf8_len];
    let utf8_text = std::str::from_utf8(utf8_slice)
        .map_err(|e| MugenError::CorruptRecord(format!("invalid UTF-8 in wal frame: {e}")))?
        .to_string();

    Ok((
        TokenWalRecord {
            page_id,
            logical_pos_start,
            tokens,
            utf8_text,
            unix_ts,
        },
        frame_end,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MugenConfig;
    use crate::manifest::CompatibilityVerdict;

    fn test_sig() -> MugenModelSignature {
        let cfg = MugenConfig::default_8b_8k();
        MugenModelSignature::from_geometry(&cfg.geometry, [0x42; 16], 0x9988_7766)
    }

    #[test]
    fn page_file_starts_with_64b_model_signature_per_spec_5_1() {
        // Devin D09 verification: first 64 bytes of .mgpage MUST decode via MugenModelSignature::decode!
        let sig = test_sig();
        let store = PageBlockBuffer::new(sig, 4096).expect("valid alignment");
        let raw = store.to_bytes();
        let decoded_sig =
            MugenModelSignature::decode(&raw[0..SIGNATURE_LEN]).expect("first 64B is valid sig");
        assert_eq!(decoded_sig, sig);
        assert_eq!(
            decoded_sig.check_compatibility(&sig),
            CompatibilityVerdict::ExactDirectMount
        );
    }

    #[test]
    fn page_block_buffer_batch_and_bit_rot_detection() {
        let sig = test_sig();
        let mut store = PageBlockBuffer::new(sig, 4096).expect("valid alignment");
        let mut requests = Vec::new();
        for i in 0u64..8 {
            let payload = format!("mugen-page-slot-{i}").into_bytes();
            let (offset, crc) = store.write_slot(i, &payload).expect("write slot");
            assert_eq!(offset % DISK_PAGE_ALIGN, 0);
            requests.push((offset, payload.len(), crc));
        }
        let batch = store.read_batch(&requests);
        assert!(batch.into_iter().all(|r| r.is_ok()));

        let mut raw = store.to_bytes().to_vec();
        raw[4098] ^= 0x01;
        let corrupted = PageBlockBuffer::from_bytes(raw, 4096).expect("header intact");
        assert!(matches!(
            corrupted.read_slot(requests[0].0, requests[0].1, requests[0].2),
            Err(MugenError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn token_wal_torn_tail_and_oversized_frame_rejection() {
        let mut wal = TokenWal::header_bytes().to_vec();
        let r0 = TokenWalRecord {
            page_id: 0,
            logical_pos_start: 0,
            tokens: vec![10, 20, 30],
            utf8_text: "hello mugen".to_string(),
            unix_ts: 1_700_000_000,
        };
        let r1 = TokenWalRecord {
            page_id: 1,
            logical_pos_start: 64,
            tokens: vec![40, 50, 60],
            utf8_text: "無限KV".to_string(),
            unix_ts: 1_700_000_010,
        };
        wal.extend_from_slice(&TokenWal::encode_frame(&r0));
        let clean_len = wal.len();
        let f1 = TokenWal::encode_frame(&r1);
        wal.extend_from_slice(&f1[..f1.len() / 2]);

        assert!(TokenWal::decode_strict(&wal).is_err());
        let (recovered, valid_prefix) = TokenWal::recover_frames(&wal).expect("recover frames");
        assert_eq!(recovered, vec![r0]);
        assert_eq!(valid_prefix, clean_len);

        // Falsification F08: >16 MiB frame returns Err instead of panicking
        let huge = TokenWalRecord {
            page_id: 9,
            logical_pos_start: 0,
            tokens: vec![0u32; (MAX_WAL_FRAME_BYTES / 4) + 8],
            utf8_text: String::new(),
            unix_ts: 0,
        };
        assert!(matches!(
            TokenWal::try_encode_frame(&huge),
            Err(MugenError::OutOfCapacity(_))
        ));
    }

    #[test]
    fn f_d21_f_d22_coalesced_multi_slot_reader_order_span_cap_and_fail_closed_guards() {
        let dir = std::env::temp_dir().join(format!("mugen_coal_store_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sig = MugenModelSignature::from_geometry(
            &crate::config::MugenConfig::default_8b_8k().geometry,
            [0x33; 16],
            99,
        );

        // 1. 8 contiguous 8 KiB slots -> 1 I/O span, shuffled + duplicate order preserved (F-D21)
        let path8 = dir.join("contig8.mgpage");
        let mut pf = PageBlockFile::create(&path8, sig, 8192).unwrap();
        let mut payloads = Vec::new();
        let mut meta = Vec::new();
        for s in 0..8u64 {
            let p: Vec<u8> = (0..7000)
                .map(|k| ((s as usize * 37 + k) & 0xFF) as u8)
                .collect();
            let (off, crc) = pf.write_slot(s, &p).unwrap();
            payloads.push(p);
            meta.push((off, 7000usize, crc));
        }

        let order = [6usize, 1, 6, 0, 7, 3, 2, 5, 4];
        let reqs: Vec<(u64, usize, u32)> = order.iter().map(|&i| meta[i]).collect();
        let (got, stats) = pf.read_slots_coalesced_with_stats(&reqs).unwrap();
        assert_eq!(stats.requested_slots, order.len());
        assert_eq!(
            stats.io_spans_issued, 1,
            "F-D21: 8 contiguous slots merge into 1 read"
        );
        for (idx, &orig) in order.iter().enumerate() {
            assert_eq!(got[idx], payloads[orig]);
        }

        // 2. Span > 16 MiB splits cleanly into bounded <= 16 MiB reads (F-D21)
        let path_big = dir.join("big20m.mgpage");
        let slot_4m = 4 * 1024 * 1024u64;
        let mut pf_big = PageBlockFile::create(&path_big, sig, slot_4m).unwrap();
        let mut big_reqs = Vec::new();
        for s in 0..5u64 {
            let p = vec![(s as u8) + 11; slot_4m as usize];
            let (off, crc) = pf_big.write_slot(s, &p).unwrap();
            big_reqs.push((off, slot_4m as usize, crc));
        }
        let (big_got, big_stats) = pf_big.read_slots_coalesced_with_stats(&big_reqs).unwrap();
        assert_eq!(big_stats.io_spans_issued, 2);
        assert_eq!(big_got.len(), 5);
        assert_eq!(big_got[4][0], 15);

        // 3. F-D22: Unaligned offset, header offset < 4096, OOB offset, and 1-bit flip fail closed
        let (off0, len0, crc0) = meta[0];
        assert!(pf.read_slots_coalesced(&[(off0 + 7, len0, crc0)]).is_err());
        assert!(pf.read_slots_coalesced(&[(0, len0, crc0)]).is_err());
        assert!(pf
            .read_slots_coalesced(&[(off0 + 8192 * 100, len0, crc0)])
            .is_err());

        // Flip 1 bit in slot 3 on disk
        {
            let mut raw = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path8)
                .unwrap();
            raw.seek(SeekFrom::Start(meta[3].0 + 19)).unwrap();
            let mut b = [0u8; 1];
            raw.read_exact(&mut b).unwrap();
            b[0] ^= 0x04;
            raw.seek(SeekFrom::Start(meta[3].0 + 19)).unwrap();
            raw.write_all(&b).unwrap();
            raw.sync_all().unwrap();
        }
        let mut pf_reopen = PageBlockFile::open(&path8).unwrap();
        assert!(matches!(
            pf_reopen.read_slots_coalesced(&reqs),
            Err(MugenError::ChecksumMismatch { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fb18_token_wal_coalesced_reader_order_dedup_and_crc_fail_closed() {
        let tmp = std::env::temp_dir().join(format!("mugen_fb18_wal_{}.mgtok", std::process::id()));
        let mut raw = TokenWal::header_bytes().to_vec();
        let mut locs = Vec::new();
        let mut expected = Vec::new();
        for pid in 0..8u64 {
            let rec = TokenWalRecord {
                page_id: pid,
                logical_pos_start: pid * 64,
                tokens: (0..64u32).map(|k| (pid as u32) * 100 + k).collect(),
                utf8_text: format!("page-{pid}-payload-needle"),
                unix_ts: 1_700_000_000 + pid as i64,
            };
            let frame = TokenWal::encode_frame(&rec);
            let off = raw.len() as u64;
            let flen = frame.len();
            raw.extend_from_slice(&frame);
            locs.push((off, flen));
            expected.push(rec);
        }
        std::fs::write(&tmp, &raw).unwrap();

        // Shuffled + duplicate request order must coalesce into 1 span and preserve exact order
        let req_indices = [5usize, 1, 7, 1, 0, 4, 5];
        let req_locs: Vec<(u64, usize)> = req_indices.iter().map(|&idx| locs[idx]).collect();
        let mut reader = TokenWalFile::open_readonly(&tmp).unwrap();
        let (recs, stats) = reader.read_frames_coalesced_with_stats(&req_locs).unwrap();
        assert_eq!(
            stats.io_spans_issued, 1,
            "F-B18: contiguous WAL frames must coalesce into 1 span"
        );
        assert_eq!(recs.len(), req_indices.len());
        for (rec, &idx) in recs.iter().zip(req_indices.iter()) {
            assert_eq!(rec, &expected[idx]);
        }

        // Flip 1 bit inside frame 4 payload -> must fail closed with ChecksumMismatch
        let mut corrupted = raw.clone();
        let flip_pos = locs[4].0 as usize + WAL_FRAME_HEADER_BYTES + 12;
        corrupted[flip_pos] ^= 0x01;
        std::fs::write(&tmp, &corrupted).unwrap();
        let mut bad_reader = TokenWalFile::open_readonly(&tmp).unwrap();
        let err = bad_reader.read_frames_coalesced(&req_locs).unwrap_err();
        assert!(
            matches!(err, MugenError::ChecksumMismatch { .. }),
            "F-B18: expected ChecksumMismatch, got {err:?}"
        );
        let _ = std::fs::remove_file(&tmp);
    }
}
