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
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;

        let header = encode_page_header(&sig, aligned_page_bytes);
        file.write_all(&header)?;
        file.sync_data()?;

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
        file.sync_data()?;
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
}
