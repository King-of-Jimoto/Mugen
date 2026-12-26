#![forbid(unsafe_code)]

//! Phase 6-3 & v0.3: Deterministic Property-Based & Corruption Fuzzing Suite for Binary Parsers.

use mugen_core::config::MugenConfig;
use mugen_core::manifest::{ManifestIndex, MugenModelSignature, PageEntry, SIGNATURE_LEN};
use mugen_core::selector::{BuiltinMinHashSelector, DfProfile, SelectorConfig};
use mugen_core::selector_checkpoint::SelectorCheckpoint;
use mugen_core::session::{
    decode_direct_kv_meta_bytes, encode_direct_kv_meta_bytes, DirectKvSnapshotMeta,
    DIRECT_KV_META_VERSION,
};
use mugen_core::storage::{PageBlockBuffer, TokenWal, TokenWalRecord};
use mugen_core::types::TierState;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for b in &mut out {
            *b = (self.next_u64() & 0xFF) as u8;
        }
        out
    }
}

#[test]
fn fuzz_5000_random_and_mutated_binary_inputs_zero_panics() {
    let mut rng = SplitMix64(0xCAFE_F00D_DEAD_BEEF);
    let cfg = MugenConfig::default_8b_8k();
    let sig = MugenModelSignature::from_geometry(&cfg.geometry, [0xAA; 16], 0x1234_5678);

    let mut valid_idx = ManifestIndex::new(sig);
    valid_idx.upsert(PageEntry {
        page_id: 1,
        logical_pos_start: 64,
        kvpage_offset: 4096,
        kvpage_len: 128,
        tok_offset: 8,
        tok_count: 64,
        tier: TierState::WarmKv,
        unix_ts: 1_700_000_000,
        minhash64: 99,
        payload_crc32c: 42,
    });
    let valid_manifest_bytes = valid_idx.to_bytes();

    let mut valid_v2_idx = valid_idx.clone();
    valid_v2_idx.upsert(PageEntry {
        page_id: 2,
        logical_pos_start: 128,
        kvpage_offset: 0,
        kvpage_len: 0,
        tok_offset: 64,
        tok_count: 64,
        tier: TierState::ColdTok,
        unix_ts: 1_700_000_010,
        minhash64: 101,
        payload_crc32c: 0,
    });
    valid_v2_idx.set_persisted_max_warm_bytes(Some(64 << 20));
    valid_v2_idx.set_key_sketch(1, [0xA5A5_5A5A_DEAD_BEEF, 0x0123_4567_89AB_CDEF]);
    valid_v2_idx.set_key_sketch(2, [0xFEDC_BA98_7654_3210, 0xCAFE_BABE_1337_C0DE]);
    let valid_v2_manifest_bytes = valid_v2_idx.to_bytes();
    let valid_v3_manifest_bytes = valid_v2_idx.try_to_bytes_v3().unwrap();

    let mut valid_page_store = PageBlockBuffer::new(sig, 4096).unwrap();
    let (slot_off, slot_crc) = valid_page_store.write_slot(0, &[0x5A; 256]).unwrap();
    let valid_page_bytes = valid_page_store.to_bytes().to_vec();
    assert_eq!(
        MugenModelSignature::decode(&valid_page_bytes[0..SIGNATURE_LEN]).unwrap(),
        sig
    );

    let mut valid_wal = TokenWal::header_bytes().to_vec();
    valid_wal.extend_from_slice(&TokenWal::encode_frame(&TokenWalRecord {
        page_id: 0,
        logical_pos_start: 0,
        tokens: vec![1, 2, 3, 4],
        utf8_text: "fuzz-wal-record".to_string(),
        unix_ts: 1_700_000_000,
    }));

    let valid_dkv_meta = DirectKvSnapshotMeta {
        format_version: DIRECT_KV_META_VERSION,
        model_weights_hash: [0xAA; 16],
        vocab_hash: 0x1234_5678,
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
        evicted_pages: 3,
        next_logical_pos: 204,
        kv_blob_bytes: 65_536,
        kv_blob_crc32c: 0x89AB_CDEF,
        pinned_count: 4,
        recalled_count: 0,
        turn_count: 2,
        ring_count: 6,
        mirror_tokens: vec![1, 2, 3, 4, 10, 11, 20, 21, 22, 23, 24, 25],
    };
    let valid_dkv_bytes = encode_direct_kv_meta_bytes(&valid_dkv_meta).unwrap();

    for cut in 0..valid_manifest_bytes.len() {
        assert!(ManifestIndex::from_bytes(&valid_manifest_bytes[..cut]).is_err());
    }
    for cut in 0..valid_v2_manifest_bytes.len() {
        assert!(ManifestIndex::from_bytes(&valid_v2_manifest_bytes[..cut]).is_err());
    }
    for cut in 0..valid_v3_manifest_bytes.len() {
        assert!(ManifestIndex::from_bytes(&valid_v3_manifest_bytes[..cut]).is_err());
    }
    for cut in 0..valid_dkv_bytes.len() {
        assert!(decode_direct_kv_meta_bytes(&valid_dkv_bytes[..cut]).is_err());
    }
    for cut in 1..valid_wal.len() {
        if cut < 8 {
            assert!(TokenWal::recover_frames(&valid_wal[..cut]).is_err());
            assert!(TokenWal::decode_strict(&valid_wal[..cut]).is_err());
        } else if cut == 8 {
            assert!(TokenWal::decode_strict(&valid_wal[..8]).unwrap().is_empty());
        } else {
            let (recs, prefix) = TokenWal::recover_frames(&valid_wal[..cut]).unwrap();
            assert!(recs.is_empty());
            assert_eq!(prefix, 8);
            assert!(TokenWal::decode_strict(&valid_wal[..cut]).is_err());
        }
    }

    let mut hostile_wal = TokenWal::header_bytes().to_vec();
    hostile_wal.extend_from_slice(&u32::MAX.to_le_bytes());
    hostile_wal.extend_from_slice(&0u32.to_le_bytes());
    assert!(TokenWal::decode_strict(&hostile_wal).is_err());
    let (recovered, prefix) = TokenWal::recover_frames(&hostile_wal).unwrap();
    assert!(recovered.is_empty());
    assert_eq!(prefix, 8);

    for iter in 0..5_000usize {
        let len = (rng.next_u64() as usize) % 512;
        let blob = rng.gen_bytes(len);
        let _ = MugenModelSignature::decode(&blob);
        let _ = ManifestIndex::from_bytes(&blob);
        let _ = PageBlockBuffer::from_bytes(blob.clone(), 4096);
        let _ = TokenWal::decode_strict(&blob);
        let _ = TokenWal::recover_frames(&blob);
        let _ = decode_direct_kv_meta_bytes(&blob);

        let mut m_mut = valid_manifest_bytes.clone();
        let bit_pos = (rng.next_u64() as usize) % (m_mut.len() * 8);
        m_mut[bit_pos / 8] ^= 1u8 << (bit_pos % 8);
        assert!(
            ManifestIndex::from_bytes(&m_mut).is_err(),
            "iter {iter}: bit flip at {bit_pos} must be caught by CRC/validation"
        );

        let mut v2_mut = valid_v2_manifest_bytes.clone();
        let v2_bit = (rng.next_u64() as usize) % (v2_mut.len() * 8);
        v2_mut[v2_bit / 8] ^= 1u8 << (v2_bit % 8);
        assert!(
            ManifestIndex::from_bytes(&v2_mut).is_err(),
            "iter {iter}: v2 bit flip at {v2_bit} must be caught by CRC/validation"
        );

        let mut v3_mut = valid_v3_manifest_bytes.clone();
        let v3_bit = (rng.next_u64() as usize) % (v3_mut.len() * 8);
        v3_mut[v3_bit / 8] ^= 1u8 << (v3_bit % 8);
        assert!(
            ManifestIndex::from_bytes(&v3_mut).is_err(),
            "iter {iter}: v3 bit flip at {v3_bit} must be caught by CRC/validation"
        );

        let mut dkv_mut = valid_dkv_bytes.clone();
        let dkv_bit = (rng.next_u64() as usize) % (dkv_mut.len() * 8);
        dkv_mut[dkv_bit / 8] ^= 1u8 << (dkv_bit % 8);
        assert!(
            decode_direct_kv_meta_bytes(&dkv_mut).is_err(),
            "iter {iter}: direct_kv.mgkv.meta bit flip at {dkv_bit} must be caught by CRC/validation"
        );

        // Flip random bit across either the 4KiB .mgpage header or the slot payload
        let mut p_mut = valid_page_bytes.clone();
        if iter % 2 == 0 {
            let hdr_off = (rng.next_u64() as usize) % 4096;
            p_mut[hdr_off] ^= 0x01;
            assert!(PageBlockBuffer::from_bytes(p_mut, 4096).is_err());
        } else {
            let p_off = slot_off as usize + ((rng.next_u64() as usize) % 256);
            p_mut[p_off] ^= 0x80;
            let store_mut = PageBlockBuffer::from_bytes(p_mut, 4096).unwrap();
            assert!(store_mut.read_slot(slot_off, 256, slot_crc).is_err());
        }
    }

    // 5. Phase 22 (#140, F-B22): selector.mgidx prefix truncation + 5,000 random bit-flips
    let mut fuzz_sel = BuiltinMinHashSelector::with_config(SelectorConfig {
        df_profile: DfProfile::Compact16K,
        ..SelectorConfig::default()
    });
    fuzz_sel.set_on_disk_backed(true);
    for pid in 0..8u64 {
        fuzz_sel.on_page_evicted_with_text(
            pid,
            &[10 + pid as u32, 20, 30, 40],
            Some("fuzz anchor 987654"),
            0.5,
            TierState::ColdTok,
            1700 + pid as i64,
        );
        fuzz_sel.attach_key_sketch(pid, [pid, pid ^ 0xFF]);
        fuzz_sel.set_wal_location(pid, pid * 128, 96);
    }
    let valid_ckpt = SelectorCheckpoint::from_selector(&fuzz_sel, sig, 1024)
        .to_bytes()
        .expect("valid checkpoint encodes");
    for cut in [
        0usize,
        1,
        7,
        8,
        64,
        104,
        valid_ckpt.len() / 2,
        valid_ckpt.len() - 1,
    ] {
        assert!(SelectorCheckpoint::from_bytes(&valid_ckpt[..cut], Some(&sig)).is_err());
    }
    for _ in 0..5_000 {
        let mut mutated = valid_ckpt.clone();
        let flips = 1 + (rng.next_u64() as usize % 4);
        for _ in 0..flips {
            let idx = rng.next_u64() as usize % mutated.len();
            let bit = 1u8 << (rng.next_u64() as u8 & 7);
            mutated[idx] ^= bit;
        }
        assert!(
            SelectorCheckpoint::from_bytes(&mutated, Some(&sig)).is_err(),
            "bit-flip in SelectorCheckpoint must be rejected"
        );
    }
}
