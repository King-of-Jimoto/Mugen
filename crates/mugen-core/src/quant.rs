#![forbid(unsafe_code)]

use crate::error::{MugenError, Result};
use crate::types::{QuantType, QUANT_GROUP_SIZE};

const Q8_0_BLOCK_BYTES: usize = 34;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_HALF_GROUP: usize = QUANT_GROUP_SIZE / 2;

/// Converts an IEEE-754 `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-even.
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16);
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let f16_exp = ((unbiased + 15) as u16) << 10;
        let shifted = mant >> 13;
        let rem = mant & 0x1FFF;
        let half = 0x1000;
        let round_up = rem > half || (rem == half && (shifted & 1) != 0);
        let rounded = (shifted + u32::from(round_up)) as u16;
        return sign | (f16_exp + rounded);
    }

    if unbiased < -25 {
        return sign;
    }

    let sig = mant | 0x0080_0000;
    let shift = (-1 - unbiased) as u32;
    let shifted = sig >> shift;
    let rem_mask = (1u32 << shift) - 1;
    let rem = sig & rem_mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (shifted & 1) != 0);
    sign | ((shifted + u32::from(round_up)) as u16)
}

/// Converts IEEE-754 binary16 (`f16`) bits back to `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        let f32_mant = m << 13;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }

    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let f32_exp = (u32::from(exp) + (127 - 15)) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Converts an IEEE-754 `f32` to `bfloat16` (`bf16`) bits using round-to-nearest-even.
#[must_use]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF && mant != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }

    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts `bfloat16` (`bf16`) bits back to `f32`.
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn checked_byte_len(elem_count: usize, quant: QuantType) -> Result<usize> {
    if elem_count % QUANT_GROUP_SIZE != 0 {
        return Err(MugenError::InvalidDimension(
            "element count must be a multiple of QUANT_GROUP_SIZE (32)".into(),
        ));
    }
    let groups = elem_count / QUANT_GROUP_SIZE;
    groups
        .checked_mul(quant.bytes_per_group32())
        .ok_or_else(|| MugenError::InvalidDimension("quantized byte length overflow".into()))
}

/// Quantizes `src` in group-32 blocks into caller-provided `dst`.
///
/// Fails closed if `src` contains non-finite values or if an outlier causes the
/// encoded `f16` / `bf16` value or block scale to overflow into `±Infinity`
/// (preventing `0 * inf = NaN` block poisoning on dequantization).
pub fn quantize_into(src: &[f32], quant: QuantType, dst: &mut [u8]) -> Result<()> {
    let expected = checked_byte_len(src.len(), quant)?;
    if dst.len() != expected {
        return Err(MugenError::InvalidDimension(
            "destination buffer length does not match quantized tensor size".into(),
        ));
    }
    if src.iter().any(|x| !x.is_finite()) {
        return Err(MugenError::InvalidDimension(
            "source tensor contains non-finite (NaN/Inf) element".into(),
        ));
    }

    match quant {
        QuantType::Fp16 => {
            for (out, &x) in dst.chunks_exact_mut(2).zip(src.iter()) {
                let bits = f32_to_f16_bits(x);
                if !f16_bits_to_f32(bits).is_finite() {
                    return Err(MugenError::OutOfCapacity(format!(
                        "element {x} overflows FP16 finite range"
                    )));
                }
                out.copy_from_slice(&bits.to_le_bytes());
            }
        }
        QuantType::Bf16 => {
            for (out, &x) in dst.chunks_exact_mut(2).zip(src.iter()) {
                let bits = f32_to_bf16_bits(x);
                if !bf16_bits_to_f32(bits).is_finite() {
                    return Err(MugenError::OutOfCapacity(format!(
                        "element {x} overflows BF16 finite range"
                    )));
                }
                out.copy_from_slice(&bits.to_le_bytes());
            }
        }
        QuantType::Q8_0 => {
            for (out_block, block) in dst
                .chunks_exact_mut(Q8_0_BLOCK_BYTES)
                .zip(src.chunks_exact(QUANT_GROUP_SIZE))
            {
                let max_abs = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
                let scale_bits = f32_to_f16_bits(scale_f32);
                let scale_q = f16_bits_to_f32(scale_bits);
                if !scale_q.is_finite() {
                    return Err(MugenError::OutOfCapacity(format!(
                        "Q8_0 block scale ({scale_f32}) overflows FP16 finite range (max_abs={max_abs})"
                    )));
                }
                let inv_scale = if scale_q == 0.0 { 0.0 } else { 1.0 / scale_q };

                out_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
                for (q_out, &x) in out_block[2..].iter_mut().zip(block.iter()) {
                    let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    *q_out = q as u8;
                }
            }
        }
        QuantType::Q4_0 => {
            for (out_block, block) in dst
                .chunks_exact_mut(Q4_0_BLOCK_BYTES)
                .zip(src.chunks_exact(QUANT_GROUP_SIZE))
            {
                let max_abs = block.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale_f32 = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
                let scale_bits = f32_to_f16_bits(scale_f32);
                let scale_q = f16_bits_to_f32(scale_bits);
                if !scale_q.is_finite() {
                    return Err(MugenError::OutOfCapacity(format!(
                        "Q4_0 block scale ({scale_f32}) overflows FP16 finite range (max_abs={max_abs})"
                    )));
                }
                let inv_scale = if scale_q == 0.0 { 0.0 } else { 1.0 / scale_q };

                out_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
                for i in 0..Q4_0_HALF_GROUP {
                    let lo_v = block[i];
                    let hi_v = block[i + Q4_0_HALF_GROUP];
                    let q_lo = ((lo_v * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    let q_hi = ((hi_v * inv_scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
                    out_block[2 + i] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                }
            }
        }
    }

    Ok(())
}

/// Allocates and returns the quantized byte representation of `src`.
pub fn quantize_tensor(src: &[f32], quant: QuantType) -> Result<Vec<u8>> {
    let byte_len = checked_byte_len(src.len(), quant)?;
    let mut dst = vec![0u8; byte_len];
    quantize_into(src, quant, &mut dst)?;
    Ok(dst)
}

/// Dequantizes group-32 packed `bytes` representing `elem_count` values into `out`.
///
/// Rejects corrupted blocks containing non-finite stored scales/elements.
pub fn dequantize_tensor(
    bytes: &[u8],
    elem_count: usize,
    quant: QuantType,
    out: &mut [f32],
) -> Result<()> {
    let expected = checked_byte_len(elem_count, quant)?;
    if bytes.len() != expected {
        return Err(MugenError::InvalidDimension(
            "quantized byte length does not match element count".into(),
        ));
    }
    if out.len() != elem_count {
        return Err(MugenError::InvalidDimension(
            "output buffer length does not match element count".into(),
        ));
    }

    match quant {
        QuantType::Fp16 => {
            for (dst, raw) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = f16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
                if !v.is_finite() {
                    return Err(MugenError::CorruptRecord(
                        "non-finite FP16 element in quantized block".into(),
                    ));
                }
                *dst = v;
            }
        }
        QuantType::Bf16 => {
            for (dst, raw) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let v = bf16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
                if !v.is_finite() {
                    return Err(MugenError::CorruptRecord(
                        "non-finite BF16 element in quantized block".into(),
                    ));
                }
                *dst = v;
            }
        }
        QuantType::Q8_0 => {
            for (out_block, raw_block) in out
                .chunks_exact_mut(QUANT_GROUP_SIZE)
                .zip(bytes.chunks_exact(Q8_0_BLOCK_BYTES))
            {
                let scale = f16_bits_to_f32(u16::from_le_bytes([raw_block[0], raw_block[1]]));
                if !scale.is_finite() {
                    return Err(MugenError::CorruptRecord(
                        "non-finite FP16 scale in Q8_0 block".into(),
                    ));
                }
                for (dst, &q) in out_block.iter_mut().zip(&raw_block[2..]) {
                    *dst = f32::from(q as i8) * scale;
                }
            }
        }
        QuantType::Q4_0 => {
            for (out_block, raw_block) in out
                .chunks_exact_mut(QUANT_GROUP_SIZE)
                .zip(bytes.chunks_exact(Q4_0_BLOCK_BYTES))
            {
                let scale = f16_bits_to_f32(u16::from_le_bytes([raw_block[0], raw_block[1]]));
                if !scale.is_finite() {
                    return Err(MugenError::CorruptRecord(
                        "non-finite FP16 scale in Q4_0 block".into(),
                    ));
                }
                for i in 0..Q4_0_HALF_GROUP {
                    let packed = raw_block[2 + i];
                    let lo = i32::from(packed & 0x0F) - 8;
                    let hi = i32::from((packed >> 4) & 0x0F) - 8;
                    out_block[i] = lo as f32 * scale;
                    out_block[i + Q4_0_HALF_GROUP] = hi as f32 * scale;
                }
            }
        }
    }

    Ok(())
}

#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        norm_a += xd * xd;
        norm_b += yd * yd;
    }
    if norm_a == 0.0 && norm_b == 0.0 {
        return 1.0;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0) as f32
}

#[must_use]
pub fn sqnr_db(reference: &[f32], reconstructed: &[f32]) -> f32 {
    if reference.len() != reconstructed.len() || reference.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut signal_power = 0.0f64;
    let mut noise_power = 0.0f64;
    for (&r, &x) in reference.iter().zip(reconstructed.iter()) {
        let rd = f64::from(r);
        let diff = rd - f64::from(x);
        signal_power += rd * rd;
        noise_power += diff * diff;
    }
    if noise_power == 0.0 {
        return f32::INFINITY;
    }
    if signal_power == 0.0 {
        return f32::NEG_INFINITY;
    }
    (10.0 * (signal_power / noise_power).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Xorshift64(u64);

    impl Xorshift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_signed_unit(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    #[test]
    fn f16_and_bf16_edge_cases() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.0)), 1.0);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(-65504.0)), -65504.0);
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), min_sub);
        assert_eq!(
            f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)),
            f32::INFINITY
        );
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

        assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(1.0)), 1.0);
        assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn finite_outlier_scale_overflow_fails_closed_instead_of_nan() {
        // Devin D02 + Falsification F01 counterexample:
        // Q4_0: 500_000.0 / 7.0 > 65504.0 overflows f16 scale to +Inf.
        let mut q4_outlier = vec![1.0f32; 32];
        q4_outlier[0] = 500_000.0;
        assert!(matches!(
            quantize_tensor(&q4_outlier, QuantType::Q4_0),
            Err(MugenError::OutOfCapacity(_))
        ));
        assert!(matches!(
            quantize_tensor(&q4_outlier, QuantType::Fp16),
            Err(MugenError::OutOfCapacity(_))
        ));

        // Q8_0: 9_000_000.0 / 127.0 > 65504.0 overflows f16 scale to +Inf.
        let mut q8_outlier = vec![1.0f32; 32];
        q8_outlier[0] = 9_000_000.0;
        assert!(matches!(
            quantize_tensor(&q8_outlier, QuantType::Q8_0),
            Err(MugenError::OutOfCapacity(_))
        ));

        // Corrupt on-disk Inf scale bits (0x7C00) rejected on dequantize instead of 0 * Inf = NaN
        let mut corrupt_q4 = vec![0u8; 18];
        corrupt_q4[..2].copy_from_slice(&0x7C00u16.to_le_bytes());
        let mut out = vec![0.0f32; 32];
        assert!(matches!(
            dequantize_tensor(&corrupt_q4, 32, QuantType::Q4_0, &mut out),
            Err(MugenError::CorruptRecord(_))
        ));
    }

    #[test]
    fn round_trip_head_dims_and_outliers() {
        for dim in [64usize, 96, 128, 256] {
            let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15 ^ (dim as u64));
            let mut src = vec![0.0f32; dim];
            for (i, v) in src.iter_mut().enumerate() {
                let base = rng.next_signed_unit() * 1.5;
                *v = if i % 32 == 7 { base * 4.5 } else { base };
            }
            let mut out = vec![0.0f32; dim];
            for quant in [
                QuantType::Fp16,
                QuantType::Bf16,
                QuantType::Q8_0,
                QuantType::Q4_0,
            ] {
                let packed = quantize_tensor(&src, quant).expect("quantize succeeds");
                dequantize_tensor(&packed, dim, quant, &mut out).expect("dequantize succeeds");
                let cos = cosine_similarity(&src, &out);
                let snr = sqnr_db(&src, &out);
                match quant {
                    QuantType::Fp16 => assert!(cos > 0.999_999 && snr > 60.0),
                    QuantType::Bf16 => assert!(cos > 0.999_9 && snr > 40.0),
                    QuantType::Q8_0 => assert!(cos > 0.999 && snr > 30.0),
                    QuantType::Q4_0 => assert!(cos > 0.98 && snr > 11.0),
                }
            }
        }
    }

    #[test]
    fn all_zero_and_dimension_errors() {
        let zeros = vec![0.0f32; 64];
        let mut out = vec![1.0f32; 64];
        for quant in [
            QuantType::Fp16,
            QuantType::Bf16,
            QuantType::Q8_0,
            QuantType::Q4_0,
        ] {
            let packed = quantize_tensor(&zeros, quant).expect("zero block quantizes");
            dequantize_tensor(&packed, zeros.len(), quant, &mut out)
                .expect("zero block dequantizes");
            assert_eq!(cosine_similarity(&zeros, &out), 1.0);
        }
        assert!(matches!(
            quantize_tensor(&[1.0f32; 33], QuantType::Q8_0),
            Err(MugenError::InvalidDimension(_))
        ));
    }
}
