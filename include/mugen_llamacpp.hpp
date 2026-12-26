#ifndef MUGEN_LLAMACPP_HPP
#define MUGEN_LLAMACPP_HPP

// Header-only C++17 RAII integration layer connecting Mugen's 3-Zone Virtual KV &
// SSD Paging Engine (`mugen.h`) to `llama.cpp` (Zero-Patch Mode B & Direct KV Mode A).

#include "mugen.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#include <array>
#include <atomic>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mugen {
namespace llamacpp {

inline const char* status_to_cstr(mugen_status_t st) noexcept {
    switch (st) {
        case MUGEN_OK:
            return "MUGEN_OK";
        case MUGEN_ERR_NULL_PTR:
            return "MUGEN_ERR_NULL_PTR";
        case MUGEN_ERR_INVALID_CONFIG:
            return "MUGEN_ERR_INVALID_CONFIG";
        case MUGEN_ERR_CAPACITY:
            return "MUGEN_ERR_CAPACITY";
        case MUGEN_ERR_CORRUPT:
            return "MUGEN_ERR_CORRUPT";
        case MUGEN_ERR_PANIC:
            return "MUGEN_ERR_PANIC";
        case MUGEN_ERR_INTERNAL:
            return "MUGEN_ERR_INTERNAL";
        default:
            return "MUGEN_ERR_UNKNOWN";
    }
}

class MugenException : public std::runtime_error {
public:
    MugenException(const std::string& context, mugen_status_t status)
        : std::runtime_error(context + ": " + status_to_cstr(status)), status_(status) {}

    mugen_status_t status() const noexcept { return status_; }

private:
    mugen_status_t status_;
};

/// Full, non-sampled FNV-1a 64-bit vocabulary fingerprint hashing every token ID `0..n_vocab`
/// with unambiguous length-delimited framing plus BOS/EOS/EOG metadata (`D53-3`).
/// Always returns a non-zero hash (`!= 0`) so `0` is reserved for unbound `mugen init` sessions (`D54-1`).
inline uint64_t compute_vocab_fingerprint_fnv1a64(
    int32_t n_vocab,
    int32_t bos_id,
    int32_t eos_id,
    const std::function<std::pair<std::string, bool>(int32_t)>& token_info_fn) {
    auto fnv_mix = [](uint64_t h, const void* data, size_t len) noexcept -> uint64_t {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };

    uint64_t h = 14695981039346656037ULL;
    h = fnv_mix(h, &n_vocab, sizeof(n_vocab));
    h = fnv_mix(h, &bos_id, sizeof(bos_id));
    h = fnv_mix(h, &eos_id, sizeof(eos_id));

    for (int32_t id = 0; id < n_vocab; ++id) {
        const auto info = token_info_fn(id);
        const uint8_t eog_flag = info.second ? 1u : 0u;
        const uint32_t plen = static_cast<uint32_t>(info.first.size());
        h = fnv_mix(h, &id, sizeof(id));
        h = fnv_mix(h, &eog_flag, sizeof(eog_flag));
        h = fnv_mix(h, &plen, sizeof(plen));
        if (plen > 0) {
            h = fnv_mix(h, info.first.data(), info.first.size());
        }
    }
    return (h == 0) ? 1ULL : h;
}

/// Incremental UTF-8 byte assembler for BPE tokenizers that split multi-byte characters
/// (e.g. Japanese `'あ' = [0xE3, 0x81] + [0x82]` or 4-byte emoji) across consecutive tokens (`D53-1`).
/// Emits only complete valid UTF-8 codepoints so partial multi-byte prefixes are never written to stdout.
class Utf8IncrementalAssembler {
public:
    std::string push_bytes(const char* raw, size_t len) {
        if (len > 0 && raw != nullptr) {
            pending_.append(raw, len);
        }
        std::string out;
        size_t i = 0;
        const size_t n = pending_.size();
        while (i < n) {
            const unsigned char b0 = static_cast<unsigned char>(pending_[i]);
            size_t seq_len = 0;
            if (b0 < 0x80u) {
                seq_len = 1;
            } else if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u) {
                seq_len = 2;
            } else if ((b0 & 0xF0u) == 0xE0u) {
                seq_len = 3;
            } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u) {
                seq_len = 4;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }

            if (i + seq_len > n) {
                // Verify available continuation bytes are valid so far; if not, emit replacement immediately
                bool prefix_valid = true;
                for (size_t k = 1; k < n - i; ++k) {
                    const unsigned char bk = static_cast<unsigned char>(pending_[i + k]);
                    if ((bk & 0xC0u) != 0x80u || !check_second_byte(b0, bk, k)) {
                        prefix_valid = false;
                        break;
                    }
                }
                if (prefix_valid) {
                    break;  // Wait for next token's continuation bytes!
                }
                out.append("\xEF\xBF\xBD", 3);
                ++i;
                continue;
            }

            bool valid = true;
            for (size_t k = 1; k < seq_len; ++k) {
                const unsigned char bk = static_cast<unsigned char>(pending_[i + k]);
                if ((bk & 0xC0u) != 0x80u || !check_second_byte(b0, bk, k)) {
                    valid = false;
                    break;
                }
            }
            if (valid) {
                out.append(pending_, i, seq_len);
                i += seq_len;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
        pending_.erase(0, i);
        return out;
    }

    std::string flush_incomplete() {
        if (pending_.empty()) {
            return {};
        }
        pending_.clear();
        return std::string("\xEF\xBF\xBD", 3);
    }

private:
    static bool check_second_byte(unsigned char b0, unsigned char b1, size_t k) noexcept {
        if (k != 1) {
            return true;
        }
        if (b0 == 0xE0u && b1 < 0xA0u) {
            return false;  // overlong 3-byte
        }
        if (b0 == 0xEDu && b1 >= 0xA0u) {
            return false;  // UTF-16 surrogate
        }
        if (b0 == 0xF0u && b1 < 0x90u) {
            return false;  // overlong 4-byte
        }
        if (b0 == 0xF4u && b1 >= 0x90u) {
            return false;  // > U+10FFFF
        }
        return true;
    }

    std::string pending_;
};

/// Aligns raw detokenized token pieces back onto the verbatim source byte slice `src[0..src_len]`
/// (`D53-R2-2`).
///
/// SentencePiece tokenizers (`add_space_prefix = true`) synthesize a leading `' '` (`0x20`, from `▁`)
/// on the first piece of a chunk even when `src` does not begin with a space (e.g. `"次の行"` ->
/// `[" 次の", "行"]`), and `add_special = true` may prepend a BOS piece (`"<s>"` or `"<|begin_of_text|>"`)
/// absent from `src`. This function returns per-token byte lengths `lens[0..raw_pieces.size()]` whose sum
/// equals `src_len` (when `raw_pieces` is non-empty) so callers can pass verbatim `src[0..src_len]`
/// into Mugen's WAL and `ring_tail.mgring` without injecting synthetic spaces or special-token strings.
inline std::vector<uint32_t> align_token_pieces_to_source_bytes(
    const char* src,
    size_t src_len,
    const std::vector<std::string>& raw_pieces) {
    const size_t n = raw_pieces.size();
    std::vector<uint32_t> lens(n, 0);
    if (n == 0 || src == nullptr || src_len == 0) {
        return lens;
    }

    auto piece_matches_at = [&](const std::string& p, size_t pos, size_t& matched_len) -> bool {
        const size_t rem = src_len - pos;
        if (p.size() <= rem && (p.empty() || std::memcmp(src + pos, p.data(), p.size()) == 0)) {
            matched_len = p.size();
            return true;
        }
        // SentencePiece synthesized leading space (`" 次の"` against `"次の..."`)
        if (!p.empty() && p[0] == ' ' && src[pos] != ' ') {
            const size_t stripped = p.size() - 1;
            if (stripped <= rem &&
                (stripped == 0 || std::memcmp(src + pos, p.data() + 1, stripped) == 0)) {
                matched_len = stripped;
                return true;
            }
        }
        return false;
    };

    size_t cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        if (cursor >= src_len) {
            lens[i] = 0;
            continue;
        }
        const std::string& p = raw_pieces[i];
        size_t matched = 0;
        if (piece_matches_at(p, cursor, matched)) {
            lens[i] = static_cast<uint32_t>(matched);
            cursor += matched;
            continue;
        }

        // Check if token `i` is a prepended/inserted special token absent from `src` while token `i+1`
        // aligns cleanly right at `cursor` (e.g. `["<s>", " Hello"]` for `src = "Hello"`).
        if (i + 1 < n) {
            size_t next_matched = 0;
            if (!raw_pieces[i + 1].empty() && piece_matches_at(raw_pieces[i + 1], cursor, next_matched)) {
                lens[i] = 0;
                continue;
            }
        }

        if (i + 1 == n) {
            const size_t tail_rem = src_len - cursor;
            lens[i] = static_cast<uint32_t>(tail_rem);
            cursor = src_len;
            continue;
        }

        // Fallback for NFKC/normalized pieces: locate where `raw_pieces[i + 1]` anchors in a bounded window.
        const size_t rem = src_len - cursor;
        const size_t max_probe = std::min(rem, p.size() + 16);
        size_t chosen = 0;
        bool anchored = false;
        if (!raw_pieces[i + 1].empty()) {
            for (size_t delta = 1; delta <= max_probe; ++delta) {
                size_t next_m = 0;
                if (piece_matches_at(raw_pieces[i + 1], cursor + delta, next_m)) {
                    chosen = delta;
                    anchored = true;
                    break;
                }
            }
        }
        if (!anchored) {
            chosen = std::min(rem, p.size());
        }
        lens[i] = static_cast<uint32_t>(chosen);
        cursor += chosen;
    }

    if (cursor < src_len) {
        lens[n - 1] += static_cast<uint32_t>(src_len - cursor);
    }
    return lens;
}

/// Determines whether `cparams.rope_scaling_type` must be promoted to `LLAMA_ROPE_SCALING_TYPE_LINEAR`
/// when `--rope-freq-scale` is explicitly overridden (`D53-R2-3`, `D53-R3-1`).
///
/// - When a GGUF model already specifies a scaling method such as `"yarn"` (or `"linear"` / `"longrope"`),
///   `llama.cpp` preserves that native method while honoring `cparams.rope_freq_scale`, so we MUST NOT
///   clobber `cparams.rope_scaling_type` (returns `false`, keeping `UNSPECIFIED`).
/// - Only when the GGUF model has no scaling method (`""`, `"none"`, or `"unspecified"`) AND the caller
///   explicitly requested a non-unit `freq_scale != 1.0f` must `LLAMA_ROPE_SCALING_TYPE_LINEAR` be set
///   so `llama.cpp` does not silently reset `rope_freq_scale` back to `1.0f`!
inline bool should_force_linear_rope_scaling(
    const std::string& model_rope_scaling_meta,
    bool freq_scale_explicitly_set,
    float freq_scale) noexcept {
    if (!freq_scale_explicitly_set || freq_scale == 1.0f) {
        return false;
    }
    std::string norm;
    norm.reserve(model_rope_scaling_meta.size());
    for (char ch : model_rope_scaling_meta) {
        if (ch >= 'A' && ch <= 'Z') {
            norm.push_back(static_cast<char>(ch - 'A' + 'a'));
        } else if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
            norm.push_back(ch);
        }
    }
    return norm.empty() || norm == "none" || norm == "unspecified";
}

/// Evaluates per-layer effective KV position-shift amplitude multipliers (`D53-R6-1`, `D53-R6-2`).
///
/// Returns `true` if `per_layer_effective_shift_gains` is empty (unknown -> fail closed) or if ANY
/// KV layer's effective shift multiplier differs from `1.0f` by more than `tol` (for example, `gpt-oss`
/// sliding-window layers retaining a non-unit trained YaRN shift multiplier even under `--rope-freq-scale 1.0`),
/// while returning `false` when every layer's effective shift gain equals `1.0f` (such as standard/Linear
/// RoPE or `DeepSeek-V2-Lite-Chat` where context initialization cancels `rope_yarn`'s log multiplier).
inline bool has_any_non_unit_layer_shift_gain(
    const std::vector<float>& per_layer_effective_shift_gains,
    float tol = 1e-4f) noexcept {
    if (per_layer_effective_shift_gains.empty()) {
        return true;
    }
    for (float g : per_layer_effective_shift_gains) {
        if (!std::isfinite(g) || std::fabs(g - 1.0f) > tol) {
            return true;
        }
    }
    return false;
}

struct KvShiftProbeResult {
    bool unit_gain_verified = false;
    float relative_l2_error = 0.0f;
    float max_abs_logit_diff = 0.0f;
};

/// Empirically verifies on a live backend (`llama_context`) whether `kv_seq_add` position shifts
/// preserve multi-layer attention logits with effective unit amplitude (`1.0`) across ALL KV layers
/// (`D53-R6-1`, `D53-R6-2`).
///
/// Compares:
/// - **Pass A (Shifted)**: decode `t0` at `1 + S` and `t1` at `2 + S`, shift `[t0, t1]` by `-1` `S` times
///   down to `[1, 2]` (amplifying any layer's non-unit shift gain `g_l != 1` to `g_l^S`, including local
///   sliding-window layers since positions `[1..4]` lie within distance `<= 3`), then decode `t2` at `3`
///   and `t0` at `4`, capturing logits at both positions `3` and `4`.
/// - **Pass B (Unshifted Reference)**: decode `t0@1`, `t1@2`, `t2@3`, `t0@4` with identical 1-token steps,
///   capturing reference logits at positions `3` and `4`.
/// Clears `[0, clear_end)` via `kv_rm_fn` after both passes so the caller's KV cache remains empty.
inline KvShiftProbeResult probe_kv_shift_logit_invariance(
    uint32_t physical_window,
    const uint32_t probe_tokens[3],
    const std::function<bool(uint32_t tok, int32_t pos, bool want_logits, std::vector<float>& out_logits)>&
        decode_one_fn,
    const std::function<bool(int32_t p0, int32_t p1)>& kv_rm_fn,
    const std::function<void(int32_t p0, int32_t p1, int32_t delta)>& kv_add_fn,
    float max_rel_l2_tol = 1.5e-2f,
    float max_abs_diff_tol = 0.15f) {
    KvShiftProbeResult res{};
    if (physical_window < 8 || probe_tokens == nullptr || !decode_one_fn || !kv_rm_fn || !kv_add_fn) {
        return res;
    }
    const uint32_t t0 = probe_tokens[0];
    const uint32_t t1 = probe_tokens[1];
    const uint32_t t2 = probe_tokens[2];
    if (t0 == t1 || t1 == t2 || t0 == t2) {
        return res;
    }

    const int32_t shifts =
        std::min<int32_t>(16, static_cast<int32_t>(physical_window) - 5);
    const int32_t clear_end = static_cast<int32_t>(
        std::min<uint32_t>(physical_window, static_cast<uint32_t>(shifts + 5)));

    if (!kv_rm_fn(0, clear_end)) {
        return res;
    }

    std::vector<float> dummy;
    std::vector<float> shifted_l3;
    std::vector<float> shifted_l4;
    if (!decode_one_fn(t0, 1 + shifts, false, dummy) ||
        !decode_one_fn(t1, 2 + shifts, false, dummy)) {
        (void)kv_rm_fn(0, clear_end);
        return res;
    }
    for (int32_t s = 0; s < shifts; ++s) {
        const int32_t cur_p0 = 1 + shifts - s;
        kv_add_fn(cur_p0, cur_p0 + 2, -1);
        // Devin D53-R7-1 & D53-R8-1: After shifting `[cur_p0, cur_p0 + 2)` by `-1`, the cached pair
        // occupies `[cur_p0 - 1, cur_p0]`, so the strictly contiguous next slot required by
        // `llama_batch_allocr::init` (`pos_max + 1`) is `cur_p0 + 1`!
        const int32_t step_scratch_pos = cur_p0 + 1;
        if (!decode_one_fn(t2, step_scratch_pos, false, dummy) ||
            !kv_rm_fn(step_scratch_pos, step_scratch_pos + 1)) {
            (void)kv_rm_fn(0, clear_end);
            return res;
        }
    }
    if (!decode_one_fn(t2, 3, true, shifted_l3) ||
        !decode_one_fn(t0, 4, true, shifted_l4)) {
        (void)kv_rm_fn(0, clear_end);
        return res;
    }
    if (!kv_rm_fn(0, clear_end)) {
        return res;
    }

    std::vector<float> fresh_l3;
    std::vector<float> fresh_l4;
    if (!decode_one_fn(t0, 1, false, dummy) ||
        !decode_one_fn(t1, 2, false, dummy) ||
        !decode_one_fn(t2, 3, true, fresh_l3) ||
        !decode_one_fn(t0, 4, true, fresh_l4)) {
        (void)kv_rm_fn(0, clear_end);
        return res;
    }
    if (!kv_rm_fn(0, clear_end)) {
        return res;
    }

    auto compare_vec = [&](const std::vector<float>& a,
                           const std::vector<float>& b,
                           float& out_rel_l2,
                           float& out_max_abs) -> bool {
        if (a.empty() || a.size() != b.size()) {
            return false;
        }
        double diff_sq = 0.0;
        double ref_sq = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return false;
            }
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            diff_sq += static_cast<double>(d) * static_cast<double>(d);
            ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        const double denom = std::max(std::sqrt(ref_sq), 1e-6);
        out_rel_l2 = static_cast<float>(std::sqrt(diff_sq) / denom);
        out_max_abs = max_abs;
        return true;
    };

    float rel3 = 0.0f;
    float abs3 = 0.0f;
    float rel4 = 0.0f;
    float abs4 = 0.0f;
    if (!compare_vec(shifted_l3, fresh_l3, rel3, abs3) ||
        !compare_vec(shifted_l4, fresh_l4, rel4, abs4)) {
        return res;
    }

    res.relative_l2_error = std::max(rel3, rel4);
    res.max_abs_logit_diff = std::max(abs3, abs4);
    res.unit_gain_verified =
        (res.relative_l2_error <= max_rel_l2_tol) && (res.max_abs_logit_diff <= max_abs_diff_tol);
    return res;
}

/// Computes a validated, page-aligned 3-zone `mugen_config_c_t` sized to `target_kv_vram_bytes` (`#79`).
inline mugen_config_c_t recommend_config_for_kv_budget(
    const mugen_config_c_t& base_geom,
    uint64_t target_kv_vram_bytes,
    uint32_t min_pin_tokens = 256u) {
    mugen_config_c_t out = base_geom;
    const uint32_t pt = (base_geom.page_tokens >= 32u) ? base_geom.page_tokens : 64u;
    const uint64_t layers = (base_geom.n_layer > 0u) ? base_geom.n_layer : 1u;
    const uint64_t heads = (base_geom.n_head_kv > 0u) ? base_geom.n_head_kv : 1u;
    const uint64_t hdim = (base_geom.head_dim >= 32u) ? base_geom.head_dim : 32u;
    uint64_t group_bytes = 64ULL; // FP16/BF16: 32 elems * 2B
    if (base_geom.quant_type == MUGEN_QUANT_Q8_0) {
        group_bytes = 36ULL;
    } else if (base_geom.quant_type == MUGEN_QUANT_Q4_0) {
        group_bytes = 20ULL;
    }
    const uint64_t groups_per_tok = (heads * hdim) / 32ULL;
    const uint64_t page_kv_bytes = 2ULL * layers * pt * std::max<uint64_t>(1ULL, groups_per_tok) * group_bytes;
    const uint64_t total_pages_64 = (page_kv_bytes > 0ULL) ? (target_kv_vram_bytes / page_kv_bytes) : 0ULL;
    if (total_pages_64 < 4ULL) {
        throw MugenException("target_kv_vram_bytes fits fewer than 4 KV pages", MUGEN_ERR_INVALID_CONFIG);
    }
    const uint32_t max_p = (UINT32_MAX / pt) - 1u;
    const uint32_t total_pages = static_cast<uint32_t>(std::min<uint64_t>(total_pages_64, max_p));
    const uint32_t min_pin_p = (std::max<uint32_t>(min_pin_tokens, pt) + pt - 1u) / pt;
    const uint32_t pin_p = std::min<uint32_t>(
        std::max<uint32_t>(total_pages / 8u, min_pin_p),
        total_pages - 2u);
    const uint32_t rem_p = total_pages - pin_p;
    const uint32_t swap_p = std::min<uint32_t>(std::max<uint32_t>(1u, rem_p / 4u), rem_p - 1u);
    const uint32_t ring_p = rem_p - swap_p;

    out.page_tokens = static_cast<uint16_t>(pt);
    out.w_pin = pin_p * pt;
    out.w_swap = swap_p * pt;
    out.w_ring = ring_p * pt;
    out.sink_tokens = std::min<uint32_t>((base_geom.sink_tokens > 0u) ? base_geom.sink_tokens : 16u, out.w_pin);
    out.evict_batch_pages = std::min<uint32_t>(std::max<uint32_t>(1u, ring_p / 8u), 8u);
    return out;
}

// ============================================================================
// Phase 15 (#104, #105, #106; F-D11..F-D15):
// llama.cpp KV Cache Quantization, Flash Attention, RoPE/YaRN Direct Scaling,
// and Asymmetric K/V VRAM Budget Direct-First Window Sizing
// ============================================================================

enum class LlamaKvCacheType : uint8_t {
    F16 = 0,
    BF16 = 1,
    Q8_0 = 2,
    Q4_0 = 3,
};

enum class LlamaFlashAttnMode : uint8_t {
    Auto = 0,
    On = 1,
    Off = 2,
};

inline std::string ascii_lower_trimmed(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    return out;
}

inline const char* llama_kv_cache_type_name(LlamaKvCacheType t) noexcept {
    switch (t) {
        case LlamaKvCacheType::F16:
            return "f16";
        case LlamaKvCacheType::BF16:
            return "bf16";
        case LlamaKvCacheType::Q8_0:
            return "q8_0";
        case LlamaKvCacheType::Q4_0:
            return "q4_0";
    }
    return "f16";
}

inline bool is_quantized_kv_cache_type(LlamaKvCacheType t) noexcept {
    return t == LlamaKvCacheType::Q8_0 || t == LlamaKvCacheType::Q4_0;
}

inline bool parse_llama_kv_cache_type(const std::string& raw, LlamaKvCacheType& out) noexcept {
    const std::string s = ascii_lower_trimmed(raw);
    if (s == "f16" || s == "fp16") {
        out = LlamaKvCacheType::F16;
        return true;
    }
    if (s == "bf16") {
        out = LlamaKvCacheType::BF16;
        return true;
    }
    if (s == "q8_0" || s == "q8") {
        out = LlamaKvCacheType::Q8_0;
        return true;
    }
    if (s == "q4_0" || s == "q4") {
        out = LlamaKvCacheType::Q4_0;
        return true;
    }
    return false;
}

inline bool parse_llama_flash_attn_mode(const std::string& raw, LlamaFlashAttnMode& out) noexcept {
    const std::string s = ascii_lower_trimmed(raw);
    if (s == "auto") {
        out = LlamaFlashAttnMode::Auto;
        return true;
    }
    if (s == "on" || s == "true" || s == "1" || s == "enabled") {
        out = LlamaFlashAttnMode::On;
        return true;
    }
    if (s == "off" || s == "false" || s == "0" || s == "disabled") {
        out = LlamaFlashAttnMode::Off;
        return true;
    }
    return false;
}

inline LlamaFlashAttnMode effective_flash_attn_mode(
    LlamaKvCacheType type_k,
    LlamaKvCacheType type_v,
    LlamaFlashAttnMode fa_mode) noexcept {
    (void)type_k;
    if (fa_mode == LlamaFlashAttnMode::Auto && is_quantized_kv_cache_type(type_v)) {
        return LlamaFlashAttnMode::On;
    }
    return fa_mode;
}

inline bool validate_kv_cache_flash_attn_compat(
    LlamaKvCacheType type_k,
    LlamaKvCacheType type_v,
    LlamaFlashAttnMode fa_mode,
    std::string* out_err = nullptr) {
    (void)type_k;
    if (is_quantized_kv_cache_type(type_v) && fa_mode == LlamaFlashAttnMode::Off) {
        if (out_err != nullptr) {
            *out_err = std::string("quantized V cache (") + llama_kv_cache_type_name(type_v) +
                       ") requires Flash Attention (--flash-attn auto|on); --flash-attn off is unsupported";
        }
        return false;
    }
    return true;
}

/// Exact ggml KV cache bytes per token per layer for a single tensor (K or V):
///   F16 / BF16 : 64 B per 32-element block
///   Q8_0       : 34 B per 32-element block (2B fp16 scale + 32B int8 quants)
///   Q4_0       : 18 B per 32-element block (2B fp16 scale + 16B nibbles)
inline uint64_t kv_cache_bytes_per_token_per_layer_single_tensor(
    LlamaKvCacheType t,
    uint16_t n_head_kv,
    uint16_t head_dim) noexcept {
    const uint64_t elems = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim);
    if (elems == 0ULL) {
        return 0ULL;
    }
    const uint64_t groups = (elems + 31ULL) / 32ULL;
    uint64_t block_bytes = 64ULL;
    switch (t) {
        case LlamaKvCacheType::F16:
        case LlamaKvCacheType::BF16:
            block_bytes = 64ULL;
            break;
        case LlamaKvCacheType::Q8_0:
            block_bytes = 34ULL;
            break;
        case LlamaKvCacheType::Q4_0:
            block_bytes = 18ULL;
            break;
    }
    return groups * block_bytes;
}

enum class LlamaRopeScalingMode : int8_t {
    Unspecified = -1,
    None = 0,
    Linear = 1,
    Yarn = 2,
};

struct DirectRopeYarnConfig {
    LlamaRopeScalingMode scaling_mode = LlamaRopeScalingMode::Unspecified;
    bool freq_base_set = false;
    float freq_base = 10000.0f;
    bool freq_scale_set = false;
    float freq_scale = 1.0f;
    bool yarn_factor_set = false;
    float yarn_factor = 1.0f;
    bool yarn_orig_ctx_set = false;
    uint32_t yarn_orig_ctx = 0;
    bool yarn_ext_factor_set = false;
    float yarn_ext_factor = -1.0f;
    bool yarn_attn_factor_set = false;
    float yarn_attn_factor = 1.0f;
    bool yarn_beta_fast_set = false;
    float yarn_beta_fast = 32.0f;
    bool yarn_beta_slow_set = false;
    float yarn_beta_slow = 1.0f;
};

inline bool parse_llama_rope_scaling_mode(
    const std::string& raw,
    LlamaRopeScalingMode& out) noexcept {
    const std::string s = ascii_lower_trimmed(raw);
    if (s == "unspecified" || s == "auto") {
        out = LlamaRopeScalingMode::Unspecified;
        return true;
    }
    if (s == "none") {
        out = LlamaRopeScalingMode::None;
        return true;
    }
    if (s == "linear") {
        out = LlamaRopeScalingMode::Linear;
        return true;
    }
    if (s == "yarn") {
        out = LlamaRopeScalingMode::Yarn;
        return true;
    }
    return false;
}

inline bool resolve_and_validate_rope_yarn_config(
    DirectRopeYarnConfig& cfg,
    uint32_t model_n_ctx_train,
    const std::string& model_rope_scaling_meta,
    std::string* out_err = nullptr) {
    auto fail = [&](const char* msg) -> bool {
        if (out_err != nullptr) {
            *out_err = msg;
        }
        return false;
    };

    if (cfg.freq_base_set && (!std::isfinite(cfg.freq_base) || cfg.freq_base <= 0.0f)) {
        return fail("rope_freq_base must be finite and > 0");
    }
    if (cfg.freq_scale_set && (!std::isfinite(cfg.freq_scale) || cfg.freq_scale <= 0.0f)) {
        return fail("rope_freq_scale must be finite and > 0");
    }
    if (cfg.yarn_factor_set && (!std::isfinite(cfg.yarn_factor) || cfg.yarn_factor <= 0.0f)) {
        return fail("yarn_factor must be finite and > 0");
    }
    if (cfg.yarn_attn_factor_set &&
        (!std::isfinite(cfg.yarn_attn_factor) || cfg.yarn_attn_factor <= 0.0f)) {
        return fail("yarn_attn_factor must be finite and > 0");
    }
    if (!std::isfinite(cfg.yarn_beta_fast) || cfg.yarn_beta_fast <= 0.0f ||
        !std::isfinite(cfg.yarn_beta_slow) || cfg.yarn_beta_slow <= 0.0f ||
        cfg.yarn_beta_fast <= cfg.yarn_beta_slow) {
        return fail("yarn_beta_fast and yarn_beta_slow must be finite, > 0, and beta_fast > beta_slow");
    }
    if (cfg.yarn_ext_factor_set &&
        (!std::isfinite(cfg.yarn_ext_factor) || cfg.yarn_ext_factor < 0.0f)) {
        return fail("explicit yarn_ext_factor must be finite and >= 0");
    }
    if (cfg.yarn_orig_ctx_set && cfg.yarn_orig_ctx == 0u) {
        return fail("explicit yarn_orig_ctx must be > 0");
    }

    if (cfg.yarn_factor_set && cfg.freq_scale_set) {
        if (std::fabs(cfg.freq_scale * cfg.yarn_factor - 1.0f) > 1e-3f) {
            return fail("contradictory --rope-freq-scale and --yarn-factor (product must equal 1.0)");
        }
    } else if (cfg.yarn_factor_set && !cfg.freq_scale_set) {
        cfg.freq_scale = 1.0f / cfg.yarn_factor;
        cfg.freq_scale_set = true;
    }

    if (cfg.scaling_mode == LlamaRopeScalingMode::Unspecified) {
        if (cfg.yarn_factor_set || cfg.yarn_ext_factor_set || cfg.yarn_attn_factor_set ||
            cfg.yarn_orig_ctx_set || cfg.yarn_beta_fast_set || cfg.yarn_beta_slow_set) {
            cfg.scaling_mode = LlamaRopeScalingMode::Yarn;
        } else if (should_force_linear_rope_scaling(
                       model_rope_scaling_meta, cfg.freq_scale_set, cfg.freq_scale)) {
            cfg.scaling_mode = LlamaRopeScalingMode::Linear;
        }
    }

    if (cfg.scaling_mode == LlamaRopeScalingMode::Yarn &&
        !cfg.yarn_orig_ctx_set &&
        model_n_ctx_train > 0u) {
        cfg.yarn_orig_ctx = model_n_ctx_train;
        cfg.yarn_orig_ctx_set = true;
    }
    return true;
}

/// Computes a validated 3-zone `mugen_config_c_t` sized to fit `target_kv_vram_bytes`
/// accounting for asymmetric `llama.cpp` K/V cache quantization (`type_k`, `type_v`)
/// and optional `--direct-first` Zone 2 maximization (`#106`, `F-D15`).
inline mugen_config_c_t recommend_config_for_llamacpp_kv_budget(
    const mugen_config_c_t& base_geom,
    uint64_t target_kv_vram_bytes,
    LlamaKvCacheType type_k,
    LlamaKvCacheType type_v,
    bool direct_first,
    uint32_t min_pin_tokens = 256u) {
    if (base_geom.n_layer == 0u || base_geom.n_head_kv == 0u ||
        base_geom.head_dim < 32u || (base_geom.head_dim % 32u) != 0u ||
        base_geom.page_tokens < 32u ||
        (base_geom.page_tokens & (base_geom.page_tokens - 1u)) != 0u) {
        throw MugenException(
            "invalid geometry for recommend_config_for_llamacpp_kv_budget",
            MUGEN_ERR_INVALID_CONFIG);
    }

    const uint32_t pt = base_geom.page_tokens;
    const uint64_t k_b =
        kv_cache_bytes_per_token_per_layer_single_tensor(type_k, base_geom.n_head_kv, base_geom.head_dim);
    const uint64_t v_b =
        kv_cache_bytes_per_token_per_layer_single_tensor(type_v, base_geom.n_head_kv, base_geom.head_dim);
    const uint64_t per_tok_layer = k_b + v_b;
    if (per_tok_layer == 0ULL ||
        static_cast<uint64_t>(base_geom.n_layer) >
            std::numeric_limits<uint64_t>::max() / per_tok_layer) {
        throw MugenException("KV cache layer byte product overflow", MUGEN_ERR_INVALID_CONFIG);
    }
    const uint64_t per_tok_bytes = per_tok_layer * static_cast<uint64_t>(base_geom.n_layer);
    if (static_cast<uint64_t>(pt) > std::numeric_limits<uint64_t>::max() / per_tok_bytes) {
        throw MugenException("KV cache page byte product overflow", MUGEN_ERR_INVALID_CONFIG);
    }
    const uint64_t page_kv_bytes = per_tok_bytes * static_cast<uint64_t>(pt);
    const uint64_t total_pages_64 = target_kv_vram_bytes / page_kv_bytes;
    if (total_pages_64 < 4ULL) {
        throw MugenException(
            "target_kv_vram_bytes fits fewer than 4 KV pages",
            MUGEN_ERR_INVALID_CONFIG);
    }

    const uint32_t max_p = (UINT32_MAX / pt) - 1u;
    const uint32_t total_pages = static_cast<uint32_t>(std::min<uint64_t>(total_pages_64, max_p));
    const uint32_t min_pin_p = (std::max<uint32_t>(min_pin_tokens, pt) + pt - 1u) / pt;

    uint32_t pin_p = 1u;
    uint32_t swap_p = 1u;
    uint32_t ring_p = 2u;
    if (direct_first) {
        pin_p = std::min<uint32_t>(min_pin_p, total_pages - 2u);
        const uint32_t rem_p = total_pages - pin_p;
        swap_p = std::min<uint32_t>(std::max<uint32_t>(1u, rem_p / 16u), rem_p - 1u);
        ring_p = rem_p - swap_p;
    } else {
        pin_p = std::min<uint32_t>(std::max<uint32_t>(total_pages / 8u, min_pin_p), total_pages - 2u);
        const uint32_t rem_p = total_pages - pin_p;
        swap_p = std::min<uint32_t>(std::max<uint32_t>(1u, rem_p / 4u), rem_p - 1u);
        ring_p = rem_p - swap_p;
    }

    mugen_config_c_t out = base_geom;
    out.w_pin = pin_p * pt;
    out.w_swap = swap_p * pt;
    out.w_ring = ring_p * pt;
    out.sink_tokens =
        std::min<uint32_t>((base_geom.sink_tokens > 0u) ? base_geom.sink_tokens : 16u, out.w_pin);
    out.evict_batch_pages = std::min<uint32_t>(std::max<uint32_t>(1u, ring_p / 8u), 8u);
    return out;
}

// ============================================================================
// Phase 16 (#107, #108, #109; F-D16..F-D20):
// Zero-Recompute SSD Direct-KV Snapshot (`direct_kv.mgkv` + `direct_kv.mgkv.meta`)
// ============================================================================

inline constexpr size_t kDirectKvMetaHeaderBytes = 124u;
inline constexpr size_t kDirectKvMetaTrailerBytes = 4u;
inline constexpr uint32_t kDirectKvMetaVersion = 1u;
inline constexpr uint64_t kMaxDirectKvMetaBytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxDirectKvMirrorTokens = 4194304u;

/// Recommends a power-of-two `page_tokens` in `[64, 4096]` proportional to `total_window` (`#124`, `F-B01`).
inline uint16_t recommend_page_tokens_for_window(uint32_t total_window) noexcept {
    const uint32_t raw = total_window / 2048u;
    if (raw <= 64u) {
        return 64u;
    }
    uint32_t pow2 = 64u;
    while (pow2 < 4096u && (pow2 << 1u) <= raw) {
        pow2 <<= 1u;
    }
    return static_cast<uint16_t>(pow2);
}

/// Castagnoli CRC32C (polynomial `0x82F63B78`), bit-identical to `mugen_core::manifest::crc32c`.
inline uint32_t crc32c_update_castagnoli(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
}

inline uint32_t crc32c_castagnoli(const void* data, size_t len) noexcept {
    return ~crc32c_update_castagnoli(0xFFFFFFFFu, static_cast<const uint8_t*>(data), len);
}

struct DirectKvSnapshotMeta {
    uint32_t format_version = kDirectKvMetaVersion;
    std::array<uint8_t, 16> model_weights_hash{};
    uint64_t vocab_hash = 0;
    uint32_t physical_window = 0;
    uint16_t n_layer = 0;
    uint16_t n_head_kv = 0;
    uint16_t head_dim = 0;
    uint16_t page_tokens = 0;
    uint8_t cache_type_k = 0;
    uint8_t cache_type_v = 0;
    int8_t rope_scaling_mode = -1;
    uint8_t reserved_flags = 0;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float yarn_ext_factor = -1.0f;
    float yarn_attn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    uint32_t yarn_orig_ctx = 0;
    uint64_t evicted_pages = 0;
    uint64_t next_logical_pos = 0;
    uint64_t kv_blob_bytes = 0;
    uint32_t kv_blob_crc32c = 0;
    uint32_t pinned_count = 0;
    uint32_t recalled_count = 0;
    uint32_t turn_count = 0;
    uint32_t ring_count = 0;
    std::vector<uint32_t> mirror_tokens;
};

inline bool encode_direct_kv_meta(const DirectKvSnapshotMeta& meta, std::vector<uint8_t>& out) {
    if (meta.format_version != kDirectKvMetaVersion || meta.cache_type_k > 3u ||
        meta.cache_type_v > 3u || meta.rope_scaling_mode < -1 || meta.rope_scaling_mode > 2 ||
        meta.reserved_flags != 0u) {
        return false;
    }
    if (!std::isfinite(meta.rope_freq_base) || !std::isfinite(meta.rope_freq_scale) ||
        !std::isfinite(meta.yarn_ext_factor) || !std::isfinite(meta.yarn_attn_factor) ||
        !std::isfinite(meta.yarn_beta_fast) || !std::isfinite(meta.yarn_beta_slow)) {
        return false;
    }
    const uint64_t part_sum =
        static_cast<uint64_t>(meta.pinned_count) + static_cast<uint64_t>(meta.recalled_count) +
        static_cast<uint64_t>(meta.turn_count) + static_cast<uint64_t>(meta.ring_count);
    if (part_sum != meta.mirror_tokens.size() || part_sum > kMaxDirectKvMirrorTokens ||
        part_sum > meta.physical_window) {
        return false;
    }
    const size_t total_len =
        kDirectKvMetaHeaderBytes + meta.mirror_tokens.size() * 4u + kDirectKvMetaTrailerBytes;
    if (total_len > kMaxDirectKvMetaBytes) {
        return false;
    }

    out.clear();
    out.reserve(total_len);
    auto put_u8 = [&](uint8_t v) { out.push_back(v); };
    auto put_u16 = [&](uint16_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    };
    auto put_u32 = [&](uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    };
    auto put_u64 = [&](uint64_t v) {
        for (unsigned s = 0; s < 64; s += 8) {
            out.push_back(static_cast<uint8_t>((v >> s) & 0xFFULL));
        }
    };
    auto put_f32 = [&](float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        put_u32(bits);
    };

    const char magic[8] = {'M', 'U', 'G', 'E', 'N', 'K', 'V', 'S'};
    out.insert(out.end(), magic, magic + 8);
    put_u32(meta.format_version);
    out.insert(out.end(), meta.model_weights_hash.begin(), meta.model_weights_hash.end());
    put_u64(meta.vocab_hash);
    put_u32(meta.physical_window);
    put_u16(meta.n_layer);
    put_u16(meta.n_head_kv);
    put_u16(meta.head_dim);
    put_u16(meta.page_tokens);
    put_u8(meta.cache_type_k);
    put_u8(meta.cache_type_v);
    put_u8(static_cast<uint8_t>(meta.rope_scaling_mode));
    put_u8(meta.reserved_flags);
    put_f32(meta.rope_freq_base);
    put_f32(meta.rope_freq_scale);
    put_f32(meta.yarn_ext_factor);
    put_f32(meta.yarn_attn_factor);
    put_f32(meta.yarn_beta_fast);
    put_f32(meta.yarn_beta_slow);
    put_u32(meta.yarn_orig_ctx);
    put_u64(meta.evicted_pages);
    put_u64(meta.next_logical_pos);
    put_u64(meta.kv_blob_bytes);
    put_u32(meta.kv_blob_crc32c);
    put_u32(meta.pinned_count);
    put_u32(meta.recalled_count);
    put_u32(meta.turn_count);
    put_u32(meta.ring_count);
    if (out.size() != kDirectKvMetaHeaderBytes) {
        return false;
    }
    for (uint32_t tok : meta.mirror_tokens) {
        put_u32(tok);
    }
    const uint32_t crc = crc32c_castagnoli(out.data(), out.size());
    put_u32(crc);
    return out.size() == total_len;
}

inline bool decode_direct_kv_meta(
    const uint8_t* raw,
    size_t len,
    DirectKvSnapshotMeta& out) {
    if (raw == nullptr || len < kDirectKvMetaHeaderBytes + kDirectKvMetaTrailerBytes ||
        len > kMaxDirectKvMetaBytes) {
        return false;
    }
    if (std::memcmp(raw, "MUGENKVS", 8) != 0) {
        return false;
    }
    auto rd_u16 = [&](size_t o) -> uint16_t {
        return static_cast<uint16_t>(raw[o]) |
               static_cast<uint16_t>(static_cast<uint16_t>(raw[o + 1]) << 8u);
    };
    auto rd_u32 = [&](size_t o) -> uint32_t {
        return static_cast<uint32_t>(raw[o]) |
               (static_cast<uint32_t>(raw[o + 1]) << 8u) |
               (static_cast<uint32_t>(raw[o + 2]) << 16u) |
               (static_cast<uint32_t>(raw[o + 3]) << 24u);
    };
    auto rd_u64 = [&](size_t o) -> uint64_t {
        uint64_t v = 0;
        for (unsigned s = 0; s < 8; ++s) {
            v |= (static_cast<uint64_t>(raw[o + s]) << (s * 8u));
        }
        return v;
    };
    auto rd_f32 = [&](size_t o) -> float {
        const uint32_t bits = rd_u32(o);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };

    const size_t crc_off = len - 4u;
    const uint32_t stored_crc = rd_u32(crc_off);
    if (crc32c_castagnoli(raw, crc_off) != stored_crc) {
        return false;
    }

    DirectKvSnapshotMeta m{};
    m.format_version = rd_u32(8);
    if (m.format_version != kDirectKvMetaVersion) {
        return false;
    }
    std::memcpy(m.model_weights_hash.data(), raw + 12, 16);
    m.vocab_hash = rd_u64(28);
    m.physical_window = rd_u32(36);
    m.n_layer = rd_u16(40);
    m.n_head_kv = rd_u16(42);
    m.head_dim = rd_u16(44);
    m.page_tokens = rd_u16(46);
    m.cache_type_k = raw[48];
    m.cache_type_v = raw[49];
    m.rope_scaling_mode = static_cast<int8_t>(raw[50]);
    m.reserved_flags = raw[51];
    m.rope_freq_base = rd_f32(52);
    m.rope_freq_scale = rd_f32(56);
    m.yarn_ext_factor = rd_f32(60);
    m.yarn_attn_factor = rd_f32(64);
    m.yarn_beta_fast = rd_f32(68);
    m.yarn_beta_slow = rd_f32(72);
    m.yarn_orig_ctx = rd_u32(76);
    m.evicted_pages = rd_u64(80);
    m.next_logical_pos = rd_u64(88);
    m.kv_blob_bytes = rd_u64(96);
    m.kv_blob_crc32c = rd_u32(104);
    m.pinned_count = rd_u32(108);
    m.recalled_count = rd_u32(112);
    m.turn_count = rd_u32(116);
    m.ring_count = rd_u32(120);

    if (m.cache_type_k > 3u || m.cache_type_v > 3u || m.rope_scaling_mode < -1 ||
        m.rope_scaling_mode > 2 || m.reserved_flags != 0u ||
        !std::isfinite(m.rope_freq_base) || !std::isfinite(m.rope_freq_scale) ||
        !std::isfinite(m.yarn_ext_factor) || !std::isfinite(m.yarn_attn_factor) ||
        !std::isfinite(m.yarn_beta_fast) || !std::isfinite(m.yarn_beta_slow)) {
        return false;
    }

    const uint64_t part_sum =
        static_cast<uint64_t>(m.pinned_count) + static_cast<uint64_t>(m.recalled_count) +
        static_cast<uint64_t>(m.turn_count) + static_cast<uint64_t>(m.ring_count);
    if (part_sum > kMaxDirectKvMirrorTokens || part_sum > m.physical_window) {
        return false;
    }
    const size_t expected_len =
        kDirectKvMetaHeaderBytes + static_cast<size_t>(part_sum) * 4u + kDirectKvMetaTrailerBytes;
    if (len != expected_len) {
        return false;
    }
    m.mirror_tokens.resize(static_cast<size_t>(part_sum));
    for (size_t i = 0; i < m.mirror_tokens.size(); ++i) {
        m.mirror_tokens[i] = rd_u32(kDirectKvMetaHeaderBytes + i * 4u);
    }
    out = std::move(m);
    return true;
}

inline bool compute_regular_file_size_and_crc32c(
    const std::filesystem::path& p,
    uint64_t& out_bytes,
    uint32_t& out_crc) noexcept {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(p, ec);
    if (ec || st.type() != std::filesystem::file_type::regular) {
        return false;
    }
    const uint64_t expected_size = std::filesystem::file_size(p, ec);
    if (ec) {
        return false;
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        return false;
    }
    std::vector<uint8_t> buf(64 * 1024);
    uint32_t crc = 0xFFFFFFFFu;
    uint64_t total = 0;
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<size_t>(ifs.gcount());
        if (got == 0u) {
            break;
        }
        crc = crc32c_update_castagnoli(crc, buf.data(), got);
        total += got;
    }
    if (ifs.bad() || total != expected_size) {
        return false;
    }
    out_bytes = total;
    out_crc = ~crc;
    return true;
}

// Fixed slots are for backends that accept sparse positions. Stock llama.cpp
// requires one consecutive sequence, even when Zone 0/1 have free slots.
enum class ModeBLayout { FixedSlots, ContiguousShift, ContiguousReplay };

/// Callbacks binding `MugenLlamaController` to a live `llama_context` (or custom KV backend).
struct LlamaBackendCallbacks {
    int32_t seq_id = 0;
    uint32_t max_decode_batch = 512;
    /// True when the backend's `kv_seq_add` applies a non-unit amplitude multiplier (e.g. YaRN `mscale != 1.0`).
    bool backend_has_non_unit_shift_gain = false;
    /// Explicit opt-in fallback (`--allow-yarn-redecode-fallback`) that rebuilds Zone 2 KV via re-decoding
    /// when neither Mode A Direct KV nor `kv_seq_shift_unit_gain` is provided (`D53-R5-1`).
    bool allow_approximate_redecode_on_shift = false;

    std::function<bool(
        const uint32_t* tokens,
        const int32_t* positions,
        uint32_t n_tokens,
        bool compute_last_logit)>
        decode_tokens_at_positions;

    std::function<bool(int32_t seq_id, int32_t p0, int32_t p1)> kv_seq_rm;
    std::function<void(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta)> kv_seq_add;
    /// Optional unit-gain position shift callback that rotates `K` with effective amplitude `1.0`
    /// while preserving all layers' cached `V` tensors untouched (`D53-R4-1`, `D53-R5-1`).
    std::function<bool(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta)>
        kv_seq_shift_unit_gain;

    std::function<bool(
        uint16_t layer_idx,
        uint32_t slot_start,
        uint64_t logical_pos,
        uint32_t n_tokens,
        float* out_k_pre,
        float* out_v)>
        tap_layer_pre_rope_kv;

    std::function<bool(
        uint16_t layer_idx,
        uint32_t slot_start,
        uint32_t n_tokens,
        const float* k_rot,
        const float* v)>
        write_kv_slots;

    /// Contiguous layouts own the sequence and use kv_seq_rm(seq_id, 0, -1)
    /// to reset it. Only ContiguousShift moves surviving KV on ring eviction.
    ModeBLayout mode_b_layout = ModeBLayout::FixedSlots;
    /// Use spare prefix and recall capacity for evicted turn tokens in either contiguous layout.
    bool retain_turn_on_replay = false;
    /// Borrow unused Zone 0 / Zone 1 physical slots for Zone 2 Direct-Read up to full `W` (#98-#100).
    bool elastic_direct_borrow = false;

    /// Phase 16 (#108): Direct-KV snapshot configuration metadata & sequence state callbacks.
    uint8_t snapshot_cache_type_k = 0;
    uint8_t snapshot_cache_type_v = 0;
    int8_t snapshot_rope_scaling_mode = -1;
    float snapshot_yarn_ext_factor = -1.0f;
    float snapshot_yarn_attn_factor = 1.0f;
    float snapshot_yarn_beta_fast = 32.0f;
    float snapshot_yarn_beta_slow = 1.0f;
    uint32_t snapshot_yarn_orig_ctx = 0;

    std::function<bool(
        int32_t seq_id,
        const std::string& filepath,
        const uint32_t* tokens,
        size_t n_tokens)>
        save_sequence_kv_state;

    std::function<bool(
        int32_t seq_id,
        const std::string& filepath,
        std::vector<uint32_t>& out_tokens)>
        load_sequence_kv_state;
};

struct StepTokenOutcome {
    bool repacked_zone1 = false;
    mugen_repack_reason_t repack_reason = MUGEN_REPACK_NONE;
    uint32_t evicted_pages = 0;
    uint32_t shifted_tokens = 0;
};

inline uint64_t sample_process_peak_rss_bytes() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#if defined(__APPLE__)
        return static_cast<uint64_t>(ru.ru_maxrss);
#else
        return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
#endif
    }
#endif
    return 0ULL;
}

/// Structured session telemetry snapshot (`#88`, `F-W37`) exported by `MugenLlamaController::telemetry()`.
struct MugenSessionTelemetry {
    double last_turn_ttft_ms = 0.0;
    uint64_t prefill_evaluated_tokens = 0;
    uint64_t lcp_saved_tokens = 0;
    uint64_t zone1_reused_pages = 0;
    uint64_t zone1_dma_pages = 0;
    uint64_t retained_turn_zero_copy_hits = 0;
    uint64_t think_repack_checks = 0;
    uint64_t think_repack_applied = 0;
    uint64_t think_repack_suppressed = 0;
    uint64_t evicted_pages_total = 0;
    uint64_t kv_seq_rm_calls = 0;
    uint64_t direct_kv_restored_tokens = 0;
    uint64_t peak_rss_bytes = 0;
    uint16_t resolved_page_tokens = 0;

    std::string to_json() const {
        char buf[768];
        const double safe_ttft = std::isfinite(last_turn_ttft_ms) ? last_turn_ttft_ms : 0.0;
        std::snprintf(
            buf,
            sizeof(buf),
            "{\"last_turn_ttft_ms\":%.4f,"
            "\"prefill_evaluated_tokens\":%llu,"
            "\"lcp_saved_tokens\":%llu,"
            "\"zone1_reused_pages\":%llu,"
            "\"zone1_dma_pages\":%llu,"
            "\"retained_turn_zero_copy_hits\":%llu,"
            "\"think_repack_checks\":%llu,"
            "\"think_repack_applied\":%llu,"
            "\"think_repack_suppressed\":%llu,"
            "\"evicted_pages_total\":%llu,"
            "\"kv_seq_rm_calls\":%llu,"
            "\"direct_kv_restored_tokens\":%llu,"
            "\"peak_rss_bytes\":%llu,"
            "\"page_tokens\":%u}",
            safe_ttft,
            static_cast<unsigned long long>(prefill_evaluated_tokens),
            static_cast<unsigned long long>(lcp_saved_tokens),
            static_cast<unsigned long long>(zone1_reused_pages),
            static_cast<unsigned long long>(zone1_dma_pages),
            static_cast<unsigned long long>(retained_turn_zero_copy_hits),
            static_cast<unsigned long long>(think_repack_checks),
            static_cast<unsigned long long>(think_repack_applied),
            static_cast<unsigned long long>(think_repack_suppressed),
            static_cast<unsigned long long>(evicted_pages_total),
            static_cast<unsigned long long>(kv_seq_rm_calls),
            static_cast<unsigned long long>(direct_kv_restored_tokens),
            static_cast<unsigned long long>(peak_rss_bytes),
            static_cast<unsigned>(resolved_page_tokens));
        return std::string(buf);
    }
};

class MugenLlamaController {
public:
    static MugenLlamaController create_volatile(
        const mugen_config_c_t& cfg,
        LlamaBackendCallbacks callbacks) {
        validate_callbacks(callbacks);
        mugen_engine_t* raw = nullptr;
        const mugen_status_t st = mugen_engine_create(&cfg, &raw);
        if (st != MUGEN_OK || raw == nullptr) {
            throw MugenException("mugen_engine_create failed", st == MUGEN_OK ? MUGEN_ERR_INTERNAL : st);
        }
        return MugenLlamaController(raw, cfg, std::move(callbacks));
    }

    static MugenLlamaController open_session(
        const mugen_config_c_t& cfg,
        const std::string& session_dir,
        const uint8_t model_weights_hash_16b[16],
        uint64_t vocab_hash,
        LlamaBackendCallbacks callbacks) {
        validate_callbacks(callbacks);
        mugen_engine_t* raw = nullptr;
        const mugen_status_t st = mugen_engine_open_session(
            &cfg,
            session_dir.c_str(),
            model_weights_hash_16b,
            vocab_hash,
            &raw);
        if (st != MUGEN_OK || raw == nullptr) {
            throw MugenException(
                "mugen_engine_open_session(" + session_dir + ") failed",
                st == MUGEN_OK ? MUGEN_ERR_INTERNAL : st);
        }
        std::array<uint8_t, 16> wh{};
        if (model_weights_hash_16b != nullptr) {
            std::memcpy(wh.data(), model_weights_hash_16b, 16);
        }
        return MugenLlamaController(raw, cfg, std::move(callbacks), session_dir, wh, vocab_hash);
    }

    MugenLlamaController(const MugenLlamaController&) = delete;
    MugenLlamaController& operator=(const MugenLlamaController&) = delete;

    MugenLlamaController(MugenLlamaController&& other) noexcept
        : engine_(other.engine_),
          cfg_(other.cfg_),
          callbacks_(std::move(other.callbacks_)),
          resident_zone1_pages_(std::move(other.resident_zone1_pages_)),
          zone1_dirty_(other.zone1_dirty_),
          tapped_any_layer_(other.tapped_any_layer_),
          recent_query_tail_(std::move(other.recent_query_tail_)),
          active_ring_tokens_(std::move(other.active_ring_tokens_)),
          pinned_(std::move(other.pinned_)),
          recalled_(std::move(other.recalled_)),
          turn_(std::move(other.turn_)),
          needs_replay_(other.needs_replay_),
          live_contiguous_mirror_(std::move(other.live_contiguous_mirror_)),
          lcp_saved_tokens_(other.lcp_saved_tokens_),
          telemetry_(other.telemetry_),
          session_dir_(std::move(other.session_dir_)),
          weights_hash_(other.weights_hash_),
          vocab_hash_(other.vocab_hash_) {
        other.engine_ = nullptr;
    }

    MugenLlamaController& operator=(MugenLlamaController&& other) noexcept {
        if (this != &other) {
            close();
            engine_ = other.engine_;
            cfg_ = other.cfg_;
            callbacks_ = std::move(other.callbacks_);
            resident_zone1_pages_ = std::move(other.resident_zone1_pages_);
            zone1_dirty_ = other.zone1_dirty_;
            tapped_any_layer_ = other.tapped_any_layer_;
            recent_query_tail_ = std::move(other.recent_query_tail_);
            active_ring_tokens_ = std::move(other.active_ring_tokens_);
            pinned_ = std::move(other.pinned_);
            recalled_ = std::move(other.recalled_);
            turn_ = std::move(other.turn_);
            needs_replay_ = other.needs_replay_;
            live_contiguous_mirror_ = std::move(other.live_contiguous_mirror_);
            lcp_saved_tokens_ = other.lcp_saved_tokens_;
            telemetry_ = other.telemetry_;
            session_dir_ = std::move(other.session_dir_);
            weights_hash_ = other.weights_hash_;
            vocab_hash_ = other.vocab_hash_;
            other.engine_ = nullptr;
        }
        return *this;
    }

    ~MugenLlamaController() noexcept { close(); }

    void close() noexcept {
        live_contiguous_mirror_.clear();
        if (engine_ != nullptr) {
            (void)mugen_engine_flush_session(engine_);
            mugen_engine_destroy(engine_);
            engine_ = nullptr;
        }
    }

    mugen_engine_t* raw_engine() noexcept { return engine_; }
    const mugen_engine_t* raw_engine() const noexcept { return engine_; }
    const mugen_config_c_t& config() const noexcept { return cfg_; }

    uint32_t total_physical_window() const noexcept {
        return cfg_.w_pin + cfg_.w_swap + cfg_.w_ring;
    }

    uint64_t lcp_saved_tokens() const noexcept { return lcp_saved_tokens_; }

    MugenSessionTelemetry telemetry() const noexcept {
        MugenSessionTelemetry snap = telemetry_;
        snap.resolved_page_tokens = cfg_.page_tokens;
        snap.lcp_saved_tokens = lcp_saved_tokens_;
        snap.peak_rss_bytes = std::max(snap.peak_rss_bytes, sample_process_peak_rss_bytes());
        return snap;
    }

    void reset_telemetry() noexcept {
        telemetry_ = MugenSessionTelemetry{};
        lcp_saved_tokens_ = 0;
    }

    void flush_session() {
        ensure_open();
        check_status("mugen_engine_flush_session", mugen_engine_flush_session(engine_));
        if (!session_dir_.empty() && contiguous() && callbacks_.save_sequence_kv_state &&
            !needs_replay_ && !live_contiguous_mirror_.empty()) {
            (void)save_direct_kv_snapshot();
        }
    }

    /// Atomically saves `direct_kv.mgkv` + `direct_kv.mgkv.meta` into `session_dir_` (`#107`, `#108`, `F-D16`).
    bool save_direct_kv_snapshot() {
        ensure_open();
        if (session_dir_.empty() || !contiguous() || !callbacks_.save_sequence_kv_state ||
            needs_replay_ || live_contiguous_mirror_.empty()) {
            return false;
        }
        const size_t part_sum =
            pinned_.size() + recalled_.size() + turn_.tokens.size() + active_ring_tokens_.size();
        if (part_sum != live_contiguous_mirror_.size() ||
            part_sum > static_cast<size_t>(total_physical_window())) {
            return false;
        }

        static std::atomic<uint64_t> s_snap_seq{1};
        const uint64_t seq = s_snap_seq.fetch_add(1, std::memory_order_relaxed);
        const std::filesystem::path dir(session_dir_);
        const std::filesystem::path final_kv = dir / "direct_kv.mgkv";
        const std::filesystem::path final_meta = dir / "direct_kv.mgkv.meta";
        const std::filesystem::path tmp_kv =
            dir / ("direct_kv.mgkv.tmp." + std::to_string(seq));
        const std::filesystem::path tmp_meta =
            dir / ("direct_kv.mgkv.meta.tmp." + std::to_string(seq));

        std::error_code ec;
        auto cleanup_tmps = [&]() {
            std::filesystem::remove(tmp_kv, ec);
            std::filesystem::remove(tmp_meta, ec);
        };

        if (!callbacks_.save_sequence_kv_state(
                callbacks_.seq_id,
                tmp_kv.string(),
                live_contiguous_mirror_.data(),
                live_contiguous_mirror_.size())) {
            cleanup_tmps();
            return false;
        }

        uint64_t blob_bytes = 0;
        uint32_t blob_crc = 0;
        if (!compute_regular_file_size_and_crc32c(tmp_kv, blob_bytes, blob_crc)) {
            cleanup_tmps();
            return false;
        }

        const auto info = restored_session_info();
        DirectKvSnapshotMeta meta{};
        meta.format_version = kDirectKvMetaVersion;
        meta.model_weights_hash = weights_hash_;
        meta.vocab_hash = vocab_hash_;
        meta.physical_window = total_physical_window();
        meta.n_layer = cfg_.n_layer;
        meta.n_head_kv = cfg_.n_head_kv;
        meta.head_dim = cfg_.head_dim;
        meta.page_tokens = cfg_.page_tokens;
        meta.cache_type_k = callbacks_.snapshot_cache_type_k;
        meta.cache_type_v = callbacks_.snapshot_cache_type_v;
        meta.rope_scaling_mode = callbacks_.snapshot_rope_scaling_mode;
        meta.reserved_flags = 0;
        meta.rope_freq_base = cfg_.rope_freq_base;
        meta.rope_freq_scale = cfg_.rope_freq_scale;
        meta.yarn_ext_factor = callbacks_.snapshot_yarn_ext_factor;
        meta.yarn_attn_factor = callbacks_.snapshot_yarn_attn_factor;
        meta.yarn_beta_fast = callbacks_.snapshot_yarn_beta_fast;
        meta.yarn_beta_slow = callbacks_.snapshot_yarn_beta_slow;
        meta.yarn_orig_ctx = callbacks_.snapshot_yarn_orig_ctx;
        meta.evicted_pages = info.first;
        meta.next_logical_pos = info.second;
        meta.kv_blob_bytes = blob_bytes;
        meta.kv_blob_crc32c = blob_crc;
        meta.pinned_count = static_cast<uint32_t>(pinned_.size());
        meta.recalled_count = static_cast<uint32_t>(recalled_.size());
        meta.turn_count = static_cast<uint32_t>(turn_.tokens.size());
        meta.ring_count = static_cast<uint32_t>(active_ring_tokens_.size());
        meta.mirror_tokens = live_contiguous_mirror_;

        std::vector<uint8_t> meta_bytes;
        if (!encode_direct_kv_meta(meta, meta_bytes)) {
            cleanup_tmps();
            return false;
        }
        {
            std::ofstream mofs(tmp_meta, std::ios::binary | std::ios::trunc);
            if (!mofs) {
                cleanup_tmps();
                return false;
            }
            mofs.write(
                reinterpret_cast<const char*>(meta_bytes.data()),
                static_cast<std::streamsize>(meta_bytes.size()));
            if (!mofs.good()) {
                cleanup_tmps();
                return false;
            }
        }

        // Rename .mgkv BEFORE .meta so a published .meta never points to a missing/stale .mgkv!
        std::filesystem::rename(tmp_kv, final_kv, ec);
        if (ec) {
            cleanup_tmps();
            return false;
        }
        std::filesystem::rename(tmp_meta, final_meta, ec);
        if (ec) {
            std::filesystem::remove(final_kv, ec);
            cleanup_tmps();
            return false;
        }
        return true;
    }

    /// Attempts zero-recompute cold-resume from `direct_kv.mgkv` + `direct_kv.mgkv.meta` (`#108`, `#109`).
    /// On ANY mismatch, missing file, CRC bit-rot, config change, or GC invalidation, leaves `engine_`
    /// completely unconsumed and returns `false` so caller falls back cleanly to token re-decode (`F-D20`).
    bool try_restore_direct_kv_snapshot(
        const std::vector<uint32_t>& sink_tokens,
        const std::vector<uint32_t>& extra_anchor_tokens = {}) {
        ensure_open();
        if (session_dir_.empty() || !contiguous() || !callbacks_.load_sequence_kv_state) {
            return false;
        }
        if (sink_tokens.size() != cfg_.sink_tokens ||
            extra_anchor_tokens.size() > cfg_.w_pin - cfg_.sink_tokens) {
            return false;
        }

        const std::filesystem::path dir(session_dir_);
        const std::filesystem::path kv_path = dir / "direct_kv.mgkv";
        const std::filesystem::path meta_path = dir / "direct_kv.mgkv.meta";
        std::error_code ec;
        auto invalidate_and_fail = [&]() -> bool {
            std::filesystem::remove(meta_path, ec);
            std::filesystem::remove(kv_path, ec);
            return false;
        };

        const auto meta_st = std::filesystem::symlink_status(meta_path, ec);
        if (ec || meta_st.type() != std::filesystem::file_type::regular) {
            if (!ec && meta_st.type() == std::filesystem::file_type::symlink) {
                return invalidate_and_fail();
            }
            return false;
        }
        const uint64_t meta_size = std::filesystem::file_size(meta_path, ec);
        if (ec || meta_size > kMaxDirectKvMetaBytes) {
            return invalidate_and_fail();
        }
        std::vector<uint8_t> meta_raw(static_cast<size_t>(meta_size));
        {
            std::ifstream mifs(meta_path, std::ios::binary);
            if (!mifs) {
                return invalidate_and_fail();
            }
            mifs.read(
                reinterpret_cast<char*>(meta_raw.data()),
                static_cast<std::streamsize>(meta_raw.size()));
            if (static_cast<size_t>(mifs.gcount()) != meta_raw.size()) {
                return invalidate_and_fail();
            }
        }

        DirectKvSnapshotMeta meta{};
        if (!decode_direct_kv_meta(meta_raw.data(), meta_raw.size(), meta)) {
            return invalidate_and_fail();
        }

        auto feq = [](float a, float b) noexcept -> bool { return std::fabs(a - b) <= 1e-6f; };
        if (meta.model_weights_hash != weights_hash_ || meta.vocab_hash != vocab_hash_ ||
            meta.physical_window != total_physical_window() || meta.n_layer != cfg_.n_layer ||
            meta.n_head_kv != cfg_.n_head_kv || meta.head_dim != cfg_.head_dim ||
            meta.page_tokens != cfg_.page_tokens ||
            meta.cache_type_k != callbacks_.snapshot_cache_type_k ||
            meta.cache_type_v != callbacks_.snapshot_cache_type_v ||
            meta.rope_scaling_mode != callbacks_.snapshot_rope_scaling_mode ||
            !feq(meta.rope_freq_base, cfg_.rope_freq_base) ||
            !feq(meta.rope_freq_scale, cfg_.rope_freq_scale) ||
            !feq(meta.yarn_ext_factor, callbacks_.snapshot_yarn_ext_factor) ||
            !feq(meta.yarn_attn_factor, callbacks_.snapshot_yarn_attn_factor) ||
            !feq(meta.yarn_beta_fast, callbacks_.snapshot_yarn_beta_fast) ||
            !feq(meta.yarn_beta_slow, callbacks_.snapshot_yarn_beta_slow) ||
            meta.yarn_orig_ctx != callbacks_.snapshot_yarn_orig_ctx) {
            return invalidate_and_fail();
        }

        // Verify Zone 0 pinned prefix matches current --system prompt
        std::vector<uint32_t> expected_pinned;
        expected_pinned.reserve(sink_tokens.size() + extra_anchor_tokens.size());
        expected_pinned.insert(expected_pinned.end(), sink_tokens.begin(), sink_tokens.end());
        expected_pinned.insert(
            expected_pinned.end(), extra_anchor_tokens.begin(), extra_anchor_tokens.end());
        if (meta.pinned_count != expected_pinned.size() ||
            !std::equal(
                expected_pinned.begin(),
                expected_pinned.end(),
                meta.mirror_tokens.begin())) {
            return invalidate_and_fail();
        }

        // Verify manifest evicted_pages & ring_tail.mgring match snapshot (detects mugen gc or external edits!)
        const auto cur_info = restored_session_info();
        if (meta.evicted_pages != cur_info.first) {
            return invalidate_and_fail();
        }
        uint64_t tail_logical_start = 0;
        uint32_t tail_count = 0;
        size_t tail_utf8_len = 0;
        check_status(
            "mugen_take_restored_ring_tail(peek_snapshot)",
            mugen_take_restored_ring_tail(
                engine_,
                &tail_logical_start,
                nullptr,
                nullptr,
                0,
                &tail_count,
                nullptr,
                0,
                &tail_utf8_len));
        if (tail_count != meta.ring_count) {
            return invalidate_and_fail();
        }
        const uint64_t expected_next_pos =
            (meta.evicted_pages == 0ULL && tail_count == 0u)
                ? static_cast<uint64_t>(expected_pinned.size())
                : (std::max<uint64_t>(
                       tail_logical_start, static_cast<uint64_t>(expected_pinned.size())) +
                   static_cast<uint64_t>(tail_count));
        if (meta.next_logical_pos != expected_next_pos) {
            return invalidate_and_fail();
        }

        // Verify direct_kv.mgkv regular file size + Castagnoli CRC32C BEFORE calling backend loader
        uint64_t actual_blob_bytes = 0;
        uint32_t actual_blob_crc = 0;
        if (!compute_regular_file_size_and_crc32c(kv_path, actual_blob_bytes, actual_blob_crc) ||
            actual_blob_bytes != meta.kv_blob_bytes || actual_blob_crc != meta.kv_blob_crc32c) {
            return invalidate_and_fail();
        }

        // Load KV tensor state into backend sequence and verify token vector parity
        std::vector<uint32_t> loaded_tokens;
        if (!callbacks_.load_sequence_kv_state(callbacks_.seq_id, kv_path.string(), loaded_tokens) ||
            loaded_tokens != meta.mirror_tokens) {
            (void)invoke_kv_seq_rm(0, -1);
            return invalidate_and_fail();
        }

        // Peek tail tokens without mutating first? No, we already verified everything EXCEPT exact
        // tail token IDs vs meta.mirror_tokens tail; take tail now, and if IDs mismatch, reset!
        std::vector<uint32_t> tail_tokens(tail_count);
        std::vector<uint32_t> tail_piece_lens(tail_count);
        std::vector<char> tail_utf8(tail_utf8_len > 0 ? tail_utf8_len : 1);
        if (tail_count > 0u) {
            check_status(
                "mugen_take_restored_ring_tail(take_snapshot)",
                mugen_take_restored_ring_tail(
                    engine_,
                    &tail_logical_start,
                    tail_tokens.data(),
                    tail_piece_lens.data(),
                    tail_count,
                    &tail_count,
                    tail_utf8_len > 0 ? tail_utf8.data() : nullptr,
                    tail_utf8_len,
                    &tail_utf8_len));
            const size_t ring_off = meta.mirror_tokens.size() - tail_count;
            if (!std::equal(
                    tail_tokens.begin(),
                    tail_tokens.end(),
                    meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(ring_off))) {
                (void)invoke_kv_seq_rm(0, -1);
                // Re-step engine cleanly via normal path by throwing or replaying? Wait: to never
                // consume tail on mismatch, verify tail_count <= effective capacity and step it!
                // Even better: since meta.kv_blob_crc32c & meta_crc32c & next_logical_pos all matched,
                // only intentional tampering of .mgring could differ; step tail into engine + rebuild!
                // Do not call `mugen_pin_anchor_tokens` here: returning `false` causes the caller
                // (`mugen_llama_cli.cpp`) to run `initialize_zone0_prefix` + `restore_session_ring_tail`,
                // which pins `extra_anchor_tokens` once and avoids double-pinning (#164).
                recalled_.clear();
                turn_ = {};
                active_ring_tokens_.assign(tail_tokens.begin(), tail_tokens.end());
                uint32_t ev = 0, sh = 0;
                check_status(
                    "mugen_step_ring_with_token_texts(fallback)",
                    mugen_step_ring_with_token_texts(
                        engine_,
                        tail_tokens.data(),
                        tail_piece_lens.data(),
                        tail_count,
                        tail_utf8_len > 0 ? tail_utf8.data() : nullptr,
                        tail_utf8_len,
                        &ev,
                        &sh));
                return invalidate_and_fail();
            }
        }

        // Fast-forward engine_ allocator & ring_token_fifo in RAM with ZERO backend Transformer decode!
        if (!extra_anchor_tokens.empty()) {
            uint32_t s0 = 0;
            uint32_t s1 = 0;
            check_status(
                "mugen_pin_anchor_tokens(snapshot)",
                mugen_pin_anchor_tokens(
                    engine_, static_cast<uint32_t>(extra_anchor_tokens.size()), &s0, &s1));
        }
        if (tail_count > 0u) {
            uint32_t ev = 0;
            uint32_t sh = 0;
            check_status(
                "mugen_step_ring_with_token_texts(snapshot)",
                mugen_step_ring_with_token_texts(
                    engine_,
                    tail_tokens.data(),
                    tail_piece_lens.data(),
                    tail_count,
                    tail_utf8_len > 0 ? tail_utf8.data() : nullptr,
                    tail_utf8_len,
                    &ev,
                    &sh));
        }

        const size_t o_rec = meta.pinned_count;
        const size_t o_turn = o_rec + meta.recalled_count;
        const size_t o_ring = o_turn + meta.turn_count;
        pinned_.assign(
            meta.mirror_tokens.begin(),
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_rec));
        recalled_.assign(
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_rec),
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_turn));
        turn_ = {};
        turn_.tokens.assign(
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_turn),
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_ring));
        active_ring_tokens_.assign(
            meta.mirror_tokens.begin() + static_cast<std::ptrdiff_t>(o_ring),
            meta.mirror_tokens.end());
        for (uint32_t rt : active_ring_tokens_) {
            push_recent_query_token(rt);
        }
        live_contiguous_mirror_ = std::move(meta.mirror_tokens);
        needs_replay_ = false;
        telemetry_.direct_kv_restored_tokens += live_contiguous_mirror_.size();
        return true;
    }

    std::pair<uint64_t, uint64_t> restored_session_info() const {
        ensure_open();
        uint64_t pages = 0;
        uint64_t next_pos = 0;
        check_status(
            "mugen_get_restored_session_info",
            mugen_get_restored_session_info(engine_, &pages, &next_pos));
        return {pages, next_pos};
    }

    void register_selector(mugen_selector_vtable_t vtable) {
        ensure_open();
        check_status(
            "mugen_engine_register_selector",
            mugen_engine_register_selector(engine_, vtable));
    }

    void notify_backend_kv_cleared() noexcept {
        if (!session_dir_.empty()) {
            std::error_code ec;
            const std::filesystem::path dir(session_dir_);
            std::filesystem::remove(dir / "direct_kv.mgkv.meta", ec);
            std::filesystem::remove(dir / "direct_kv.mgkv", ec);
        }
        if (contiguous()) {
            // The allocator still owns the ring. Keep its tokens for the next decode.
            live_contiguous_mirror_.clear();
            needs_replay_ = true;
            return;
        }
        resident_zone1_pages_.clear();
        active_ring_tokens_.clear();
        zone1_dirty_ = false;
    }

    void initialize_zone0_prefix(
        const std::vector<uint32_t>& sink_tokens,
        const std::vector<uint32_t>& extra_anchor_tokens = {},
        bool compute_last_logit = false) {
        ensure_open();
        if (sink_tokens.size() != cfg_.sink_tokens) {
            throw MugenException("sink_tokens.size() must equal cfg.sink_tokens", MUGEN_ERR_INVALID_CONFIG);
        }
        if (extra_anchor_tokens.size() > cfg_.w_pin - cfg_.sink_tokens) {
            throw MugenException("Zone 0 anchor tokens exceed cfg.w_pin", MUGEN_ERR_CAPACITY);
        }

        if (!extra_anchor_tokens.empty()) {
            uint32_t s0 = 0;
            uint32_t s1 = 0;
            check_status(
                "mugen_pin_anchor_tokens",
                mugen_pin_anchor_tokens(
                    engine_,
                    static_cast<uint32_t>(extra_anchor_tokens.size()),
                    &s0,
                    &s1));
        }

        std::vector<uint32_t> combined;
        combined.reserve(sink_tokens.size() + extra_anchor_tokens.size());
        combined.insert(combined.end(), sink_tokens.begin(), sink_tokens.end());
        combined.insert(combined.end(), extra_anchor_tokens.begin(), extra_anchor_tokens.end());

        if (contiguous()) {
            pinned_ = std::move(combined);
            rebuild_sequence(compute_last_logit);
            return;
        }
        (void)invoke_kv_seq_rm(0, static_cast<int32_t>(cfg_.w_pin));
        decode_contiguous_range(combined.data(), static_cast<uint32_t>(combined.size()), 0, compute_last_logit);
    }

    /// Replays any un-evicted Zone 2 sliding-ring tail restored from `ring_tail.mgring` with exact
    /// per-token byte piece boundaries (`D53-4`), preserving un-replayed tail safety even if
    /// `--w-ring` was shrunk (`D53-2`).
    uint32_t restore_session_ring_tail(bool compute_last_logit = false) {
        ensure_open();
        uint64_t tail_logical_start = 0;
        uint32_t tail_count = 0;
        size_t tail_utf8_len = 0;
        check_status(
            "mugen_take_restored_ring_tail(peek)",
            mugen_take_restored_ring_tail(
                engine_,
                &tail_logical_start,
                nullptr,
                nullptr,
                0,
                &tail_count,
                nullptr,
                0,
                &tail_utf8_len));
        if (tail_count == 0) {
            return 0;
        }

        std::vector<uint32_t> tail_tokens(tail_count);
        std::vector<uint32_t> tail_piece_lens(tail_count);
        std::vector<char> tail_utf8(tail_utf8_len > 0 ? tail_utf8_len : 1);
        check_status(
            "mugen_take_restored_ring_tail(take)",
            mugen_take_restored_ring_tail(
                engine_,
                &tail_logical_start,
                tail_tokens.data(),
                tail_piece_lens.data(),
                tail_count,
                &tail_count,
                tail_utf8_len > 0 ? tail_utf8.data() : nullptr,
                tail_utf8_len,
                &tail_utf8_len));

        (void)ingest_streaming_tokens_with_pieces(
            tail_tokens.data(),
            tail_piece_lens.data(),
            tail_count,
            tail_utf8_len > 0 ? tail_utf8.data() : nullptr,
            tail_utf8_len,
            compute_last_logit);
        return tail_count;
    }

    mugen_turn_plan_t repack_zone1(const uint32_t* query_tokens, uint32_t n_query_tokens) {
        ensure_open();
        if (n_query_tokens > 0 && query_tokens == nullptr) {
            throw MugenException("null query_tokens with n_query_tokens > 0", MUGEN_ERR_NULL_PTR);
        }

        mugen_turn_plan_t plan{};
        uint8_t applied = 0;
        check_status("mugen_prepare_zone1",
                     mugen_prepare_zone1(engine_, query_tokens, n_query_tokens, 0, &plan, &applied));
        return apply_zone1(plan);
    }

private:
    mugen_turn_plan_t apply_zone1(const mugen_turn_plan_t& plan) {
        telemetry_.zone1_reused_pages += plan.n_reused_pages;
        telemetry_.zone1_dma_pages += plan.n_dma_pages;

        uint32_t n_mounts = 0;
        check_status(
            "mugen_get_turn_mounts(count)",
            mugen_get_turn_mounts(engine_, nullptr, 0, &n_mounts));
        std::vector<mugen_page_mount_t> mounts(n_mounts);
        if (n_mounts > 0) {
            check_status(
                "mugen_get_turn_mounts",
                mugen_get_turn_mounts(engine_, mounts.data(), n_mounts, &n_mounts));
        }

        uint32_t n_synth = 0;
        check_status(
            "mugen_get_turn_synth_tokens(count)",
            mugen_get_turn_synth_tokens(engine_, nullptr, 0, &n_synth));
        std::vector<uint32_t> synth_tokens(n_synth);
        if (n_synth > 0) {
            check_status(
                "mugen_get_turn_synth_tokens",
                mugen_get_turn_synth_tokens(engine_, synth_tokens.data(), n_synth, &n_synth));
        }

        if (contiguous()) {
            if (callbacks_.elastic_direct_borrow) {
                uint32_t rust_ring_used = 0u;
                check_status("mugen_engine_ring_used", mugen_engine_ring_used(engine_, &rust_ring_used));
                if (active_ring_tokens_.size() > rust_ring_used) {
                    const size_t drop = active_ring_tokens_.size() - rust_ring_used;
                    const uint32_t old_start = static_cast<uint32_t>(pinned_.size() + recalled_.size());
                    telemetry_.evicted_pages_total +=
                        static_cast<uint64_t>(drop / std::max<uint32_t>(1u, cfg_.page_tokens));
                    retain_evicted_turn(old_start, drop, rust_ring_used);
                    active_ring_tokens_.erase(
                        active_ring_tokens_.begin(),
                        active_ring_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
                    needs_replay_ = true;
                }
            }
            // The allocator orders raw pages by slot, then places synthetic spans.
            // Insert the entire recall before the live ring in one replay.
            std::vector<uint32_t> next;
            for (const auto& m : mounts) {
                const auto page = page_tokens(m);
                next.insert(next.end(), page.begin(), page.end());
            }
            next.insert(next.end(), synth_tokens.begin(), synth_tokens.end());
            if (needs_replay_ || next != recalled_) {
                recalled_ = std::move(next);
                rebuild_sequence(false);
            }
            return plan;
        }

        const uint32_t z1_start = cfg_.w_pin;
        const uint32_t z1_end = cfg_.w_pin + cfg_.w_swap;

        std::vector<bool> keep_mount(n_mounts, false);
        for (uint32_t i = 0; i < n_mounts; ++i) {
            const auto& m = mounts[i];
            if (m.is_reused != 0 && is_resident_in_backend(m.page_id, m.slot_start, m.n_tokens)) {
                keep_mount[i] = true;
            }
        }

        if (zone1_dirty_ || !resident_zone1_pages_.empty()) {
            std::vector<std::pair<uint32_t, uint32_t>> kept_intervals;
            for (uint32_t i = 0; i < n_mounts; ++i) {
                if (keep_mount[i]) {
                    kept_intervals.emplace_back(mounts[i].slot_start, mounts[i].slot_start + mounts[i].n_tokens);
                }
            }
            std::sort(kept_intervals.begin(), kept_intervals.end());

            uint32_t cursor = z1_start;
            for (const auto& kv_int : kept_intervals) {
                if (kv_int.first > cursor) {
                    if (!invoke_kv_seq_rm(
                            static_cast<int32_t>(cursor),
                            static_cast<int32_t>(kv_int.first))) {
                        throw std::runtime_error("backend kv_seq_rm failed while clearing Zone 1 gap");
                    }
                }
                cursor = std::max(cursor, kv_int.second);
            }
            if (cursor < z1_end) {
                if (!invoke_kv_seq_rm(
                        static_cast<int32_t>(cursor),
                        static_cast<int32_t>(z1_end))) {
                    throw std::runtime_error("backend kv_seq_rm failed while clearing Zone 1 tail");
                }
            }
        }

        std::vector<ResidentMount> next_resident;
        next_resident.reserve(n_mounts);

        const size_t per_tok_elems =
            static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(cfg_.head_dim);

        for (uint32_t i = 0; i < n_mounts; ++i) {
            const auto& m = mounts[i];
            if (!keep_mount[i]) {
                bool mounted_via_dma = false;
                if (callbacks_.write_kv_slots && m.n_tokens == cfg_.page_tokens) {
                    const size_t page_floats = static_cast<size_t>(m.n_tokens) * per_tok_elems;
                    std::vector<std::vector<float>> layer_k(cfg_.n_layer, std::vector<float>(page_floats));
                    std::vector<std::vector<float>> layer_v(cfg_.n_layer, std::vector<float>(page_floats));
                    bool all_layers_ok = true;
                    for (uint16_t l = 0; l < cfg_.n_layer; ++l) {
                        const mugen_status_t mst = mugen_materialize_mounted_page_kv(
                            engine_,
                            m.page_id,
                            l,
                            layer_k[l].data(),
                            layer_v[l].data(),
                            page_floats);
                        if (mst != MUGEN_OK) {
                            all_layers_ok = false;
                            break;
                        }
                    }
                    if (all_layers_ok) {
                        for (uint16_t l = 0; l < cfg_.n_layer; ++l) {
                            if (!callbacks_.write_kv_slots(
                                    l,
                                    m.slot_start,
                                    m.n_tokens,
                                    layer_k[l].data(),
                                    layer_v[l].data())) {
                                throw std::runtime_error("backend write_kv_slots failed during Zone 1 DMA mount");
                            }
                        }
                        mounted_via_dma = true;
                    }
                }

                if (!mounted_via_dma) {
                    const auto page = page_tokens(m);
                    decode_contiguous_range(page.data(), static_cast<uint32_t>(page.size()), m.slot_start, false);
                }
            }
            next_resident.push_back(ResidentMount{m.page_id, m.slot_start, m.n_tokens});
        }

        if (plan.n_prefill_tokens > 0 && !synth_tokens.empty()) {
            const uint32_t count =
                std::min<uint32_t>(plan.n_prefill_tokens, static_cast<uint32_t>(synth_tokens.size()));
            decode_contiguous_range(synth_tokens.data(), count, plan.prefill_slot_start, false);
        }

        resident_zone1_pages_ = std::move(next_resident);
        zone1_dirty_ = (!resident_zone1_pages_.empty() || plan.n_prefill_tokens > 0);
        return plan;
    }

public:
    /// Streams `n_tokens` without attached UTF-8 text (or a single token with `single_token_piece`).
    std::pair<uint32_t, uint32_t> ingest_streaming_tokens(
        const uint32_t* tokens,
        size_t n_tokens,
        const std::string& single_token_piece = std::string(),
        bool compute_last_logit = true) {
        if (single_token_piece.empty()) {
            return ingest_streaming_tokens_with_pieces(
                tokens,
                nullptr,
                n_tokens,
                nullptr,
                0,
                compute_last_logit);
        }
        if (n_tokens != 1) {
            throw MugenException(
                "multi-token batches with text must use ingest_streaming_tokens_with_pieces",
                MUGEN_ERR_INVALID_CONFIG);
        }
        const uint32_t one_len = static_cast<uint32_t>(single_token_piece.size());
        return ingest_streaming_tokens_with_pieces(
            tokens,
            &one_len,
            1,
            single_token_piece.data(),
            single_token_piece.size(),
            compute_last_logit);
    }

    /// Streams `n_tokens` with exact per-token raw byte piece lengths (`token_utf8_lens[0..n_tokens]`,
    /// summing to `utf8_len`), preserving 1-to-1 token/text correspondence across page boundaries (`D52-6`, `D53-4`).
    std::pair<uint32_t, uint32_t> ingest_streaming_tokens_with_pieces(
        const uint32_t* tokens,
        const uint32_t* token_utf8_lens,
        size_t n_tokens,
        const char* utf8_bytes,
        size_t utf8_len,
        bool compute_last_logit = true) {
        ensure_open();
        if (n_tokens == 0) {
            return {0, 0};
        }
        if (tokens == nullptr) {
            throw MugenException("null tokens with n_tokens > 0", MUGEN_ERR_NULL_PTR);
        }
        if (utf8_len > 0 && (utf8_bytes == nullptr || token_utf8_lens == nullptr)) {
            throw MugenException("null utf8_bytes or token_utf8_lens with utf8_len > 0", MUGEN_ERR_NULL_PTR);
        }

        const uint32_t batch_limit = std::max<uint32_t>(1u, callbacks_.max_decode_batch);
        const uint32_t chunk_cap = std::max<uint32_t>(
            1u,
            std::min<uint32_t>({batch_limit, static_cast<uint32_t>(cfg_.page_tokens), cfg_.w_ring}));

        uint32_t sum_evicted = 0;
        uint32_t sum_shifted = 0;
        const size_t per_tok_elems =
            static_cast<size_t>(cfg_.n_head_kv) * static_cast<size_t>(cfg_.head_dim);

        size_t cursor = 0;
        size_t byte_cursor = 0;
        while (cursor < n_tokens) {
            uint32_t chunk_len = static_cast<uint32_t>(std::min<size_t>(n_tokens - cursor, chunk_cap));
            // Bound a contiguous step to one write, optionally after a single eviction.
            const uint32_t eff_ring_cap = effective_contiguous_ring_cap();
            if (contiguous() && active_ring_tokens_.size() < eff_ring_cap) {
                chunk_len = std::min(chunk_len, eff_ring_cap - static_cast<uint32_t>(active_ring_tokens_.size()));
            }
            const bool is_final_chunk = (cursor + chunk_len == n_tokens);

            size_t chunk_bytes = 0;
            if (token_utf8_lens != nullptr) {
                for (uint32_t k = 0; k < chunk_len; ++k) {
                    chunk_bytes += token_utf8_lens[cursor + k];
                }
                if (byte_cursor + chunk_bytes > utf8_len) {
                    throw MugenException("token_utf8_lens sum exceeds utf8_len", MUGEN_ERR_INVALID_CONFIG);
                }
            }
            const char* chunk_text_ptr =
                (chunk_bytes > 0 && utf8_bytes != nullptr) ? (utf8_bytes + byte_cursor) : nullptr;
            const uint32_t* chunk_lens_ptr =
                (token_utf8_lens != nullptr) ? (token_utf8_lens + cursor) : nullptr;

            uint32_t ev = 0;
            uint32_t sh = 0;
            const auto commit = [&]() {
                check_status(
                    "mugen_step_ring_with_token_texts",
                    mugen_step_ring_with_token_texts(
                        engine_, tokens + cursor, chunk_lens_ptr, chunk_len, chunk_text_ptr, chunk_bytes, &ev, &sh));
                sum_evicted += ev;
                sum_shifted += sh;
                telemetry_.evicted_pages_total += ev;
            };

            if (contiguous()) {
                // A ring step may durably publish both a page and its new tail.
                // Decode first so a failed write never appears in a reopened session.
                try {
                    append_contiguous(tokens + cursor, chunk_len, compute_last_logit && is_final_chunk);
                    commit();
                } catch (...) {
                    // Backend state may already have advanced. Resume from the last committed tail.
                    close();
                    throw;
                }
                for (uint32_t j = 0; j < chunk_len; ++j) {
                    push_recent_query_token(tokens[cursor + j]);
                }
                cursor += chunk_len;
                byte_cursor += chunk_bytes;
                continue;
            }

            commit();
            uint32_t n_actions = 0;
            check_status(
                "mugen_get_last_ring_actions(count)",
                mugen_get_last_ring_actions(engine_, nullptr, 0, &n_actions));
            std::vector<mugen_ring_action_t> actions(n_actions);
            if (n_actions > 0) {
                check_status(
                    "mugen_get_last_ring_actions",
                    mugen_get_last_ring_actions(engine_, actions.data(), n_actions, &n_actions));
            }

            uint32_t local_write_cursor = 0;
            for (uint32_t a = 0; a < n_actions; ++a) {
                const auto& act = actions[a];
                if (act.kind == MUGEN_RING_ACTION_EVICT_SHIFT) {
                    const size_t drop_n =
                        std::min<size_t>(active_ring_tokens_.size(), act.shift_left_tokens);
                    active_ring_tokens_.erase(
                        active_ring_tokens_.begin(),
                        active_ring_tokens_.begin() + static_cast<std::ptrdiff_t>(drop_n));

                    const bool has_mode_a_dma = (callbacks_.write_kv_slots && tapped_any_layer_);
                    if (has_mode_a_dma) {
                        // Mode A Direct KV (`ShadowPreRopeRing`): preserves every layer's exact pre-shift `V`
                        // AND applies fresh single-step RoPE to `K_pre` at `remaining_dst_start`, completely
                        // bypassing `kv_seq_add` so YaRN `mscale` never compounds (`D53-R4-1`, `D53-R5-1`)!
                        const uint32_t clear_end = (act.remaining_len > 0)
                            ? (act.remaining_src_start + act.remaining_len)
                            : (act.slot_start + act.shift_left_tokens);
                        if (!invoke_kv_seq_rm(
                                static_cast<int32_t>(act.slot_start),
                                static_cast<int32_t>(clear_end))) {
                            throw std::runtime_error("backend kv_seq_rm failed during Mode A Zone 2 shift");
                        }
                        if (act.remaining_len > 0) {
                            std::vector<float> k_rot(per_tok_elems);
                            std::vector<float> v_raw(per_tok_elems);
                            for (uint16_t l = 0; l < cfg_.n_layer; ++l) {
                                for (uint32_t r = 0; r < act.remaining_len; ++r) {
                                    check_status(
                                        "mugen_read_ring_kv",
                                        mugen_read_ring_kv(
                                            engine_,
                                            l,
                                            r,
                                            k_rot.data(),
                                            v_raw.data(),
                                            per_tok_elems));
                                    if (!callbacks_.write_kv_slots(
                                            l,
                                            act.remaining_dst_start + r,
                                            1,
                                            k_rot.data(),
                                            v_raw.data())) {
                                        throw std::runtime_error(
                                            "backend write_kv_slots failed during ShadowPreRopeRing refresh");
                                    }
                                }
                            }
                        }
                    } else if (callbacks_.kv_seq_shift_unit_gain) {
                        // Unit-gain shift backend: rotates `K` with effective amplitude `1.0` while keeping
                        // every layer's cached `V` tensor untouched (`D53-R4-1`, `D53-R5-1`)!
                        if (!invoke_kv_seq_rm(
                                static_cast<int32_t>(act.slot_start),
                                static_cast<int32_t>(act.slot_start + act.shift_left_tokens))) {
                            throw std::runtime_error("backend kv_seq_rm failed during unit-gain Zone 2 shift");
                        }
                        if (act.remaining_len > 0) {
                            if (!callbacks_.kv_seq_shift_unit_gain(
                                    callbacks_.seq_id,
                                    static_cast<int32_t>(act.remaining_src_start),
                                    static_cast<int32_t>(act.remaining_src_start + act.remaining_len),
                                    -static_cast<int32_t>(act.shift_left_tokens))) {
                                throw std::runtime_error("backend kv_seq_shift_unit_gain failed");
                            }
                        }
                    } else if (callbacks_.backend_has_non_unit_shift_gain) {
                        if (!callbacks_.allow_approximate_redecode_on_shift) {
                            throw MugenException(
                                "non-unit YaRN shift gain cannot use unmodified kv_seq_add without compounding key norms; "
                                "provide Mode A Direct KV / kv_seq_shift_unit_gain or explicitly enable allow_approximate_redecode_on_shift",
                                MUGEN_ERR_INVALID_CONFIG);
                        }
                        // Explicit opt-in context-rebuilding fallback (`--allow-yarn-redecode-fallback`):
                        const uint32_t clear_end = (act.remaining_len > 0)
                            ? (act.remaining_src_start + act.remaining_len)
                            : (act.slot_start + act.shift_left_tokens);
                        if (!invoke_kv_seq_rm(
                                static_cast<int32_t>(act.slot_start),
                                static_cast<int32_t>(clear_end))) {
                            throw std::runtime_error("backend kv_seq_rm failed during explicit YaRN redecode fallback");
                        }
                        if (act.remaining_len > 0) {
                            if (active_ring_tokens_.size() < act.remaining_len) {
                                throw std::runtime_error(
                                    "internal active_ring_tokens_ shorter than remaining_len during YaRN redecode");
                            }
                            std::vector<uint32_t> surviving(
                                active_ring_tokens_.begin(),
                                active_ring_tokens_.begin() +
                                    static_cast<std::ptrdiff_t>(act.remaining_len));
                            const bool shift_is_final_op =
                                compute_last_logit && is_final_chunk && (a + 1 == n_actions);
                            decode_contiguous_range(
                                surviving.data(),
                                act.remaining_len,
                                act.remaining_dst_start,
                                shift_is_final_op);
                        }
                    } else {
                        if (!invoke_kv_seq_rm(
                                static_cast<int32_t>(act.slot_start),
                                static_cast<int32_t>(act.slot_start + act.shift_left_tokens))) {
                            throw std::runtime_error("backend kv_seq_rm failed during Zone 2 eviction");
                        }
                        if (act.remaining_len > 0) {
                            callbacks_.kv_seq_add(
                                callbacks_.seq_id,
                                static_cast<int32_t>(act.remaining_src_start),
                                static_cast<int32_t>(act.remaining_src_start + act.remaining_len),
                                -static_cast<int32_t>(act.shift_left_tokens));
                        }
                    }
                } else if (act.kind == MUGEN_RING_ACTION_WRITE_SLOTS) {
                    if (local_write_cursor + act.n_tokens > chunk_len) {
                        throw std::runtime_error("internal ring write action exceeded chunk_len");
                    }
                    const uint32_t* write_ptr = tokens + cursor + local_write_cursor;
                    for (uint32_t w = 0; w < act.n_tokens; ++w) {
                        active_ring_tokens_.push_back(write_ptr[w]);
                    }
                    const bool want_logit =
                        compute_last_logit && is_final_chunk && (local_write_cursor + act.n_tokens == chunk_len);
                    decode_contiguous_range(
                        write_ptr,
                        act.n_tokens,
                        act.slot_start,
                        want_logit);

                    if (callbacks_.tap_layer_pre_rope_kv) {
                        const size_t batch_floats = static_cast<size_t>(act.n_tokens) * per_tok_elems;
                        std::vector<float> k_pre(batch_floats);
                        std::vector<float> v_buf(batch_floats);
                        for (uint16_t l = 0; l < cfg_.n_layer; ++l) {
                            if (callbacks_.tap_layer_pre_rope_kv(
                                    l,
                                    act.slot_start,
                                    act.logical_start,
                                    act.n_tokens,
                                    k_pre.data(),
                                    v_buf.data())) {
                                check_status(
                                    "mugen_tap_pre_rope",
                                    mugen_tap_pre_rope(
                                        engine_,
                                        l,
                                        act.logical_start,
                                        k_pre.data(),
                                        v_buf.data(),
                                        batch_floats));
                                tapped_any_layer_ = true;
                            }
                        }
                    }

                    local_write_cursor += act.n_tokens;
                }
            }

            for (uint32_t j = 0; j < chunk_len; ++j) {
                push_recent_query_token(tokens[cursor + j]);
            }
            cursor += chunk_len;
            byte_cursor += chunk_bytes;
        }

        if (token_utf8_lens != nullptr && byte_cursor != utf8_len) {
            throw MugenException("token_utf8_lens sum did not match utf8_len", MUGEN_ERR_INVALID_CONFIG);
        }

        return {sum_evicted, sum_shifted};
    }

    mugen_turn_plan_t prepare_turn_and_decode_prompt(
        const std::vector<uint32_t>& prompt_tokens,
        const std::vector<uint32_t>& prompt_piece_lens = {},
        const std::string& prompt_concatenated_pieces = std::string()) {
        if (prompt_tokens.empty()) {
            throw MugenException("prompt_tokens must not be empty", MUGEN_ERR_INVALID_CONFIG);
        }
        if (!prompt_piece_lens.empty() && prompt_piece_lens.size() != prompt_tokens.size()) {
            throw MugenException("prompt_piece_lens.size() != prompt_tokens.size()", MUGEN_ERR_INVALID_CONFIG);
        }
        if (prompt_tokens.size() > UINT32_MAX - kMaxQueryTailTokens - 1) {
            throw MugenException("prompt too large for stream queries", MUGEN_ERR_CAPACITY);
        }
        if (callbacks_.retain_turn_on_replay && contiguous()) {
            needs_replay_ = needs_replay_ || !turn_.tokens.empty();
            turn_ = {};
            turn_.prompt = prompt_tokens.size();
            turn_.skip = active_ring_tokens_.size();
        }
        const auto ttft_t0 = std::chrono::steady_clock::now();
        const mugen_turn_plan_t plan =
            repack_zone1(prompt_tokens.data(), static_cast<uint32_t>(prompt_tokens.size()));
        (void)ingest_streaming_tokens_with_pieces(
            prompt_tokens.data(),
            prompt_piece_lens.empty() ? nullptr : prompt_piece_lens.data(),
            prompt_tokens.size(),
            prompt_concatenated_pieces.empty() ? nullptr : prompt_concatenated_pieces.data(),
            prompt_concatenated_pieces.size(),
            true);
        const auto ttft_t1 = std::chrono::steady_clock::now();
        telemetry_.last_turn_ttft_ms =
            std::chrono::duration<double, std::milli>(ttft_t1 - ttft_t0).count();
        telemetry_.peak_rss_bytes =
            std::max(telemetry_.peak_rss_bytes, sample_process_peak_rss_bytes());
        // Keep one copy of the question plus a rolling tail of generated tokens.
        turn_.query = prompt_tokens;
        recent_query_tail_.clear();
        return plan;
    }

    StepTokenOutcome step_generated_token(
        uint32_t sampled_token,
        const std::string& raw_token_piece,
        bool allow_mid_stream_repack = true,
        bool allow_novel_identifier_trigger = true) {
        ensure_open();
        StepTokenOutcome out{};

        uint8_t should_repack = 0;
        mugen_repack_reason_t reason = MUGEN_REPACK_NONE;
        check_status(
            "mugen_observe_stream_token",
            mugen_observe_stream_token(
                engine_,
                sampled_token,
                raw_token_piece.empty() ? nullptr : raw_token_piece.data(),
                raw_token_piece.size(),
                allow_novel_identifier_trigger ? 1u : 0u,
                &should_repack,
                &reason));

        // Once the turn itself is on disk, reselecting its pages can replay
        // the same answer twice. Keep the last selection until the next turn.
        if (allow_mid_stream_repack && should_repack != 0 && !turn_.evicted) {
            auto& query = turn_.query;
            const size_t prompt_size = query.size();
            query.reserve(prompt_size + kMaxQueryTailTokens + 1);
            query.insert(query.end(), recent_query_tail_.begin(), recent_query_tail_.end());
            query.push_back(sampled_token);
            mugen_turn_plan_t plan{};
            uint8_t applied = 0;
            const auto status = mugen_prepare_zone1(engine_, query.data(), static_cast<uint32_t>(query.size()),
                                                     1, &plan, &applied);
            query.resize(prompt_size);
            check_status("mugen_prepare_zone1", status);
            ++telemetry_.think_repack_checks;
            if (applied) {
                ++telemetry_.think_repack_applied;
                apply_zone1(plan);
                out.repacked_zone1 = true;
            } else {
                ++telemetry_.think_repack_suppressed;
            }
            out.repack_reason = reason;
        }

        const auto ring_res =
            ingest_streaming_tokens(&sampled_token, 1, raw_token_piece, /*compute_last_logit=*/true);
        out.evicted_pages = ring_res.first;
        out.shifted_tokens = ring_res.second;
        return out;
    }

private:
    struct ResidentMount {
        uint64_t page_id;
        uint32_t slot_start;
        uint32_t n_tokens;
    };

    static constexpr size_t kMaxQueryTailTokens = 128;

    MugenLlamaController(
        mugen_engine_t* engine,
        const mugen_config_c_t& cfg,
        LlamaBackendCallbacks callbacks,
        std::string session_dir = std::string(),
        std::array<uint8_t, 16> weights_hash = {},
        uint64_t vocab_hash = 0)
        : engine_(engine),
          cfg_(cfg),
          callbacks_(std::move(callbacks)),
          session_dir_(std::move(session_dir)),
          weights_hash_(weights_hash),
          vocab_hash_(vocab_hash) {
        if (callbacks_.elastic_direct_borrow) {
            const mugen_status_t est = mugen_engine_set_elastic_direct(engine_, 1u);
            if (est != MUGEN_OK) {
                mugen_engine_destroy(engine_);
                engine_ = nullptr;
                throw MugenException("mugen_engine_set_elastic_direct failed", est);
            }
        }
    }

    static void validate_callbacks(const LlamaBackendCallbacks& cb) {
        if (!cb.decode_tokens_at_positions || !cb.kv_seq_rm || !cb.kv_seq_add) {
            throw MugenException(
                "LlamaBackendCallbacks requires decode_tokens_at_positions, kv_seq_rm, and kv_seq_add",
                MUGEN_ERR_NULL_PTR);
        }
        if (cb.mode_b_layout != ModeBLayout::FixedSlots &&
            (cb.tap_layer_pre_rope_kv || cb.write_kv_slots || cb.kv_seq_shift_unit_gain)) {
            throw MugenException("direct KV callbacks require fixed slots", MUGEN_ERR_INVALID_CONFIG);
        }
        if (cb.mode_b_layout == ModeBLayout::ContiguousShift && cb.backend_has_non_unit_shift_gain) {
            throw MugenException("contiguous shift requires unit gain", MUGEN_ERR_INVALID_CONFIG);
        }
        const bool can_preserve_v_with_unit_gain =
            static_cast<bool>(cb.kv_seq_shift_unit_gain) ||
            (static_cast<bool>(cb.tap_layer_pre_rope_kv) && static_cast<bool>(cb.write_kv_slots));
        if (cb.backend_has_non_unit_shift_gain &&
            !can_preserve_v_with_unit_gain &&
            !cb.allow_approximate_redecode_on_shift) {
            throw MugenException(
                "non-unit YaRN shift gain requires Mode A Direct KV, kv_seq_shift_unit_gain, or explicit allow_approximate_redecode_on_shift",
                MUGEN_ERR_INVALID_CONFIG);
        }
    }

    void ensure_open() const {
        if (engine_ == nullptr) {
            throw MugenException("MugenLlamaController is closed", MUGEN_ERR_NULL_PTR);
        }
    }

    static void check_status(const char* op, mugen_status_t st) {
        if (st != MUGEN_OK) {
            throw MugenException(op, st);
        }
    }

    bool is_resident_in_backend(uint64_t page_id, uint32_t slot_start, uint32_t n_tokens) const noexcept {
        for (const auto& rm : resident_zone1_pages_) {
            if (rm.page_id == page_id && rm.slot_start == slot_start && rm.n_tokens == n_tokens) {
                return true;
            }
        }
        return false;
    }

    std::vector<uint32_t> page_tokens(const mugen_page_mount_t& mount) const {
        uint32_t count = 0;
        check_status("mugen_get_page_tokens(count)",
                     mugen_get_page_tokens(engine_, mount.page_id, nullptr, 0, &count));
        std::vector<uint32_t> tokens(count);
        if (count > 0) {
            check_status("mugen_get_page_tokens",
                         mugen_get_page_tokens(engine_, mount.page_id, tokens.data(), count, &count));
            tokens.resize(std::min(count, mount.n_tokens));
        }
        return tokens;
    }

    bool contiguous() const noexcept {
        return callbacks_.mode_b_layout != ModeBLayout::FixedSlots;
    }

    uint32_t effective_contiguous_ring_cap() const noexcept {
        if (!contiguous() || !callbacks_.elastic_direct_borrow) {
            return cfg_.w_ring;
        }
        const uint32_t used_prefix = static_cast<uint32_t>(pinned_.size() + recalled_.size());
        const uint32_t total = total_physical_window();
        return (used_prefix < total) ? std::max(cfg_.w_ring, total - used_prefix) : cfg_.w_ring;
    }

    void rebuild_sequence(bool compute_last_logit) {
        // Two-stage LCP delta replay (#80, F-W28, F-W29):
        // 1. Attempt partial suffix truncation `kv_seq_rm(seq_id, lcp, -1)` to skip re-evaluating
        //    unchanged Zone 0 + Zone 1 prefix tokens `[0..lcp)`.
        // 2. If `lcp == 0` or a recurrent/SSM backend rejects partial truncation (`p0 > 0` returns false),
        //    transparently fall back to full sequence reset `kv_seq_rm(seq_id, 0, -1)` + full replay.
        try {
            needs_replay_ = true;
            const auto start = static_cast<uint32_t>(pinned_.size() + recalled_.size());
            trim_retained_turn(
                start,
                start + static_cast<uint32_t>(turn_.tokens.size()),
                active_ring_tokens_.size());
            std::vector<uint32_t> live(pinned_);
            live.insert(live.end(), recalled_.begin(), recalled_.end());
            live.insert(live.end(), turn_.tokens.begin(), turn_.tokens.end());
            live.insert(live.end(), active_ring_tokens_.begin(), active_ring_tokens_.end());

            size_t lcp = 0;
            const size_t min_n = std::min(live_contiguous_mirror_.size(), live.size());
            while (lcp < min_n && live_contiguous_mirror_[lcp] == live[lcp]) {
                ++lcp;
            }
            if (compute_last_logit && lcp == live.size() && !live.empty()) {
                lcp = live.size() - 1;
            }

            bool replayed_delta = false;
            if (lcp > 0 && lcp <= live_contiguous_mirror_.size()) {
                bool partial_ok = true;
                if (lcp < live_contiguous_mirror_.size()) {
                    partial_ok = invoke_kv_seq_rm(
                        static_cast<int32_t>(lcp),
                        -1);
                }
                if (partial_ok) {
                    lcp_saved_tokens_ += static_cast<uint64_t>(lcp);
                    const auto delta_len = static_cast<uint32_t>(live.size() - lcp);
                    if (delta_len > 0u) {
                        decode_contiguous_range(
                            live.data() + lcp,
                            delta_len,
                            static_cast<uint32_t>(lcp),
                            compute_last_logit);
                    }
                    replayed_delta = true;
                }
            }

            if (!replayed_delta) {
                if (!invoke_kv_seq_rm(0, -1)) {
                    throw std::runtime_error("backend failed to reset sequence");
                }
                if (!live.empty()) {
                    decode_contiguous_range(
                        live.data(),
                        static_cast<uint32_t>(live.size()),
                        0,
                        compute_last_logit);
                }
            }

            live_contiguous_mirror_ = std::move(live);
            needs_replay_ = false;
        } catch (...) {
            close();
            throw;
        }
    }

    // Shift only the KV intervals actually discarded. If every evicted token
    // stays visible, even a recurrent backend can continue without replay.
    void discard_range(uint32_t first, uint32_t count, uint32_t& end) {
        if (count == 0) {
            return;
        }
        if (callbacks_.mode_b_layout == ModeBLayout::ContiguousReplay) {
            needs_replay_ = true;
        } else if (!needs_replay_) {
            if (!invoke_kv_seq_rm(first, first + count)) {
                throw std::runtime_error("backend failed to evict contiguous ring");
            }
            if (first + count < end) {
                callbacks_.kv_seq_add(callbacks_.seq_id, first + count, end, -static_cast<int32_t>(count));
            }
            const size_t s = std::min<size_t>(first, live_contiguous_mirror_.size());
            const size_t e = std::min<size_t>(static_cast<size_t>(first) + count, live_contiguous_mirror_.size());
            if (s < e) {
                live_contiguous_mirror_.erase(
                    live_contiguous_mirror_.begin() + static_cast<std::ptrdiff_t>(s),
                    live_contiguous_mirror_.begin() + static_cast<std::ptrdiff_t>(e));
            }
        }
        end -= count;
    }

    void retain_evicted_turn(uint32_t start, size_t drop, size_t next_ring_size) {
        uint32_t end = start + static_cast<uint32_t>(turn_.tokens.size() + active_ring_tokens_.size());
        if (turn_.prompt == 0) {
            discard_range(start, static_cast<uint32_t>(drop), end);
            return;
        }
        const size_t skip = std::min(drop, turn_.skip);
        discard_range(start, static_cast<uint32_t>(skip), end);
        turn_.skip -= skip;
        if (skip < drop) {
            ++telemetry_.retained_turn_zero_copy_hits;
        }
        turn_.evicted = turn_.evicted || skip < drop;
        auto& saved = turn_.tokens;
        saved.insert(
            saved.end(),
            active_ring_tokens_.begin() + static_cast<std::ptrdiff_t>(skip),
            active_ring_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
        trim_retained_turn(start, end, next_ring_size);
    }

    void trim_retained_turn(uint32_t start, uint32_t end, size_t next_ring_size) {
        // No selected page is displaced. Unused Zone 1 slots can keep an
        // entire evicted page in place without any KV operation.
        const size_t capacity = callbacks_.elastic_direct_borrow
            ? ((static_cast<size_t>(total_physical_window()) > static_cast<size_t>(start) + next_ring_size)
                   ? (static_cast<size_t>(total_physical_window()) - static_cast<size_t>(start) - next_ring_size)
                   : 0u)
            : (static_cast<size_t>(cfg_.w_pin + cfg_.w_swap) - static_cast<size_t>(start));
        auto& saved = turn_.tokens;
        if (saved.size() <= capacity) {
            return;
        }
        // Keep both chat boundaries when the prompt spans multiple evictions.
        // Only trim prompt tokens already evicted, never the live ring suffix.
        const size_t prompt_budget = (capacity + 1) / 2;
        const size_t saved_prompt = std::min(turn_.prompt, saved.size());
        if (saved_prompt > prompt_budget) {
            const size_t trim = std::min(saved_prompt - prompt_budget, saved.size() - capacity);
            const auto middle = saved.begin() + prompt_budget / 2;
            discard_range(start + prompt_budget / 2, trim, end);
            saved.erase(middle, middle + trim);
            turn_.prompt -= trim;
        }
        if (saved.size() > capacity) {
            // Keep the start of the response beside a short prompt. Reserve
            // at most a quarter for this combined prefix unless the prompt
            // alone needs more, leaving the rest for the most recent tokens.
            const size_t prefix = std::max(turn_.prompt, capacity / 4);
            const size_t excess = saved.size() - capacity;
            discard_range(start + prefix, excess, end);
            saved.erase(saved.begin() + prefix, saved.begin() + prefix + excess);
        }
    }

    void append_contiguous(const uint32_t* tokens, uint32_t count, bool compute_last_logit) {
        const auto start = static_cast<uint32_t>(pinned_.size() + recalled_.size());
        const uint32_t ring_cap = effective_contiguous_ring_cap();
        if (active_ring_tokens_.size() >= ring_cap) {
            const size_t requested_drop =
                static_cast<size_t>(cfg_.evict_batch_pages) * static_cast<size_t>(cfg_.page_tokens);
            const size_t drop = std::min<size_t>(active_ring_tokens_.size(), requested_drop);
            const size_t next_ring = (active_ring_tokens_.size() - drop) + static_cast<size_t>(count);
            retain_evicted_turn(start, static_cast<uint32_t>(drop), next_ring);
            active_ring_tokens_.erase(
                active_ring_tokens_.begin(),
                active_ring_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
        } else if (callbacks_.elastic_direct_borrow && !turn_.tokens.empty()) {
            const uint32_t end_now =
                start + static_cast<uint32_t>(turn_.tokens.size() + active_ring_tokens_.size());
            trim_retained_turn(start, end_now, active_ring_tokens_.size() + count);
        }
        if (needs_replay_) {
            rebuild_sequence(false);
        }
        const auto pos = start + static_cast<uint32_t>(turn_.tokens.size() + active_ring_tokens_.size());
        decode_contiguous_range(tokens, count, pos, compute_last_logit);
        active_ring_tokens_.insert(active_ring_tokens_.end(), tokens, tokens + count);
        live_contiguous_mirror_.insert(live_contiguous_mirror_.end(), tokens, tokens + count);
    }

    void push_recent_query_token(uint32_t tok) {
        if (recent_query_tail_.size() >= kMaxQueryTailTokens) {
            recent_query_tail_.pop_front();
        }
        recent_query_tail_.push_back(tok);
    }

    bool invoke_kv_seq_rm(int32_t p0, int32_t p1) {
        ++telemetry_.kv_seq_rm_calls;
        return callbacks_.kv_seq_rm(callbacks_.seq_id, p0, p1);
    }

    void decode_contiguous_range(
        const uint32_t* tokens,
        uint32_t n_tokens,
        uint32_t slot_start,
        bool compute_last_logit) {
        if (n_tokens == 0) {
            return;
        }
        telemetry_.prefill_evaluated_tokens += n_tokens;
        const uint32_t batch_cap = std::max<uint32_t>(1u, callbacks_.max_decode_batch);
        uint32_t done = 0;
        std::vector<int32_t> pos_buf;

        while (done < n_tokens) {
            const uint32_t step = std::min<uint32_t>(n_tokens - done, batch_cap);
            pos_buf.resize(step);
            for (uint32_t i = 0; i < step; ++i) {
                pos_buf[i] = static_cast<int32_t>(slot_start + done + i);
            }
            const bool want_logit = compute_last_logit && (done + step == n_tokens);
            if (!callbacks_.decode_tokens_at_positions(tokens + done, pos_buf.data(), step, want_logit)) {
                throw std::runtime_error("backend decode_tokens_at_positions returned false");
            }
            done += step;
        }
    }

    mugen_engine_t* engine_ = nullptr;
    mugen_config_c_t cfg_{};
    LlamaBackendCallbacks callbacks_{};
    std::vector<ResidentMount> resident_zone1_pages_{};
    bool zone1_dirty_ = false;
    bool tapped_any_layer_ = false;
    std::deque<uint32_t> recent_query_tail_{};
    std::deque<uint32_t> active_ring_tokens_{};
    std::vector<uint32_t> pinned_{};
    std::vector<uint32_t> recalled_{};
    struct TurnReplay {
        std::vector<uint32_t> query;
        bool evicted = false;
        size_t skip = 0;
        size_t prompt = 0;
        std::vector<uint32_t> tokens;
    } turn_{};
    bool needs_replay_ = false;
    std::vector<uint32_t> live_contiguous_mirror_{};
    uint64_t lcp_saved_tokens_ = 0;
    MugenSessionTelemetry telemetry_{};
    std::string session_dir_{};
    std::array<uint8_t, 16> weights_hash_{};
    uint64_t vocab_hash_ = 0;
};

}  // namespace llamacpp
}  // namespace mugen

#endif  // MUGEN_LLAMACPP_HPP
