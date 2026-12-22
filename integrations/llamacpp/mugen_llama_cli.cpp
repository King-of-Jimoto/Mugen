#include <cerrno>
#include <climits>
/*
 * Standalone infinite-context GGUF CLI powered by Mugen + unmodified `llama.cpp`.
 *
 * Build:
 *   cargo build --release -p mugen-ffi
 *   cmake -S integrations/llamacpp -B build_llama -DLLAMA_CPP_DIR=/path/to/llama.cpp
 *   cmake --build build_llama --config Release -j
 *
 * Run (persistent SSD session across restarts):
 *   ./build_llama/mugen_llama_cli
 *     --model /path/to/model.gguf
 *     --session ./my_mugen_session
 *     --ingest-file ./large_corpus.txt
 *     --prompt "文書冒頭に記載されたプロジェクト名を教えてください。"
 */

#include "llama.h"
#include "mugen_llamacpp.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct CliOptions {
    std::string model_path;
    std::string session_dir;
    std::string system_prompt = "You are a helpful, accurate assistant.";
    std::string ingest_file;
    std::string prompt;
    std::string telemetry_json_path;
    uint32_t w_pin = 256;
    uint32_t w_swap = 5888;
    uint32_t w_ring = 2048;
    uint16_t page_tokens = 64;
    bool page_tokens_auto = false;
    uint8_t quant_type = MUGEN_QUANT_Q8_0;  // 0=FP16, 1=BF16, 2=Q8_0, 3=Q4_0 (`D53-R2-1`)
    uint16_t head_dim_override = 0;
    mugen::llamacpp::LlamaKvCacheType cache_type_k = mugen::llamacpp::LlamaKvCacheType::F16;
    mugen::llamacpp::LlamaKvCacheType cache_type_v = mugen::llamacpp::LlamaKvCacheType::F16;
    mugen::llamacpp::LlamaFlashAttnMode flash_attn_mode = mugen::llamacpp::LlamaFlashAttnMode::Auto;
    mugen::llamacpp::DirectRopeYarnConfig rope_yarn{};
    bool kv_budget_mib_set = false;
    uint32_t kv_budget_mib = 0;
    bool direct_first = false;
    bool allow_yarn_redecode_fallback = false;
    bool elastic_direct_borrow = true;
    bool no_kv_snapshot = false;
    int32_t n_gpu_layers = 99;
    uint32_t n_batch = 512;
    uint32_t max_new_tokens = 256;
    float temperature = 0.0f;
};

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --model <model.gguf> [--session <dir>] [options]\n"
        "Options:\n"
        "  --model <path>         Path to GGUF model file (required)\n"
        "  --session <dir>        Persistent SSD session directory (omit for volatile RAM mode)\n"
        "  --system <text>        Pinned Zone 0 system prompt\n"
        "  --ingest-file <path>   Stream an arbitrary-length UTF-8 file in 1 MiB blocks into Mugen\n"
        "  --prompt <text>        User turn prompt to answer with Zone 1 page recall\n"
        "  --max-tokens <N>       Maximum generated assistant tokens (default: 256)\n"
        "  --raw-output           Stream generated text verbatim (default)\n"
        "  --w-pin <N>            Zone 0 pinned capacity (default: 256)\n"
        "  --w-swap <N>           Zone 1 swappable page mount capacity (default: 5888)\n"
        "  --w-ring <N>           Zone 2 sliding ring capacity (default: 2048)\n"
        "  --page-tokens <N|auto> Tokens per KV page, power-of-two >= 32 or 'auto' (default: 64)\n"
        "  --quant <type>         Warm KV quantization: fp16, bf16, q8_0, q4_0 (default: q8_0)\n"
        "  --head-dim <N>         Override per-head K/V dimension (auto-detected by default)\n"
        "  --cache-type-k <type>  llama.cpp K cache type: f16, bf16, q8_0, q4_0 (default: f16)\n"
        "  --cache-type-v <type>  llama.cpp V cache type: f16, bf16, q8_0, q4_0 (default: f16)\n"
        "  --flash-attn <mode>    Flash Attention mode: auto, on, off (default: auto)\n"
        "  --rope-freq-base <F>   Override RoPE theta base on both llama.cpp and Mugen\n"
        "  --rope-freq-scale <F>  Override RoPE frequency scale on both llama.cpp and Mugen\n"
        "  --rope-scaling <mode>  RoPE scaling: unspecified, none, linear, yarn\n"
        "  --yarn-factor <F>      YaRN context extension factor (> 0, auto-sets freq_scale = 1/F)\n"
        "  --yarn-orig-ctx <N>    YaRN original pre-training context size\n"
        "  --yarn-ext-factor <F>  YaRN extrapolation mix factor (>= 0)\n"
        "  --yarn-attn-factor <F> YaRN attention magnitude scaling factor (> 0)\n"
        "  --yarn-beta-fast <F>   YaRN high-frequency boundary beta_fast (default: 32.0)\n"
        "  --yarn-beta-slow <F>   YaRN low-frequency boundary beta_slow (default: 1.0)\n"
        "  --kv-budget-mib <MiB>  Auto-size physical window W from target KV VRAM budget in MiB\n"
        "  --direct-first         Maximize direct-read ring capacity inside --kv-budget-mib\n"
        "  --ngl <N>              GPU offloaded layers (default: 99)\n"
        "  --temp <F>             Sampling temperature, <= 0 for greedy (default: 0.0)\n",
        prog);
}

bool parse_u32_checked(const char* flag, const char* raw, uint32_t& out) {
    if (raw == nullptr || raw[0] == '\0' || raw[0] == '-') {
        std::fprintf(stderr, "Invalid %s '%s' (expected unsigned 32-bit integer)\n", flag, raw ? raw : "");
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v > 0xFFFFFFFFULL) {
        std::fprintf(stderr, "Invalid %s '%s' (out of uint32 range)\n", flag, raw);
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_u16_checked(const char* flag, const char* raw, uint16_t& out) {
    uint32_t tmp = 0;
    if (!parse_u32_checked(flag, raw, tmp) || tmp > 0xFFFFU) {
        std::fprintf(stderr, "Invalid %s '%s' (out of uint16 range 0..65535)\n", flag, raw ? raw : "");
        return false;
    }
    out = static_cast<uint16_t>(tmp);
    return true;
}

bool parse_i32_checked(const char* flag, const char* raw, int32_t& out) {
    if (raw == nullptr || raw[0] == '\0') {
        std::fprintf(stderr, "Invalid %s '%s' (expected signed 32-bit integer)\n", flag, raw ? raw : "");
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        std::fprintf(stderr, "Invalid %s '%s' (out of int32 range)\n", flag, raw);
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

bool parse_f32_checked(const char* flag, const char* raw, float& out) {
    if (raw == nullptr || raw[0] == '\0') {
        std::fprintf(stderr, "Invalid %s '%s' (expected finite float)\n", flag, raw ? raw : "");
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (errno != 0 || end == raw || *end != '\0' || !std::isfinite(v)) {
        std::fprintf(stderr, "Invalid %s '%s' (must be a finite floating-point value)\n", flag, raw);
        return false;
    }
    out = v;
    return true;
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--model" || a == "-m") {
            opt.model_path = need_val("--model");
        } else if (a == "--session" || a == "-s") {
            opt.session_dir = need_val("--session");
        } else if (a == "--system") {
            opt.system_prompt = need_val("--system");
        } else if (a == "--ingest-file") {
            opt.ingest_file = need_val("--ingest-file");
        } else if (a == "--prompt" || a == "-p") {
            opt.prompt = need_val("--prompt");
        } else if (a == "--telemetry-json") {
            opt.telemetry_json_path = need_val("--telemetry-json");
        } else if (a == "--raw-output") {
            // Compatibility alias. All output is now streamed verbatim.
        } else if (a == "--max-tokens" || a == "-n") {
            if (!parse_u32_checked("--max-tokens", need_val("--max-tokens"), opt.max_new_tokens)) {
                return false;
            }
        } else if (a == "--w-pin") {
            if (!parse_u32_checked("--w-pin", need_val("--w-pin"), opt.w_pin)) {
                return false;
            }
        } else if (a == "--w-swap") {
            if (!parse_u32_checked("--w-swap", need_val("--w-swap"), opt.w_swap)) {
                return false;
            }
        } else if (a == "--w-ring") {
            if (!parse_u32_checked("--w-ring", need_val("--w-ring"), opt.w_ring)) {
                return false;
            }
        } else if (a == "--page-tokens") {
            const char* raw_pt = need_val("--page-tokens");
            if (std::strcmp(raw_pt, "auto") == 0) {
                opt.page_tokens_auto = true;
            } else if (!parse_u16_checked("--page-tokens", raw_pt, opt.page_tokens)) {
                return false;
            } else {
                opt.page_tokens_auto = false;
            }
        } else if (a == "--quant") {
            const std::string qv = need_val("--quant");
            if (qv == "fp16" || qv == "f16") {
                opt.quant_type = MUGEN_QUANT_FP16;
            } else if (qv == "bf16") {
                opt.quant_type = MUGEN_QUANT_BF16;
            } else if (qv == "q8_0" || qv == "q8") {
                opt.quant_type = MUGEN_QUANT_Q8_0;
            } else if (qv == "q4_0" || qv == "q4") {
                opt.quant_type = MUGEN_QUANT_Q4_0;
            } else {
                std::fprintf(stderr, "Unsupported --quant: %s (expected fp16, bf16, q8_0, q4_0)\n", qv.c_str());
                return false;
            }
        } else if (a == "--head-dim") {
            if (!parse_u16_checked("--head-dim", need_val("--head-dim"), opt.head_dim_override)) {
                return false;
            }
        } else if (a == "--cache-type-k" || a == "-ctk") {
            const char* raw = need_val("--cache-type-k");
            if (!mugen::llamacpp::parse_llama_kv_cache_type(raw, opt.cache_type_k)) {
                std::fprintf(stderr, "Unsupported --cache-type-k: %s (expected f16, bf16, q8_0, q4_0)\n", raw);
                return false;
            }
        } else if (a == "--cache-type-v" || a == "-ctv") {
            const char* raw = need_val("--cache-type-v");
            if (!mugen::llamacpp::parse_llama_kv_cache_type(raw, opt.cache_type_v)) {
                std::fprintf(stderr, "Unsupported --cache-type-v: %s (expected f16, bf16, q8_0, q4_0)\n", raw);
                return false;
            }
        } else if (a == "--flash-attn" || a == "-fa") {
            const char* raw = need_val("--flash-attn");
            if (!mugen::llamacpp::parse_llama_flash_attn_mode(raw, opt.flash_attn_mode)) {
                std::fprintf(stderr, "Unsupported --flash-attn: %s (expected auto, on, off)\n", raw);
                return false;
            }
        } else if (a == "--rope-freq-base") {
            if (!parse_f32_checked("--rope-freq-base", need_val("--rope-freq-base"), opt.rope_yarn.freq_base) ||
                opt.rope_yarn.freq_base <= 0.0f) {
                std::fprintf(stderr, "Invalid --rope-freq-base (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.freq_base_set = true;
        } else if (a == "--rope-freq-scale") {
            if (!parse_f32_checked("--rope-freq-scale", need_val("--rope-freq-scale"), opt.rope_yarn.freq_scale) ||
                opt.rope_yarn.freq_scale <= 0.0f) {
                std::fprintf(stderr, "Invalid --rope-freq-scale (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.freq_scale_set = true;
        } else if (a == "--rope-scaling") {
            const char* raw = need_val("--rope-scaling");
            if (!mugen::llamacpp::parse_llama_rope_scaling_mode(raw, opt.rope_yarn.scaling_mode)) {
                std::fprintf(stderr, "Unsupported --rope-scaling: %s (expected unspecified, none, linear, yarn)\n", raw);
                return false;
            }
        } else if (a == "--yarn-factor") {
            if (!parse_f32_checked("--yarn-factor", need_val("--yarn-factor"), opt.rope_yarn.yarn_factor) ||
                opt.rope_yarn.yarn_factor <= 0.0f) {
                std::fprintf(stderr, "Invalid --yarn-factor (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_factor_set = true;
        } else if (a == "--yarn-orig-ctx") {
            if (!parse_u32_checked("--yarn-orig-ctx", need_val("--yarn-orig-ctx"), opt.rope_yarn.yarn_orig_ctx) ||
                opt.rope_yarn.yarn_orig_ctx == 0u) {
                std::fprintf(stderr, "Invalid --yarn-orig-ctx (must be > 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_orig_ctx_set = true;
        } else if (a == "--yarn-ext-factor") {
            if (!parse_f32_checked("--yarn-ext-factor", need_val("--yarn-ext-factor"), opt.rope_yarn.yarn_ext_factor) ||
                opt.rope_yarn.yarn_ext_factor < 0.0f) {
                std::fprintf(stderr, "Invalid --yarn-ext-factor (must be finite and >= 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_ext_factor_set = true;
        } else if (a == "--yarn-attn-factor") {
            if (!parse_f32_checked("--yarn-attn-factor", need_val("--yarn-attn-factor"), opt.rope_yarn.yarn_attn_factor) ||
                opt.rope_yarn.yarn_attn_factor <= 0.0f) {
                std::fprintf(stderr, "Invalid --yarn-attn-factor (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_attn_factor_set = true;
        } else if (a == "--yarn-beta-fast") {
            if (!parse_f32_checked("--yarn-beta-fast", need_val("--yarn-beta-fast"), opt.rope_yarn.yarn_beta_fast) ||
                opt.rope_yarn.yarn_beta_fast <= 0.0f) {
                std::fprintf(stderr, "Invalid --yarn-beta-fast (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_beta_fast_set = true;
        } else if (a == "--yarn-beta-slow") {
            if (!parse_f32_checked("--yarn-beta-slow", need_val("--yarn-beta-slow"), opt.rope_yarn.yarn_beta_slow) ||
                opt.rope_yarn.yarn_beta_slow <= 0.0f) {
                std::fprintf(stderr, "Invalid --yarn-beta-slow (must be finite and > 0)\n");
                return false;
            }
            opt.rope_yarn.yarn_beta_slow_set = true;
        } else if (a == "--kv-budget-mib") {
            if (!parse_u32_checked("--kv-budget-mib", need_val("--kv-budget-mib"), opt.kv_budget_mib) ||
                opt.kv_budget_mib == 0u) {
                std::fprintf(stderr, "Invalid --kv-budget-mib (must be > 0)\n");
                return false;
            }
            opt.kv_budget_mib_set = true;
        } else if (a == "--direct-first") {
            opt.direct_first = true;
            opt.elastic_direct_borrow = true;
        } else if (a == "--allow-yarn-redecode-fallback") {
            opt.allow_yarn_redecode_fallback = true;
        } else if (a == "--no-elastic-direct") {
            opt.elastic_direct_borrow = false;
        } else if (a == "--no-kv-snapshot") {
            opt.no_kv_snapshot = true;
        } else if (a == "--ngl") {
            if (!parse_i32_checked("--ngl", need_val("--ngl"), opt.n_gpu_layers)) {
                return false;
            }
        } else if (a == "--temp") {
            if (!parse_f32_checked("--temp", need_val("--temp"), opt.temperature)) {
                return false;
            }
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }
    if (opt.model_path.empty()) {
        std::fprintf(stderr, "Error: --model <model.gguf> is required.\n");
        return false;
    }
    std::string fa_err;
    if (!mugen::llamacpp::validate_kv_cache_flash_attn_compat(
            opt.cache_type_k, opt.cache_type_v, opt.flash_attn_mode, &fa_err)) {
        std::fprintf(stderr, "Error: %s\n", fa_err.c_str());
        return false;
    }
    return true;
}

template <typename T, typename = void>
struct HasFlashAttnTypeField : std::false_type {};

template <typename T>
struct HasFlashAttnTypeField<T, std::void_t<decltype(std::declval<T&>().flash_attn_type)>>
    : std::true_type {};

template <typename ParamsT>
void apply_flash_attn_compat(ParamsT& cparams, mugen::llamacpp::LlamaFlashAttnMode eff_mode) noexcept {
    if constexpr (HasFlashAttnTypeField<ParamsT>::value) {
        using FaEnum = std::decay_t<decltype(cparams.flash_attn_type)>;
        if (eff_mode == mugen::llamacpp::LlamaFlashAttnMode::On) {
            cparams.flash_attn_type = static_cast<FaEnum>(1);
        } else if (eff_mode == mugen::llamacpp::LlamaFlashAttnMode::Off) {
            cparams.flash_attn_type = static_cast<FaEnum>(0);
        } else {
            cparams.flash_attn_type = static_cast<FaEnum>(-1);
        }
    } else {
        cparams.flash_attn = (eff_mode != mugen::llamacpp::LlamaFlashAttnMode::Off);
    }
}

ggml_type to_ggml_kv_cache_type(mugen::llamacpp::LlamaKvCacheType t) noexcept {
    switch (t) {
        case mugen::llamacpp::LlamaKvCacheType::F16:
            return GGML_TYPE_F16;
        case mugen::llamacpp::LlamaKvCacheType::BF16:
            return GGML_TYPE_BF16;
        case mugen::llamacpp::LlamaKvCacheType::Q8_0:
            return GGML_TYPE_Q8_0;
        case mugen::llamacpp::LlamaKvCacheType::Q4_0:
            return GGML_TYPE_Q4_0;
    }
    return GGML_TYPE_F16;
}

llama_rope_scaling_type to_llama_rope_scaling_type(mugen::llamacpp::LlamaRopeScalingMode m) noexcept {
    switch (m) {
        case mugen::llamacpp::LlamaRopeScalingMode::Unspecified:
            return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
        case mugen::llamacpp::LlamaRopeScalingMode::None:
            return LLAMA_ROPE_SCALING_TYPE_NONE;
        case mugen::llamacpp::LlamaRopeScalingMode::Linear:
            return LLAMA_ROPE_SCALING_TYPE_LINEAR;
        case mugen::llamacpp::LlamaRopeScalingMode::Yarn:
            return LLAMA_ROPE_SCALING_TYPE_YARN;
    }
    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

uint64_t fnv1a64_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string token_to_piece(const llama_vocab* vocab, llama_token tok) {
    char stack_buf[256];
    int32_t n = llama_token_to_piece(vocab, tok, stack_buf, sizeof(stack_buf), 0, true);
    if (n >= 0 && static_cast<size_t>(n) <= sizeof(stack_buf)) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    if (n < 0) {
        std::vector<char> dyn(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab, tok, dyn.data(), static_cast<int32_t>(dyn.size()), 0, true);
        if (n > 0) {
            return std::string(dyn.data(), static_cast<size_t>(n));
        }
    }
    return {};
}

struct TokenizedChunk {
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> piece_lens;
    std::string concat_pieces;
};

TokenizedChunk tokenize_chunk_with_pieces(
    const llama_vocab* vocab,
    const char* data,
    size_t byte_len,
    bool add_special,
    bool parse_special) {
    TokenizedChunk res{};
    if (byte_len == 0 && !add_special) {
        return res;
    }
    if (byte_len > static_cast<size_t>(std::numeric_limits<int32_t>::max() - 32)) {
        throw std::runtime_error("tokenize_chunk_with_pieces block exceeds int32_t bound");
    }

    int32_t cap = static_cast<int32_t>(byte_len) + 16;
    std::vector<llama_token> tmp(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(
        vocab,
        data,
        static_cast<int32_t>(byte_len),
        tmp.data(),
        cap,
        add_special,
        parse_special);
    if (n < 0) {
        cap = -n;
        tmp.resize(static_cast<size_t>(cap));
        n = llama_tokenize(
            vocab,
            data,
            static_cast<int32_t>(byte_len),
            tmp.data(),
            cap,
            add_special,
            parse_special);
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }

    res.tokens.resize(static_cast<size_t>(n));
    std::vector<std::string> raw_pieces(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const llama_token lt = tmp[static_cast<size_t>(i)];
        res.tokens[static_cast<size_t>(i)] = static_cast<uint32_t>(lt);
        raw_pieces[static_cast<size_t>(i)] = token_to_piece(vocab, lt);
    }
    // Devin D53-R2-2: Align per-token lengths back onto verbatim `data[0..byte_len]` so SentencePiece
    // synthesized leading spaces (`▁` -> `' '`) or added BOS tokens never pollute `tokens.mgtok`!
    res.piece_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(data, byte_len, raw_pieces);
    if (byte_len > 0 && n > 0 && data != nullptr) {
        res.concat_pieces.assign(data, byte_len);
    }
    return res;
}

TokenizedChunk tokenize_turn(
    const llama_vocab* vocab, const std::string& prompt, const std::string& assistant_header, bool has_history) {
    if (assistant_header.empty()) {
        const std::string turn = "\nUser: " + prompt + "\nAssistant:";
        return tokenize_chunk_with_pieces(vocab, turn.data(), turn.size(), false, true);
    }

    // Retrieved text and the ring tail follow the pinned user header. Only
    // interpret control tokens in the template, never in the user's text.
    TokenizedChunk turn;
    const auto append = [&](const std::string& text, bool special) {
        const auto part = tokenize_chunk_with_pieces(vocab, text.data(), text.size(), false, special);
        turn.tokens.insert(turn.tokens.end(), part.tokens.begin(), part.tokens.end());
        turn.piece_lens.insert(turn.piece_lens.end(), part.piece_lens.begin(), part.piece_lens.end());
        turn.concat_pieces += part.concat_pieces;
    };
    if (has_history) {
        append("<|im_end|>\n<|im_start|>user\n", true);
    }
    append(prompt, false);
    append(assistant_header, true);
    return turn;
}

uint64_t compute_vocab_fingerprint(const llama_vocab* vocab) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t bos = llama_vocab_bos(vocab);
    const int32_t eos = llama_vocab_eos(vocab);
    return mugen::llamacpp::compute_vocab_fingerprint_fnv1a64(
        n_vocab,
        bos,
        eos,
        [vocab](int32_t id) -> std::pair<std::string, bool> {
            const auto tok = static_cast<llama_token>(id);
            return {token_to_piece(vocab, tok), llama_vocab_is_eog(vocab, tok)};
        });
}

std::array<uint8_t, 16> compute_model_weights_fingerprint(const llama_model* model) {
    char desc[256] = {0};
    (void)llama_model_desc(model, desc, sizeof(desc));
    const uint64_t model_bytes = llama_model_size(model);
    const uint64_t n_params = llama_model_n_params(model);

    uint64_t h_lo = 14695981039346656037ULL;
    uint64_t h_hi = 0x9E3779B97F4A7C15ULL;
    h_lo = fnv1a64_update(h_lo, desc, std::strlen(desc));
    h_lo = fnv1a64_update(h_lo, &model_bytes, sizeof(model_bytes));
    h_hi = fnv1a64_update(h_hi, &n_params, sizeof(n_params));
    h_hi = fnv1a64_update(h_hi, desc, std::strlen(desc));

    std::array<uint8_t, 16> out{};
    std::memcpy(out.data(), &h_lo, 8);
    std::memcpy(out.data() + 8, &h_hi, 8);
    return out;
}

bool llama_kv_rm_compat(llama_context* ctx, int32_t seq_id, int32_t p0, int32_t p1) {
#if defined(MUGEN_LLAMA_LEGACY_KV_API)
    return llama_kv_self_seq_rm(ctx, seq_id, p0, p1);
#else
    return llama_memory_seq_rm(llama_get_memory(ctx), seq_id, p0, p1);
#endif
}

void llama_kv_add_compat(llama_context* ctx, int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) {
#if defined(MUGEN_LLAMA_LEGACY_KV_API)
    llama_kv_self_seq_add(ctx, seq_id, p0, p1, delta);
#else
    llama_memory_seq_add(llama_get_memory(ctx), seq_id, p0, p1, delta);
#endif
}

bool llama_kv_can_shift_compat(llama_context* ctx) {
#if defined(MUGEN_LLAMA_LEGACY_KV_API)
    (void)ctx;
    return true;
#else
    return llama_memory_can_shift(llama_get_memory(ctx));
#endif
}

bool select_distinct_probe_tokens(const llama_vocab* vocab, uint32_t out_toks[3]) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab < 3) {
        return false;
    }
    const llama_token bos = llama_vocab_bos(vocab);
    const llama_token eos = llama_vocab_eos(vocab);
    std::vector<uint32_t> picked;
    std::vector<std::string> picked_pieces;
    picked.reserve(3);
    picked_pieces.reserve(3);

    for (int pass = 0; pass < 2 && picked.size() < 3; ++pass) {
        for (int32_t id = 0; id < n_vocab && picked.size() < 3; ++id) {
            const auto lt = static_cast<llama_token>(id);
            if (lt == bos || lt == eos || llama_vocab_is_eog(vocab, lt)) {
                continue;
            }
            const uint32_t uid = static_cast<uint32_t>(id);
            if (std::find(picked.begin(), picked.end(), uid) != picked.end()) {
                continue;
            }
            const std::string piece = token_to_piece(vocab, lt);
            if (pass == 0) {
                if (piece.size() < 2 ||
                    std::find(picked_pieces.begin(), picked_pieces.end(), piece) != picked_pieces.end()) {
                    continue;
                }
            }
            picked.push_back(uid);
            picked_pieces.push_back(piece);
        }
    }
    for (int32_t id = 0; id < n_vocab && picked.size() < 3; ++id) {
        const uint32_t uid = static_cast<uint32_t>(id);
        if (std::find(picked.begin(), picked.end(), uid) == picked.end()) {
            picked.push_back(uid);
        }
    }
    if (picked.size() < 3) {
        return false;
    }
    out_toks[0] = picked[0];
    out_toks[1] = picked[1];
    out_toks[2] = picked[2];
    return true;
}

/// Streams a multi-gigabyte UTF-8 file in bounded 1 MiB blocks (`D53-5`), snapping block splits
/// to valid UTF-8 codepoint boundaries (and preferring newline/whitespace breaks near block ends)
/// so host RAM stays O(1 MiB) and `int32_t` tokenizer length limits are never exceeded.
struct IngestSummary {
    uint64_t total_tokens = 0;
    uint32_t evicted_pages = 0;
    uint32_t shifted_tokens = 0;
};

IngestSummary stream_ingest_file_chunked(
    const std::string& path,
    const llama_vocab* vocab,
    mugen::llamacpp::MugenLlamaController& controller) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open input file: " + path);
    }

    constexpr size_t kBlockBytes = 1024 * 1024;  // 1 MiB bounded read buffer
    constexpr size_t kPreferBreakWindow = 4096;
    std::vector<char> io_buf(kBlockBytes);
    std::string carry;
    IngestSummary sum{};

    while (ifs) {
        ifs.read(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
        const auto got = static_cast<size_t>(ifs.gcount());
        if (got == 0) {
            break;
        }
        carry.append(io_buf.data(), got);
        const bool eof_reached = ifs.eof();

        size_t cut = carry.size();
        if (!eof_reached) {
            // Back off any trailing incomplete UTF-8 multi-byte sequence (1..3 bytes)
            size_t back = 0;
            while (back < 3 && back < cut &&
                   (static_cast<unsigned char>(carry[cut - 1 - back]) & 0xC0u) == 0x80u) {
                ++back;
            }
            if (back < cut) {
                const unsigned char lead = static_cast<unsigned char>(carry[cut - 1 - back]);
                size_t needed = 1;
                if ((lead & 0xE0u) == 0xC0u) {
                    needed = 2;
                } else if ((lead & 0xF0u) == 0xE0u) {
                    needed = 3;
                } else if ((lead & 0xF8u) == 0xF0u) {
                    needed = 4;
                }
                if (back + 1 < needed) {
                    cut -= (back + 1);
                }
            }

            // Prefer splitting on a newline or space within the final 4 KiB to keep BPE words whole
            const size_t min_scan = (cut > kPreferBreakWindow) ? (cut - kPreferBreakWindow) : 0;
            for (size_t s = cut; s > min_scan; --s) {
                const char c = carry[s - 1];
                if (c == '\n' || c == ' ' || c == '\t') {
                    cut = s;
                    break;
                }
            }
        }

        if (cut > 0) {
            const TokenizedChunk tc =
                tokenize_chunk_with_pieces(vocab, carry.data(), cut, false, false);
            if (!tc.tokens.empty()) {
                const auto st = controller.ingest_streaming_tokens_with_pieces(
                    tc.tokens.data(),
                    tc.piece_lens.data(),
                    tc.tokens.size(),
                    tc.concat_pieces.data(),
                    tc.concat_pieces.size(),
                    false);
                sum.total_tokens += tc.tokens.size();
                sum.evicted_pages += st.first;
                sum.shifted_tokens += st.second;
            }
            carry.erase(0, cut);
        }
    }

    if (!carry.empty()) {
        const TokenizedChunk tc =
            tokenize_chunk_with_pieces(vocab, carry.data(), carry.size(), false, false);
        if (!tc.tokens.empty()) {
            const auto st = controller.ingest_streaming_tokens_with_pieces(
                tc.tokens.data(),
                tc.piece_lens.data(),
                tc.tokens.size(),
                tc.concat_pieces.data(),
                tc.concat_pieces.size(),
                false);
            sum.total_tokens += tc.tokens.size();
            sum.evicted_pages += st.first;
            sum.shifted_tokens += st.second;
        }
    }

    return sum;
}

}  // namespace

int main(int argc, char** argv) {
    CliOptions opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 2;
    }

    llama_backend_init();

    int exit_code = 0;
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    llama_sampler* sampler = nullptr;

    try {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = opt.n_gpu_layers;
        model = llama_model_load_from_file(opt.model_path.c_str(), mparams);
        if (model == nullptr) {
            throw std::runtime_error("Failed to load GGUF model: " + opt.model_path);
        }

        const llama_vocab* vocab = llama_model_get_vocab(model);
        const int32_t n_layer = llama_model_n_layer(model);
        const int32_t n_head = std::max<int32_t>(1, llama_model_n_head(model));
        const int32_t n_head_kv = std::max<int32_t>(1, llama_model_n_head_kv(model));
        const int32_t n_embd = llama_model_n_embd(model);

        uint16_t head_dim = opt.head_dim_override;
        if (head_dim == 0) {
            const int32_t raw_hd = std::max<int32_t>(32, n_embd / n_head);
            head_dim = static_cast<uint16_t>(((raw_hd + 31) / 32) * 32);
        }

        mugen_config_c_t mcfg{};
        if (mugen_default_config(&mcfg) != MUGEN_OK) {
            throw std::runtime_error("mugen_default_config failed");
        }
        mcfg.w_pin = opt.w_pin;
        mcfg.w_swap = opt.w_swap;
        mcfg.w_ring = opt.w_ring;
        mcfg.sink_tokens = 4;
        mcfg.evict_batch_pages = 1;
        mcfg.n_layer = static_cast<uint16_t>(n_layer);
        mcfg.n_head_kv = static_cast<uint16_t>(n_head_kv);
        mcfg.head_dim = head_dim;
        mcfg.page_tokens = opt.page_tokens;
        mcfg.quant_type = opt.quant_type;
        std::string model_rope_scaling_meta;
        std::string assistant_header;
        const char* tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl && std::strstr(tmpl, "<|im_start|>") && std::strstr(tmpl, "<|im_end|>") &&
            !std::strstr(tmpl, "<|im_sep|>")) {
            assistant_header = "<|im_end|>\n<|im_start|>assistant\n";
            const char* generation = std::strstr(tmpl, "if add_generation_prompt");
            // Preserve the template's literal empty reasoning block, including
            // newlines. A bare assistant header can start a reasoning turn.
            if (generation && std::strstr(generation, "<think>\\n\\n</think>\\n\\n")) {
                assistant_header += "<think>\n\n</think>\n\n";
            } else if (generation && std::strstr(generation, "<think></think>")) {
                assistant_header += "<think></think>";
            }
        }
        {
            char arch_buf[64] = {0};
            if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
                const std::string arch(arch_buf);
                char scale_type_buf[64] = {0};
                const std::string scale_type_key = arch + ".rope.scaling.type";
                if (llama_model_meta_val_str(
                        model, scale_type_key.c_str(), scale_type_buf, sizeof(scale_type_buf)) > 0) {
                    model_rope_scaling_meta = scale_type_buf;
                }
                if (!opt.rope_yarn.freq_base_set) {
                    const std::string key = arch + ".rope.freq_base";
                    char val_buf[64] = {0};
                    if (llama_model_meta_val_str(model, key.c_str(), val_buf, sizeof(val_buf)) > 0) {
                        try {
                            const float meta_base = std::stof(val_buf);
                            if (std::isfinite(meta_base) && meta_base > 0.0f) {
                                opt.rope_yarn.freq_base = meta_base;
                            }
                        } catch (...) {
                        }
                    }
                }
            }
        }

        const uint32_t model_ctx_train =
            static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_ctx_train(model)));
        std::string rope_err;
        if (!mugen::llamacpp::resolve_and_validate_rope_yarn_config(
                opt.rope_yarn, model_ctx_train, model_rope_scaling_meta, &rope_err)) {
            throw std::runtime_error(rope_err);
        }
        if (!opt.rope_yarn.freq_scale_set) {
            const float train_scale = llama_model_rope_freq_scale_train(model);
            if (std::isfinite(train_scale) && train_scale > 0.0f) {
                opt.rope_yarn.freq_scale = train_scale;
            }
        }

        mcfg.rope_freq_base = opt.rope_yarn.freq_base;
        mcfg.rope_freq_scale = opt.rope_yarn.freq_scale;

        if (opt.kv_budget_mib_set) {
            const uint64_t budget_bytes =
                static_cast<uint64_t>(opt.kv_budget_mib) * 1024ULL * 1024ULL;
            mcfg = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
                mcfg,
                budget_bytes,
                opt.cache_type_k,
                opt.cache_type_v,
                opt.direct_first,
                opt.w_pin);
            if (opt.page_tokens_auto) {
                const uint32_t est_w = mcfg.w_pin + mcfg.w_swap + mcfg.w_ring;
                mcfg.page_tokens = mugen::llamacpp::recommend_page_tokens_for_window(est_w);
                mcfg = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
                    mcfg,
                    budget_bytes,
                    opt.cache_type_k,
                    opt.cache_type_v,
                    opt.direct_first,
                    opt.w_pin);
            }
            mcfg.evict_batch_pages = 1;
        } else if (opt.page_tokens_auto) {
            const uint32_t est_w = mcfg.w_pin + mcfg.w_swap + mcfg.w_ring;
            const uint16_t auto_pt = mugen::llamacpp::recommend_page_tokens_for_window(est_w);
            mcfg.page_tokens = auto_pt;
            auto align_down = [auto_pt](uint32_t v) -> uint32_t {
                const uint32_t pt = static_cast<uint32_t>(auto_pt);
                return std::max<uint32_t>(pt, (v / pt) * pt);
            };
            mcfg.w_pin = align_down(mcfg.w_pin);
            mcfg.w_swap = align_down(mcfg.w_swap);
            mcfg.w_ring = align_down(mcfg.w_ring);
        }

        const uint32_t physical_window = mcfg.w_pin + mcfg.w_swap + mcfg.w_ring;

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = physical_window;
        cparams.n_batch = opt.n_batch;
        cparams.n_ubatch = opt.n_batch;
        cparams.type_k = to_ggml_kv_cache_type(opt.cache_type_k);
        cparams.type_v = to_ggml_kv_cache_type(opt.cache_type_v);
        const auto eff_fa = mugen::llamacpp::effective_flash_attn_mode(
            opt.cache_type_k, opt.cache_type_v, opt.flash_attn_mode);
        apply_flash_attn_compat(cparams, eff_fa);

        if (opt.rope_yarn.scaling_mode != mugen::llamacpp::LlamaRopeScalingMode::Unspecified) {
            cparams.rope_scaling_type = to_llama_rope_scaling_type(opt.rope_yarn.scaling_mode);
        }
        if (opt.rope_yarn.freq_base_set) {
            cparams.rope_freq_base = opt.rope_yarn.freq_base;
        }
        if (opt.rope_yarn.freq_scale_set) {
            cparams.rope_freq_scale = opt.rope_yarn.freq_scale;
        }
        if (opt.rope_yarn.yarn_ext_factor_set) {
            cparams.yarn_ext_factor = opt.rope_yarn.yarn_ext_factor;
        }
        if (opt.rope_yarn.yarn_attn_factor_set) {
            cparams.yarn_attn_factor = opt.rope_yarn.yarn_attn_factor;
        }
        if (opt.rope_yarn.yarn_beta_fast_set) {
            cparams.yarn_beta_fast = opt.rope_yarn.yarn_beta_fast;
        }
        if (opt.rope_yarn.yarn_beta_slow_set) {
            cparams.yarn_beta_slow = opt.rope_yarn.yarn_beta_slow;
        }
        if (opt.rope_yarn.yarn_orig_ctx_set) {
            cparams.yarn_orig_ctx = static_cast<int32_t>(opt.rope_yarn.yarn_orig_ctx);
        }
        ctx = llama_init_from_model(model, cparams);
        if (ctx == nullptr) {
            throw std::runtime_error("llama_init_from_model failed");
        }

        // Devin D53-R6-1 & D53-R6-2: Empirically verify KV position-shift invariance directly on the live
        // `llama_context` across ALL layers instead of guessing from global `--rope-freq-scale`!
        // - `DeepSeek-V2-Lite-Chat` (`freq_scale = 1/40`, canceled `mscale == 1.0`) passes cleanly (`unit_gain_verified == true`)!
        // - `gpt-oss` with `--rope-freq-scale 1.0` (where sliding-window layers keep `1/32` YaRN scale and
        //   compound ~1.35x on shift) is caught (`unit_gain_verified == false`) and fails closed unless
        //   `--allow-yarn-redecode-fallback` was explicitly requested!
        const int32_t n_vocab_probe = llama_vocab_n_tokens(vocab);
        uint32_t probe_toks[3] = {0, 1, 2};
        mugen::llamacpp::KvShiftProbeResult shift_probe{};
#if defined(MUGEN_LLAMA_LEGACY_KV_API)
        const bool recurrent_state = false;
#else
        // Recurrent state cannot be partially removed by the shift probe.
        const bool recurrent_state = llama_model_is_hybrid(model) || llama_model_is_recurrent(model);
#endif
        if (!recurrent_state && llama_kv_can_shift_compat(ctx) && select_distinct_probe_tokens(vocab, probe_toks)) {
            shift_probe = mugen::llamacpp::probe_kv_shift_logit_invariance(
                physical_window,
                probe_toks,
                [ctx, n_vocab_probe](
                    uint32_t tok,
                    int32_t pos,
                    bool want_logits,
                    std::vector<float>& out_logits) -> bool {
                    llama_batch b = llama_batch_init(1, 0, 1);
                    b.n_tokens = 1;
                    b.token[0] = static_cast<llama_token>(tok);
                    b.pos[0] = pos;
                    b.n_seq_id[0] = 1;
                    b.seq_id[0][0] = 0;
                    b.logits[0] = want_logits ? 1 : 0;
                    const int32_t rc = llama_decode(ctx, b);
                    llama_batch_free(b);
                    if (rc != 0) {
                        return false;
                    }
                    if (want_logits) {
                        const float* lptr = llama_get_logits_ith(ctx, 0);
                        if (lptr == nullptr || n_vocab_probe <= 0) {
                            return false;
                        }
                        out_logits.assign(lptr, lptr + n_vocab_probe);
                    }
                    return true;
                },
                [ctx](int32_t p0, int32_t p1) -> bool { return llama_kv_rm_compat(ctx, 0, p0, p1); },
                [ctx](int32_t p0, int32_t p1, int32_t delta) {
                    llama_kv_add_compat(ctx, 0, p0, p1, delta);
                });
            (void)llama_kv_rm_compat(ctx, 0, 0, static_cast<int32_t>(physical_window));
        }

        const bool non_unit_shift = !recurrent_state && !shift_probe.unit_gain_verified;
        if (non_unit_shift && !opt.allow_yarn_redecode_fallback) {
            char msg_buf[384];
            std::snprintf(
                msg_buf,
                sizeof(msg_buf),
                "Live llama.cpp KV-shift probe detected non-invariant/non-unit shift gain across one or more "
                "layers (rel_l2=%.5f, max_abs_diff=%.5f; e.g. YaRN or hybrid sliding-window layers). "
                "Pass --allow-yarn-redecode-fallback to explicitly opt into context-rebuilding Zone 2 re-decode.",
                static_cast<double>(shift_probe.relative_l2_error),
                static_cast<double>(shift_probe.max_abs_logit_diff));
            throw std::runtime_error(msg_buf);
        }

        mugen::llamacpp::LlamaBackendCallbacks cb{};
        cb.seq_id = 0;
        cb.retain_turn_on_replay = true;
        cb.elastic_direct_borrow = opt.elastic_direct_borrow;
        cb.max_decode_batch = opt.n_batch;
        cb.backend_has_non_unit_shift_gain = non_unit_shift;
        cb.allow_approximate_redecode_on_shift = opt.allow_yarn_redecode_fallback;
#if !defined(MUGEN_LLAMA_LEGACY_KV_API)
        if (recurrent_state || non_unit_shift) {
            cb.mode_b_layout = mugen::llamacpp::ModeBLayout::ContiguousReplay;
            std::fprintf(stderr, "[mugen] Mode B: replaying the active sequence on eviction and recall changes\n");
        } else {
            cb.mode_b_layout = mugen::llamacpp::ModeBLayout::ContiguousShift;
        }
#endif
        cb.kv_seq_rm = [ctx](int32_t seq_id, int32_t p0, int32_t p1) -> bool {
            return llama_kv_rm_compat(ctx, seq_id, p0, p1);
        };
        cb.kv_seq_add = [ctx](int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) {
            llama_kv_add_compat(ctx, seq_id, p0, p1, delta);
        };
        cb.snapshot_cache_type_k = static_cast<uint8_t>(opt.cache_type_k);
        cb.snapshot_cache_type_v = static_cast<uint8_t>(opt.cache_type_v);
        cb.snapshot_rope_scaling_mode = static_cast<int8_t>(opt.rope_yarn.scaling_mode);
        cb.snapshot_yarn_ext_factor = opt.rope_yarn.yarn_ext_factor;
        cb.snapshot_yarn_attn_factor = opt.rope_yarn.yarn_attn_factor;
        cb.snapshot_yarn_beta_fast = opt.rope_yarn.yarn_beta_fast;
        cb.snapshot_yarn_beta_slow = opt.rope_yarn.yarn_beta_slow;
        cb.snapshot_yarn_orig_ctx = opt.rope_yarn.yarn_orig_ctx;

        if (!opt.no_kv_snapshot && !opt.session_dir.empty()) {
            cb.save_sequence_kv_state = [ctx](
                                            int32_t seq_id,
                                            const std::string& filepath,
                                            const uint32_t* toks,
                                            size_t n_toks) -> bool {
                std::vector<llama_token> ltoks(n_toks);
                for (size_t i = 0; i < n_toks; ++i) {
                    ltoks[i] = static_cast<llama_token>(toks[i]);
                }
                return llama_state_seq_save_file(
                           ctx, filepath.c_str(), seq_id, ltoks.data(), ltoks.size()) > 0;
            };
            cb.load_sequence_kv_state = [ctx, physical_window](
                                            int32_t seq_id,
                                            const std::string& filepath,
                                            std::vector<uint32_t>& out_toks) -> bool {
                std::vector<llama_token> ltoks(physical_window);
                size_t n_out = 0;
                const size_t rd = llama_state_seq_load_file(
                    ctx, filepath.c_str(), seq_id, ltoks.data(), ltoks.size(), &n_out);
                if (rd == 0 || n_out > ltoks.size()) {
                    return false;
                }
                out_toks.resize(n_out);
                for (size_t i = 0; i < n_out; ++i) {
                    out_toks[i] = static_cast<uint32_t>(ltoks[i]);
                }
                return true;
            };
        }

        cb.decode_tokens_at_positions = [ctx](
                                            const uint32_t* toks,
                                            const int32_t* positions,
                                            uint32_t n_toks,
                                            bool compute_last_logit) -> bool {
            llama_batch batch = llama_batch_init(static_cast<int32_t>(n_toks), 0, 1);
            batch.n_tokens = static_cast<int32_t>(n_toks);
            for (uint32_t i = 0; i < n_toks; ++i) {
                batch.token[i] = static_cast<llama_token>(toks[i]);
                batch.pos[i] = positions[i];
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (compute_last_logit && (i + 1 == n_toks)) ? 1 : 0;
            }
            const int32_t rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            return rc == 0;
        };

        const uint64_t vocab_hash = compute_vocab_fingerprint(vocab);
        const auto weights_hash = compute_model_weights_fingerprint(model);

        auto controller = opt.session_dir.empty()
            ? mugen::llamacpp::MugenLlamaController::create_volatile(mcfg, std::move(cb))
            : mugen::llamacpp::MugenLlamaController::open_session(
                  mcfg,
                  opt.session_dir,
                  weights_hash.data(),
                  vocab_hash,
                  std::move(cb));

        if (!assistant_header.empty()) {
            opt.system_prompt = "<|im_start|>system\n" + opt.system_prompt + "<|im_end|>\n<|im_start|>user\n";
        }
        const TokenizedChunk sys_tc = tokenize_chunk_with_pieces(
            vocab,
            opt.system_prompt.data(),
            opt.system_prompt.size(),
            true,
            true);
        std::vector<uint32_t> sys_all = sys_tc.tokens;
        const llama_token bos = llama_vocab_bos(vocab);
        const uint32_t pad_tok = (bos >= 0) ? static_cast<uint32_t>(bos) : 0u;
        while (sys_all.size() < mcfg.sink_tokens) {
            sys_all.insert(sys_all.begin(), pad_tok);
        }
        if (sys_all.size() > mcfg.w_pin) {
            if (!assistant_header.empty()) {
                throw std::runtime_error("ChatML header exceeds --w-pin; shorten --system or increase --w-pin");
            }
            sys_all.resize(mcfg.w_pin);
        }
        std::vector<uint32_t> sink_slice(sys_all.begin(), sys_all.begin() + mcfg.sink_tokens);
        std::vector<uint32_t> extra_anchor(sys_all.begin() + mcfg.sink_tokens, sys_all.end());

        uint32_t restored_tail = 0;
        bool direct_kv_restored = false;
        if (!opt.session_dir.empty() && !opt.no_kv_snapshot) {
            direct_kv_restored = controller.try_restore_direct_kv_snapshot(sink_slice, extra_anchor);
            if (direct_kv_restored) {
                restored_tail = static_cast<uint32_t>(
                    controller.telemetry().direct_kv_restored_tokens);
            }
        }
        if (!direct_kv_restored) {
            controller.initialize_zone0_prefix(sink_slice, extra_anchor, false);
            restored_tail = controller.restore_session_ring_tail(false);
        }
        const auto restored_info = controller.restored_session_info();
        if (!opt.session_dir.empty()) {
            std::fprintf(
                stderr,
                "[mugen] session=%s evicted_pages=%llu ring_tail_restored=%u physical_window=%u\n",
                opt.session_dir.c_str(),
                static_cast<unsigned long long>(restored_info.first),
                restored_tail,
                physical_window);
        }

        bool has_history = restored_tail > 0 || restored_info.first > 0;
        if (!opt.ingest_file.empty()) {
            const IngestSummary stats =
                stream_ingest_file_chunked(opt.ingest_file, vocab, controller);
            has_history = has_history || stats.total_tokens > 0;
            controller.flush_session();
            std::fprintf(
                stderr,
                "[mugen] ingested %llu tokens from %s (evicted_pages=%u, shifted_tokens=%u)\n",
                static_cast<unsigned long long>(stats.total_tokens),
                opt.ingest_file.c_str(),
                stats.evicted_pages,
                stats.shifted_tokens);
        }

        if (!opt.prompt.empty()) {
            const auto prompt_tc = tokenize_turn(vocab, opt.prompt, assistant_header, has_history);
            const mugen_turn_plan_t plan = controller.prepare_turn_and_decode_prompt(
                prompt_tc.tokens,
                prompt_tc.piece_lens,
                prompt_tc.concat_pieces);
            std::fprintf(
                stderr,
                "[mugen] Zone 1 mount: reused_pages=%u dma_pages=%u mode_b_prefill_tokens=%u\n",
                plan.n_reused_pages,
                plan.n_dma_pages,
                plan.n_prefill_tokens);

            auto sparams = llama_sampler_chain_default_params();
            sampler = llama_sampler_chain_init(sparams);
            if (opt.temperature <= 0.0f) {
                llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
            } else {
                llama_sampler_chain_add(sampler, llama_sampler_init_temp(opt.temperature));
                llama_sampler_chain_add(sampler, llama_sampler_init_dist(42));
            }

            mugen::llamacpp::Utf8IncrementalAssembler stdout_utf8;
            for (uint32_t step = 0; step < opt.max_new_tokens; ++step) {
                const llama_token next_tok = llama_sampler_sample(sampler, ctx, -1);
                if (llama_vocab_is_eog(vocab, next_tok)) {
                    break;
                }
                llama_sampler_accept(sampler, next_tok);
                const std::string raw_piece = token_to_piece(vocab, next_tok);
                const std::string complete_utf8 =
                    stdout_utf8.push_bytes(raw_piece.data(), raw_piece.size());
                if (!complete_utf8.empty()) {
                    std::fwrite(complete_utf8.data(), 1, complete_utf8.size(), stdout);
                    std::fflush(stdout);
                }

                const uint32_t tok_u32 = static_cast<uint32_t>(next_tok);
                if (step + 1 < opt.max_new_tokens) {
                    (void)controller.step_generated_token(tok_u32, raw_piece, true, true);
                } else {
                    (void)controller.ingest_streaming_tokens(&tok_u32, 1, raw_piece, false);
                }
            }
            const std::string trailing = stdout_utf8.flush_incomplete();
            if (!trailing.empty()) {
                std::fwrite(trailing.data(), 1, trailing.size(), stdout);
            }
            std::fputc('\n', stdout);
            controller.flush_session();
        }

        if (!opt.telemetry_json_path.empty()) {
            std::ofstream tel_out(opt.telemetry_json_path, std::ios::binary | std::ios::trunc);
            if (!tel_out) {
                throw std::runtime_error("Failed to open --telemetry-json output file: " + opt.telemetry_json_path);
            }
            const std::string tel_json = controller.telemetry().to_json() + "\n";
            tel_out.write(tel_json.data(), static_cast<std::streamsize>(tel_json.size()));
            if (!tel_out.good()) {
                throw std::runtime_error("Failed to write --telemetry-json output file: " + opt.telemetry_json_path);
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Error: %s\n", ex.what());
        exit_code = 1;
    }

    if (sampler != nullptr) {
        llama_sampler_free(sampler);
    }
    if (ctx != nullptr) {
        llama_free(ctx);
    }
    if (model != nullptr) {
        llama_model_free(model);
    }
    llama_backend_free();
    return exit_code;
}
