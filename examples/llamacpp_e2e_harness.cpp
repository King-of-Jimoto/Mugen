// Cycle-accurate C++17 End-to-End Verification Harness for `include/mugen_llamacpp.hpp`.
//
// Verifies physical `[0, W)` KV cell capacity invariants, Zone 0 pinning, Zone 2 streaming
// eviction + `kv_seq_rm`/`kv_seq_add` shift, persistent SSD session close & reopen across
// process restarts (including exact per-token byte boundaries in `ring_tail.mgring`),
// multi-token split UTF-8 BPE assembly (`D53-1`), full non-sampled vocabulary fingerprinting
// (`D53-3`), unpredictable private `mkdtemp` directory security (`D53-7`), Zone 1 page recall,
// and mid-stream `<think>` repack preserving sampling logits.

#include "mugen_llamacpp.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace {

void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "llamacpp_e2e_harness assertion failed: %s\n", msg);
        std::exit(1);
    }
}

/// Creates an unpredictable private (`0700`) temporary directory (`D53-7`) so unprivileged
/// local users cannot pre-create a fixed path in `/tmp` to DoS CI verification.
std::filesystem::path create_secure_temp_dir() {
    namespace fs = std::filesystem;
#if defined(__unix__) || defined(__APPLE__)
    std::string tmpl = (fs::temp_directory_path() / "mugen_cpp17_e2e.XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    require_true(res != nullptr, "mkdtemp created private temp dir");
    return fs::path(res);
#else
    const auto base = fs::temp_directory_path();
    for (uint32_t attempt = 0; attempt < 64; ++attempt) {
        const auto ticks = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        fs::path cand = base / ("mugen_cpp17_e2e_" + std::to_string(ticks) + "_" + std::to_string(attempt));
    
        std::error_code ec;
        if (fs::create_directory(cand, ec) && !ec) {
            return cand;
        }
    }
    std::fprintf(stderr, "Failed to allocate unique temporary directory\n");
    std::exit(1);
#endif
}

struct SimulatedKvCell {
    uint32_t token_id = 0;
    bool via_dma = false;
    int32_t pending_shift_delta = 0;
    std::vector<float> l0_k;
    std::vector<float> l0_v;
    std::vector<float> l1_k;
    std::vector<float> l1_v;
};

class SimulatedLlamaKvBackend {
public:
    SimulatedLlamaKvBackend(
        uint32_t max_window,
        uint16_t n_layer,
        size_t per_tok_elems,
        float l0_decode_mscale = 1.0f,
        float l0_shift_gain = 1.0f,
        float l1_decode_mscale = 1.0f,
        float l1_shift_gain = 1.0f)
        : max_window_(max_window),
          n_layer_(n_layer),
          per_tok_elems_(per_tok_elems),
          l0_decode_mscale_(l0_decode_mscale),
          l0_shift_gain_(l0_shift_gain),
          l1_decode_mscale_(l1_decode_mscale),
          l1_shift_gain_(l1_shift_gain) {}

    mugen::llamacpp::LlamaBackendCallbacks make_callbacks(bool enable_mode_a_dma) {
        mugen::llamacpp::LlamaBackendCallbacks cb{};
        cb.seq_id = 0;
        cb.max_decode_batch = 16;

        cb.decode_tokens_at_positions = [this](
                                            const uint32_t* tokens,
                                            const int32_t* positions,
                                            uint32_t n_tokens,
                                            bool compute_last_logit) -> bool {
            // Reproduce llama.cpp `llama_memory_update` -> `build_rope_shift`: queued `kv_seq_add`
            // deltas coalesce per cell and apply `shift_gain_` ONCE when `llama_decode` runs (`D53-R7-1`)!
            flush_pending_rope_shifts();
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const int32_t pos = positions[i];
                if (pos < 0 || static_cast<uint32_t>(pos) >= max_window_) {
                    return false;
                }
                // Layer 1's V depends on causal context (`context_digest`) present at initial decode time!
                float context_digest = 0.0f;
                for (const auto& kv_prev : cells_) {
                    if (kv_prev.first < pos && !kv_prev.second.l0_v.empty()) {
                        context_digest += kv_prev.second.l0_v[0] * 0.01f;
                    }
                }
                SimulatedKvCell cell{};
                cell.token_id = tokens[i];
                cell.via_dma = false;
                cell.l0_k.resize(per_tok_elems_);
                cell.l0_v.resize(per_tok_elems_);
                cell.l1_k.resize(per_tok_elems_);
                cell.l1_v.resize(per_tok_elems_);
                for (size_t e = 0; e < per_tok_elems_; ++e) {
                    cell.l0_k[e] =
                        l0_decode_mscale_ * std::sin(static_cast<float>(tokens[i] * 7u + e) * 0.03f);
                    cell.l0_v[e] = std::cos(static_cast<float>(tokens[i] * 11u + e) * 0.02f);
                    cell.l1_k[e] =
                        l1_decode_mscale_ * std::sin(static_cast<float>(tokens[i] * 13u + e) * 0.027f);
                    cell.l1_v[e] =
                        std::cos(static_cast<float>(tokens[i] * 17u + e) * 0.019f) + context_digest;
                }
                cells_[pos] = std::move(cell);
                peak_live_cells_ = std::max(peak_live_cells_, cells_.size());
                if (cells_.size() > max_window_) {
                    return false;
                }
            }
            ++decode_calls_;
            decoded_tokens_total_ += n_tokens;
            last_decode_had_logit_ = compute_last_logit;
            return true;
        };

        cb.kv_seq_rm = [this](int32_t seq_id, int32_t p0, int32_t p1) -> bool {
            if (seq_id != 0 || p0 < 0 || p1 < p0) {
                return false;
            }
            auto it = cells_.lower_bound(p0);
            while (it != cells_.end() && it->first < p1) {
                it = cells_.erase(it);
            }
            return true;
        };

        cb.kv_seq_add = [this](int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) {
            require_true(seq_id == 0, "seq_id == 0");
            std::vector<std::pair<int32_t, SimulatedKvCell>> moved;
            auto it = cells_.lower_bound(p0);
            while (it != cells_.end() && it->first < p1) {
                // Reproduce llama.cpp `llama_kv_cells::seq_add`: update cell position and accumulate
                // `pending_shift_delta += delta` WITHOUT applying `build_rope_shift` until next decode!
                it->second.pending_shift_delta += delta;
                moved.emplace_back(it->first + delta, std::move(it->second));
                it = cells_.erase(it);
            }
            for (auto& kv : moved) {
                require_true(
                    kv.first >= 0 && static_cast<uint32_t>(kv.first) < max_window_,
                    "shifted position within [0, max_window)");
                cells_[kv.first] = std::move(kv.second);
            }
            peak_live_cells_ = std::max(peak_live_cells_, cells_.size());
        };

        if (enable_mode_a_dma) {
            cb.tap_layer_pre_rope_kv = [this](
                                           uint16_t layer_idx,
                                           uint32_t /*slot_start*/,
                                           uint64_t logical_pos,
                                           uint32_t n_tokens,
                                           float* out_k_pre,
                                           float* out_v) -> bool {
                if (layer_idx >= n_layer_) {
                    return false;
                }
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    const uint64_t lp = logical_pos + t;
                    for (size_t e = 0; e < per_tok_elems_; ++e) {
                        const float base = static_cast<float>((lp + 1) * 13 + layer_idx * 5 + e);
                        out_k_pre[t * per_tok_elems_ + e] = std::sin(base * 0.025f);
                        out_v[t * per_tok_elems_ + e] = std::cos(base * 0.019f);
                    }
                }
                return true;
            };

            cb.write_kv_slots = [this](
                                    uint16_t layer_idx,
                                    uint32_t slot_start,
                                    uint32_t n_tokens,
                                    const float* k_rot,
                                    const float* v) -> bool {
                if (layer_idx >= n_layer_ || slot_start + n_tokens > max_window_) {
                    return false;
                }
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    const int32_t pos = static_cast<int32_t>(slot_start + t);
                    auto& cell = cells_[pos];
                    cell.via_dma = true;
                    if (layer_idx == 0) {
                        cell.l0_k.assign(
                            k_rot + t * per_tok_elems_,
                            k_rot + (t + 1) * per_tok_elems_);
                        cell.l0_v.assign(
                            v + t * per_tok_elems_,
                            v + (t + 1) * per_tok_elems_);
                    } else if (layer_idx == 1) {
                        cell.l1_k.assign(
                            k_rot + t * per_tok_elems_,
                            k_rot + (t + 1) * per_tok_elems_);
                        cell.l1_v.assign(
                            v + t * per_tok_elems_,
                            v + (t + 1) * per_tok_elems_);
                    }
                }
                peak_live_cells_ = std::max(peak_live_cells_, cells_.size());
                ++dma_writes_;
                return cells_.size() <= max_window_;
            };
        }

        cb.save_sequence_kv_state = [this](
                                        int32_t seq_id,
                                        const std::string& filepath,
                                        const uint32_t* tokens,
                                        size_t n_tokens) -> bool {
            if (seq_id != 0 || cells_.size() != n_tokens) {
                return false;
            }
            flush_pending_rope_shifts();
            std::ofstream ofs(filepath, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                return false;
            }
            const uint32_t n32 = static_cast<uint32_t>(n_tokens);
            const uint32_t d32 = static_cast<uint32_t>(per_tok_elems_);
            ofs.write(reinterpret_cast<const char*>(&n32), sizeof(n32));
            ofs.write(reinterpret_cast<const char*>(&d32), sizeof(d32));
            for (size_t i = 0; i < n_tokens; ++i) {
                const int32_t pos = static_cast<int32_t>(i);
                auto it = cells_.find(pos);
                if (it == cells_.end() || it->second.token_id != tokens[i]) {
                    return false;
                }
                ofs.write(reinterpret_cast<const char*>(&tokens[i]), sizeof(uint32_t));
                ofs.write(reinterpret_cast<const char*>(it->second.l0_k.data()), d32 * sizeof(float));
                ofs.write(reinterpret_cast<const char*>(it->second.l0_v.data()), d32 * sizeof(float));
                ofs.write(reinterpret_cast<const char*>(it->second.l1_k.data()), d32 * sizeof(float));
                ofs.write(reinterpret_cast<const char*>(it->second.l1_v.data()), d32 * sizeof(float));
            }
            return ofs.good();
        };

        cb.load_sequence_kv_state = [this](
                                        int32_t seq_id,
                                        const std::string& filepath,
                                        std::vector<uint32_t>& out_tokens) -> bool {
            if (seq_id != 0) {
                return false;
            }
            std::ifstream ifs(filepath, std::ios::binary);
            if (!ifs) {
                return false;
            }
            uint32_t n32 = 0;
            uint32_t d32 = 0;
            ifs.read(reinterpret_cast<char*>(&n32), sizeof(n32));
            ifs.read(reinterpret_cast<char*>(&d32), sizeof(d32));
            if (!ifs.good() || n32 > max_window_ || d32 != per_tok_elems_) {
                return false;
            }
            cells_.clear();
            out_tokens.resize(n32);
            for (uint32_t i = 0; i < n32; ++i) {
                SimulatedKvCell c{};
                c.l0_k.resize(d32);
                c.l0_v.resize(d32);
                c.l1_k.resize(d32);
                c.l1_v.resize(d32);
                ifs.read(reinterpret_cast<char*>(&c.token_id), sizeof(uint32_t));
                ifs.read(reinterpret_cast<char*>(c.l0_k.data()), d32 * sizeof(float));
                ifs.read(reinterpret_cast<char*>(c.l0_v.data()), d32 * sizeof(float));
                ifs.read(reinterpret_cast<char*>(c.l1_k.data()), d32 * sizeof(float));
                ifs.read(reinterpret_cast<char*>(c.l1_v.data()), d32 * sizeof(float));
                if (!ifs.good()) {
                    cells_.clear();
                    return false;
                }
                out_tokens[i] = c.token_id;
                cells_[static_cast<int32_t>(i)] = std::move(c);
            }
            peak_live_cells_ = std::max(peak_live_cells_, cells_.size());
            return true;
        };

        return cb;
    }

    /// Runs `mugen::llamacpp::probe_kv_shift_logit_invariance` against this simulated multi-layer
    /// KV backend, computing causal softmax attention across BOTH layer 0 (global) and layer 1
    /// (local sliding-window `w_swa = 8`) so any per-layer non-unit shift gain skews output logits!
    mugen::llamacpp::KvShiftProbeResult run_live_shift_probe(uint32_t window) {
        const uint32_t ptoks[3] = {101u, 103u, 105u};
        auto cb = make_callbacks(false);
        return mugen::llamacpp::probe_kv_shift_logit_invariance(
            window,
            ptoks,
            [this, &cb](
                uint32_t tok,
                int32_t pos,
                bool want_logits,
                std::vector<float>& out_logits) -> bool {
                // Reproduce llama.cpp b9000 `llama_batch_allocr::init` strict contiguous-position check!
                if (!cells_.empty() && pos != cells_.rbegin()->first + 1) {
                    return false;
                }
                if (!cb.decode_tokens_at_positions(&tok, &pos, 1, want_logits)) {
                    return false;
                }
                if (want_logits) {
                    out_logits.assign(16, 0.0f);
                    std::vector<float> q0(per_tok_elems_);
                    std::vector<float> q1(per_tok_elems_);
                    for (size_t e = 0; e < per_tok_elems_; ++e) {
                        q0[e] = std::sin(static_cast<float>(tok * 7u + e) * 0.03f);
                        q1[e] = std::sin(static_cast<float>(tok * 13u + e) * 0.027f);
                    }
                    // Multi-layer causal softmax attention (Layer 0 global, Layer 1 sliding-window <= 8)
                    std::vector<double> w0;
                    std::vector<double> w1;
                    std::vector<const SimulatedKvCell*> vis0;
                    std::vector<const SimulatedKvCell*> vis1;
                    for (const auto& kv : cells_) {
                        if (kv.first <= pos) {
                            double dot0 = 0.0;
                            for (size_t e = 0; e < per_tok_elems_; ++e) {
                                dot0 += static_cast<double>(q0[e]) * kv.second.l0_k[e];
                            }
                            w0.push_back(std::exp(dot0 * 0.2));
                            vis0.push_back(&kv.second);
                            if (pos - kv.first <= 8) {
                                double dot1 = 0.0;
                                for (size_t e = 0; e < per_tok_elems_; ++e) {
                                    dot1 += static_cast<double>(q1[e]) * kv.second.l1_k[e];
                                }
                                w1.push_back(std::exp(dot1 * 0.2));
                                vis1.push_back(&kv.second);
                            }
                        }
                    }
                    double sum0 = 1e-12;
                    for (double x : w0) sum0 += x;
                    double sum1 = 1e-12;
                    for (double x : w1) sum1 += x;
                    for (size_t v = 0; v < 16; ++v) {
                        double acc = 0.0;
                        for (size_t j = 0; j < vis0.size(); ++j) {
                            acc += (w0[j] / sum0) * vis0[j]->l0_v[v % per_tok_elems_];
                        }
                        for (size_t j = 0; j < vis1.size(); ++j) {
                            acc += (w1[j] / sum1) * vis1[j]->l1_v[(v + 3) % per_tok_elems_];
                        }
                        out_logits[v] = static_cast<float>(acc);
                    }
                }
                return true;
            },
            [&cb](int32_t p0, int32_t p1) -> bool { return cb.kv_seq_rm(0, p0, p1); },
            [&cb](int32_t p0, int32_t p1, int32_t delta) { cb.kv_seq_add(0, p0, p1, delta); });
    }

    /// Unit-gain shift callback (`D53-R4-1`, `D53-R5-1`): shifts positions `[p0, p1)` by `delta`
    /// with effective amplitude `1.0` while preserving multi-layer `l0_v` and `l1_v` bit-for-bit!
    std::function<bool(int32_t, int32_t, int32_t, int32_t)> make_unit_gain_shift_callback() {
        return [this](int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) -> bool {
            if (seq_id != 0 || p0 < 0 || p1 < p0) {
                return false;
            }
            std::vector<std::pair<int32_t, SimulatedKvCell>> moved;
            auto it = cells_.lower_bound(p0);
            while (it != cells_.end() && it->first < p1) {
                moved.emplace_back(it->first + delta, std::move(it->second));
                it = cells_.erase(it);
            }
            for (auto& kv : moved) {
                if (kv.first < 0 || static_cast<uint32_t>(kv.first) >= max_window_) {
                    return false;
                }
                cells_[kv.first] = std::move(kv.second);
            }
            peak_live_cells_ = std::max(peak_live_cells_, cells_.size());
            return true;
        };
    }

    void flush_pending_rope_shifts() {
        for (auto& kv : cells_) {
            if (kv.second.pending_shift_delta != 0) {
                for (float& kv_elem : kv.second.l0_k) {
                    kv_elem *= l0_shift_gain_;
                }
                for (float& kv_elem : kv.second.l1_k) {
                    kv_elem *= l1_shift_gain_;
                }
                kv.second.pending_shift_delta = 0;
            }
        }
    }

    size_t live_cells() const noexcept { return cells_.size(); }
    size_t peak_live_cells() const noexcept { return peak_live_cells_; }
    bool last_decode_had_logit() const noexcept { return last_decode_had_logit_; }
    size_t dma_writes() const noexcept { return dma_writes_; }
    const std::map<int32_t, SimulatedKvCell>& cells() const noexcept { return cells_; }

private:
    uint32_t max_window_;
    uint16_t n_layer_;
    size_t per_tok_elems_;
    float l0_decode_mscale_ = 1.0f;
    float l0_shift_gain_ = 1.0f;
    float l1_decode_mscale_ = 1.0f;
    float l1_shift_gain_ = 1.0f;
    std::map<int32_t, SimulatedKvCell> cells_;
    size_t peak_live_cells_ = 0;
    size_t decode_calls_ = 0;
    size_t decoded_tokens_total_ = 0;
    size_t dma_writes_ = 0;
    bool last_decode_had_logit_ = false;
};

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path base_tmp = create_secure_temp_dir();
    const fs::path mode_b_dir = base_tmp / "mode_b_session";
    const fs::path mode_a_dir = base_tmp / "mode_a_session";

    // =========================================================================
    // Pre-check 1 (Devin D53-1): Utf8IncrementalAssembler handles multi-token BPE
    // splits of 3-byte Japanese ('あ' = E3 81 + 82) without outputting partial bytes!
    // =========================================================================
    {
        mugen::llamacpp::Utf8IncrementalAssembler utf8_asm;
        const std::string part1 = utf8_asm.push_bytes("\xE3\x81", 2);
        require_true(part1.empty(), "incomplete 2/3 UTF-8 prefix held back from stdout");
        const std::string part2 = utf8_asm.push_bytes("\x82!", 2);
        require_true(part2 == "あ!", "completed 3-byte UTF-8 character emitted cleanly");
    }

    // =========================================================================
    // Pre-check 2 (Devin D53-3): Full non-sampled vocabulary fingerprint detects
    // a single difference at ID 101 inside a 32,768-token vocabulary!
    // =========================================================================
    const uint64_t vocab_hash = mugen::llamacpp::compute_vocab_fingerprint_fnv1a64(
        32768,
        1,
        2,
        [](int32_t id) -> std::pair<std::string, bool> {
            return {"tok_" + std::to_string(id), id == 2};
        });
    const uint64_t vocab_hash_mut101 = mugen::llamacpp::compute_vocab_fingerprint_fnv1a64(
        32768,
        1,
        2,
        [](int32_t id) -> std::pair<std::string, bool> {
            return {(id == 101) ? "tok_ALT_101" : ("tok_" + std::to_string(id)), id == 2};
        });
    require_true(vocab_hash != 0 && vocab_hash != vocab_hash_mut101,
                 "non-sampled vocab fingerprint detects mutation at ID 101 / 32768");

    // =========================================================================
    // Pre-check 3 (Devin D53-R2-1): All 4 C11 MUGEN_QUANT_* constants (0..3) map
    // 1-to-1 to mugen-core QuantType, while out-of-range value 4 is rejected!
    // =========================================================================
    {
        const uint8_t valid_quants[4] = {
            MUGEN_QUANT_FP16,
            MUGEN_QUANT_BF16,
            MUGEN_QUANT_Q8_0,
            MUGEN_QUANT_Q4_0};
        for (uint8_t qt : valid_quants) {
            mugen_config_c_t qcfg{};
            require_true(mugen_default_config(&qcfg) == MUGEN_OK, "default config for quant check");
            qcfg.quant_type = qt;
            mugen_engine_t* qeng = nullptr;
            require_true(mugen_engine_create(&qcfg, &qeng) == MUGEN_OK && qeng != nullptr,
                         "valid MUGEN_QUANT_* constant accepted by mugen_engine_create");
            mugen_engine_destroy(qeng);
        }
        mugen_config_c_t bad_qcfg{};
        require_true(mugen_default_config(&bad_qcfg) == MUGEN_OK, "default config for bad quant");
        bad_qcfg.quant_type = 4;
        mugen_engine_t* bad_qeng = nullptr;
        require_true(mugen_engine_create(&bad_qcfg, &bad_qeng) == MUGEN_ERR_INVALID_CONFIG,
                     "out-of-range quant_type=4 rejected with MUGEN_ERR_INVALID_CONFIG");
    }

    // =========================================================================
    // Pre-check 4 (Devin D53-R2-2): align_token_pieces_to_source_bytes strips
    // SentencePiece synthesized leading spaces (' ') and prepended BOS pieces!
    // =========================================================================
    {
        const std::string sp_src = "次の行";  // 9 UTF-8 bytes (3 + 3 + 3)
        const std::vector<std::string> sp_raw = {" 次の", "行"};  // 7 + 3 = 10 bytes with dummy ' '
        const auto sp_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(
            sp_src.data(), sp_src.size(), sp_raw);
        require_true(sp_lens.size() == 2 && sp_lens[0] == 6 && sp_lens[1] == 3,
                     "SentencePiece synthesized leading space stripped cleanly ([6, 3] == 9 bytes)");

        const std::string bos_src = "Hello";
        const std::vector<std::string> bos_raw = {"<s>", " Hello"};
        const auto bos_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(
            bos_src.data(), bos_src.size(), bos_raw);
        require_true(bos_lens.size() == 2 && bos_lens[0] == 0 && bos_lens[1] == 5,
                     "prepended BOS + SentencePiece leading space aligned to [0, 5]");

        const std::string split_src = "\xE3\x81\x82";  // 3-byte UTF-8 'a'
        const std::vector<std::string> split_raw = {std::string(" \xE3\x81", 3), std::string("\x82", 1)};
        const auto split_lens = mugen::llamacpp::align_token_pieces_to_source_bytes(
            split_src.data(), split_src.size(), split_raw);
        require_true(split_lens.size() == 2 && split_lens[0] == 2 && split_lens[1] == 1,
                     "SentencePiece leading space + split UTF-8 BPE aligned to [2, 1]");
    }

    // =========================================================================
    // Pre-check 5 (Devin D53-R3-1): YaRN GGUF models preserve native YaRN scaling
    // when `--rope-freq-scale` is overridden (both 0.5 and 1.0), while unscaled
    // (`""` / `"none"`) GGUF models promote non-unit scale to LINEAR!
    // =========================================================================
    {
        require_true(
            !mugen::llamacpp::should_force_linear_rope_scaling("yarn", true, 0.5f) &&
            !mugen::llamacpp::should_force_linear_rope_scaling("YaRN", true, 1.0f),
            "YaRN GGUF preserves native YaRN scaling type under --rope-freq-scale");
        require_true(
            mugen::llamacpp::should_force_linear_rope_scaling("none", true, 0.5f) &&
            mugen::llamacpp::should_force_linear_rope_scaling("", true, 0.25f),
            "unscaled GGUF promotes non-unit --rope-freq-scale to LINEAR");
        require_true(
            !mugen::llamacpp::should_force_linear_rope_scaling("none", true, 1.0f) &&
            !mugen::llamacpp::should_force_linear_rope_scaling("none", false, 0.5f),
            "unit or unset --rope-freq-scale leaves scaling type untouched");
    }

    mugen_config_c_t cfg{};
    require_true(mugen_default_config(&cfg) == MUGEN_OK, "mugen_default_config");
    cfg.w_pin = 32;
    cfg.w_swap = 64;
    cfg.w_ring = 32;
    cfg.sink_tokens = 4;
    cfg.evict_batch_pages = 1;
    cfg.n_layer = 2;
    cfg.n_head_kv = 2;
    cfg.head_dim = 32;
    cfg.page_tokens = 32;

    const uint32_t window = cfg.w_pin + cfg.w_swap + cfg.w_ring;  // 128 physical KV slots!
    const size_t per_tok_elems = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim;  // 64
    const uint8_t weights_hash[16] = {
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80,
        0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0, 0x01};

    const std::vector<uint32_t> sink_toks = {1, 2, 3, 4};
    const std::vector<uint32_t> sys_toks = {11, 12, 13, 14, 15, 16, 17, 18};  // total Zone 0 = 12

    // Stock llama.cpp rejects gaps. Recurrent memory additionally rejects partial removal.
    using mugen::llamacpp::ModeBLayout;
    for (const auto layout : {ModeBLayout::ContiguousReplay, ModeBLayout::ContiguousShift}) {
        auto dense_cfg = cfg;
        dense_cfg.w_ring = 64;
        const bool recurrent = layout == ModeBLayout::ContiguousReplay;
        const auto dir = base_tmp / (recurrent ? "replay" : "shift");
        SimulatedLlamaKvBackend backend(160, cfg.n_layer, per_tok_elems);
        auto cb = backend.make_callbacks(false);
        cb.mode_b_layout = layout;
        cb.retain_turn_on_replay = true;
        cb.max_decode_batch = 13;  // unaligned with both ring and page boundaries
        cb.kv_seq_rm = [recurrent, remove = cb.kv_seq_rm](int32_t seq, int32_t lo, int32_t hi) {
            if (recurrent && (lo != 0 || hi != -1)) {
                return false;
            }
            return remove(seq, lo, hi == -1 ? 160 : hi);
        };
        bool rejected = false;
        cb.decode_tokens_at_positions = [&, decode = cb.decode_tokens_at_positions](
            const uint32_t* tokens, const int32_t* positions, uint32_t count, bool logits) {
            for (uint32_t i = 0; i < count; ++i) {
                require_true(positions[i] == static_cast<int32_t>(backend.live_cells() + i),
                             "dense positions across replay and shift");
            }
            if (tokens[0] == 99999) {
                rejected = true;
                return false;
            }
            return decode(tokens, positions, count, logits);
        };
        auto open = [&]() {
            auto ctrl = mugen::llamacpp::MugenLlamaController::open_session(
                dense_cfg, dir.string(), weights_hash, vocab_hash, cb);
            ctrl.initialize_zone0_prefix(sink_toks, sys_toks);
            return ctrl;
        };
        auto ctrl = open();
        std::vector<uint32_t> input;
        for (uint32_t i = 0; i < 96; ++i) {
            input.push_back(70000 + i);
        }
        const auto stats = ctrl.ingest_streaming_tokens(input.data(), input.size());
        require_true(stats.first == 1 && backend.cells().at(12).token_id == input[32],
                     "one full page evicted, surviving page follows anchors");
        const uint32_t failed = 99999;
        try {
            ctrl.ingest_streaming_tokens(&failed, 1);
        } catch (const std::runtime_error&) {
            require_true(rejected, "failure came from decoding the incoming token");
        }
        require_true(rejected && !ctrl.raw_engine(), "close on failed decode after eviction");
        auto resumed = open();
        require_true(resumed.restore_session_ring_tail() == 64 && resumed.restored_session_info().first == 1,
                     "failed write published neither the eviction nor the rejected token");
        const auto plan = resumed.prepare_turn_and_decode_prompt({70002, 70003, 70004, 70005});
        require_true(plan.n_prefill_tokens == 32 && backend.cells().at(12).token_id == input[0] &&
                     backend.cells().at(44).token_id == input[64] &&
                     backend.cells().at(79).token_id == 70005 && backend.last_decode_had_logit(),
                     "recall precedes ring survivors and prompt after restart");
        require_true(cb.kv_seq_rm(0, 0, -1), "external sequence reset");
        resumed.notify_backend_kv_cleared();
        resumed.step_generated_token(80000, " ", false);
        require_true(backend.cells().at(12).token_id == input[0] &&
                     backend.cells().at(44).token_id == input[64] &&
                     backend.cells().at(80).token_id == 80000 && backend.last_decode_had_logit(),
                     "generation restores the active sequence after an external reset");

        std::vector<uint32_t> query;
        mugen_selector_vtable_t selector{};
        selector.user_ctx = &query;
        selector.select_mounts = [](void* ctx, const uint32_t* tokens, uint32_t count,
                                    uint32_t, mugen_mount_candidate_t*, uint32_t, uint32_t* out_count) {
            static_cast<std::vector<uint32_t>*>(ctx)->assign(tokens, tokens + count);
            *out_count = 0;
            return 0;
        };
        resumed.register_selector(selector);
        resumed.step_generated_token(80001, "<think>");
        require_true(query == std::vector<uint32_t>({70002, 70003, 70004, 70005, 80000, 80001}),
                     "stream repack queries only the current prompt and generated tokens");
        {
            for (uint32_t i = 2; i <= 124; ++i) {
                resumed.step_generated_token(80000 + i, " ", false);
                if (i == 60) {
                    require_true(backend.live_cells() == 77 && backend.cells().at(12).token_id == 70002 &&
                                 backend.cells().at(16).token_id == 80000,
                                 "unused recall slots preserve all evicted turn tokens");
                }
            }
            // Of 84 spare slots, 21 keep the question and answer opening.
            // The newest 63 evicted tokens immediately precede the live ring.
            require_true(backend.live_cells() == 129 && backend.cells().at(12).token_id == 70002 &&
                         backend.cells().at(15).token_id == 70005 && backend.cells().at(16).token_id == 80000 &&
                         backend.cells().at(32).token_id == 80016 && backend.cells().at(33).token_id == 80029 &&
                         backend.cells().at(95).token_id == 80091 && backend.cells().at(96).token_id == 80092 &&
                         backend.cells().at(128).token_id == 80124, "handoff preserves the prompt and answer");
            resumed.prepare_turn_and_decode_prompt({90000});
            require_true(backend.live_cells() == 46 && backend.cells().at(12).token_id == 80092 &&
                         backend.cells().at(45).token_id == 90000, "next prompt clears temporary replay tokens");
            std::vector<uint32_t> long_prompt;
            for (uint32_t i = 0; i < 64; ++i) {
                long_prompt.push_back(91000 + i);
            }
            resumed.prepare_turn_and_decode_prompt(long_prompt);
            for (uint32_t i = 0; i < 127; ++i) {
                resumed.step_generated_token(92000 + i, " ", false);
                if (i == 30) {
                    require_true(backend.live_cells() == 107 && backend.cells().at(33).token_id == 91021 &&
                                 backend.cells().at(75).token_id == 91063,
                                 "preserve the full prompt while evicted tokens fit");
                }
            }
            require_true(backend.live_cells() == 129 && backend.cells().at(12).token_id == 91000 &&
                         backend.cells().at(32).token_id == 91020 && backend.cells().at(33).token_id == 91043 &&
                         backend.cells().at(53).token_id == 91063 && backend.cells().at(54).token_id == 92052 &&
                         backend.cells().at(128).token_id == 92126, "long prompt preserves both chat boundaries");
        }
    }

    // =========================================================================
    // Phase 1: Zero-Patch Mode B stream (20 pages = 640 tokens + 19 tail tokens)
    //          with exact per-token byte piece lengths (`D52-6`, `D53-4`).
    // =========================================================================
    {
        SimulatedLlamaKvBackend backend(window, cfg.n_layer, per_tok_elems);
        auto ctrl = mugen::llamacpp::MugenLlamaController::open_session(
            cfg,
            mode_b_dir.string(),
            weights_hash,
            vocab_hash,
            backend.make_callbacks(/*enable_mode_a_dma=*/false));

        mugen::llamacpp::MugenLlamaController moved_ctrl = std::move(ctrl);
        moved_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false);

        std::vector<uint32_t> corpus;
        std::vector<uint32_t> piece_lens;
        std::string concat_pieces;
        corpus.reserve(659);
        piece_lens.reserve(659);

        for (uint32_t p = 0; p < 20; ++p) {
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t tid = (p == 2) ? (77000u + t) : (1000u + p * 40u + t);
                corpus.push_back(tid);
                const std::string pc = (p == 2 && t == 0) ? "MUGEN-77000:" : "w";
                piece_lens.push_back(static_cast<uint32_t>(pc.size()));
                concat_pieces.append(pc);
            }
        }
        for (uint32_t t = 0; t < 19; ++t) {
            corpus.push_back(88000u + t);
            // Uneven piece lengths in tail (`D53-4`): 1 byte vs 9 bytes!
            const std::string pc = (t == 18) ? "TAIL_END!" : "x";
            piece_lens.push_back(static_cast<uint32_t>(pc.size()));
            concat_pieces.append(pc);
        }

        const auto stats = moved_ctrl.ingest_streaming_tokens_with_pieces(
            corpus.data(),
            piece_lens.data(),
            corpus.size(),
            concat_pieces.data(),
            concat_pieces.size(),
            false);
        require_true(stats.first == 20, "20 pages evicted to SSD");
        require_true(backend.peak_live_cells() <= window, "Mode B peak KV cells <= 128");
        moved_ctrl.flush_session();
    }

    // Reopening with vocab_hash_mut101 (differing ONLY at token ID 101!) MUST fail closed (`D53-3`)!
    {
        SimulatedLlamaKvBackend bad_backend(window, cfg.n_layer, per_tok_elems);
        bool rejected = false;
        try {
            auto bad_ctrl = mugen::llamacpp::MugenLlamaController::open_session(
                cfg,
                mode_b_dir.string(),
                weights_hash,
                vocab_hash_mut101,
                bad_backend.make_callbacks(false));
            (void)bad_ctrl;
        } catch (const mugen::llamacpp::MugenException&) {
            rejected = true;
        }
        require_true(rejected, "mismatched vocab at token 101 rejected on reopen");
    }

    // =========================================================================
    // Phase 2: Reopen SSD session -> verify ring_tail.mgring exact restoration,
    //          Page 2 needle recall, split multi-token UTF-8 streaming (`D53-1`),
    //          and `<thi` + `nk>` mid-stream repack!
    // =========================================================================
    {
        SimulatedLlamaKvBackend backend2(window, cfg.n_layer, per_tok_elems);
        auto ctrl2 = mugen::llamacpp::MugenLlamaController::open_session(
            cfg,
            mode_b_dir.string(),
            weights_hash,
            vocab_hash,
            backend2.make_callbacks(/*enable_mode_a_dma=*/false));

        ctrl2.initialize_zone0_prefix(sink_toks, sys_toks, false);
        const uint32_t tail_restored = ctrl2.restore_session_ring_tail(false);
        require_true(tail_restored == 19, "19 un-evicted Zone 2 tail tokens restored from SSD");
        require_true(backend2.cells().count(96) == 1 && backend2.cells().at(96).token_id == 88000u,
                     "restored ring tail occupies physical Zone 2 slot 96");

        const std::vector<uint32_t> needle_prompt = {77002u, 77003u, 77004u, 77005u, 77006u};
        const mugen_turn_plan_t plan = ctrl2.prepare_turn_and_decode_prompt(needle_prompt);
        require_true(plan.n_prefill_tokens >= 32, "Mode B recalled Page 2 tokens into Zone 1");
        require_true(backend2.last_decode_had_logit(), "prompt final token computed logits");
        require_true(backend2.peak_live_cells() <= window, "reopened peak KV cells <= 128");

        bool found_needle_in_zone1 = false;
        for (int32_t pos = 32; pos < 96; ++pos) {
            auto it = backend2.cells().find(pos);
            if (it != backend2.cells().end() && it->second.token_id == 77000u) {
                found_needle_in_zone1 = true;
                break;
            }
        }
        require_true(found_needle_in_zone1, "Page 2 needle token 77000 physically present in Zone 1");

        // Stream split `<thi` + `nk>` + split multi-byte UTF-8 `'あ' = E3 81 + 82` (`D53-1`)!
        const auto newline = ctrl2.step_generated_token(91000u, "\n", true, true);
        require_true(!newline.repacked_zone1, "pre-thinking delimiter leaves the mount unchanged");
        const auto s1 = ctrl2.step_generated_token(91001u, "<thi", true, true);
        require_true(!s1.repacked_zone1, "<thi prefix does not trigger repack yet");
        const auto s2 = ctrl2.step_generated_token(91002u, "nk>", true, true);
        require_true(!s2.repacked_zone1 && s2.repack_reason == MUGEN_REPACK_THINK_START,
                     "split think tag triggers scoring without churning equivalent pages");
        require_true(backend2.last_decode_had_logit(), "s2 preserved sampling logits after repack");

        (void)ctrl2.step_generated_token(91003u, std::string("\xE3\x81", 2), true, true);
        (void)ctrl2.step_generated_token(91004u, std::string("\x82", 1), true, true);
        require_true(backend2.last_decode_had_logit(), "split UTF-8 tokens decoded without error");
        std::vector<uint32_t> query;
        mugen_selector_vtable_t selector{};
        selector.user_ctx = &query;
        selector.select_mounts = [](void* ctx, const uint32_t* tokens, uint32_t count,
                                    uint32_t, mugen_mount_candidate_t*, uint32_t, uint32_t* out_count) {
            static_cast<std::vector<uint32_t>*>(ctx)->assign(tokens, tokens + count);
            *out_count = 0;
            return 0;
        };
        ctrl2.register_selector(selector);
        for (uint32_t i = 0; i < 140; ++i) {
            ctrl2.step_generated_token(92000 + i, " ");
        }
        ctrl2.step_generated_token(93000, ".");
        require_true(query.size() == needle_prompt.size() + 129 &&
                     std::equal(needle_prompt.begin(), needle_prompt.end(), query.begin()) &&
                     query[needle_prompt.size()] == 92012 && query.back() == 93000,
                     "stream query retains prompt beyond 128 generated tokens");
        query.clear();
        ctrl2.step_generated_token(93001, "</thi");
        ctrl2.step_generated_token(93002, "nk>");
        for (uint32_t i = 0; i < 35; ++i) {
            ctrl2.step_generated_token(94000 + i, ".");
        }
        require_true(query.empty(), "closing tag during cooldown freezes answer pages");
        require_true(backend2.peak_live_cells() <= window, "post-repack peak KV cells <= 128");
    }

    // =========================================================================
    // Phase 3: Mode A Direct Pre-RoPE KV DMA + ShadowPreRopeRing shift (w_ring=64)
    // =========================================================================
    mugen_config_c_t cfg_a = cfg;
    cfg_a.w_ring = 64;
    const uint32_t window_a = cfg_a.w_pin + cfg_a.w_swap + cfg_a.w_ring;  // 160 slots
    {
        SimulatedLlamaKvBackend backend_a1(window_a, cfg_a.n_layer, per_tok_elems);
        auto ctrl_a1 = mugen::llamacpp::MugenLlamaController::open_session(
            cfg_a,
            mode_a_dir.string(),
            weights_hash,
            vocab_hash,
            backend_a1.make_callbacks(/*enable_mode_a_dma=*/true));

        ctrl_a1.initialize_zone0_prefix(sink_toks, {}, false);
        std::vector<uint32_t> stream_a(160);
        for (uint32_t i = 0; i < 160; ++i) {
            stream_a[i] = 40000u + i;
        }
        const auto st_a = ctrl_a1.ingest_streaming_tokens(stream_a.data(), stream_a.size(), "", false);
        require_true(st_a.first == 3, "Mode A evicted 3 WarmKv pages to SSD");
        require_true(backend_a1.dma_writes() > 0, "ShadowPreRopeRing refreshed shifted Zone 2 slots");
        require_true(backend_a1.peak_live_cells() <= window_a, "Mode A stream peak KV cells <= 160");
        ctrl_a1.flush_session();
    }

    {
        SimulatedLlamaKvBackend backend_a2(window_a, cfg_a.n_layer, per_tok_elems);
        auto ctrl_a2 = mugen::llamacpp::MugenLlamaController::open_session(
            cfg_a,
            mode_a_dir.string(),
            weights_hash,
            vocab_hash,
            backend_a2.make_callbacks(/*enable_mode_a_dma=*/true));

        ctrl_a2.initialize_zone0_prefix(sink_toks, {}, false);
        (void)ctrl_a2.restore_session_ring_tail(false);

        const std::vector<uint32_t> q_a = {40001u, 40002u, 40003u, 40004u};
        const mugen_turn_plan_t plan_a = ctrl_a2.prepare_turn_and_decode_prompt(q_a);
        require_true(plan_a.n_dma_pages >= 1, "Mode A scheduled Direct KV DMA mount from SSD");
        require_true(backend_a2.cells().count(32) == 1 && backend_a2.cells().at(32).via_dma,
                     "Zone 1 slot 32 populated via Mode A Direct KV DMA");
        require_true(backend_a2.peak_live_cells() <= window_a, "Mode A reopen peak KV cells <= 160");
    }

    // =========================================================================
    // Phase 4 (Devin D53-R4-1, D53-R5-1, D53-R6-1 & D53-R6-2):
    // 1. `DeepSeek-V2-Lite-Chat` (`freq_scale = 1/40`, canceled `shift_gain = 1.0` on all layers):
    //    passes `probe_kv_shift_logit_invariance` (`unit_gain_verified == true`) and streams
    //    with normal fast KV shifts (NO false startup rejection!).
    // 2. `gpt-oss` with `--rope-freq-scale 1.0` (global layer 0 `shift_gain = 1.0`, sliding-window
    //    layer 1 `shift_gain = 1.35`): caught by BOTH `has_any_non_unit_layer_shift_gain` AND
    //    `probe_kv_shift_logit_invariance` (`unit_gain_verified == false`), failing closed unless
    //    unit-gain shift / Mode A / explicit fallback is enabled!
    // 3. Unit-gain shift backend (`kv_seq_shift_unit_gain`) preserves BOTH multi-layer `K` norms
    //    AND multi-layer `V` (`l0_v` & context-dependent `l1_v`) bit-for-bit across shifts!
    // =========================================================================
    {
        require_true(
            !mugen::llamacpp::has_any_non_unit_layer_shift_gain({1.0f, 1.0f}) &&
            mugen::llamacpp::has_any_non_unit_layer_shift_gain({1.0f, 1.35f}) &&
            mugen::llamacpp::has_any_non_unit_layer_shift_gain({}),
            "has_any_non_unit_layer_shift_gain evaluates every KV layer and fails closed when empty");

        // (1) DeepSeek-V2-Lite-Chat simulation: freq_scale = 1/40, canceled effective shift_gain = 1.0f
        {
            SimulatedLlamaKvBackend ds_backend(
                window_a, cfg_a.n_layer, per_tok_elems, 1.0f, 1.0f, 1.0f, 1.0f);
            const auto ds_probe = ds_backend.run_live_shift_probe(window_a);
            require_true(ds_probe.unit_gain_verified,
                         "DeepSeek-V2-Lite-Chat unit-gain YaRN passes live shift probe without rejection");
            auto ds_cb = ds_backend.make_callbacks(false);
            ds_cb.backend_has_non_unit_shift_gain = !ds_probe.unit_gain_verified;
            auto ds_ctrl =
                mugen::llamacpp::MugenLlamaController::create_volatile(cfg_a, std::move(ds_cb));
            ds_ctrl.initialize_zone0_prefix(sink_toks, {}, false);
            std::vector<uint32_t> ds_toks(96, 51000u);
            const auto ds_st = ds_ctrl.ingest_streaming_tokens(ds_toks.data(), ds_toks.size(), "", true);
            require_true(ds_st.first == 1, "DeepSeek-V2-Lite-Chat streamed & shifted normally");
        }

        // (2) gpt-oss simulation with `--rope-freq-scale 1.0`: Layer 0 global has shift_gain=1.0f,
        //     Layer 1 sliding-window retains trained 1/32 scale with shift_gain=1.35f!
        {
            SimulatedLlamaKvBackend gpt_oss_backend(
                window_a, cfg_a.n_layer, per_tok_elems, 1.0f, 1.0f, 1.35f, 1.35f);
            const auto oss_probe = gpt_oss_backend.run_live_shift_probe(window_a);
            require_true(!oss_probe.unit_gain_verified,
                         "gpt-oss sliding-window 1.35x shift amplification caught by live shift probe");
            auto oss_cb = gpt_oss_backend.make_callbacks(false);
            oss_cb.backend_has_non_unit_shift_gain = !oss_probe.unit_gain_verified;
            bool rejected_oss = false;
            try {
                auto bad_oss =
                    mugen::llamacpp::MugenLlamaController::create_volatile(cfg_a, std::move(oss_cb));
                (void)bad_oss;
            } catch (const mugen::llamacpp::MugenException& ex) {
                rejected_oss = (ex.status() == MUGEN_ERR_INVALID_CONFIG);
            }
            require_true(rejected_oss,
                         "gpt-oss non-unit SWA shift rejected fail-closed without explicit fallback");
        }

        // (3) Unit-gain shift backend (`kv_seq_shift_unit_gain`): preserves BOTH multi-layer `K` norms
        //     AND multi-layer `V` (`l0_v`, context-dependent `l1_v`) bit-for-bit across shifts!
        constexpr float kYarnMscale = 1.069f;
        {
            SimulatedLlamaKvBackend yarn_backend(
                window_a, cfg_a.n_layer, per_tok_elems,
                kYarnMscale, kYarnMscale, kYarnMscale, kYarnMscale);
            const auto y_probe = yarn_backend.run_live_shift_probe(window_a);
            require_true(!y_probe.unit_gain_verified,
                         "uncanceled 1.069x YaRN shift gain caught by live shift probe");

            auto yarn_cb = yarn_backend.make_callbacks(false);
            yarn_cb.backend_has_non_unit_shift_gain = !y_probe.unit_gain_verified;
            yarn_cb.kv_seq_shift_unit_gain = yarn_backend.make_unit_gain_shift_callback();

            auto yarn_ctrl =
                mugen::llamacpp::MugenLlamaController::create_volatile(cfg_a, std::move(yarn_cb));
            yarn_ctrl.initialize_zone0_prefix(sink_toks, {}, false);

            std::vector<uint32_t> batch1(48);
            for (uint32_t i = 0; i < 48; ++i) {
                batch1[i] = 60000u + i;
            }
            (void)yarn_ctrl.ingest_streaming_tokens(batch1.data(), batch1.size(), "", false);

            std::map<uint32_t, std::pair<std::vector<float>, std::vector<float>>> pre_shift_v;
            for (uint32_t off = 32; off < 48; ++off) {
                const auto& c = yarn_backend.cells().at(96 + static_cast<int32_t>(off));
                pre_shift_v[c.token_id] = {c.l0_v, c.l1_v};
            }

            std::vector<uint32_t> batch2(32);
            for (uint32_t i = 0; i < 32; ++i) {
                batch2[i] = 60048u + i;
            }
            const auto s_ev1 =
                yarn_ctrl.ingest_streaming_tokens(batch2.data(), batch2.size(), "", true);
            require_true(s_ev1.first == 1, "Page 0 evicted and surviving tokens shifted");

            for (uint32_t i = 0; i < 16; ++i) {
                const int32_t dst_slot = 96 + static_cast<int32_t>(i);
                const uint32_t expected_tok = 60032u + i;
                const auto& c = yarn_backend.cells().at(dst_slot);
                require_true(c.token_id == expected_tok, "shifted YaRN token ID at dst_slot");
                require_true(c.l0_v == pre_shift_v.at(expected_tok).first,
                             "layer 0 V preserved identically across YaRN shift");
                require_true(c.l1_v == pre_shift_v.at(expected_tok).second,
                             "layer 1 context-dependent V preserved identically across YaRN shift");
                for (size_t e = 0; e < per_tok_elems; ++e) {
                    const float exp_k0 =
                        kYarnMscale * std::sin(static_cast<float>(expected_tok * 7u + e) * 0.03f);
                    const float exp_k1 =
                        kYarnMscale * std::sin(static_cast<float>(expected_tok * 13u + e) * 0.027f);
                    require_true(
                        std::fabs(c.l0_k[e] - exp_k0) < 1e-5f &&
                        std::fabs(c.l1_k[e] - exp_k1) < 1e-5f,
                        "multi-layer YaRN K norms invariant after shift");
                }
            }
        }
    }

    // =========================================================================
    // Phase 5 (Phase 10-2 & 10-3: F-W26, F-W27, F-W28, F-W29):
    // - F-W26/F-W27: recommend_config_for_kv_budget sizing + Direct-First zero kv_seq_rm within W
    //   and smooth crossover to 4W.
    // - F-W28: ContiguousReplay LCP delta truncation skips re-decoding shared Zone 0 + Zone 1 prefix!
    // - F-W29: Recurrent SSM backend rejecting partial kv_seq_rm(p0 > 0) falls back to full reset!
    // =========================================================================
    {
        const auto rec_w =
            mugen::llamacpp::recommend_config_for_kv_budget(cfg, 32ULL * 1024ULL * 1024ULL, 128u);
        const auto rec_4w =
            mugen::llamacpp::recommend_config_for_kv_budget(cfg, 128ULL * 1024ULL * 1024ULL, 128u);
        require_true(rec_w.w_pin >= 128u && (rec_w.w_swap % rec_w.page_tokens) == 0u &&
                     (rec_w.w_ring % rec_w.page_tokens) == 0u,
                     "F-W26 recommend_config_for_kv_budget produces page-aligned 3-zone config");
        require_true((rec_4w.w_pin + rec_4w.w_swap + rec_4w.w_ring) >
                     2u * (rec_w.w_pin + rec_w.w_swap + rec_w.w_ring),
                     "F-W27 4x VRAM budget scales 3-zone physical window monotonically");

        // F-W26 + F-W28: ContiguousReplay backend that accepts suffix truncation (hi == -1)
        mugen_config_c_t lcp_cfg = cfg;
        lcp_cfg.w_pin = 32;
        lcp_cfg.w_swap = 64;
        lcp_cfg.w_ring = 64; // total W = 160
        SimulatedLlamaKvBackend lcp_backend(256, lcp_cfg.n_layer, per_tok_elems);
        auto lcp_cb = lcp_backend.make_callbacks(false);
        lcp_cb.mode_b_layout = ModeBLayout::ContiguousReplay;
        lcp_cb.retain_turn_on_replay = true;
        uint64_t rm_calls = 0;
        uint64_t partial_rm_calls = 0;
        lcp_cb.kv_seq_rm = [&, base_rm = lcp_cb.kv_seq_rm](int32_t seq, int32_t lo, int32_t hi) {
            ++rm_calls;
            if (lo > 0) {
                ++partial_rm_calls;
            }
            return base_rm(seq, lo, hi == -1 ? 256 : hi);
        };
        auto lcp_ctrl =
            mugen::llamacpp::MugenLlamaController::create_volatile(lcp_cfg, std::move(lcp_cb));
        lcp_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false); // 1 full reset on init
        const uint64_t rm_after_init = rm_calls;

        // F-W26: Stream 60 tokens (<= w_ring=64, well within W=160) -> strictly 0 kv_seq_rm calls!
        std::vector<uint32_t> within_w(60);
        for (uint32_t i = 0; i < 60; ++i) {
            within_w[i] = 30000u + i;
        }
        (void)lcp_ctrl.ingest_streaming_tokens(within_w.data(), within_w.size(), "", true);
        require_true(rm_calls == rm_after_init,
                     "F-W26 Direct-First within W executes strictly 0 kv_seq_rm calls");

        // F-W27 + F-W28: Stream 260 more tokens (> 2W) -> smooth crossover + LCP skips Zone 0 prefix (12 tokens)!
        std::vector<uint32_t> beyond_w(260);
        for (uint32_t i = 0; i < 260; ++i) {
            beyond_w[i] = 31000u + i;
        }
        (void)lcp_ctrl.ingest_streaming_tokens(beyond_w.data(), beyond_w.size(), "", true);
        require_true(partial_rm_calls >= 1 && lcp_ctrl.lcp_saved_tokens() >= 12,
                     "F-W28 ContiguousReplay LCP delta truncation saved Zone 0 prefix evaluations");

        // F-W29: Recurrent SSM backend rejecting partial kv_seq_rm(lo > 0) falls back cleanly to full reset!
        SimulatedLlamaKvBackend ssm_backend(256, lcp_cfg.n_layer, per_tok_elems);
        auto ssm_cb = ssm_backend.make_callbacks(false);
        ssm_cb.mode_b_layout = ModeBLayout::ContiguousReplay;
        uint64_t ssm_partial_rejects = 0;
        uint64_t ssm_full_resets = 0;
        ssm_cb.kv_seq_rm = [&, base_rm = ssm_cb.kv_seq_rm](int32_t seq, int32_t lo, int32_t hi) {
            if (lo > 0) {
                ++ssm_partial_rejects;
                return false;
            }
            ++ssm_full_resets;
            return base_rm(seq, 0, hi == -1 ? 256 : hi);
        };
        auto ssm_ctrl =
            mugen::llamacpp::MugenLlamaController::create_volatile(lcp_cfg, std::move(ssm_cb));
        ssm_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false);
        (void)ssm_ctrl.ingest_streaming_tokens(beyond_w.data(), 160, "", true);
        require_true(ssm_partial_rejects >= 1 && ssm_full_resets >= 2 && ssm_ctrl.lcp_saved_tokens() == 0,
                     "F-W29 recurrent backend rejecting partial kv_seq_rm falls back to full replay");
    }

    // =========================================================================
    // Phase 6 (Phase 12-1: F-W37 MugenSessionTelemetry JSON & Monotonic Counters):
    // Verifies last_turn_ttft_ms, prefill_evaluated_tokens, lcp_saved_tokens,
    // retained_turn_zero_copy_hits, think_repack_checks/applied/suppressed,
    // evicted_pages_total, kv_seq_rm_calls, peak_rss_bytes, and JSON export!
    // =========================================================================
    {
        mugen_config_c_t tel_cfg = cfg;
        tel_cfg.w_pin = 32;
        tel_cfg.w_swap = 64;
        tel_cfg.w_ring = 64; // W = 160
        SimulatedLlamaKvBackend tel_backend(256, tel_cfg.n_layer, per_tok_elems);
        auto tel_cb = tel_backend.make_callbacks(false);
        tel_cb.mode_b_layout = ModeBLayout::ContiguousReplay;
        tel_cb.retain_turn_on_replay = true;
        tel_cb.kv_seq_rm = [base_rm = tel_cb.kv_seq_rm](int32_t seq, int32_t lo, int32_t hi) {
            return base_rm(seq, lo, hi == -1 ? 256 : hi);
        };
        auto tel_ctrl =
            mugen::llamacpp::MugenLlamaController::create_volatile(tel_cfg, std::move(tel_cb));
        tel_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false);

        std::vector<uint32_t> hist(160);
        for (uint32_t i = 0; i < 160; ++i) {
            hist[i] = 44000u + i;
        }
        (void)tel_ctrl.ingest_streaming_tokens(hist.data(), hist.size(), "", false);
        (void)tel_ctrl.prepare_turn_and_decode_prompt({44001u, 44002u, 44003u, 44004u});
        (void)tel_ctrl.step_generated_token(81000u, "<think>", true, true);
        for (uint32_t i = 1; i <= 80; ++i) {
            (void)tel_ctrl.step_generated_token(81000u + i, " ", true, false);
        }

        const auto snap = tel_ctrl.telemetry();
        require_true(snap.last_turn_ttft_ms >= 0.0, "F-W37 non-negative last_turn_ttft_ms");
        require_true(snap.prefill_evaluated_tokens > 0, "F-W37 prefill_evaluated_tokens > 0");
        require_true(snap.lcp_saved_tokens >= 12, "F-W37 lcp_saved_tokens >= Zone 0 prefix");
        require_true(snap.evicted_pages_total >= 3, "F-W37 evicted_pages_total counted");
        require_true(snap.retained_turn_zero_copy_hits >= 1, "F-W37 retained_turn_zero_copy_hits >= 1");
        require_true(snap.think_repack_checks >= 1 &&
                     (snap.think_repack_applied + snap.think_repack_suppressed == snap.think_repack_checks),
                     "F-W37 think repack checks partitioned into applied + suppressed");
        require_true(snap.kv_seq_rm_calls >= 1, "F-W37 kv_seq_rm_calls counted");
#if defined(__unix__) || defined(__APPLE__)
        require_true(snap.peak_rss_bytes > 0, "F-W37 peak_rss_bytes > 0 on POSIX");
#endif
        const std::string tel_json = snap.to_json();
        require_true(
            tel_json.find("\"last_turn_ttft_ms\":") != std::string::npos &&
            tel_json.find("\"lcp_saved_tokens\":") != std::string::npos &&
            tel_json.find("\"think_repack_suppressed\":") != std::string::npos &&
            tel_json.find("\"retained_turn_zero_copy_hits\":") != std::string::npos &&
            tel_json.find("\"peak_rss_bytes\":") != std::string::npos,
            "F-W37 telemetry JSON schema contains all required keys");

        tel_ctrl.reset_telemetry();
        const auto cleared = tel_ctrl.telemetry();
        require_true(cleared.prefill_evaluated_tokens == 0 && cleared.lcp_saved_tokens == 0 &&
                     cleared.evicted_pages_total == 0 && cleared.think_repack_checks == 0,
                     "F-W37 reset_telemetry resets session counters cleanly");
    }

    // =========================================================================
    // Phase 7 (v0.3 Phase 13: Elastic Direct-First Borrowing — F-D03, F-D04, F-D05):
    // - F-D03: Ingesting up to W - anchor_used (148 tokens > w_ring=32 inside W=160)
    //   performs strictly 0 evictions and 0 kv_seq_rm calls after Zone 0 init!
    // - F-D04: Initial long prompt (130 tokens > w_ring=32, 12 + 130 <= W=160)
    //   suffers 0 middle-trimming and preserves every single token in [0, 142)!
    // - F-D05: Overflowing W -> W + 96 smoothly transitions to 3-zone SSD paging,
    //   reclaims borrowed slots on Zone 1 mount without exceeding W=160, and
    //   round-trips cleanly across close & reopen!
    // =========================================================================
    {
        mugen_config_c_t el_cfg = cfg;
        el_cfg.w_pin = 32;
        el_cfg.w_swap = 96;
        el_cfg.w_ring = 32; // W = 160, page_tokens = 32, evict_batch_pages = 1
        const uint32_t el_window = el_cfg.w_pin + el_cfg.w_swap + el_cfg.w_ring;

        // F-D03 & F-D05: Persistent SSD session ingest up to full W, then overflow & reopen
        const fs::path el_session_dir = base_tmp / "phase13_elastic_session";
        {
            SimulatedLlamaKvBackend el_backend(el_window, el_cfg.n_layer, per_tok_elems);
            auto el_cb = el_backend.make_callbacks(false);
            el_cb.mode_b_layout = ModeBLayout::ContiguousShift;
            el_cb.retain_turn_on_replay = true;
            el_cb.elastic_direct_borrow = true;
            el_cb.kv_seq_rm = [base_rm = el_cb.kv_seq_rm, el_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(el_window) : hi);
            };
            auto el_ctrl = mugen::llamacpp::MugenLlamaController::open_session(
                el_cfg,
                el_session_dir.string(),
                weights_hash,
                vocab_hash,
                std::move(el_cb));
            el_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false); // 4 + 8 = 12 Zone 0 tokens
            const uint64_t rm_after_z0 = el_ctrl.telemetry().kv_seq_rm_calls;

            // Stream 148 tokens (12 + 148 == 160 == W, 4.625x larger than w_ring=32!)
            std::vector<uint32_t> full_w_doc(148);
            for (uint32_t i = 0; i < 148; ++i) {
                full_w_doc[i] = 71000u + i;
            }
            const auto st_in_w =
                el_ctrl.ingest_streaming_tokens(full_w_doc.data(), full_w_doc.size(), "", false);
            require_true(st_in_w.first == 0 && el_ctrl.telemetry().evicted_pages_total == 0,
                         "F-D03 zero evicted pages when ingesting 148 tokens inside W=160");
            require_true(el_ctrl.telemetry().kv_seq_rm_calls == rm_after_z0,
                         "F-D03 zero kv_seq_rm calls during full-window W direct ingest");
            require_true(el_backend.cells().size() == el_window && el_backend.peak_live_cells() == el_window,
                         "F-D03 100% of physical window W=160 utilized directly");

            // F-D05: Stream 96 more tokens (W -> W + 96) -> evicts 3 pages smoothly, then recall page 0!
            std::vector<uint32_t> over_doc(96);
            for (uint32_t i = 0; i < 96; ++i) {
                over_doc[i] = 72000u + i;
            }
            const auto st_over =
                el_ctrl.ingest_streaming_tokens(over_doc.data(), over_doc.size(), "", false);
            require_true(st_over.first == 3, "F-D05 exact 3 pages evicted on W -> W+96 overflow");
            require_true(el_backend.peak_live_cells() <= el_window,
                         "F-D05 peak live KV cells strictly bounded by W=160 during overflow");

            // Query matching evicted page 0 (`71000..71003`) triggers Zone 1 mount & borrowed-ring reclamation!
            const mugen_turn_plan_t plan_rec =
                el_ctrl.prepare_turn_and_decode_prompt({71001u, 71002u, 71003u, 71004u});
            require_true(plan_rec.n_dma_pages >= 1 || plan_rec.n_prefill_tokens >= 32,
                         "F-D05 Zone 1 mounted recalled page after reclaiming borrowed slots");
            require_true(el_backend.peak_live_cells() <= el_window &&
                         el_backend.cells().size() <= el_window,
                         "F-D05 active KV cells <= W=160 after Zone 1 reclamation & mount");
            const auto info1 = el_ctrl.restored_session_info();
            require_true(info1.first == 7 && info1.second == 260, "F-D05 pre-close logical cursor is 12 + 248 = 260");
            el_ctrl.flush_session();
        }

        // Reopen persistent session and verify restored evicted_pages & ring_tail parity (F-D05)
        {
            SimulatedLlamaKvBackend el_backend2(el_window, el_cfg.n_layer, per_tok_elems);
            auto el_cb2 = el_backend2.make_callbacks(false);
            el_cb2.mode_b_layout = ModeBLayout::ContiguousShift;
            el_cb2.retain_turn_on_replay = true;
            el_cb2.elastic_direct_borrow = true;
            el_cb2.kv_seq_rm = [base_rm = el_cb2.kv_seq_rm, el_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(el_window) : hi);
            };
            auto el_ctrl2 = mugen::llamacpp::MugenLlamaController::open_session(
                el_cfg,
                el_session_dir.string(),
                weights_hash,
                vocab_hash,
                std::move(el_cb2));
            el_ctrl2.initialize_zone0_prefix(sink_toks, sys_toks, false);
            const uint32_t tail_n = el_ctrl2.restore_session_ring_tail(false);
            const auto info2 = el_ctrl2.restored_session_info();
            require_true(info2.first == 7 && tail_n == 24 && info2.second == 260,
                         "F-D05 reopened elastic session preserves exact 260 (12 Zone0 + 248 Zone2) logical cursor");
            require_true(el_backend2.peak_live_cells() <= el_window,
                         "F-D05 reopened elastic session stays within W=160");
        }

        // F-D04: Initial long prompt (130 tokens > w_ring=32, 12 + 130 = 142 <= W=160) has ZERO middle-trimming!
        {
            SimulatedLlamaKvBackend p_backend(el_window, el_cfg.n_layer, per_tok_elems);
            auto p_cb = p_backend.make_callbacks(false);
            p_cb.mode_b_layout = ModeBLayout::ContiguousShift;
            p_cb.retain_turn_on_replay = true;
            p_cb.elastic_direct_borrow = true;
            p_cb.kv_seq_rm = [base_rm = p_cb.kv_seq_rm, el_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(el_window) : hi);
            };
            auto p_ctrl = mugen::llamacpp::MugenLlamaController::create_volatile(el_cfg, std::move(p_cb));
            p_ctrl.initialize_zone0_prefix(sink_toks, sys_toks, false);

            std::vector<uint32_t> long_prompt(130);
            for (uint32_t i = 0; i < 130; ++i) {
                long_prompt[i] = 75000u + i;
            }
            (void)p_ctrl.prepare_turn_and_decode_prompt(long_prompt);
            require_true(p_ctrl.telemetry().evicted_pages_total == 0,
                         "F-D04 zero evictions on 130-token initial prompt inside W=160");
            require_true(p_backend.cells().size() == 12u + 130u,
                         "F-D04 zero middle-trimming: all 142 tokens remain live in KV cache");
            for (uint32_t i = 0; i < 130; ++i) {
                const int32_t pos = static_cast<int32_t>(12u + i);
                require_true(p_backend.cells().count(pos) == 1 &&
                             p_backend.cells().at(pos).token_id == 75000u + i,
                             "F-D04 middle prompt token preserved verbatim at exact contiguous position");
            }
        }
    }

    // =========================================================================
    // Phase 8 (v0.3 Phase 15: KV Quantization, Flash-Attn, YaRN & VRAM Budget — F-D11..F-D15):
    // =========================================================================
    {
        using mugen::llamacpp::DirectRopeYarnConfig;
        using mugen::llamacpp::LlamaFlashAttnMode;
        using mugen::llamacpp::LlamaKvCacheType;
        using mugen::llamacpp::LlamaRopeScalingMode;

        // F-D11 & F-D12: KV cache type & Flash Attention parsing + fail-closed V-quant guard
        LlamaKvCacheType tk = LlamaKvCacheType::F16;
        LlamaKvCacheType tv = LlamaKvCacheType::F16;
        LlamaFlashAttnMode fa = LlamaFlashAttnMode::Auto;
        require_true(
            mugen::llamacpp::parse_llama_kv_cache_type("Q8_0", tk) && tk == LlamaKvCacheType::Q8_0 &&
            mugen::llamacpp::parse_llama_kv_cache_type("q4_0", tv) && tv == LlamaKvCacheType::Q4_0 &&
            !mugen::llamacpp::parse_llama_kv_cache_type("fp8_unknown", tk),
            "F-D11/F-D12 KV cache type parser accepts f16/bf16/q8_0/q4_0 and rejects unknown types");
        require_true(
            mugen::llamacpp::parse_llama_flash_attn_mode("auto", fa) && fa == LlamaFlashAttnMode::Auto &&
            !mugen::llamacpp::parse_llama_flash_attn_mode("bogus", fa),
            "F-D12 Flash Attention parser validates modes");
        require_true(
            mugen::llamacpp::effective_flash_attn_mode(tk, tv, LlamaFlashAttnMode::Auto) ==
                LlamaFlashAttnMode::On,
            "F-D11 quantized V cache promotes Flash Attention Auto -> On");
        std::string compat_err;
        require_true(
            !mugen::llamacpp::validate_kv_cache_flash_attn_compat(
                tk, tv, LlamaFlashAttnMode::Off, &compat_err) &&
                !compat_err.empty(),
            "F-D12 quantized V cache with --flash-attn off fails closed");

        // F-D13 & F-D14: RoPE scaling & YaRN factor / beta / orig_ctx validation
        DirectRopeYarnConfig yc{};
        yc.yarn_factor = 4.0f;
        yc.yarn_factor_set = true;
        std::string rope_err;
        require_true(
            mugen::llamacpp::resolve_and_validate_rope_yarn_config(yc, 32768u, "", &rope_err) &&
                yc.scaling_mode == LlamaRopeScalingMode::Yarn &&
                std::fabs(yc.freq_scale - 0.25f) < 1e-6f &&
                yc.yarn_orig_ctx == 32768u,
            "F-D13 --yarn-factor 4.0 auto-derives freq_scale=0.25, Yarn mode, and orig_ctx=32768");

        DirectRopeYarnConfig bad_beta{};
        bad_beta.scaling_mode = LlamaRopeScalingMode::Yarn;
        bad_beta.yarn_beta_fast = 1.0f;
        bad_beta.yarn_beta_slow = 8.0f;
        require_true(
            !mugen::llamacpp::resolve_and_validate_rope_yarn_config(bad_beta, 4096u, "", &rope_err),
            "F-D14 beta_fast <= beta_slow fails closed");

        DirectRopeYarnConfig bad_conflict{};
        bad_conflict.yarn_factor = 4.0f;
        bad_conflict.yarn_factor_set = true;
        bad_conflict.freq_scale = 0.5f;
        bad_conflict.freq_scale_set = true;
        require_true(
            !mugen::llamacpp::resolve_and_validate_rope_yarn_config(bad_conflict, 4096u, "", &rope_err),
            "F-D14 contradictory --yarn-factor and --rope-freq-scale fails closed");

        // F-D15: Asymmetric K/V VRAM budget auto-window sizing (1 GiB budget on 8B GQA geometry)
        mugen_config_c_t g8b{};
        require_true(mugen_default_config(&g8b) == MUGEN_OK, "default 8B config");
        const uint64_t one_gib = 1024ULL * 1024ULL * 1024ULL;
        const auto c_f16 = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
            g8b, one_gib, LlamaKvCacheType::F16, LlamaKvCacheType::F16, true, 256u);
        const auto c_q8 = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
            g8b, one_gib, LlamaKvCacheType::Q8_0, LlamaKvCacheType::Q8_0, true, 256u);
        const auto c_q4 = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
            g8b, one_gib, LlamaKvCacheType::Q4_0, LlamaKvCacheType::Q4_0, true, 256u);
        const auto c_asym = mugen::llamacpp::recommend_config_for_llamacpp_kv_budget(
            g8b, one_gib, LlamaKvCacheType::Q8_0, LlamaKvCacheType::Q4_0, true, 256u);

        const uint32_t w_f16 = c_f16.w_pin + c_f16.w_swap + c_f16.w_ring;
        const uint32_t w_q8 = c_q8.w_pin + c_q8.w_swap + c_q8.w_ring;
        const uint32_t w_q4 = c_q4.w_pin + c_q4.w_swap + c_q4.w_ring;
        const uint32_t w_asym = c_asym.w_pin + c_asym.w_swap + c_asym.w_ring;
        require_true(w_f16 == 8192u && w_q8 == 15360u && w_asym == 20160u && w_q4 == 29120u,
                     "F-D15 exact ggml block KV budget expands 8192 -> 15360 (Q8) -> 20160 (Q8/Q4) -> 29120 (Q4)");
        require_true(c_q4.w_ring * 100ULL >= 85ULL * w_q4,
                     "F-D15 --direct-first assigns >= 85% of physical window directly to Zone 2");

        // Verify recommended large Q4 config actually instantiates a live MugenEngine cleanly
        mugen_engine_t* test_eng = nullptr;
        require_true(mugen_engine_create(&c_q4, &test_eng) == MUGEN_OK && test_eng != nullptr,
                     "F-D15 recommended Q4 direct-first config creates live MugenEngine");
        mugen_engine_destroy(test_eng);
    }

    // =========================================================================
    // Phase 9 (v0.3 Phase 16: Zero-Recompute SSD Direct-KV Snapshot — F-D16..F-D20):
    // - F-D16/F-D17: Atomic direct_kv.mgkv + direct_kv.mgkv.meta publication & CRC32C validation.
    // - F-D18: Cold reopen restores 12 Zone 0 + 136 Zone 2 = 148 KV cells with 0 Transformer
    //   decode calls (`prefill_evaluated_tokens == 0`, `direct_kv_restored_tokens == 148`)!
    // - F-D19: Next turn after snapshot restore produces bit-identical multi-layer KV tensors
    //   (including causal context-dependent Layer 1 V!) to an uninterrupted live session!
    // - F-D20: Corrupting direct_kv.mgkv or changing K/V cache type invalidates the snapshot
    //   without touching engine cursor and falls back cleanly to ring_tail.mgring re-decode!
    // =========================================================================
    {
        mugen_config_c_t snap_cfg = cfg;
        snap_cfg.w_pin = 32;
        snap_cfg.w_swap = 96;
        snap_cfg.w_ring = 32; // W = 160
        const uint32_t snap_window = snap_cfg.w_pin + snap_cfg.w_swap + snap_cfg.w_ring;
        const fs::path snap_dir = base_tmp / "phase16_direct_kv_snapshot";

        std::vector<uint32_t> doc136(136);
        for (uint32_t i = 0; i < 136; ++i) {
            doc136[i] = 88000u + i;
        }
        const std::vector<uint32_t> follow_q = {88100u, 88101u, 88102u, 88103u};
        std::map<int32_t, SimulatedKvCell> uninterrupted_cells;

        // 1. Live session: ingest 136 tokens (12 + 136 = 148 <= W=160), flush snapshot,
        //    then run follow_q to capture uninterrupted reference multi-layer KV cells!
        {
            SimulatedLlamaKvBackend b_live(snap_window, snap_cfg.n_layer, per_tok_elems);
            auto cb_live = b_live.make_callbacks(false);
            cb_live.mode_b_layout = ModeBLayout::ContiguousShift;
            cb_live.retain_turn_on_replay = true;
            cb_live.elastic_direct_borrow = true;
            cb_live.snapshot_cache_type_k = 2; // Q8_0
            cb_live.snapshot_cache_type_v = 3; // Q4_0
            cb_live.kv_seq_rm = [base_rm = cb_live.kv_seq_rm, snap_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(snap_window) : hi);
            };
            auto c_live = mugen::llamacpp::MugenLlamaController::open_session(
                snap_cfg, snap_dir.string(), weights_hash, vocab_hash, std::move(cb_live));
            c_live.initialize_zone0_prefix(sink_toks, sys_toks, false);
            (void)c_live.ingest_streaming_tokens(doc136.data(), doc136.size(), "", false);
            c_live.flush_session();

            require_true(fs::exists(snap_dir / "direct_kv.mgkv") &&
                         fs::exists(snap_dir / "direct_kv.mgkv.meta"),
                         "F-D16 direct_kv.mgkv and direct_kv.mgkv.meta published atomically");

            // Reference uninterrupted continuation in a separate volatile twin
            SimulatedLlamaKvBackend b_ref(snap_window, snap_cfg.n_layer, per_tok_elems);
            auto cb_ref = b_ref.make_callbacks(false);
            cb_ref.mode_b_layout = ModeBLayout::ContiguousShift;
            cb_ref.retain_turn_on_replay = true;
            cb_ref.elastic_direct_borrow = true;
            cb_ref.kv_seq_rm = [base_rm = cb_ref.kv_seq_rm, snap_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(snap_window) : hi);
            };
            auto c_ref = mugen::llamacpp::MugenLlamaController::create_volatile(snap_cfg, std::move(cb_ref));
            c_ref.initialize_zone0_prefix(sink_toks, sys_toks, false);
            (void)c_ref.ingest_streaming_tokens(doc136.data(), doc136.size(), "", false);
            (void)c_ref.prepare_turn_and_decode_prompt(follow_q);
            uninterrupted_cells = b_ref.cells();
        }

        // 2. Cold restart #1: restore directly from SSD Direct-KV snapshot with ZERO decode calls!
        {
            SimulatedLlamaKvBackend b_cold(snap_window, snap_cfg.n_layer, per_tok_elems);
            auto cb_cold = b_cold.make_callbacks(false);
            cb_cold.mode_b_layout = ModeBLayout::ContiguousShift;
            cb_cold.retain_turn_on_replay = true;
            cb_cold.elastic_direct_borrow = true;
            cb_cold.snapshot_cache_type_k = 2;
            cb_cold.snapshot_cache_type_v = 3;
            cb_cold.kv_seq_rm = [base_rm = cb_cold.kv_seq_rm, snap_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(snap_window) : hi);
            };
            auto c_cold = mugen::llamacpp::MugenLlamaController::open_session(
                snap_cfg, snap_dir.string(), weights_hash, vocab_hash, std::move(cb_cold));
            const bool restored_ok = c_cold.try_restore_direct_kv_snapshot(sink_toks, sys_toks);
            require_true(restored_ok, "F-D18 try_restore_direct_kv_snapshot succeeded");
            require_true(c_cold.telemetry().prefill_evaluated_tokens == 0 &&
                         c_cold.telemetry().direct_kv_restored_tokens == 148 &&
                         c_cold.telemetry().to_json().find("\"direct_kv_restored_tokens\":148") != std::string::npos,
                         "F-D18 148 tokens restored from SSD KV snapshot with 0 Transformer decode evaluations");

            // F-D19: Run follow_q and verify ONLY 4 prompt tokens are decoded and ALL 152 KV cells
            // match the uninterrupted reference bit-for-bit (including causal Layer 1 V!)
            (void)c_cold.prepare_turn_and_decode_prompt(follow_q);
            require_true(c_cold.telemetry().prefill_evaluated_tokens == 4,
                         "F-D18/F-D19 follow-up turn evaluated strictly the 4 new prompt tokens");
            require_true(b_cold.cells().size() == uninterrupted_cells.size(),
                         "F-D19 restored KV cell count matches uninterrupted session");
            for (const auto& kv_pair : uninterrupted_cells) {
                const auto& got = b_cold.cells().at(kv_pair.first);
                require_true(got.token_id == kv_pair.second.token_id &&
                             got.l0_k == kv_pair.second.l0_k &&
                             got.l0_v == kv_pair.second.l0_v &&
                             got.l1_k == kv_pair.second.l1_k &&
                             got.l1_v == kv_pair.second.l1_v,
                             "F-D19 bit-identical multi-layer K/V parity after Direct-KV cold restart");
            }
            c_cold.flush_session();
        }

        // 3. F-D20: Corrupt 1 byte in direct_kv.mgkv -> snapshot rejected & invalidated,
        //    automatic fallback to initialize_zone0_prefix + restore_session_ring_tail succeeds 100%!
        {
            const fs::path kv_blob_p = snap_dir / "direct_kv.mgkv";
            {
                std::fstream corrupt_fs(kv_blob_p, std::ios::in | std::ios::out | std::ios::binary);
                char byte0 = 0;
                corrupt_fs.read(&byte0, 1);
                byte0 = static_cast<char>(byte0 ^ 0x55);
                corrupt_fs.seekp(0);
                corrupt_fs.write(&byte0, 1);
            }

            SimulatedLlamaKvBackend b_fb(snap_window, snap_cfg.n_layer, per_tok_elems);
            auto cb_fb = b_fb.make_callbacks(false);
            cb_fb.mode_b_layout = ModeBLayout::ContiguousShift;
            cb_fb.retain_turn_on_replay = true;
            cb_fb.elastic_direct_borrow = true;
            cb_fb.snapshot_cache_type_k = 2;
            cb_fb.snapshot_cache_type_v = 3;
            cb_fb.kv_seq_rm = [base_rm = cb_fb.kv_seq_rm, snap_window](int32_t seq, int32_t lo, int32_t hi) {
                return base_rm(seq, lo, hi == -1 ? static_cast<int32_t>(snap_window) : hi);
            };
            auto c_fb = mugen::llamacpp::MugenLlamaController::open_session(
                snap_cfg, snap_dir.string(), weights_hash, vocab_hash, std::move(cb_fb));
            require_true(!c_fb.try_restore_direct_kv_snapshot(sink_toks, sys_toks),
                         "F-D20 corrupted direct_kv.mgkv detected by CRC32C and rejected");
            require_true(!fs::exists(snap_dir / "direct_kv.mgkv.meta"),
                         "F-D20 stale corrupted snapshot metadata cleaned up automatically");

            c_fb.initialize_zone0_prefix(sink_toks, sys_toks, false);
            const uint32_t fb_tail = c_fb.restore_session_ring_tail(false);
            require_true(fb_tail == 140 && b_fb.cells().size() == 152,
                         "F-D20 fallback to ring_tail.mgring re-decoded all 12 + 140 = 152 tokens cleanly");
        }
    }

    std::error_code ec;
    fs::remove_all(base_tmp, ec);
    std::printf(
        "llamacpp_e2e_harness ok: window=%u, mode_b_pages=20+19tail, mode_a_dma_verified=true\n",
        window);
    return 0;
}
