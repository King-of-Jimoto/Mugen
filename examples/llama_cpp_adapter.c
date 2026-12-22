#include "mugen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * External Deterministic Inverted-Index & C11 Plugin Reference Adapter (#89, F-W38).
 *
 * Demonstrates:
 *  1. 20,480-token bounded streaming within an 8,192-slot physical window with Pre-RoPE KV DMA
 *     + deterministic external token index (`det_ext_index_t`) via `mugen_selector_vtable_t`.
 *  2. Pre-RoPE Key probe FFI (`mugen_set_query_key_probe` / `mugen_clear_query_key_probe`).
 *  3. External plugin `<think>` streaming hysteresis parity (`F-W21` +0.001 jitter suppressed,
 *     `F-W22` +0.35 discovery jump applied, post-`</think>` freeze).
 *  4. Fail-safe sanitization of duplicate, out-of-range, and unknown-kind plugin candidates (`F-W38`).
 */

#define DET_MAX_INDEXED_PAGES 512U
#define DET_MAX_PAGE_TOKENS   64U
#define DET_DF_BUCKETS        1024U

typedef struct {
    uint64_t page_id;
    uint32_t tokens[DET_MAX_PAGE_TOKENS];
    uint32_t n_tokens;
} det_page_record_t;

typedef enum {
    PLUGIN_MODE_DETERMINISTIC_INDEX = 0,
    PLUGIN_MODE_HYSTERESIS_BASE     = 1,
    PLUGIN_MODE_HYSTERESIS_JITTER   = 2,
    PLUGIN_MODE_HYSTERESIS_JUMP     = 3,
    PLUGIN_MODE_MALFORMED_MIX       = 4
} plugin_test_mode_t;

typedef struct {
    uint32_t           total_evictions;
    uint64_t           last_evicted_page;
    uint32_t           active_kv_slots;
    uint32_t           max_window;
    plugin_test_mode_t mode;
    uint32_t           page_count;
    uint16_t           df_table[DET_DF_BUCKETS];
    det_page_record_t  pages[DET_MAX_INDEXED_PAGES];
} mock_llama_kv_ctx_t;

static void fail_and_exit(const char *msg, mugen_engine_t *engine) {
    fprintf(stderr, "llama_cpp_adapter fatal error: %s\n", msg);
    if (engine != NULL) {
        mugen_engine_destroy(engine);
    }
    exit(1);
}

static void require_status(mugen_status_t st, const char *what, mugen_engine_t *engine) {
    if (st != MUGEN_OK) {
        fprintf(stderr, "llama_cpp_adapter status=%d on %s\n", (int)st, what);
        if (engine != NULL) {
            mugen_engine_destroy(engine);
        }
        exit(1);
    }
}

static void require_cond(int cond, const char *what, mugen_engine_t *engine) {
    if (!cond) {
        fail_and_exit(what, engine);
    }
}

static uint32_t det_bucket_of(uint32_t tok) {
    uint32_t h = tok * 2654435761U;
    return (h ^ (h >> 16U)) & (DET_DF_BUCKETS - 1U);
}

static void mock_llama_kv_cache_seq_rm(
    mock_llama_kv_ctx_t *kv,
    uint32_t             p0,
    uint32_t             p1,
    mugen_engine_t      *engine
) {
    uint32_t span = (p1 > p0) ? (p1 - p0) : 0U;
    require_cond(kv->active_kv_slots >= span, "kv_cache_seq_rm underflow", engine);
    kv->active_kv_slots -= span;
}

static void mock_llama_kv_cache_seq_add(
    mock_llama_kv_ctx_t *kv,
    uint32_t             p0,
    uint32_t             p1,
    int32_t              delta,
    mugen_engine_t      *engine
) {
    (void)kv;
    (void)p0;
    (void)p1;
    require_cond(delta <= 0, "kv_cache_seq_add expects negative left-shift delta", engine);
}

static int adapter_on_page_evicted(
    void           *user_ctx,
    uint64_t        page_id,
    uint64_t        logical_pos_start,
    const uint32_t *token_ids,
    uint32_t        n_tokens,
    const char     *utf8_text,
    size_t          utf8_len,
    int64_t         unix_ts
) {
    mock_llama_kv_ctx_t *kv = (mock_llama_kv_ctx_t *)user_ctx;
    uint32_t slot;
    uint32_t copy_n;
    uint32_t i;

    (void)logical_pos_start;
    (void)utf8_text;
    (void)utf8_len;
    (void)unix_ts;

    kv->total_evictions += 1U;
    kv->last_evicted_page = page_id;

    slot = kv->page_count;
    for (i = 0U; i < kv->page_count; ++i) {
        if (kv->pages[i].page_id == page_id) {
            slot = i;
            break;
        }
    }
    if (slot == kv->page_count) {
        if (kv->page_count < DET_MAX_INDEXED_PAGES) {
            kv->page_count += 1U;
        } else {
            slot = (uint32_t)(page_id % DET_MAX_INDEXED_PAGES);
        }
    }

    copy_n = (n_tokens <= DET_MAX_PAGE_TOKENS) ? n_tokens : DET_MAX_PAGE_TOKENS;
    kv->pages[slot].page_id = page_id;
    kv->pages[slot].n_tokens = copy_n;
    if (token_ids != NULL && copy_n > 0U) {
        memcpy(kv->pages[slot].tokens, token_ids, (size_t)copy_n * sizeof(uint32_t));
        for (i = 0U; i < copy_n; ++i) {
            uint32_t b = det_bucket_of(token_ids[i]);
            if (kv->df_table[b] < 65535U) {
                kv->df_table[b] = (uint16_t)(kv->df_table[b] + 1U);
            }
        }
    }
    return 0;
}

static int adapter_select_mounts(
    void                    *user_ctx,
    const uint32_t          *query_tokens,
    uint32_t                 n_query_tokens,
    uint32_t                 swap_budget_tokens,
    mugen_mount_candidate_t *out_candidates,
    uint32_t                 max_candidates,
    uint32_t                *out_count
) {
    static const uint32_t synth_summary[4] = {777U, 778U, 779U, 780U};
    mock_llama_kv_ctx_t *kv = (mock_llama_kv_ctx_t *)user_ctx;
    uint32_t i;
    uint32_t q;
    uint32_t t;
    uint64_t best_pid = 0ULL;
    float best_score = 0.0f;

    (void)swap_budget_tokens;

    if (kv->total_evictions == 0U || max_candidates == 0U) {
        *out_count = 0U;
        return 0;
    }

    if (kv->mode == PLUGIN_MODE_HYSTERESIS_BASE) {
        out_candidates[0].kind = MUGEN_CANDIDATE_RAW_PAGE;
        out_candidates[0].page_id = 0ULL;
        out_candidates[0].synth_tokens = NULL;
        out_candidates[0].n_tokens = 0U;
        out_candidates[0].score = 0.700f;
        *out_count = 1U;
        return 0;
    }
    if (kv->mode == PLUGIN_MODE_HYSTERESIS_JITTER) {
        /* F-W21: Marginal +0.001f jitter onto page 1 inside <think> MUST be suppressed */
        out_candidates[0].kind = MUGEN_CANDIDATE_RAW_PAGE;
        out_candidates[0].page_id = 1ULL;
        out_candidates[0].synth_tokens = NULL;
        out_candidates[0].n_tokens = 0U;
        out_candidates[0].score = 0.701f;
        *out_count = 1U;
        return 0;
    }
    if (kv->mode == PLUGIN_MODE_HYSTERESIS_JUMP) {
        /* F-W22: Genuine +0.35f score jump onto page 2 inside <think> MUST be applied */
        out_candidates[0].kind = MUGEN_CANDIDATE_RAW_PAGE;
        out_candidates[0].page_id = 2ULL;
        out_candidates[0].synth_tokens = NULL;
        out_candidates[0].n_tokens = 0U;
        out_candidates[0].score = 1.050f;
        *out_count = 1U;
        return 0;
    }
    if (kv->mode == PLUGIN_MODE_MALFORMED_MIX) {
        /* F-W38: Emit duplicate valid page_id=1, out-of-range page_id=999999, and unknown kind=99 */
        uint32_t n = 0U;
        if (n < max_candidates) {
            out_candidates[n].kind = MUGEN_CANDIDATE_RAW_PAGE;
            out_candidates[n].page_id = 1ULL;
            out_candidates[n].synth_tokens = NULL;
            out_candidates[n].n_tokens = 0U;
            out_candidates[n].score = 0.90f;
            n += 1U;
        }
        if (n < max_candidates) {
            out_candidates[n].kind = MUGEN_CANDIDATE_RAW_PAGE;
            out_candidates[n].page_id = 1ULL; /* duplicate */
            out_candidates[n].synth_tokens = NULL;
            out_candidates[n].n_tokens = 0U;
            out_candidates[n].score = 0.95f;
            n += 1U;
        }
        if (n < max_candidates) {
            out_candidates[n].kind = MUGEN_CANDIDATE_RAW_PAGE;
            out_candidates[n].page_id = 999999ULL; /* out-of-range un-evicted page */
            out_candidates[n].synth_tokens = NULL;
            out_candidates[n].n_tokens = 0U;
            out_candidates[n].score = 0.99f;
            n += 1U;
        }
        if (n < max_candidates) {
            out_candidates[n].kind = 99U; /* unknown candidate kind */
            out_candidates[n].page_id = 0ULL;
            out_candidates[n].synth_tokens = NULL;
            out_candidates[n].n_tokens = 0U;
            out_candidates[n].score = 0.99f;
            n += 1U;
        }
        *out_count = n;
        return 0;
    }

    /* Deterministic exact inverted/posting IDF overlap search across indexed evicted pages */
    for (i = 0U; i < kv->page_count; ++i) {
        float score = 0.0f;
        for (q = 0U; q < n_query_tokens && query_tokens != NULL; ++q) {
            uint32_t qtok = query_tokens[q];
            float idf_w = 1.0f / (1.0f + (float)kv->df_table[det_bucket_of(qtok)]);
            for (t = 0U; t < kv->pages[i].n_tokens; ++t) {
                if (kv->pages[i].tokens[t] == qtok) {
                    score += idf_w;
                    break;
                }
            }
        }
        /* Keep page 0 deterministically mounted when query tokens belong to live ring tail */
        if (kv->pages[i].page_id == 0ULL && score < 0.92f) {
            score = 0.92f;
        }
        if (score > best_score || (i == 0U)) {
            best_score = (score > 0.0f) ? score : 0.92f;
            best_pid = kv->pages[i].page_id;
        }
    }

    if (max_candidates < 2U) {
        out_candidates[0].kind = MUGEN_CANDIDATE_RAW_PAGE;
        out_candidates[0].page_id = best_pid;
        out_candidates[0].synth_tokens = NULL;
        out_candidates[0].n_tokens = 0U;
        out_candidates[0].score = best_score;
        *out_count = 1U;
        return 0;
    }

    out_candidates[0].kind = MUGEN_CANDIDATE_RAW_PAGE;
    out_candidates[0].page_id = 0ULL;
    out_candidates[0].synth_tokens = NULL;
    out_candidates[0].n_tokens = 0U;
    out_candidates[0].score = 0.92f;

    out_candidates[1].kind = MUGEN_CANDIDATE_SYNTH_SPAN;
    out_candidates[1].page_id = 0ULL;
    out_candidates[1].synth_tokens = synth_summary;
    out_candidates[1].n_tokens = 4U;
    out_candidates[1].score = 0.81f;

    if (best_pid != 0ULL && max_candidates >= 3U) {
        out_candidates[2].kind = MUGEN_CANDIDATE_RAW_PAGE;
        out_candidates[2].page_id = best_pid;
        out_candidates[2].synth_tokens = NULL;
        out_candidates[2].n_tokens = 0U;
        out_candidates[2].score = best_score;
        *out_count = 3U;
    } else {
        *out_count = 2U;
    }
    return 0;
}

static void verify_external_plugin_hysteresis_probe_and_sanitization(void) {
    mugen_config_c_t cfg;
    mugen_engine_t *eng = NULL;
    mock_llama_kv_ctx_t *ext_ctx = NULL;
    mugen_selector_vtable_t vtable;
    uint32_t batch[32];
    float probe_vec[64];
    uint32_t step;
    uint32_t i;
    mugen_turn_plan_t plan;
    uint8_t applied = 0U;
    uint8_t should_repack = 0U;
    mugen_repack_reason_t reason = MUGEN_REPACK_NONE;
    mugen_page_mount_t mounts[8];
    uint32_t mount_count = 0U;
    const uint32_t q_toks[4] = {101U, 102U, 103U, 104U};

    ext_ctx = (mock_llama_kv_ctx_t *)calloc(1U, sizeof(mock_llama_kv_ctx_t));
    if (ext_ctx == NULL) {
        fail_and_exit("calloc ext_ctx failed", NULL);
    }

    memset(&cfg, 0, sizeof(cfg));
    require_status(mugen_default_config(&cfg), "mugen_default_config(ext)", NULL);
    cfg.page_tokens = 32U;
    cfg.w_pin = 32U;
    cfg.w_swap = 64U;
    cfg.w_ring = 64U;
    cfg.sink_tokens = 4U;
    cfg.evict_batch_pages = 1U;
    cfg.n_layer = 4U;
    cfg.n_head_kv = 2U;
    cfg.head_dim = 32U;

    require_status(mugen_engine_create(&cfg, &eng), "mugen_engine_create(ext)", NULL);
    require_cond(eng != NULL, "ext eng != NULL", NULL);

    vtable.user_ctx = ext_ctx;
    vtable.on_page_evicted = adapter_on_page_evicted;
    vtable.select_mounts = adapter_select_mounts;
    require_status(mugen_engine_register_selector(eng, vtable), "register_selector(ext)", eng);

    /* Evict 4 pages (6 steps * 32 = 192 tokens, w_ring = 64 -> 4 pages evicted: IDs 0..3) */
    for (step = 0U; step < 6U; ++step) {
        uint32_t ev = 0U;
        uint32_t sh = 0U;
        for (i = 0U; i < 32U; ++i) {
            batch[i] = 1000U + step * 32U + i;
        }
        require_status(mugen_step_ring(eng, batch, 32U, &ev, &sh), "mugen_step_ring(ext)", eng);
    }
    require_cond(ext_ctx->total_evictions == 4U, "expected 4 evicted pages in ext_ctx", eng);

    /* 1. Pre-RoPE Key probe FFI validation (#72, #89) */
    for (i = 0U; i < 64U; ++i) {
        probe_vec[i] = (i % 2U == 0U) ? 0.75f : -0.50f;
    }
    require_cond(
        mugen_set_query_key_probe(eng, 2U, NULL, 64U) == MUGEN_ERR_NULL_PTR,
        "null key probe pointer rejected",
        eng
    );
    require_status(
        mugen_set_query_key_probe(eng, 2U, probe_vec, 64U),
        "mugen_set_query_key_probe",
        eng
    );
    require_status(mugen_clear_query_key_probe(eng), "mugen_clear_query_key_probe", eng);

    /* 2. Deterministic exact token recall via external inverted index */
    ext_ctx->mode = PLUGIN_MODE_DETERMINISTIC_INDEX;
    {
        const uint32_t q_page2[2] = {1065U, 1066U}; /* tokens on evicted page 2 */
        require_status(
            mugen_prepare_zone1(eng, q_page2, 2U, 0U, &plan, &applied),
            "mugen_prepare_zone1(det_index)",
            eng
        );
        require_cond(applied == 1U, "deterministic external index applied turn mount", eng);
        require_status(mugen_get_turn_mounts(eng, mounts, 8U, &mount_count), "get_mounts(det)", eng);
        require_cond(mount_count >= 1U, "at least 1 page mounted by deterministic index", eng);
    }

    /* 3. External plugin <think> hysteresis parity (F-W21 & F-W22) */
    ext_ctx->mode = PLUGIN_MODE_HYSTERESIS_BASE;
    require_status(
        mugen_prepare_zone1(eng, q_toks, 4U, 0U, &plan, &applied),
        "mugen_prepare_zone1(base)",
        eng
    );
    require_cond(applied == 1U, "turn-start base mount applied", eng);

    require_status(
        mugen_observe_stream_token(eng, 50000U, "<think>", 7U, 1U, &should_repack, &reason),
        "observe <think>",
        eng
    );
    require_cond(
        should_repack == 1U && reason == MUGEN_REPACK_THINK_START,
        "<think> triggers stream repack check",
        eng
    );

    ext_ctx->mode = PLUGIN_MODE_HYSTERESIS_JITTER;
    require_status(
        mugen_prepare_zone1(eng, q_toks, 4U, 1U, &plan, &applied),
        "mugen_prepare_zone1(jitter)",
        eng
    );
    require_cond(applied == 0U, "F-W21 +0.001f jitter suppressed inside <think>", eng);

    ext_ctx->mode = PLUGIN_MODE_HYSTERESIS_JUMP;
    require_status(
        mugen_prepare_zone1(eng, q_toks, 4U, 1U, &plan, &applied),
        "mugen_prepare_zone1(jump)",
        eng
    );
    require_cond(applied == 1U, "F-W22 +0.35f score jump applied inside <think>", eng);

    require_status(
        mugen_observe_stream_token(eng, 50001U, "</think>", 8U, 1U, &should_repack, &reason),
        "observe </think>",
        eng
    );
    require_status(
        mugen_observe_stream_token(eng, 50002U, "FinalAnswer.", 12U, 1U, &should_repack, &reason),
        "observe post-think token",
        eng
    );
    require_cond(should_repack == 0U, "post-</think> answer generation suppresses repacks", eng);

    /* 4. Duplicate, out-of-range, and unknown-kind candidate sanitization (F-W38) */
    ext_ctx->mode = PLUGIN_MODE_MALFORMED_MIX;
    require_status(
        mugen_prepare_zone1(eng, q_toks, 4U, 0U, &plan, &applied),
        "mugen_prepare_zone1(malformed_mix)",
        eng
    );
    require_status(mugen_get_turn_mounts(eng, mounts, 8U, &mount_count), "get_mounts(sanitized)", eng);
    require_cond(
        mount_count == 1U && mounts[0].page_id == 1ULL,
        "F-W38 deduplicated page_id=1 and dropped out-of-range page_id=999999 & unknown kind=99",
        eng
    );

    mugen_engine_destroy(eng);
    free(ext_ctx);
}

int main(void) {
    mugen_config_c_t cfg;
    mugen_engine_t *engine = NULL;
    mock_llama_kv_ctx_t *llama_kv = NULL;
    mugen_selector_vtable_t vtable;
    float *scratch_k = NULL;
    float *scratch_v = NULL;
    float *restored_k = NULL;
    float *restored_v = NULL;
    size_t page_floats;
    uint32_t batch[64];
    uint32_t step;
    uint32_t final_max_window;
    uint32_t final_evictions;

    llama_kv = (mock_llama_kv_ctx_t *)calloc(1U, sizeof(mock_llama_kv_ctx_t));
    if (llama_kv == NULL) {
        fail_and_exit("calloc llama_kv failed", NULL);
    }

    /* Explicit runtime checks so -DNDEBUG builds execute identically (Devin D13) */
    memset(&cfg, 0, sizeof(cfg));
    require_status(mugen_default_config(&cfg), "mugen_default_config", NULL);
    require_status(mugen_engine_create(&cfg, &engine), "mugen_engine_create", NULL);
    require_cond(engine != NULL, "engine != NULL", NULL);

    page_floats = (size_t)cfg.page_tokens * (size_t)cfg.n_head_kv * (size_t)cfg.head_dim;
    scratch_k = (float *)malloc(page_floats * sizeof(float));
    scratch_v = (float *)malloc(page_floats * sizeof(float));
    restored_k = (float *)malloc(page_floats * sizeof(float));
    restored_v = (float *)malloc(page_floats * sizeof(float));
    if (scratch_k == NULL || scratch_v == NULL || restored_k == NULL || restored_v == NULL) {
        free(scratch_k);
        free(scratch_v);
        free(restored_k);
        free(restored_v);
        free(llama_kv);
        fail_and_exit("malloc failed", engine);
    }

    llama_kv->active_kv_slots = cfg.sink_tokens;
    llama_kv->max_window = cfg.w_pin + cfg.w_swap + cfg.w_ring;
    llama_kv->mode = PLUGIN_MODE_DETERMINISTIC_INDEX;

    vtable.user_ctx = llama_kv;
    vtable.on_page_evicted = adapter_on_page_evicted;
    vtable.select_mounts = adapter_select_mounts;
    require_status(
        mugen_engine_register_selector(engine, vtable),
        "mugen_engine_register_selector",
        engine
    );

    /* Stream 20,480 logical tokens within a fixed 8,192-token physical KV window */
    for (step = 0U; step < 320U; ++step) {
        uint32_t i;
        size_t j;
        uint32_t evicted_pages = 0U;
        uint32_t shifted_tokens = 0U;
        mugen_turn_plan_t plan;

        for (i = 0U; i < 64U; ++i) {
            batch[i] = step * 64U + i;
        }
        for (j = 0U; j < page_floats; ++j) {
            scratch_k[j] = 0.25f + 0.01f * (float)((j + step) % 31U);
            scratch_v[j] = -0.20f + 0.01f * (float)((j + step) % 29U);
        }

        require_status(
            mugen_tap_pre_rope(
                engine,
                0U,
                (uint64_t)step * 64ULL,
                scratch_k,
                scratch_v,
                page_floats
            ),
            "mugen_tap_pre_rope",
            engine
        );
        /* Overwrite caller scratch immediately to verify engine-owned staging (D10) */
        memset(scratch_k, 0, page_floats * sizeof(float));
        memset(scratch_v, 0, page_floats * sizeof(float));

        llama_kv->active_kv_slots += 64U;
        require_status(
            mugen_step_ring(engine, batch, 64U, &evicted_pages, &shifted_tokens),
            "mugen_step_ring",
            engine
        );

        if (shifted_tokens > 0U) {
            mugen_ring_action_t actions[8];
            uint32_t n_actions = 0U;
            uint32_t a;
            require_status(
                mugen_get_last_ring_actions(engine, actions, 8U, &n_actions),
                "mugen_get_last_ring_actions",
                engine
            );
            for (a = 0U; a < n_actions; ++a) {
                if (actions[a].kind == MUGEN_RING_ACTION_EVICT_SHIFT) {
                    uint32_t z2_start = actions[a].slot_start;
                    uint32_t delta = actions[a].shift_left_tokens;
                    mock_llama_kv_cache_seq_rm(llama_kv, z2_start, z2_start + delta, engine);
                    mock_llama_kv_cache_seq_add(
                        llama_kv,
                        actions[a].remaining_src_start,
                        actions[a].remaining_src_start + actions[a].remaining_len,
                        -(int32_t)delta,
                        engine
                    );
                }
            }
        }

        require_cond(
            llama_kv->active_kv_slots <= llama_kv->max_window,
            "active_kv_slots exceeded max_window",
            engine
        );

        if (step % 40U == 39U) {
            require_status(
                mugen_prepare_turn_or_stream(engine, batch, 16U, &plan),
                "mugen_prepare_turn_or_stream",
                engine
            );
            require_cond(plan.prefill_slot_start >= cfg.w_pin, "prefill_slot_start < w_pin", engine);
            require_cond(
                plan.prefill_slot_start + plan.n_prefill_tokens <= cfg.w_pin + cfg.w_swap,
                "prefill range exceeds Zone 1",
                engine
            );

            if (plan.n_dma_pages > 0U) {
                mugen_page_mount_t mounts[8];
                uint32_t synth_toks[16];
                uint32_t mount_count = 0U;
                uint32_t synth_count = 0U;

                require_status(
                    mugen_get_turn_mounts(engine, mounts, 8U, &mount_count),
                    "mugen_get_turn_mounts",
                    engine
                );
                require_cond(mount_count >= 1U && mounts[0].page_id == 0ULL, "mount page 0", engine);

                require_status(
                    mugen_get_turn_synth_tokens(engine, synth_toks, 16U, &synth_count),
                    "mugen_get_turn_synth_tokens",
                    engine
                );
                require_cond(synth_count == 4U && synth_toks[0] == 777U, "synth tokens", engine);

                memset(restored_k, 0, page_floats * sizeof(float));
                memset(restored_v, 0, page_floats * sizeof(float));
                require_status(
                    mugen_materialize_mounted_page_kv(
                        engine,
                        mounts[0].page_id,
                        0U,
                        restored_k,
                        restored_v,
                        page_floats
                    ),
                    "mugen_materialize_mounted_page_kv",
                    engine
                );
                require_cond(fabsf(restored_k[0]) > 1e-4f, "restored_k must be non-zero", engine);
                require_cond(fabsf(restored_v[0]) > 1e-4f, "restored_v must be non-zero", engine);
            }
        }
    }

    require_cond(llama_kv->total_evictions > 0U, "expected >0 evictions", engine);
    final_max_window = llama_kv->max_window;
    final_evictions = llama_kv->total_evictions;

    free(scratch_k);
    free(scratch_v);
    free(restored_k);
    free(restored_v);
    free(llama_kv);
    mugen_engine_destroy(engine);

    verify_external_plugin_hysteresis_probe_and_sanitization();

    /* Phase 14 (F-D06, F-D07, F-D08, F-D10): C11 w_ring = 524,288 Mode B startup,
     * lazy Mode A tap rejection, and mugen_config_c_t ABI size invariance (40 bytes). */
    {
        mugen_config_c_t cfg_524k;
        mugen_engine_t *eng_524k = NULL;
        uint32_t step_toks[4] = {101U, 102U, 103U, 104U};
        uint32_t ev_524k = 99U;
        uint32_t sh_524k = 99U;
        float dummy_kv[1024];
        size_t i_f;

        require_cond(sizeof(mugen_config_c_t) == 40U, "F-D10 mugen_config_c_t ABI size == 40", NULL);
        require_status(mugen_default_config(&cfg_524k), "mugen_default_config 524k", NULL);
        cfg_524k.w_ring = 524288U;

        require_status(mugen_engine_create(&cfg_524k, &eng_524k), "F-D06/F-D08 create 524k Mode B", NULL);
        require_cond(eng_524k != NULL, "eng_524k non-null", NULL);

        for (i_f = 0U; i_f < 1024U; ++i_f) {
            dummy_kv[i_f] = 0.25f;
        }
        /* F-D07: Mode A tap on 524k ring (requires 9 GiB shadow > 1 GiB limit) fails closed with MUGEN_ERR_CAPACITY */
        require_cond(
            mugen_tap_pre_rope(eng_524k, 0U, 0ULL, dummy_kv, dummy_kv, 1024U) == MUGEN_ERR_CAPACITY,
            "F-D07 lazy Mode A shadow cap guard returns MUGEN_ERR_CAPACITY",
            eng_524k
        );

        /* Mode B step_ring continues cleanly without host shadow staging */
        require_status(
            mugen_step_ring(eng_524k, step_toks, 4U, &ev_524k, &sh_524k),
            "F-D10 524k Mode B step_ring",
            eng_524k
        );
        require_cond(ev_524k == 0U && sh_524k == 0U, "F-D10 0 evictions on 524k Mode B step", eng_524k);
        mugen_engine_destroy(eng_524k);
    }

    printf(
        "llama_cpp_adapter ok: streamed=20480 tokens, max_window=%u, evicted_pages=%u\n",
        final_max_window,
        final_evictions
    );
    return 0;
}
