#include "mugen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t total_evictions;
    uint64_t last_evicted_page;
    uint32_t active_kv_slots;
    uint32_t max_window;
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
    (void)logical_pos_start;
    (void)token_ids;
    (void)n_tokens;
    (void)utf8_text;
    (void)utf8_len;
    (void)unix_ts;
    kv->total_evictions += 1U;
    kv->last_evicted_page = page_id;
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
    (void)query_tokens;
    (void)n_query_tokens;
    (void)swap_budget_tokens;

    if (kv->total_evictions == 0U || max_candidates < 2U) {
        *out_count = 0U;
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

    *out_count = 2U;
    return 0;
}

int main(void) {
    mugen_config_c_t cfg;
    mugen_engine_t *engine = NULL;
    mock_llama_kv_ctx_t llama_kv;
    mugen_selector_vtable_t vtable;
    float *scratch_k = NULL;
    float *scratch_v = NULL;
    float *restored_k = NULL;
    float *restored_v = NULL;
    size_t page_floats;
    uint32_t batch[64];
    uint32_t step;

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
        fail_and_exit("malloc failed", engine);
    }

    memset(&llama_kv, 0, sizeof(llama_kv));
    llama_kv.active_kv_slots = cfg.sink_tokens;
    llama_kv.max_window = cfg.w_pin + cfg.w_swap + cfg.w_ring;

    vtable.user_ctx = &llama_kv;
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

        llama_kv.active_kv_slots += 64U;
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
                    mock_llama_kv_cache_seq_rm(&llama_kv, z2_start, z2_start + delta, engine);
                    mock_llama_kv_cache_seq_add(
                        &llama_kv,
                        actions[a].remaining_src_start,
                        actions[a].remaining_src_start + actions[a].remaining_len,
                        -(int32_t)delta,
                        engine
                    );
                }
            }
        }

        require_cond(
            llama_kv.active_kv_slots <= llama_kv.max_window,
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

    require_cond(llama_kv.total_evictions > 0U, "expected >0 evictions", engine);

    free(scratch_k);
    free(scratch_v);
    free(restored_k);
    free(restored_v);
    mugen_engine_destroy(engine);

    printf(
        "llama_cpp_adapter ok: streamed=20480 tokens, max_window=%u, evicted_pages=%u\n",
        llama_kv.max_window,
        llama_kv.total_evictions
    );
    return 0;
}
