#ifndef MUGEN_H
#define MUGEN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MUGEN_OK = 0,
    MUGEN_ERR_NULL_PTR = 1,
    MUGEN_ERR_INVALID_CONFIG = 2,
    MUGEN_ERR_CAPACITY = 3,
    MUGEN_ERR_CORRUPT = 4,
    MUGEN_ERR_PANIC = 5,
    MUGEN_ERR_INTERNAL = 6
} mugen_status_t;

#define MUGEN_QUANT_FP16 ((uint8_t)0)
#define MUGEN_QUANT_BF16 ((uint8_t)1)
#define MUGEN_QUANT_Q8_0 ((uint8_t)2)
#define MUGEN_QUANT_Q4_0 ((uint8_t)3)

typedef struct mugen_engine mugen_engine_t;

typedef struct {
    uint32_t w_pin;
    uint32_t w_swap;
    uint32_t w_ring;
    uint32_t sink_tokens;
    uint32_t evict_batch_pages;
    uint16_t n_layer;
    uint16_t n_head_kv;
    uint16_t head_dim;
    uint16_t page_tokens;
    uint8_t  quant_type;
    float    rope_freq_base;
    float    rope_freq_scale;
} mugen_config_c_t;

typedef enum {
    MUGEN_CANDIDATE_RAW_PAGE   = 1,
    MUGEN_CANDIDATE_SYNTH_SPAN = 2
} mugen_candidate_kind_t;

typedef struct {
    mugen_candidate_kind_t kind;
    uint64_t               page_id;
    const uint32_t        *synth_tokens;
    uint32_t               n_tokens;
    float                  score;
} mugen_mount_candidate_t;

typedef struct {
    void *user_ctx;

    int (*on_page_evicted)(
        void           *user_ctx,
        uint64_t        page_id,
        uint64_t        logical_pos_start,
        const uint32_t *token_ids,
        uint32_t        n_tokens,
        const char     *utf8_text,
        size_t          utf8_len,
        int64_t         unix_ts
    );

    int (*select_mounts)(
        void                    *user_ctx,
        const uint32_t          *query_tokens,
        uint32_t                 n_query_tokens,
        uint32_t                 swap_budget_tokens,
        mugen_mount_candidate_t *out_candidates,
        uint32_t                 max_candidates,
        uint32_t                *out_count
    );
} mugen_selector_vtable_t;

typedef enum {
    MUGEN_RING_ACTION_EVICT_SHIFT = 1,
    MUGEN_RING_ACTION_WRITE_SLOTS = 2
} mugen_ring_action_kind_t;

typedef struct {
    mugen_ring_action_kind_t kind;
    uint32_t                 slot_start;
    uint32_t                 n_tokens;
    uint32_t                 shift_left_tokens;
    uint32_t                 remaining_src_start;
    uint32_t                 remaining_dst_start;
    uint32_t                 remaining_len;
    uint64_t                 logical_start;
    uint64_t                 first_evicted_page_id;
    uint32_t                 n_evicted_pages;
} mugen_ring_action_t;

typedef struct {
    uint64_t page_id;
    uint32_t slot_start;
    uint32_t n_tokens;
    uint8_t  is_reused;
} mugen_page_mount_t;

typedef struct {
    uint32_t n_reused_pages;
    uint32_t n_dma_pages;
    uint32_t prefill_slot_start;
    uint32_t n_prefill_tokens;
} mugen_turn_plan_t;

typedef enum {
    MUGEN_REPACK_NONE             = 0,
    MUGEN_REPACK_THINK_START      = 1,
    MUGEN_REPACK_THINK_END        = 2,
    MUGEN_REPACK_DELIMITER        = 3,
    MUGEN_REPACK_NOVEL_IDENTIFIER = 4
} mugen_repack_reason_t;

mugen_status_t mugen_default_config(mugen_config_c_t *out_cfg);

mugen_status_t mugen_engine_create(
    const mugen_config_c_t *cfg,
    mugen_engine_t        **out_engine
);

mugen_status_t mugen_engine_open_session(
    const mugen_config_c_t *cfg,
    const char             *session_dir_utf8,
    const uint8_t          *model_weights_hash_16b,
    uint64_t                vocab_hash,
    mugen_engine_t        **out_engine
);

mugen_status_t mugen_engine_flush_session(mugen_engine_t *engine);

mugen_status_t mugen_get_restored_session_info(
    const mugen_engine_t *engine,
    uint64_t             *out_evicted_pages,
    uint64_t             *out_next_logical_pos
);

mugen_status_t mugen_take_restored_ring_tail(
    mugen_engine_t *engine,
    uint64_t       *out_logical_start,
    uint32_t       *out_tokens,
    uint32_t       *out_token_utf8_lens,
    uint32_t        max_tokens,
    uint32_t       *out_token_count,
    char           *out_utf8,
    size_t          max_utf8_bytes,
    size_t         *out_utf8_len
);

mugen_status_t mugen_get_page_tokens(
    const mugen_engine_t *engine,
    uint64_t              page_id,
    uint32_t             *out_tokens,
    uint32_t              max_tokens,
    uint32_t             *out_count
);

void mugen_engine_destroy(mugen_engine_t *engine);

mugen_status_t mugen_engine_set_memory_limits(
    mugen_engine_t *engine,
    uint64_t        max_warm_bytes,
    uint64_t        max_host_staging_bytes
);

mugen_status_t mugen_set_ring_logical_start(
    mugen_engine_t *engine,
    uint64_t        logical_start
);

mugen_status_t mugen_pin_anchor_tokens(
    mugen_engine_t *engine,
    uint32_t        n_extra_tokens,
    uint32_t       *out_slot_start,
    uint32_t       *out_slot_end
);

mugen_status_t mugen_engine_register_selector(
    mugen_engine_t          *engine,
    mugen_selector_vtable_t  vtable
);

mugen_status_t mugen_tap_pre_rope(
    mugen_engine_t *engine,
    uint16_t        layer_idx,
    uint64_t        logical_pos,
    const float    *k_pre_ptr,
    const float    *v_ptr,
    size_t          n_floats
);

mugen_status_t mugen_step_ring(
    mugen_engine_t *engine,
    const uint32_t *new_tokens,
    uint32_t        n_new_tokens,
    uint32_t       *out_evicted_pages,
    uint32_t       *out_shifted_tokens
);

mugen_status_t mugen_step_ring_with_text(
    mugen_engine_t *engine,
    const uint32_t *new_tokens,
    uint32_t        n_new_tokens,
    const char     *utf8_text,
    size_t          utf8_len,
    uint32_t       *out_evicted_pages,
    uint32_t       *out_shifted_tokens
);

mugen_status_t mugen_step_ring_with_token_texts(
    mugen_engine_t *engine,
    const uint32_t *new_tokens,
    const uint32_t *token_utf8_lens,
    uint32_t        n_new_tokens,
    const char     *utf8_bytes,
    size_t          utf8_len,
    uint32_t       *out_evicted_pages,
    uint32_t       *out_shifted_tokens
);

mugen_status_t mugen_get_last_ring_actions(
    const mugen_engine_t *engine,
    mugen_ring_action_t  *out_actions,
    uint32_t              max_actions,
    uint32_t             *out_count
);

mugen_status_t mugen_read_ring_kv(
    const mugen_engine_t *engine,
    uint16_t              layer_idx,
    uint32_t              ring_offset,
    float                *out_k_rot,
    float                *out_v,
    size_t                n_floats
);

mugen_status_t mugen_prepare_turn_or_stream(
    mugen_engine_t    *engine,
    const uint32_t    *latest_tokens,
    uint32_t           n_tokens,
    mugen_turn_plan_t *out_plan
);

/* stream=0 begins a turn. stream=1 permits changes inside a thinking block
 * only. If *out_applied is zero, keep existing KV and ignore out_plan. */
mugen_status_t mugen_prepare_zone1(
    mugen_engine_t    *engine,
    const uint32_t    *latest_tokens,
    uint32_t           n_tokens,
    uint8_t            stream,
    mugen_turn_plan_t *out_plan,
    uint8_t           *out_applied
);

mugen_status_t mugen_observe_stream_token(
    mugen_engine_t        *engine,
    uint32_t               token_id,
    const char            *utf8_fragment,
    size_t                 utf8_len,
    uint8_t                is_novel_token,
    uint8_t               *out_should_repack,
    mugen_repack_reason_t *out_reason
);

mugen_status_t mugen_get_turn_mounts(
    const mugen_engine_t *engine,
    mugen_page_mount_t   *out_mounts,
    uint32_t              max_mounts,
    uint32_t             *out_count
);

mugen_status_t mugen_get_turn_synth_tokens(
    const mugen_engine_t *engine,
    uint32_t             *out_tokens,
    uint32_t              max_tokens,
    uint32_t             *out_count
);

mugen_status_t mugen_materialize_mounted_page_kv(
    mugen_engine_t *engine,
    uint64_t        page_id,
    uint16_t        layer_idx,
    float          *out_k_rot,
    float          *out_v,
    size_t          n_floats
);

mugen_status_t mugen_set_query_key_probe(
    mugen_engine_t *engine,
    uint16_t        layer_idx,
    const float    *k_or_q_pre_ptr,
    size_t          n_floats
);

mugen_status_t mugen_clear_query_key_probe(mugen_engine_t *engine);

/* Enables (`enabled != 0`) or disables (`enabled == 0`, default) elastic direct-first
 * borrowing of unused Zone 0 / Zone 1 physical slots by Zone 2 (#98-#100). */
mugen_status_t mugen_engine_set_elastic_direct(
    mugen_engine_t *engine,
    uint8_t         enabled
);

mugen_status_t mugen_engine_get_elastic_direct(
    const mugen_engine_t *engine,
    uint8_t              *out_enabled
);

mugen_status_t mugen_engine_ring_used(
    const mugen_engine_t *engine,
    uint32_t             *out_ring_used
);

#ifdef __cplusplus
}
#endif

#endif /* MUGEN_H */
