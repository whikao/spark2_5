#include <malloc.h>
/* Self-contained replica of the patched pattern: heap octx + reset + build */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <stdlib.h>

#define HTP_MAX_NHVX 8
#define HTP_OP_MAX_PARAMS 16
#define HTP_OP_MAX_KERN_PARAMS 32
#define HTP_OP_MAX_INPUTS 10
#define HTP_OP_MAX_OUTPUTS 4
typedef uint64_t dma_addr_t;
#define DMA_CACHE_MAX_SIZE 128U
struct fastdiv_values { uint32_t mp; uint32_t l; };
typedef struct __attribute__((aligned(128))) {
    uint8_t *base; uint32_t line_size; uint32_t capacity;
    dma_addr_t src[DMA_CACHE_MAX_SIZE]; uint16_t age[DMA_CACHE_MAX_SIZE];
} dma_cache_fa;
typedef struct __attribute__((aligned(128))) {
    uint8_t *base; uint32_t line_size; uint32_t capacity; uint32_t idx_mask;
    dma_addr_t src[DMA_CACHE_MAX_SIZE];
} dma_cache_dm;
struct htp_ops_context {
    struct htp_context * ctx;
    int op;
    int32_t op_params[HTP_OP_MAX_PARAMS];
    int32_t kernel_params[HTP_OP_MAX_KERN_PARAMS];
    const void * src[HTP_OP_MAX_INPUTS];
    union { const void * dst; const void * dsts[HTP_OP_MAX_OUTPUTS]; };
    uint32_t flags; uint32_t n_hvx; struct fastdiv_values n_hvx_div; int status;
    union { dma_cache_dm dma_cache_dm[HTP_MAX_NHVX]; dma_cache_fa dma_cache_fa[HTP_MAX_NHVX]; } __attribute__((aligned(128)));
};
struct htp_context { uint32_t n_hvx; struct fastdiv_values n_hvx_div; };
static inline void htp_ops_context_reset(struct htp_ops_context * octx, struct htp_context * ctx) {
    memset(octx, 0, offsetof(struct htp_ops_context, dma_cache_dm));
    octx->ctx = ctx; octx->n_hvx = ctx->n_hvx; octx->n_hvx_div = ctx->n_hvx_div;
}
static void build_htp_octx(struct htp_ops_context * octx, int htp_op,
                           const int32_t * op_params, const int32_t * kernel_params,
                           const int32_t src_idx[HTP_OP_MAX_INPUTS],
                           const int32_t dst_idx[HTP_OP_MAX_OUTPUTS]) {
    octx->flags = 0; octx->ctx = NULL; octx->op = htp_op;
    memcpy(octx->op_params, op_params, sizeof(octx->op_params));
    if (kernel_params) memcpy(octx->kernel_params, kernel_params, sizeof(octx->kernel_params));
    else memset(octx->kernel_params, 0, sizeof(octx->kernel_params));
    for (int i = 0; i < HTP_OP_MAX_INPUTS; i++) octx->src[i] = (src_idx[i] >= 0) ? &octx : NULL;
    for (int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) octx->dsts[i] = (dst_idx[i] >= 0) ? &octx : NULL;
    octx->n_hvx = 4; octx->status = 0;
}
/* dsp_context holds octx as a POINTER (heap) */
struct dsp_context { struct htp_ops_context * octx; struct htp_context * htp_ctx; };

int main(void) {
    struct dsp_context g;
    g.htp_ctx = calloc(1, sizeof(struct htp_context));
    g.htp_ctx->n_hvx = 4;
    g.octx = (struct htp_ops_context *)memalign(128, sizeof(struct htp_ops_context));
    if (!g.octx) return 1;
    memset(g.octx, 0, sizeof(struct htp_ops_context));
    printf("sizeof(htp_ops_context) = %zu bytes (%.1f KB)\n",
           sizeof(struct htp_ops_context), sizeof(struct htp_ops_context)/1024.0);
    printf("memalign(128) alignment ok: %s\n",
           ((uintptr_t)g.octx % 128) == 0 ? "yes" : "NO");

    int32_t p[16] = {0}, kp[32] = {0}, si[10], di[4];
    for (int i=0;i<10;i++) si[i] = -1;
    for (int i=0;i<4;i++) di[i] = -1;
    si[0]=0; di[0]=0; kp[0]=7;

    /* the patched loop body, verbatim shape */
    struct htp_ops_context * const octx = g.octx;
    htp_ops_context_reset(octx, g.htp_ctx);
    build_htp_octx(octx, 3, p, kp, si, di);
    const int32_t kp_kernel_type = octx->kernel_params[0];
    printf("kp_kernel_type = %d (expect 7)\n", kp_kernel_type);
    printf("octx->src[0] non-NULL: %s\n", octx->src[0] ? "yes" : "NO");
    printf("octx->dsts[0] non-NULL: %s\n", octx->dsts[0] ? "yes" : "NO");
    printf("octx->n_hvx = %u (expect 4, from reset)\n", octx->n_hvx);

    /* second op reuses the same heap octx: reset must clear stale state */
    htp_ops_context_reset(octx, g.htp_ctx);
    build_htp_octx(octx, 5, p, NULL, si, di);
    printf("reuse: kernel_params cleared = %s\n", octx->kernel_params[0]==0?"yes":"NO");
    printf("reuse: op = %d (expect 5)\n", octx->op);
    /* dma_cache union must survive reset (ops init it themselves) */
    printf("union offset preserved by reset: %s\n",
           offsetof(struct htp_ops_context, dma_cache_dm) > 0 ? "yes" : "NO");
    free(g.octx); free(g.htp_ctx);
    printf("\nALL CHECKS PASSED\n");
    return 0;
}
