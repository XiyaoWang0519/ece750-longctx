/* Coarse-grained CPU kernel for Kimi MLA single-query online softmax.
 *
 * Each thread claims a small chunk of BF16 history, widens it to FP32 in its own
 * buffer and computes it from start to finish with register-blocked kernels.
 * Chunk results are folded in chunk order. The fold is parallel across columns,
 * and every element still sees the chunks in the same order, so the output does
 * not depend on thread count or claim timing. All keys must be causally visible.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__)
#include <immintrin.h>
#define CPU_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define CPU_RELAX() __asm__ __volatile__("yield")
#else
#define CPU_RELAX() ((void)0)
#endif

#define LANES 16
#define ALIGNMENT 64
#define COLUMN_BLOCK 64
#define WINDOW_CHUNKS 32
#define MAX_VECTORS 8
#define FOLD_COLUMNS 32
#define MICRO 12
#define ALWAYS_INLINE static inline __attribute__((always_inline))

enum { KIMI_OK = 0, KIMI_INVALID = 1, KIMI_NONFINITE = 2, KIMI_NO_MEMORY = 3 };

typedef float vf __attribute__((vector_size(LANES * sizeof(float)), aligned(ALIGNMENT)));
typedef int32_t vi __attribute__((vector_size(LANES * sizeof(int32_t)), aligned(ALIGNMENT)));
typedef uint32_t vu __attribute__((vector_size(LANES * sizeof(uint32_t)), aligned(ALIGNMENT)));
typedef uint16_t vh __attribute__((vector_size(LANES * sizeof(uint16_t)), aligned(2)));

typedef struct kimi_pool kimi_pool;

typedef struct {
    kimi_pool *pool;
    pthread_t thread;
    int cpu, index;
    vf *scratch;
} kimi_helper;

typedef struct {
    _Alignas(ALIGNMENT) uint64_t busy_ns;
} kimi_counter;

enum { JOB_CHUNKS, JOB_FOLD, JOB_COPY };

struct kimi_pool {
    int threads, spin_us;
    kimi_helper *helpers;
    vf *caller_scratch;
    size_t scratch_vectors;

    pthread_mutex_t lock;
    pthread_cond_t wake;

    int heads, rank, shared, chunk, vectors, width;
    float scale;
    size_t slot_floats;
    float *slots;
    vf *query_latent, *query_shared, *state_numerator, *fold_keep, *fold_add;
    float *state_max, *state_denominator;
    int64_t state_tokens;

    const uint16_t *job_latent, *job_shared;
    int64_t job_chunks, job_items;
    /* One window of chunks. A chunk never crosses a span, so batching spans into one
     * window folds the same chunks in the same order as one update per span. */
    int64_t job_begin[WINDOW_CHUNKS];
    int job_length[WINDOW_CHUNKS];

    /* A gather: pieces of selected history copied into one contiguous destination. */
    const char *copy_from_latent, *copy_from_shared;
    char *copy_to_latent, *copy_to_shared;
    size_t copy_row_latent, copy_row_shared;
    int64_t *piece_from, *piece_to, *piece_tokens, piece_capacity;
    int job_kind, profile;
    uint64_t compute_ns, fold_ns, windows;
    kimi_counter *counters;

    /* Written on every claim, so kept away from the read-only job description. */
    _Alignas(ALIGNMENT) _Atomic int64_t next;
    _Alignas(ALIGNMENT) _Atomic uint64_t epoch;
    _Atomic int sleepers, stop;
    _Alignas(ALIGNMENT) _Atomic int finished, error;
    char tail_padding[ALIGNMENT];
};

ALWAYS_INLINE vf select_vf(vi mask, vf yes, vf no) {
    return (vf)((mask & (vi)yes) | (~mask & (vi)no));
}

ALWAYS_INLINE vf broadcast(float value) {
#if defined(__AVX512F__)
    return (vf)_mm512_set1_ps(value);
#else
    return value - (vf){0};
#endif
}

ALWAYS_INLINE float bf16_value(uint16_t bits) {
    uint32_t widened = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &widened, sizeof(value));
    return value;
}

/* exp(x) for x <= 0, with the Cephes single-precision polynomial. */
ALWAYS_INLINE vf exp_nonpositive(vf x) {
    const float minimum = -87.33642578125f;
    vi underflow = x < broadcast(minimum);
    vf clamped = select_vf(underflow, broadcast(minimum), x);
    vi n = __builtin_convertvector(clamped * 1.44269504088896341f - 0.5f, vi);
    vf whole = __builtin_convertvector(n, vf);
    vf r = clamped - whole * 0.693359375f + whole * 2.12194440e-4f;
    vf p = broadcast(1.9875691500e-4f);
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    vf y = p * r * r + r + 1.0f;
    y *= (vf)((n + 127) << 23);
    return select_vf(underflow, broadcast(0.f), y);
}

ALWAYS_INLINE void widen_bf16(float *restrict out, const uint16_t *restrict in, int count) {
    int i = 0;
    for (; i + LANES <= count; i += LANES) {
        vh narrow;
        memcpy(&narrow, in + i, sizeof(narrow));
        vu wide = __builtin_convertvector(narrow, vu) << 16;
        memcpy(out + i, &wide, sizeof(wide));
    }
    for (; i < count; i++) out[i] = bf16_value(in[i]);
}

#define EACH_MICRO(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)
#define MICRO_LOAD(i) vf a##i = target[2 * (i)], b##i = target[2 * (i) + 1];
#define MICRO_SAVE(i) target[2 * (i)] = a##i; target[2 * (i) + 1] = b##i;

/* Twelve tokens by two head vectors: 24 accumulators stay in registers. */
ALWAYS_INLINE void score_micro(vf *restrict target, const float *restrict values, size_t stride,
                               const vf *restrict weights, int columns) {
    EACH_MICRO(MICRO_LOAD)
    for (int j = 0; j < columns; j++) {
        const vf w0 = weights[2 * j], w1 = weights[2 * j + 1];
#define SCORE_STEP(i) { const vf x = broadcast(values[(size_t)(i) * stride + j]); a##i += x * w0; b##i += x * w1; }
        EACH_MICRO(SCORE_STEP)
#undef SCORE_STEP
    }
    EACH_MICRO(MICRO_SAVE)
}

/* Twelve columns by two head vectors, accumulated over every token. */
ALWAYS_INLINE void value_micro(vf *restrict target, const float *restrict values, size_t stride,
                               const vf *restrict probability, int tokens) {
    EACH_MICRO(MICRO_LOAD)
    for (int t = 0; t < tokens; t++) {
        const vf p0 = probability[2 * t], p1 = probability[2 * t + 1];
        const float *row = values + (size_t)t * stride;
#define VALUE_STEP(i) { const vf x = broadcast(row[i]); a##i += x * p0; b##i += x * p1; }
        EACH_MICRO(VALUE_STEP)
#undef VALUE_STEP
    }
    EACH_MICRO(MICRO_SAVE)
}

ALWAYS_INLINE void add_scores(vf *restrict scores, const float *restrict packed, size_t stride,
                              const vf *restrict weights, int columns, int tokens, const int vectors) {
    for (int block = 0; block < columns; block += COLUMN_BLOCK) {
        const int width = columns - block < COLUMN_BLOCK ? columns - block : COLUMN_BLOCK;
        const vf *block_weights = weights + block * vectors;
        int t = 0;
        if (vectors == 2)
            for (; t + MICRO <= tokens; t += MICRO)
                score_micro(scores + t * 2, packed + (size_t)t * stride + block, stride, block_weights, width);
        for (; t < tokens; t++) {
            vf sum[MAX_VECTORS];
            const float *row = packed + (size_t)t * stride + block;
            for (int v = 0; v < vectors; v++) sum[v] = scores[t * vectors + v];
            for (int j = 0; j < width; j++) {
                const vf x = broadcast(row[j]);
                for (int v = 0; v < vectors; v++) sum[v] += x * block_weights[j * vectors + v];
            }
            for (int v = 0; v < vectors; v++) scores[t * vectors + v] = sum[v];
        }
    }
}

ALWAYS_INLINE void add_values(vf *restrict numerator, const float *restrict packed, size_t stride,
                              const vf *restrict probability, int columns, int tokens, const int vectors) {
    int c = 0;
    if (vectors == 2)
        for (; c + MICRO <= columns; c += MICRO)
            value_micro(numerator + c * 2, packed + c, stride, probability, tokens);
    for (; c < columns; c++) {
        vf sum[MAX_VECTORS];
        for (int v = 0; v < vectors; v++) sum[v] = numerator[c * vectors + v];
        for (int t = 0; t < tokens; t++) {
            const vf x = broadcast(packed[(size_t)t * stride + c]);
            for (int v = 0; v < vectors; v++) sum[v] += x * probability[t * vectors + v];
        }
        for (int v = 0; v < vectors; v++) numerator[c * vectors + v] = sum[v];
    }
}

ALWAYS_INLINE int chunk_kernel(const kimi_pool *p, int64_t index, vf *restrict scores, const int vectors) {
    const int rank = p->rank, shared = p->shared;
    const size_t stride = (size_t)rank + shared;
    const int64_t begin = p->job_begin[index];
    const int tokens = p->job_length[index];
    const uint16_t *latent = p->job_latent + begin * rank;
    const uint16_t *shared_keys = p->job_shared + begin * shared;
    const float scale = p->scale;
    float *slot = p->slots + (size_t)index * p->slot_floats;
    vf *slot_max = (vf *)slot;
    vf *slot_denominator = slot_max + vectors;
    vf *slot_numerator = slot_denominator + vectors;
    float *packed = (float *)(scores + (size_t)p->chunk * vectors);

    for (int t = 0; t < tokens; t++) {
        widen_bf16(packed + (size_t)t * stride, latent + (int64_t)t * rank, rank);
        widen_bf16(packed + (size_t)t * stride + rank, shared_keys + (int64_t)t * shared, shared);
    }
    memset(scores, 0, (size_t)tokens * vectors * sizeof(vf));
    memset(slot_denominator, 0, (size_t)(rank + 1) * vectors * sizeof(vf));
    add_scores(scores, packed, stride, p->query_latent, rank, tokens, vectors);
    add_scores(scores, packed + rank, stride, p->query_shared, shared, tokens, vectors);

    vi invalid = {0};
    vf top[MAX_VECTORS];
    for (int v = 0; v < vectors; v++) top[v] = broadcast(-INFINITY);
    for (int t = 0; t < tokens; t++)
        for (int v = 0; v < vectors; v++) {
            vf score = scores[t * vectors + v] * scale;
            scores[t * vectors + v] = score;
            invalid |= (score - score) != broadcast(0.f);
            top[v] = select_vf(score > top[v], score, top[v]);
        }
    for (int lane = 0; lane < LANES; lane++)
        if (invalid[lane]) return KIMI_NONFINITE;

    vf denominator[MAX_VECTORS];
    for (int v = 0; v < vectors; v++) {
        slot_max[v] = top[v];
        denominator[v] = broadcast(0.f);
    }
    for (int t = 0; t < tokens; t++)
        for (int v = 0; v < vectors; v++) {
            vf probability = exp_nonpositive(scores[t * vectors + v] - top[v]);
            scores[t * vectors + v] = probability;
            denominator[v] += probability;
        }
    for (int v = 0; v < vectors; v++) slot_denominator[v] = denominator[v];
    add_values(slot_numerator, packed, stride, scores, rank, tokens, vectors);
    return KIMI_OK;
}

static __attribute__((noinline)) int chunk_any(const kimi_pool *p, int64_t index, vf *scores) {
    return chunk_kernel(p, index, scores, p->vectors);
}

static __attribute__((noinline)) int chunk_two(const kimi_pool *p, int64_t index, vf *scores) {
    return chunk_kernel(p, index, scores, 2);
}

/* Every element is folded with the same chunks in the same order on any team. */
static void fold_columns(const kimi_pool *p, int64_t block) {
    const int vectors = p->vectors, first = (int)block * FOLD_COLUMNS;
    const int last = p->rank - first < FOLD_COLUMNS ? p->rank : first + FOLD_COLUMNS;
    vf *restrict numerator = p->state_numerator;
    for (int64_t s = 0; s < p->job_chunks; s++) {
        const vf *restrict incoming = (const vf *)(p->slots + (size_t)s * p->slot_floats) + 2 * vectors;
        const vf *keep = p->fold_keep + s * vectors, *add = p->fold_add + s * vectors;
        for (int r = first; r < last; r++)
            for (int v = 0; v < vectors; v++)
                numerator[r * vectors + v] = numerator[r * vectors + v] * keep[v]
                                             + incoming[r * vectors + v] * add[v];
    }
}

static uint64_t now_ns(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (uint64_t)value.tv_sec * 1000000000ull + (uint64_t)value.tv_nsec;
}

static void run_job(kimi_pool *p, vf *scratch, int thread) {
    const uint64_t began = p->profile ? now_ns() : 0;
    for (;;) {
        int64_t index = atomic_fetch_add_explicit(&p->next, 1, memory_order_relaxed);
        if (index >= p->job_items) break;
        if (p->job_kind == JOB_FOLD) {
            fold_columns(p, index);
            continue;
        }
        if (p->job_kind == JOB_COPY) {
            const size_t from = (size_t)p->piece_from[index], to = (size_t)p->piece_to[index];
            const size_t tokens = (size_t)p->piece_tokens[index];
            memcpy(p->copy_to_latent + to * p->copy_row_latent,
                   p->copy_from_latent + from * p->copy_row_latent, tokens * p->copy_row_latent);
            memcpy(p->copy_to_shared + to * p->copy_row_shared,
                   p->copy_from_shared + from * p->copy_row_shared, tokens * p->copy_row_shared);
            continue;
        }
        int status = p->vectors == 2 ? chunk_two(p, index, scratch) : chunk_any(p, index, scratch);
        if (status != KIMI_OK) atomic_store_explicit(&p->error, status, memory_order_relaxed);
    }
    if (p->profile) p->counters[thread].busy_ns += now_ns() - began;
}

static uint64_t wait_for_work(kimi_pool *p, uint64_t seen) {
    uint64_t deadline = now_ns() + (uint64_t)p->spin_us * 1000ull;
    for (unsigned spin = 1;; spin++) {
        uint64_t epoch = atomic_load_explicit(&p->epoch, memory_order_acquire);
        if (epoch != seen) return epoch;
        CPU_RELAX();
        if ((spin & 255u) == 0 && now_ns() >= deadline) break;
    }
    pthread_mutex_lock(&p->lock);
    atomic_fetch_add(&p->sleepers, 1);
    uint64_t epoch;
    while ((epoch = atomic_load(&p->epoch)) == seen) pthread_cond_wait(&p->wake, &p->lock);
    atomic_fetch_sub(&p->sleepers, 1);
    pthread_mutex_unlock(&p->lock);
    return epoch;
}

static void publish(kimi_pool *p) {
    atomic_fetch_add(&p->epoch, 1);
    if (atomic_load(&p->sleepers)) {
        pthread_mutex_lock(&p->lock);
        pthread_cond_broadcast(&p->wake);
        pthread_mutex_unlock(&p->lock);
    }
}

static void *helper_main(void *argument) {
    kimi_helper *self = argument;
    kimi_pool *p = self->pool;
#if defined(__linux__)
    if (self->cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(self->cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
    uint64_t seen = 0;
    for (;;) {
        seen = wait_for_work(p, seen);
        if (atomic_load(&p->stop)) return NULL;
        run_job(p, self->scratch, self->index);
        atomic_fetch_add_explicit(&p->finished, 1, memory_order_release);
    }
}

static void *aligned_block(size_t bytes) {
    void *memory = NULL;
    size_t rounded = (bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    return posix_memalign(&memory, ALIGNMENT, rounded ? rounded : ALIGNMENT) ? NULL : memory;
}

void kimi_pool_destroy(kimi_pool *p) {
    if (!p) return;
    atomic_store(&p->stop, 1);
    publish(p);
    for (int i = 0; i < p->threads - 1; i++) {
        pthread_join(p->helpers[i].thread, NULL);
        free(p->helpers[i].scratch);
    }
    pthread_cond_destroy(&p->wake);
    pthread_mutex_destroy(&p->lock);
    free(p->helpers);
    free(p->caller_scratch);
    free(p->slots);
    free(p->query_latent);
    free(p->query_shared);
    free(p->state_numerator);
    free(p->fold_keep);
    free(p->fold_add);
    free(p->state_max);
    free(p->state_denominator);
    free(p->counters);
    free(p->piece_from);
    free(p->piece_to);
    free(p->piece_tokens);
    free(p);
}

kimi_pool *kimi_pool_create(int threads, const int *cpus, int spin_us) {
    if (threads < 1 || spin_us < 0) return NULL;
    kimi_pool *p = aligned_block(sizeof(*p));
    if (!p) return NULL;
    memset(p, 0, sizeof(*p));
    p->threads = 1;
    p->spin_us = spin_us;
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->wake, NULL);
    p->counters = aligned_block((size_t)threads * sizeof(*p->counters));
    if (!p->counters) {
        kimi_pool_destroy(p);
        return NULL;
    }
    memset(p->counters, 0, (size_t)threads * sizeof(*p->counters));
    if (threads > 1) {
        p->helpers = calloc((size_t)threads - 1, sizeof(*p->helpers));
        if (!p->helpers) {
            kimi_pool_destroy(p);
            return NULL;
        }
    }
    for (int i = 0; i < threads - 1; i++) {
        p->helpers[i].pool = p;
        p->helpers[i].cpu = cpus ? cpus[i + 1] : -1;
        p->helpers[i].index = i + 1;
        if (pthread_create(&p->helpers[i].thread, NULL, helper_main, &p->helpers[i])) {
            kimi_pool_destroy(p);
            return NULL;
        }
        p->threads++;
    }
    return p;
}

static int reserve(vf **block, size_t vectors) {
    free(*block);
    *block = aligned_block(vectors * sizeof(vf));
    return *block ? KIMI_OK : KIMI_NO_MEMORY;
}

static int reserve_scratch(kimi_pool *p, size_t vectors) {
    if (vectors <= p->scratch_vectors) return KIMI_OK;
    p->scratch_vectors = 0;
    if (reserve(&p->caller_scratch, vectors)) return KIMI_NO_MEMORY;
    for (int i = 0; i < p->threads - 1; i++)
        if (reserve(&p->helpers[i].scratch, vectors)) return KIMI_NO_MEMORY;
    p->scratch_vectors = vectors;
    return KIMI_OK;
}

int kimi_begin(kimi_pool *p, int heads, int rank, int shared, float scale,
               const float *q_latent, const float *q_shared, int chunk) {
    if (!p || heads < 1 || heads > MAX_VECTORS * LANES || rank < 1 || shared < 1 || chunk < 1
            || !q_latent || !q_shared || !isfinite(scale) || scale <= 0)
        return KIMI_INVALID;
    int vectors = (heads + LANES - 1) / LANES;
    int width = vectors * LANES;
    size_t slot_floats = (size_t)(rank + 2) * width;
    if (heads != p->heads || rank != p->rank || shared != p->shared || chunk != p->chunk) {
        p->heads = p->rank = p->shared = p->chunk = 0;
        /* Scores, then this thread's widened copy of one chunk. */
        size_t packed_bytes = (size_t)chunk * ((size_t)rank + shared) * sizeof(float);
        if (reserve_scratch(p, (size_t)chunk * vectors + (packed_bytes + sizeof(vf) - 1) / sizeof(vf)))
            return KIMI_NO_MEMORY;
        free(p->slots);
        p->slots = aligned_block(slot_floats * WINDOW_CHUNKS * sizeof(float));
        free(p->state_max);
        free(p->state_denominator);
        p->state_max = aligned_block(width * sizeof(float));
        p->state_denominator = aligned_block(width * sizeof(float));
        if (!p->slots || !p->state_max || !p->state_denominator
                || reserve(&p->query_latent, (size_t)rank * vectors)
                || reserve(&p->query_shared, (size_t)shared * vectors)
                || reserve(&p->state_numerator, (size_t)rank * vectors)
                || reserve(&p->fold_keep, (size_t)WINDOW_CHUNKS * vectors)
                || reserve(&p->fold_add, (size_t)WINDOW_CHUNKS * vectors))
            return KIMI_NO_MEMORY;
        p->heads = heads;
        p->rank = rank;
        p->shared = shared;
        p->chunk = chunk;
        p->vectors = vectors;
        p->width = width;
        p->slot_floats = slot_floats;
    }
    p->scale = scale;
    float *latent_weights = (float *)p->query_latent, *shared_weights = (float *)p->query_shared;
    memset(latent_weights, 0, (size_t)rank * width * sizeof(float));
    memset(shared_weights, 0, (size_t)shared * width * sizeof(float));
    for (int h = 0; h < heads; h++) {
        for (int r = 0; r < rank; r++) latent_weights[r * width + h] = q_latent[h * rank + r];
        for (int s = 0; s < shared; s++) shared_weights[s * width + h] = q_shared[h * shared + s];
    }
    for (int h = 0; h < width; h++) {
        p->state_max[h] = -INFINITY;
        p->state_denominator[h] = 0.f;
    }
    memset(p->state_numerator, 0, (size_t)rank * vectors * sizeof(vf));
    p->state_tokens = 0;
    return KIMI_OK;
}

static void run_team(kimi_pool *p, int kind, int64_t items) {
    p->job_kind = kind;
    p->job_items = items;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    atomic_store_explicit(&p->finished, 0, memory_order_relaxed);
    const int helpers = p->threads - 1;
    if (helpers) publish(p);
    run_job(p, p->caller_scratch, 0);
    while (atomic_load_explicit(&p->finished, memory_order_acquire) < helpers) CPU_RELAX();
}

static void fold_window(kimi_pool *p) {
    const int vectors = p->vectors;
    vf *top = (vf *)p->state_max, *denominator = (vf *)p->state_denominator;
    for (int64_t s = 0; s < p->job_chunks; s++) {
        const vf *slot = (const vf *)(p->slots + (size_t)s * p->slot_floats);
        vf *keep = p->fold_keep + s * vectors, *add = p->fold_add + s * vectors;
        for (int v = 0; v < vectors; v++) {
            const vf merged = select_vf(top[v] > slot[v], top[v], slot[v]);
            keep[v] = exp_nonpositive(top[v] - merged);
            add[v] = exp_nonpositive(slot[v] - merged);
            denominator[v] = denominator[v] * keep[v] + slot[v + vectors] * add[v];
            top[v] = merged;
        }
    }
    run_team(p, JOB_FOLD, (p->rank + FOLD_COLUMNS - 1) / FOLD_COLUMNS);
}

static int run_window(kimi_pool *p, int64_t chunks) {
    p->job_chunks = chunks;
    atomic_store_explicit(&p->error, KIMI_OK, memory_order_relaxed);
    const uint64_t began = p->profile ? now_ns() : 0;
    run_team(p, JOB_CHUNKS, chunks);
    const uint64_t computed = p->profile ? now_ns() : 0;
    int status = atomic_load_explicit(&p->error, memory_order_relaxed);
    if (status != KIMI_OK) return status;
    fold_window(p);
    if (p->profile) {
        p->compute_ns += computed - began;
        p->fold_ns += now_ns() - computed;
        p->windows++;
    }
    return KIMI_OK;
}

/* spans holds count pairs of token offsets (begin, end) into latent and shared. The whole
 * team works on every window, however short the individual spans are. */
int kimi_update_spans(kimi_pool *p, const uint16_t *latent, const uint16_t *shared,
                      const int64_t *spans, int64_t count) {
    if (!p || !p->heads || !latent || !shared || count < 0 || (count && !spans)) return KIMI_INVALID;
    int64_t total = 0;
    for (int64_t i = 0; i < count; i++) {
        if (spans[2 * i] < 0 || spans[2 * i + 1] < spans[2 * i]) return KIMI_INVALID;
        total += spans[2 * i + 1] - spans[2 * i];
    }
    p->job_latent = latent;
    p->job_shared = shared;
    int64_t filled = 0;
    for (int64_t i = 0; i < count; i++)
        for (int64_t at = spans[2 * i]; at < spans[2 * i + 1]; at += p->chunk) {
            const int64_t left = spans[2 * i + 1] - at;
            p->job_begin[filled] = at;
            p->job_length[filled] = (int)(left < p->chunk ? left : p->chunk);
            if (++filled == WINDOW_CHUNKS) {
                int status = run_window(p, filled);
                if (status != KIMI_OK) return status;
                filled = 0;
            }
        }
    if (filled) {
        int status = run_window(p, filled);
        if (status != KIMI_OK) return status;
    }
    p->state_tokens += total;
    return KIMI_OK;
}

int kimi_update(kimi_pool *p, const uint16_t *latent, const uint16_t *shared, int64_t tokens) {
    if (tokens < 0) return KIMI_INVALID;
    const int64_t span[2] = {0, tokens};
    return kimi_update_spans(p, latent, shared, span, 1);
}

/* Copy the spans, in order, to the start of the destination, with every thread of the team.
 * Row sizes are in bytes. Returns the number of tokens copied through *copied. */
int kimi_gather(kimi_pool *p, const void *from_latent, const void *from_shared, void *to_latent,
                void *to_shared, int64_t row_latent, int64_t row_shared, const int64_t *spans,
                int64_t count, int64_t piece, int64_t *copied) {
    if (!p || !from_latent || !from_shared || !to_latent || !to_shared || row_latent < 1
            || row_shared < 1 || count < 0 || (count && !spans) || piece < 1 || !copied)
        return KIMI_INVALID;
    int64_t pieces = 0;
    for (int64_t i = 0; i < count; i++) {
        if (spans[2 * i] < 0 || spans[2 * i + 1] < spans[2 * i]) return KIMI_INVALID;
        pieces += (spans[2 * i + 1] - spans[2 * i] + piece - 1) / piece;
    }
    if (pieces > p->piece_capacity) {
        free(p->piece_from);
        free(p->piece_to);
        free(p->piece_tokens);
        p->piece_capacity = 0;
        p->piece_from = malloc((size_t)pieces * sizeof(int64_t));
        p->piece_to = malloc((size_t)pieces * sizeof(int64_t));
        p->piece_tokens = malloc((size_t)pieces * sizeof(int64_t));
        if (!p->piece_from || !p->piece_to || !p->piece_tokens) return KIMI_NO_MEMORY;
        p->piece_capacity = pieces;
    }
    int64_t filled = 0, to = 0;
    for (int64_t i = 0; i < count; i++)
        for (int64_t at = spans[2 * i]; at < spans[2 * i + 1]; at += piece) {
            const int64_t left = spans[2 * i + 1] - at, tokens = left < piece ? left : piece;
            p->piece_from[filled] = at;
            p->piece_to[filled] = to;
            p->piece_tokens[filled++] = tokens;
            to += tokens;
        }
    p->copy_from_latent = from_latent;
    p->copy_from_shared = from_shared;
    p->copy_to_latent = to_latent;
    p->copy_to_shared = to_shared;
    p->copy_row_latent = (size_t)row_latent;
    p->copy_row_shared = (size_t)row_shared;
    if (filled) run_team(p, JOB_COPY, filled);
    *copied = to;
    return KIMI_OK;
}

void kimi_set_profile(kimi_pool *p, int enabled) {
    p->profile = enabled;
    p->compute_ns = p->fold_ns = p->windows = 0;
    for (int i = 0; i < p->threads; i++) p->counters[i].busy_ns = 0;
}

/* output: compute wall ns, fold wall ns, windows, then busy ns for each thread. */
void kimi_read_profile(const kimi_pool *p, uint64_t *output) {
    output[0] = p->compute_ns;
    output[1] = p->fold_ns;
    output[2] = p->windows;
    for (int i = 0; i < p->threads; i++) output[3 + i] = p->counters[i].busy_ns;
}

int kimi_finish(kimi_pool *p, float *output, float *lse) {
    if (!p || !p->heads || !output || !lse) return KIMI_INVALID;
    const float *numerator = (const float *)p->state_numerator;
    for (int h = 0; h < p->heads; h++) {
        float denominator = p->state_denominator[h];
        if (denominator > 0) {
            for (int r = 0; r < p->rank; r++)
                output[h * p->rank + r] = numerator[r * p->width + h] / denominator;
            lse[h] = p->state_max[h] + logf(denominator);
        } else {
            memset(output + (size_t)h * p->rank, 0, (size_t)p->rank * sizeof(float));
            lse[h] = -INFINITY;
        }
    }
    return KIMI_OK;
}
