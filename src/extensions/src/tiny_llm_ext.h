#pragma once

#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace tiny_llm_ext {

void load_library(const char *path);

// Week 2, Day 2: implement the wrapper and the initial vanilla path.
// Week 2, Day 3: add the decode matvec branch to the same operator.
// Week 2, Day 4: extend the same interface with SIMD-matrix scheduling.
//
// vanilla_version: 走 vanilla 分支 (use_simdgroup 为假) 时派发哪一版循环体。
// 1 = quantized_matmul_vanilla_w4a16_g128 (Day 2 原写法), 2 = _v2 (三层循环),
// 3 = _v3 (第 2 版的解码改用按位或加浮点减法), 4 = _v4 (第 3 版循环体对调 x/y 绑定)。
// 默认 4, 模型路径不传这个参数。1/2/3 留作对照组, 差别见 metal 里各 kernel 上方注释。
mx::array quantized_matmul(const mx::array &scales, const mx::array &biases, const int group_size, const int bits,
                           const mx::array &a, const mx::array &b, const bool transpose_b,
                           const bool use_simdgroup = true, const bool use_split_k = false,
                            const int vanilla_version = 4, mx::StreamOrDevice s = {});

class QuantizedMatmul : public mx::Primitive {
public:
    QuantizedMatmul(mx::Stream stream, bool use_simdgroup, bool use_split_k, int vanilla_version)
        : mx::Primitive(stream), use_simdgroup_(use_simdgroup), use_split_k_(use_split_k),
          vanilla_version_(vanilla_version) {}

    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("QuantizedMatmul has no vmap implementation.");
    }
    const char *name() const override { return "QuantizedMatmul"; }

private:
    bool use_simdgroup_;
    bool use_split_k_;
    int vanilla_version_;
};

// Week 3, Day 4: replace the readable selected-row lookup with one extension dispatch.
mx::array quantized_embedding(const mx::array &indices, const mx::array &scales, const mx::array &biases,
                              const mx::array &weight, int group_size, int bits, mx::StreamOrDevice s = {});

class QuantizedEmbedding : public mx::Primitive {
public:
    explicit QuantizedEmbedding(mx::Stream stream) : mx::Primitive(stream) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("QuantizedEmbedding has no vmap implementation.");
    }
    const char *name() const override { return "QuantizedEmbedding"; }
};

// Week 2, Day 5: implement the three fused model kernels in checkpoint order.
mx::array rms_norm(const mx::array &x, const mx::array &weight, float eps, mx::StreamOrDevice s = {});
mx::array rope(const mx::array &x, const mx::array &offsets, int dims, float base, bool traditional,
               mx::StreamOrDevice s = {});
mx::array swiglu(const mx::array &gate, const mx::array &up, mx::StreamOrDevice s = {});

class Week2RMSNorm : public mx::Primitive {
public:
    Week2RMSNorm(mx::Stream stream, float eps) : mx::Primitive(stream), eps_(eps) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("Week2RMSNorm has no vmap implementation.");
    }
    const char *name() const override { return "Week2RMSNorm"; }

private:
    float eps_;
};

class Week2RoPE : public mx::Primitive {
public:
    Week2RoPE(mx::Stream stream, int dims, float base, bool traditional)
        : mx::Primitive(stream), dims_(dims), base_(base), traditional_(traditional) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("Week2RoPE has no vmap implementation.");
    }
    const char *name() const override { return "Week2RoPE"; }

private:
    int dims_;
    float base_;
    bool traditional_;
};

class Week2SwiGLU : public mx::Primitive {
public:
    explicit Week2SwiGLU(mx::Stream stream) : mx::Primitive(stream) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("Week2SwiGLU has no vmap implementation.");
    }
    const char *name() const override { return "Week2SwiGLU"; }
};

// Week 2, Day 6: implement BQ32/BK16 tiled prefill with online max/sum.
// The leading underscore keeps the raw native shape contract private; learners
// call the checked Python wrapper in tiny_llm.week2_kernels.
mx::array _dense_attention_prefill_mma(const mx::array &q, const mx::array &k, const mx::array &v,
                                       const mx::array &mask, float scale, bool is_causal, bool has_mask, int num_heads,
                                       int num_kv_heads, mx::StreamOrDevice s = {});

class Week2DensePrefillMMA : public mx::Primitive {
public:
    Week2DensePrefillMMA(mx::Stream stream, float scale, bool is_causal, bool has_mask, int num_heads, int num_kv_heads)
        : mx::Primitive(stream),
          scale_(scale),
          is_causal_(is_causal),
          has_mask_(has_mask),
          num_heads_(num_heads),
          num_kv_heads_(num_kv_heads) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("Week2DensePrefillMMA has no vmap implementation.");
    }
    const char *name() const override { return "Week2DensePrefillMMA"; }

private:
    float scale_;
    bool is_causal_;
    bool has_mask_;
    int num_heads_;
    int num_kv_heads_;
};

// Week 3, Day 3: implement slice-sized writes into paged KV storage.
mx::array paged_cache_update(const mx::array &pages, const mx::array &values, int page_id, int start,
                             mx::StreamOrDevice s = {});

class PagedCacheUpdate : public mx::Primitive {
public:
    PagedCacheUpdate(mx::Stream stream, int page_id, int start)
        : mx::Primitive(stream), page_id_(page_id), start_(start) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("PagedCacheUpdate has no vmap implementation.");
    }
    const char *name() const override { return "PagedCacheUpdate"; }

private:
    int page_id_;
    int start_;
};

// Week 3, Day 4: implement direct paged decode and correctness-first prefill.
// Week 3, Day 5: optimize the long-query prefill schedule without changing this API.
mx::array paged_attention(const mx::array &q, const mx::array &key_pages, const mx::array &value_pages,
                          const mx::array &block_table, const mx::array &context_lens, const float scale,
                          const bool is_causal, const int num_kv_heads, const int num_heads, mx::StreamOrDevice s = {});

class PagedAttention : public mx::Primitive {
public:
    PagedAttention(mx::Stream stream, float scale, bool is_causal, int num_kv_heads, int num_heads)
        : mx::Primitive(stream),
          scale_(scale),
          is_causal_(is_causal),
          num_kv_heads_(num_kv_heads),
          num_heads_(num_heads) {}
    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override;
    std::pair<std::vector<mx::array>, std::vector<int>> vmap(const std::vector<mx::array> &,
                                                             const std::vector<int> &) override {
        throw std::runtime_error("PagedAttention has no vmap implementation.");
    }
    const char *name() const override { return "PagedAttention"; }

private:
    float scale_;
    bool is_causal_;
    int num_kv_heads_;
    int num_heads_;
};

}  // namespace tiny_llm_ext
