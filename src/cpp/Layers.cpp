//
// Intentional-RL: neural-network building blocks for the Intentional agents,
// converted from the PyTorch layers used by the reference
// (intentional_ac.py, intentional_q_minatar.py, intentional_q_atari.py):
//   nn.Linear, nn.Conv2d, nn.LayerNorm(elementwise_affine=False) via
//   F.layer_norm over the whole tensor (torch default eps 1e-5),
//   F.leaky_relu (slope 0.01), F.softplus (beta 1, threshold 20).
//
// Reference-network properties this component relies on (verified against
// the reference agents):
//   - a single unbatched sample per step, so Linear maps 1-D vectors, Conv2d
//     maps {C,H,W} -> {C_out,H_out,W_out}, and LayerNorm always normalizes
//     the whole tensor as ONE group;
//   - LayerNorm has no learnable affine parameters anywhere;
//   - every weight matrix is re-initialized by sparse_init, so layers start
//     zero-filled here and never initialize randomly.
//
// Gradient semantics mirror autograd: parameter gradients ACCUMULATE across
// Backward() calls (reset with ZeroGrad(), like optimizer.zero_grad());
// input gradients are per-pass intermediates and are overwritten by each
// Backward() call.
//
// Backward passes reproduce the PyTorch autograd math exactly:
//   Linear:    dx = W^T dy; dW = dy x^T; db = dy
//   Conv2d:    dW[c_o,c_i,u,v] = sum_{i,j} dy[c_o,i,j] * x[c_i,i*s+u,j*s+v]
//              db[c_o]         = sum_{i,j} dy[c_o,i,j]
//              dx[c_i,y,x]     = sum over overlapping (i,j,u,v) of
//                                dy[c_o,i,j] * W[c_o,c_i,u,v]
//   LayerNorm: with xhat = (x - mean) * rstd, rstd = 1/sqrt(var_biased + eps):
//              dx = rstd * (dy - mean(dy) - xhat * mean(dy * xhat))
//   LeakyReLU: dx = dy * (x > 0 ? 1 : slope)
//   Softplus:  dx = dy * (x*beta > threshold ? 1 : exp(t)/(exp(t)+1)), t = beta*x
//   Flatten:   reshape
//
// Performance model (the torch/oneDNN insight: a convolution is a set of
// SHIFTED PLANE operations, and SIMD lanes must run along contiguous memory
// with NO cross-lane FP reduction):
//   - Conv2d de-interleaves the input into its s*s stride-phase sub-planes
//     once per forward; every tap (u, v) then reads sub-plane R[u%s][v%s]
//     shifted by (u/s, v/s) — a CONTIGUOUS plane. Forward and dx become
//     plane-FMA loops (each output element an independent accumulator, so
//     they vectorize without -ffast-math), dW becomes per-tap plane dots
//     and db plane sums, all with AVX2 kernels + scalar fallbacks.
//   - Linear keeps row-major weights: Forward = per-output plane dot,
//     dW = per-output row FMA, dx = accumulation of weight rows — all
//     contiguous along in_features.
//   - Reductions (plane dots/sums, LayerNorm moments, optimizer norms) use
//     4-8 independent accumulators instead of one serial chain.
//
// These re-associations change floating-point summation order (like every
// optimized kernel, cf. torch/oneDNN); results match the reference to
// float32 rounding-scale, not bit-exactly. Scalar fallbacks keep the build
// portable to non-AVX2 machines.
//
// Precision: float (float32) project-wide.
//
// Declarations live in this file (no header); the unity build merges the
// translation units in the CMakeLists source order, so pybind.cpp and the
// agent .cpp files see them.
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define INTENTIONALRL_AVX2 1
#else
#define INTENTIONALRL_AVX2 0
#endif

namespace intentionalrl
{

// NumelOf comes from Tensor.cpp via the unity merge (implicit using-directive
// of its anonymous namespace).

// True when the AVX2+FMA kernels are compiled in (speed diagnostics).
bool Avx2Enabled();

// y = x W^T + b. Weight layout {out_features, in_features} row-major,
// matching torch.nn.Linear. Input/output are 1-D ({in_features}/{out_features}).
class Linear
{
public:
    Linear(int64_t inFeaturesInit, int64_t outFeaturesInit);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Raw views for optimizer registration and sparse init (updated in place).
    Tensor* WeightTensor();
    Tensor* BiasTensor();
    Tensor* WeightGradTensor();
    Tensor* BiasGradTensor();

    // Value copies for drivers/tests (streamx parity).
    void SetWeight(const std::vector<float>& weightInit);
    void SetBias(const std::vector<float>& biasInit);
    std::vector<float> Weight() const;
    std::vector<float> Bias() const;

    // Activation cache API (SampleAction -> UpdateParams forward reuse).
    Tensor Input() const;
    void RestoreInput(const Tensor& t);

private:
    int64_t inFeatures;
    int64_t outFeatures;
    Tensor weight;
    Tensor bias;
    Tensor weightGrad;
    Tensor biasGrad;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// Layer normalization over the WHOLE tensor as one group (the reference
// passes F.layer_norm(x, x.size()), elementwise_affine=False, torch default
// eps 1e-5, biased variance).
class LayerNorm
{
public:
    explicit LayerNorm(float epsInit = 1e-5f);

    void ZeroGrad(); // no parameters; provided for a uniform layer interface
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Activation cache API.
    Tensor Input() const;
    void RestoreState(const Tensor& t, float meanRestore, float rstdRestore);
    float Mean() const;
    float Rstd() const;

private:
    float eps;
    float mean;
    float rstd;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
    int64_t count = 0;
};

// y = x > 0 ? x : slope * x (torch default slope = 0.01; x == 0 uses the
// slope branch, exactly like ATen).
class LeakyReLU
{
public:
    explicit LeakyReLU(float negativeSlopeInit = 0.01f);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Activation cache API.
    Tensor Input() const;
    void RestoreInput(const Tensor& t);

private:
    float negativeSlope;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// torch.nn.Softplus: y = x * beta > threshold ? x : log1p(exp(x * beta)) / beta
// with torch defaults beta = 1, threshold = 20. Backward uses the ATen form
// exp(t) / (exp(t) + 1) below the threshold and 1 above it.
class Softplus
{
public:
    explicit Softplus(float betaInit = 1.0f, float thresholdInit = 20.0f);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Activation cache API.
    Tensor Input() const;
    void RestoreInput(const Tensor& t);

private:
    float beta;
    float threshold;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
};

// Cross-correlation conv (torch semantics: no kernel flip), square kernel,
// no padding, no dilation. Weight layout {out_channels, in_channels, k, k}
// row-major, matching torch.nn.Conv2d. Input/output are {C,H,W}.
class Conv2d
{
public:
    Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit);

    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Raw views for optimizer registration and sparse init (updated in place).
    Tensor* WeightTensor();
    Tensor* BiasTensor();
    Tensor* WeightGradTensor();
    Tensor* BiasGradTensor();

    // Value copies for drivers/tests (streamx parity).
    void SetWeight(const std::vector<float>& weightInit);
    void SetBias(const std::vector<float>& biasInit);
    std::vector<float> Weight() const;
    std::vector<float> Bias() const;
    std::vector<int64_t> WeightShape() const;

    // Activation cache API: Backward needs the forward's input, its
    // stride-phase sub-planes and the output shape of that forward.
    Tensor Input() const;
    Tensor OutputShapeHolder() const;
    void RestoreBackwardState(const Tensor& inputRestore, const std::vector<float>& inputSubs,
                              bool subsValidRestore, int64_t subPhRestore, int64_t subPwRestore);
    std::vector<float> InputSubs(int64_t* subPhOut, int64_t* subPwOut) const;
    bool SubsValid() const;

private:
    int64_t inChannels;
    int64_t outChannels;
    int64_t kernelSize;
    int64_t stride;
    Tensor weight;
    Tensor bias;
    Tensor weightGrad;
    Tensor biasGrad;
    Tensor input;
    Tensor output;
    Tensor inputGrad;
    // stride-phase sub-planes of the last forward's input (speed cache)
    bool subsValid_ = false;
    int64_t subPh_ = 1;
    int64_t subPw_ = 1;
    std::vector<float> inputSubs_;
};

// nn.Flatten(start_dim=0): collapses every dimension into one.
class Flatten
{
public:
    Flatten();
    void ZeroGrad();
    void Forward(const Tensor& inputInit);
    void Backward(const Tensor& gradOutput);
    Tensor Output() const;
    Tensor InputGrad() const;

    // Activation cache API.
    Tensor Input() const;
    void RestoreInput(const Tensor& t);

private:
    std::vector<int64_t> inputShape;
    Tensor output;
    Tensor inputGrad;
};

namespace
{
// dst[i] += scalar * src[i]   (independent lanes -> vectorizes cleanly)
void PlaneFMA(float* dst, const float* src, float scalar, int64_t n)
{
#if INTENTIONALRL_AVX2
    const __m256 w = _mm256_set1_ps(scalar);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(w, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
        _mm256_storeu_ps(dst + i + 16, _mm256_fmadd_ps(w, _mm256_loadu_ps(src + i + 16), _mm256_loadu_ps(dst + i + 16)));
        _mm256_storeu_ps(dst + i + 24, _mm256_fmadd_ps(w, _mm256_loadu_ps(src + i + 24), _mm256_loadu_ps(dst + i + 24)));
    }
    for (; i + 8 <= n; i += 8)
    {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++)
    {
        dst[i] += scalar * src[i];
    }
#else
    for (int64_t i = 0; i < n; i++)
    {
        dst[i] += scalar * src[i];
    }
#endif
}



} // namespace

// sum(a[i] * b[i]) — independent accumulators, fixed horizontal order
float PlaneDot(const float* a, const float* b, int64_t n)
{
#if INTENTIONALRL_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= n; i += 8)
    {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float tmp[8];
    _mm256_storeu_ps(tmp, _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    float total = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; i < n; i++)
    {
        total += a[i] * b[i];
    }
    return total;
#else
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4)
    {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++)
    {
        acc0 += a[i] * b[i];
    }
    return (acc0 + acc1) + (acc2 + acc3);
#endif
}

// sum(a[i]) — independent accumulators, fixed horizontal order
float PlaneSum(const float* a, int64_t n)
{
#if INTENTIONALRL_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
        acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(a + i + 8));
    }
    for (; i + 8 <= n; i += 8)
    {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
    }
    alignas(32) float tmp[8];
    _mm256_storeu_ps(tmp, _mm256_add_ps(acc0, acc1));
    float total = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; i < n; i++)
    {
        total += a[i];
    }
    return total;
#else
    float acc0 = 0.0f, acc1 = 0.0f;
    int64_t i = 0;
    for (; i + 2 <= n; i += 2)
    {
        acc0 += a[i];
        acc1 += a[i + 1];
    }
    for (; i < n; i++)
    {
        acc0 += a[i];
    }
    return acc0 + acc1;
#endif
}

// True when the AVX2+FMA kernels are compiled in (speed diagnostics).
bool Avx2Enabled()
{
    return INTENTIONALRL_AVX2 != 0;
}

// ---------------------------------------------------------------- Linear --

Linear::Linear(int64_t inFeaturesInit, int64_t outFeaturesInit)
    : inFeatures(inFeaturesInit), outFeatures(outFeaturesInit)
{
    if (this->inFeatures <= 0 || this->outFeatures <= 0)
    {
        throw std::invalid_argument("Linear: feature counts must be positive");
    }
    // Zero-filled on purpose: sparse_init re-initializes every weight and the
    // reference zeroes every bias.
    this->weight.Resize({this->outFeatures, this->inFeatures});
    this->bias.Resize({this->outFeatures});
    this->weightGrad.Resize({this->outFeatures, this->inFeatures});
    this->biasGrad.Resize({this->outFeatures});
}

void Linear::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

void Linear::Forward(const Tensor& inputInit)
{
    if (inputInit.shape.size() != 1 || inputInit.Numel() != this->inFeatures)
    {
        throw std::invalid_argument("Linear::Forward: input must be 1-D of size in_features");
    }
    this->input = inputInit;
    if (this->output.shape.empty())
    {
        this->output.Resize({this->outFeatures});
    }

    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    const float* b = this->bias.values.data();
    float* y = this->output.values.data();
    // per-output plane dot of a contiguous weight row with the input
    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        y[o] = b[o] + PlaneDot(w + static_cast<size_t>(o * this->inFeatures), x, this->inFeatures);
    }
}

void Linear::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != this->outFeatures)
    {
        throw std::invalid_argument("Linear::Backward: grad_output must be 1-D of size out_features");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("Linear::Backward called before Forward");
    }
    if (this->inputGrad.shape.empty())
    {
        this->inputGrad.Resize({this->inFeatures});
    }
    else
    {
        this->inputGrad.Zero();
    }

    const float* dy = gradOutput.values.data();
    const float* x = this->input.values.data();
    const float* w = this->weight.values.data();
    float* dw = this->weightGrad.values.data();
    float* db = this->biasGrad.values.data();
    float* dx = this->inputGrad.values.data();

    for (int64_t o = 0; o < this->outFeatures; o++)
    {
        const float dyo = dy[o];
        db[o] += dyo;
        // dW row o: += dy_o * x  (contiguous row -> vectorizes)
        PlaneFMA(dw + static_cast<size_t>(o * this->inFeatures), x, dyo, this->inFeatures);
        // dx: += dy_o * weight row o (contiguous row -> vectorizes)
        PlaneFMA(dx, w + static_cast<size_t>(o * this->inFeatures), dyo, this->inFeatures);
    }
}

Tensor Linear::Output() const
{
    return this->output;
}

Tensor Linear::InputGrad() const
{
    return this->inputGrad;
}

Tensor* Linear::WeightTensor()
{
    return &this->weight;
}

Tensor* Linear::BiasTensor()
{
    return &this->bias;
}

Tensor* Linear::WeightGradTensor()
{
    return &this->weightGrad;
}

Tensor* Linear::BiasGradTensor()
{
    return &this->biasGrad;
}

void Linear::SetWeight(const std::vector<float>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Linear::SetWeight: wrong size");
    }
    this->weight.values = weightInit;
}

void Linear::SetBias(const std::vector<float>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Linear::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

std::vector<float> Linear::Weight() const
{
    return this->weight.values;
}

std::vector<float> Linear::Bias() const
{
    return this->bias.values;
}

Tensor Linear::Input() const
{
    return this->input;
}

void Linear::RestoreInput(const Tensor& t)
{
    this->input = t;
}

// ------------------------------------------------------------- LayerNorm --

LayerNorm::LayerNorm(float epsInit)
    : eps(epsInit), mean(0.0f), rstd(1.0f)
{
    if (this->eps < 0.0f)
    {
        throw std::invalid_argument("LayerNorm: eps must be non-negative");
    }
}

void LayerNorm::ZeroGrad()
{
    // No learnable parameters (elementwise_affine=False everywhere in the
    // reference); nothing to reset.
}

void LayerNorm::Forward(const Tensor& inputInit)
{
    const int64_t n = inputInit.Numel();
    if (n <= 0)
    {
        throw std::invalid_argument("LayerNorm::Forward: empty input");
    }
    this->input = inputInit;
    this->output.shape = this->input.shape;
    this->output.values.resize(static_cast<size_t>(n));

    const float* x = this->input.values.data();
    this->mean = PlaneSum(x, n) / static_cast<float>(n);
    // biased variance, 8 independent accumulators (ILP; fixed final order)
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
    {
        v0 += (x[i] - this->mean) * (x[i] - this->mean);
        v1 += (x[i + 1] - this->mean) * (x[i + 1] - this->mean);
        v2 += (x[i + 2] - this->mean) * (x[i + 2] - this->mean);
        v3 += (x[i + 3] - this->mean) * (x[i + 3] - this->mean);
        v4 += (x[i + 4] - this->mean) * (x[i + 4] - this->mean);
        v5 += (x[i + 5] - this->mean) * (x[i + 5] - this->mean);
        v6 += (x[i + 6] - this->mean) * (x[i + 6] - this->mean);
        v7 += (x[i + 7] - this->mean) * (x[i + 7] - this->mean);
    }
    float m2 = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    for (; i < n; i++)
    {
        const float diff = x[i] - this->mean;
        m2 += diff * diff;
    }
    const float var = m2 / static_cast<float>(n); // biased, like torch
    this->rstd = 1.0f / std::sqrt(var + this->eps);

    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = (x[i] - this->mean) * this->rstd;
    }
}

void LayerNorm::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("LayerNorm::Backward: grad_output shape does not match output");
    }
    if (this->input.values.empty())
    {
        throw std::logic_error("LayerNorm::Backward called before Forward");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.shape = this->input.shape;
    this->inputGrad.values.resize(static_cast<size_t>(n));

    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();

    // Reductions of dy and dy * xhat (8 independent accumulators each).
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
    {
        s0 += dy[i]; s1 += dy[i + 1]; s2 += dy[i + 2]; s3 += dy[i + 3];
        s4 += dy[i + 4]; s5 += dy[i + 5]; s6 += dy[i + 6]; s7 += dy[i + 7];
        const float xh0 = (x[i] - this->mean) * this->rstd;
        const float xh1 = (x[i + 1] - this->mean) * this->rstd;
        const float xh2 = (x[i + 2] - this->mean) * this->rstd;
        const float xh3 = (x[i + 3] - this->mean) * this->rstd;
        const float xh4 = (x[i + 4] - this->mean) * this->rstd;
        const float xh5 = (x[i + 5] - this->mean) * this->rstd;
        const float xh6 = (x[i + 6] - this->mean) * this->rstd;
        const float xh7 = (x[i + 7] - this->mean) * this->rstd;
        x0 += dy[i] * xh0; x1 += dy[i + 1] * xh1; x2 += dy[i + 2] * xh2; x3 += dy[i + 3] * xh3;
        x4 += dy[i + 4] * xh4; x5 += dy[i + 5] * xh5; x6 += dy[i + 6] * xh6; x7 += dy[i + 7] * xh7;
    }
    float sumDy = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    float sumDyXhat = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    for (; i < n; i++)
    {
        const float xhat = (x[i] - this->mean) * this->rstd;
        sumDy += dy[i];
        sumDyXhat += dy[i] * xhat;
    }
    const float meanDy = sumDy / static_cast<float>(n);
    const float meanDyXhat = sumDyXhat / static_cast<float>(n);

    // dx_i = rstd * (dy_i - mean(dy) - xhat_i * mean(dy * xhat))
    for (int64_t i = 0; i < n; i++)
    {
        const float xhat = (x[i] - this->mean) * this->rstd;
        dx[i] = (dy[i] - meanDy - xhat * meanDyXhat) * this->rstd;
    }
}

Tensor LayerNorm::Output() const
{
    return this->output;
}

Tensor LayerNorm::InputGrad() const
{
    return this->inputGrad;
}

Tensor LayerNorm::Input() const
{
    return this->input;
}

void LayerNorm::RestoreState(const Tensor& t, float meanRestore, float rstdRestore)
{
    this->input = t;
    this->mean = meanRestore;
    this->rstd = rstdRestore;
}

float LayerNorm::Mean() const
{
    return this->mean;
}

float LayerNorm::Rstd() const
{
    return this->rstd;
}

// ------------------------------------------------------------- LeakyReLU --

LeakyReLU::LeakyReLU(float negativeSlopeInit)
    : negativeSlope(negativeSlopeInit)
{
}

void LeakyReLU::ZeroGrad()
{
}

void LeakyReLU::Forward(const Tensor& inputInit)
{
    this->input = inputInit;
    const int64_t n = this->input.Numel();
    this->output.shape = this->input.shape;
    this->output.values.resize(static_cast<size_t>(n));
    const float* x = this->input.values.data();
    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        y[i] = x[i] > 0.0f ? x[i] : this->negativeSlope * x[i];
    }
}

void LeakyReLU::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("LeakyReLU::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.shape = this->input.shape;
    this->inputGrad.values.resize(static_cast<size_t>(n));
    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        dx[i] = x[i] > 0.0f ? dy[i] : this->negativeSlope * dy[i];
    }
}

Tensor LeakyReLU::Output() const
{
    return this->output;
}

Tensor LeakyReLU::InputGrad() const
{
    return this->inputGrad;
}

Tensor LeakyReLU::Input() const
{
    return this->input;
}

void LeakyReLU::RestoreInput(const Tensor& t)
{
    this->input = t;
}

// -------------------------------------------------------------- Softplus --

Softplus::Softplus(float betaInit, float thresholdInit)
    : beta(betaInit), threshold(thresholdInit)
{
}

void Softplus::ZeroGrad()
{
}

void Softplus::Forward(const Tensor& inputInit)
{
    this->input = inputInit;
    this->output.Resize(this->input.shape);
    const int64_t n = this->input.Numel();
    const float* x = this->input.values.data();
    float* y = this->output.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const float t = this->beta * x[i];
        if (t > this->threshold)
        {
            y[i] = x[i]; // linear branch, exactly like ATen
        }
        else
        {
            y[i] = std::log1p(std::exp(t)) / this->beta;
        }
    }
}

void Softplus::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Softplus::Backward: grad_output shape does not match output");
    }
    const int64_t n = this->input.Numel();
    this->inputGrad.Resize(this->input.shape);
    const float* x = this->input.values.data();
    const float* dy = gradOutput.values.data();
    float* dx = this->inputGrad.values.data();
    for (int64_t i = 0; i < n; i++)
    {
        const float t = this->beta * x[i];
        if (t > this->threshold)
        {
            dx[i] = dy[i];
        }
        else
        {
            const float expT = std::exp(t);
            dx[i] = dy[i] * expT / (expT + 1.0f);
        }
    }
}

Tensor Softplus::Output() const
{
    return this->output;
}

Tensor Softplus::InputGrad() const
{
    return this->inputGrad;
}

Tensor Softplus::Input() const
{
    return this->input;
}

void Softplus::RestoreInput(const Tensor& t)
{
    this->input = t;
}

// ---------------------------------------------------------------- Conv2d --

Conv2d::Conv2d(int64_t inChannelsInit, int64_t outChannelsInit, int64_t kernelSizeInit, int64_t strideInit)
    : inChannels(inChannelsInit), outChannels(outChannelsInit), kernelSize(kernelSizeInit), stride(strideInit)
{
    if (this->inChannels <= 0 || this->outChannels <= 0 || this->kernelSize <= 0 || this->stride <= 0)
    {
        throw std::invalid_argument("Conv2d: channels, kernel size and stride must be positive");
    }
    // Zero-filled on purpose: sparse_init re-initializes every weight and the
    // reference zeroes every bias.
    this->weight.Resize({this->outChannels, this->inChannels, this->kernelSize, this->kernelSize});
    this->bias.Resize({this->outChannels});
    this->weightGrad.Resize({this->outChannels, this->inChannels, this->kernelSize, this->kernelSize});
    this->biasGrad.Resize({this->outChannels});
}

void Conv2d::ZeroGrad()
{
    this->weightGrad.Zero();
    this->biasGrad.Zero();
}

void Conv2d::Forward(const Tensor& inputInit)
{
    if (inputInit.shape.size() != 3 || inputInit.shape[0] != this->inChannels)
    {
        throw std::invalid_argument("Conv2d::Forward: input must be {in_channels, H, W}");
    }
    const int64_t inH = inputInit.shape[1];
    const int64_t inW = inputInit.shape[2];
    if (inH < this->kernelSize || inW < this->kernelSize)
    {
        throw std::invalid_argument("Conv2d::Forward: input smaller than kernel");
    }
    this->input = inputInit;
    const int64_t outH = (inH - this->kernelSize) / this->stride + 1;
    const int64_t outW = (inW - this->kernelSize) / this->stride + 1;
    this->output.Resize({this->outChannels, outH, outW});

    const int64_t s = this->stride;
    const int64_t k = this->kernelSize;

    // De-interleave every input channel into its s*s stride-phase sub-planes:
    // R[ry*s + rx] holds elements with y % s == ry, x % s == rx at index
    // (y / s, x / s). Tap (u, v) then reads sub-plane R[(u%s)*s + (v%s)] at
    // the contiguous offset (i + u/s, j + v/s) — a shifted, contiguous plane.
    this->subsValid_ = true;
    this->subPh_ = (inH + s - 1) / s; // ceil(inH / s)
    this->subPw_ = (inW + s - 1) / s;
    const size_t subBlock = static_cast<size_t>(this->subPh_ * this->subPw_);
    this->inputSubs_.assign(static_cast<size_t>(this->inChannels * s * s) * subBlock, 0.0f);
    for (int64_t ci = 0; ci < this->inChannels; ci++)
    {
        const float* plane = this->input.values.data() + static_cast<size_t>(ci * inH * inW);
        for (int64_t y = 0; y < inH; y++)
        {
            const int64_t ry = y % s;
            const int64_t py = y / s;
            for (int64_t x = 0; x < inW; x++)
            {
                const int64_t rx = x % s;
                this->inputSubs_[static_cast<size_t>(ci * s * s + ry * s + rx) * subBlock
                                 + static_cast<size_t>(py * this->subPw_ + (x / s))] = plane[y * inW + x];
            }
        }
    }

    float* y = this->output.values.data();
    std::fill(y, y + static_cast<size_t>(this->outChannels * outH * outW), 0.0f);

    // out[co](i,j) += w[co,ci,u,v] * R[ry*s+rx][i+u/s, j+v/s] — plane FMA per tap
    for (int64_t co = 0; co < this->outChannels; co++)
    {
        const size_t coBase = static_cast<size_t>(co * outH * outW);
        for (int64_t ci = 0; ci < this->inChannels; ci++)
        {
            const size_t wBase = static_cast<size_t>((co * this->inChannels + ci) * k * k);
            for (int64_t ry = 0; ry < s; ry++)
            {
                for (int64_t rx = 0; rx < s; rx++)
                {
                    const float* R = this->inputSubs_.data()
                                     + static_cast<size_t>(ci * s * s + ry * s + rx) * subBlock;
                    for (int64_t qy = 0; qy * s + ry < k; qy++)
                    {
                        for (int64_t qx = 0; qx * s + rx < k; qx++)
                        {
                            const float wv = this->weight.values[wBase
                                                                 + static_cast<size_t>((qy * s + ry) * k + (qx * s + rx))];
                            for (int64_t i = 0; i < outH; i++)
                            {
                                PlaneFMA(y + coBase + static_cast<size_t>(i * outW),
                                         R + static_cast<size_t>((i + qy) * this->subPw_ + qx), wv, outW);
                            }
                        }
                    }
                }
            }
        }
    }
}

void Conv2d::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape != this->output.shape)
    {
        throw std::invalid_argument("Conv2d::Backward: grad_output shape does not match output");
    }
    if (!this->subsValid_)
    {
        throw std::logic_error("Conv2d::Backward called before Forward");
    }
    const int64_t inH = this->input.shape[1];
    const int64_t inW = this->input.shape[2];
    const int64_t outH = this->output.shape[1];
    const int64_t outW = this->output.shape[2];
    const int64_t s = this->stride;
    const int64_t k = this->kernelSize;
    const size_t subBlock = static_cast<size_t>(this->subPh_ * this->subPw_);

    const float* dy = gradOutput.values.data();
    float* dw = this->weightGrad.values.data();
    float* db = this->biasGrad.values.data();

    // dx: accumulate into stride-phase sub-planes, then interleave back.
    std::vector<float> dxSubs(static_cast<size_t>(this->inChannels * s * s) * subBlock, 0.0f);
    for (int64_t co = 0; co < this->outChannels; co++)
    {
        const float* dyPlane = dy + static_cast<size_t>(co * outH * outW);
        db[co] += PlaneSum(dyPlane, outH * outW);
        for (int64_t ci = 0; ci < this->inChannels; ci++)
        {
            const size_t wBase = static_cast<size_t>((co * this->inChannels + ci) * k * k);
            for (int64_t ry = 0; ry < s; ry++)
            {
                for (int64_t rx = 0; rx < s; rx++)
                {
                    float* dxSub = dxSubs.data()
                                   + static_cast<size_t>(ci * s * s + ry * s + rx) * subBlock;
                    for (int64_t qy = 0; qy * s + ry < k; qy++)
                    {
                        for (int64_t qx = 0; qx * s + rx < k; qx++)
                        {
                            const float wv = this->weight.values[wBase
                                                                 + static_cast<size_t>((qy * s + ry) * k + (qx * s + rx))];
                            for (int64_t i = 0; i < outH; i++)
                            {
                                PlaneFMA(dxSub + static_cast<size_t>((i + qy) * this->subPw_ + qx),
                                         dyPlane + static_cast<size_t>(i * outW), wv, outW);
                            }
                        }
                    }
                }
            }
        }
    }

    this->inputGrad.Resize(this->input.shape);
    float* dx = this->inputGrad.values.data();
    for (int64_t ci = 0; ci < this->inChannels; ci++)
    {
        float* plane = dx + static_cast<size_t>(ci * inH * inW);
        for (int64_t y = 0; y < inH; y++)
        {
            const int64_t ry = y % s;
            const int64_t py = y / s;
            for (int64_t x = 0; x < inW; x++)
            {
                const int64_t rx = x % s;
                plane[y * inW + x] = dxSubs[static_cast<size_t>(ci * s * s + ry * s + rx) * subBlock
                                            + static_cast<size_t>(py * this->subPw_ + (x / s))];
            }
        }
    }

    // dW[co,ci,u,v] = sum over the out plane of dy * input sub-plane window.
    for (int64_t co = 0; co < this->outChannels; co++)
    {
        const float* dyPlane = dy + static_cast<size_t>(co * outH * outW);
        for (int64_t ci = 0; ci < this->inChannels; ci++)
        {
            const size_t wBase = static_cast<size_t>((co * this->inChannels + ci) * k * k);
            for (int64_t ry = 0; ry < s; ry++)
            {
                for (int64_t rx = 0; rx < s; rx++)
                {
                    const float* R = this->inputSubs_.data()
                                     + static_cast<size_t>(ci * s * s + ry * s + rx) * subBlock;
                    for (int64_t qy = 0; qy * s + ry < k; qy++)
                    {
                        for (int64_t qx = 0; qx * s + rx < k; qx++)
                        {
                            const size_t tap = wBase + static_cast<size_t>((qy * s + ry) * k + (qx * s + rx));
                            float acc = 0.0f;
                            for (int64_t i = 0; i < outH; i++)
                            {
                                acc += PlaneDot(dyPlane + static_cast<size_t>(i * outW),
                                                R + static_cast<size_t>((i + qy) * this->subPw_ + qx), outW);
                            }
                            dw[tap] += acc;
                        }
                    }
                }
            }
        }
    }
    this->subsValid_ = false; // the sub-planes belong to the consumed forward
}

Tensor Conv2d::Output() const
{
    return this->output;
}

Tensor Conv2d::InputGrad() const
{
    return this->inputGrad;
}

Tensor* Conv2d::WeightTensor()
{
    return &this->weight;
}

Tensor* Conv2d::BiasTensor()
{
    return &this->bias;
}

Tensor* Conv2d::WeightGradTensor()
{
    return &this->weightGrad;
}

Tensor* Conv2d::BiasGradTensor()
{
    return &this->biasGrad;
}

void Conv2d::SetWeight(const std::vector<float>& weightInit)
{
    if (static_cast<int64_t>(weightInit.size()) != NumelOf(this->weight.shape))
    {
        throw std::invalid_argument("Conv2d::SetWeight: wrong size");
    }
    this->weight.values = weightInit;
}

void Conv2d::SetBias(const std::vector<float>& biasInit)
{
    if (static_cast<int64_t>(biasInit.size()) != NumelOf(this->bias.shape))
    {
        throw std::invalid_argument("Conv2d::SetBias: wrong size");
    }
    this->bias.values = biasInit;
}

std::vector<float> Conv2d::Weight() const
{
    return this->weight.values;
}

std::vector<float> Conv2d::Bias() const
{
    return this->bias.values;
}

std::vector<int64_t> Conv2d::WeightShape() const
{
    return this->weight.shape;
}

Tensor Conv2d::Input() const
{
    return this->input;
}

void Conv2d::RestoreBackwardState(const Tensor& inputRestore, const std::vector<float>& inputSubs,
                                  bool subsValidRestore, int64_t subPhRestore, int64_t subPwRestore)
{
    this->input = inputRestore;
    this->inputSubs_ = inputSubs;
    this->subsValid_ = subsValidRestore;
    this->subPh_ = subPhRestore;
    this->subPw_ = subPwRestore;
}

std::vector<float> Conv2d::InputSubs(int64_t* subPhOut, int64_t* subPwOut) const
{
    *subPhOut = this->subPh_;
    *subPwOut = this->subPw_;
    return this->inputSubs_;
}

bool Conv2d::SubsValid() const
{
    return this->subsValid_;
}

Tensor Conv2d::OutputShapeHolder() const
{
    return this->output;
}

// --------------------------------------------------------------- Flatten --

Flatten::Flatten()
{
}

void Flatten::ZeroGrad()
{
}

void Flatten::Forward(const Tensor& inputInit)
{
    this->inputShape = inputInit.shape;
    this->output.Resize({inputInit.Numel()});
    this->output.values = inputInit.values;
}

void Flatten::Backward(const Tensor& gradOutput)
{
    if (gradOutput.shape.size() != 1 || gradOutput.Numel() != NumelOf(this->inputShape))
    {
        throw std::invalid_argument("Flatten::Backward: grad_output must be 1-D of the input numel");
    }
    this->inputGrad.Resize(this->inputShape);
    this->inputGrad.values = gradOutput.values;
}

Tensor Flatten::Output() const
{
    return this->output;
}

Tensor Flatten::InputGrad() const
{
    return this->inputGrad;
}

void Flatten::RestoreInput(const Tensor& t)
{
    this->inputShape = t.shape;
}

} // namespace intentionalrl
