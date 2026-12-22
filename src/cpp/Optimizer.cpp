//
// Intentional-RL: intentional-update optimizer for policy and value networks.
// Converted from optimizer.py (class IntentionalOptimizer and the
// IntentionalOptimizerPolicy / IntentionalOptimizerValue factories).
//
// One Step(delta, reset) does, exactly as in the reference:
//   1. entrywise RMSProp stats and the global norm_grad reduction:
//        v     = beta2 * v + (1 - beta2) * g^2
//        v_hat = sqrt(v / (1 - beta2^t)) + 1e-8        (per element)
//        norm_grad += sum(g^2 / v_hat)
//      with use_rmsprop=False: v_hat = ones and norm_grad += sum(g^2).
//   2. eligibility traces and the z_sum reduction:
//        e     = (gamma * lamda) * e + g
//        z_sum += sum(e^2 / v_hat)   (= sum(e^2) when v_hat is ones)
//   3. global normalizer and step size:
//        use_sigma:  sigma  += (1 - gamma*lamda) * (norm_grad - sigma)
//                    sigma_bc = sigma / (1 - (gamma*lamda)^t)
//                    u = sqrt(sigma_bc * z_sum)
//        else:       u = z_sum
//        step_size = eta / max(u, 1e-8)
//   4. delta clipping / normalization (_process_delta):
//        use_adaptive_clip: EMA of delta^2, cap = clip_mult * sqrt(bias-corrected
//          EMA), clipped = copysign(min(|delta|, cap), delta); else clip to [-1, 1].
//        normalize_delta: divide by the bias-corrected EMA of |clipped|
//          (lower-bounded by 1e-12).
//   5. p += (e / v_hat) * (safe_delta * step_size); reset=True zeroes the
//      traces AFTER the update (the current step still uses them).
//
// Deviations from the reference (documented, value-preserving):
//   - The torch optimizer state ("entrywise_squared_grad",
//     "eligibility_trace") is created lazily on first use; here the tensors
//     are zero-filled (or ones for v_hat) at registration. Flags are fixed
//     per optimizer, so the lazily-created state is identical.
//   - Tensor math runs in float32 like torch; the scalar pipeline (norm_grad,
//     z_sum, sigma, EMAs, caps, step_size, safe_delta) runs in double, like
//     the reference's Python-float math. The float32 .sum() reductions are
//     accumulated in double instead of torch's float32 pairwise order, so
//     results match to reduction-order accuracy, not bit-exactly.
//
// Parameters and gradients are registered as raw tensor views (the C++
// equivalent of passing net.parameters()); the registered tensors must
// outlive the optimizer. SetGrad(index, values) is the p.grad = ... hook for
// drivers that compute gradients without autograd.
//

#include <algorithm>
#include <cstdio>
#include <cstdio>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace intentionalrl
{
// Defined in Layers.cpp's anonymous namespace (same unity translation unit;
// Optimizer.cpp is merged before Layers.cpp, so forward-declare here).
float PlaneSum(const float* a, int64_t n);
float PlaneDot(const float* a, const float* b, int64_t n);

// Defined in Layers.cpp: true when the AVX2+FMA kernels are compiled in.
bool Avx2Enabled();

namespace
{
// Fused RMSProp+trace pass (one AVX2 sweep over the parameters):
//   v  = a * v + b * g^2                          (persistent second moment)
//   vh = sqrt(v / bias) + eps                     (v_hat, bias = 1-beta2^t)
//   e  = trace_decay * e + g                      (eligibility trace)
//   norm += g^2 / vh ;  z += e^2 / vh             (scalar accumulators)
// v_hat is a pure function of v and t, so it is computed on the fly instead
// of stored — value-identical to the reference's stored state, one array
// less memory traffic. AVX2 + scalar fallback.
void FusedVENorm(float* v, float* e, const float* g, float a, float b, float bias, float eps,
                 float trace_decay, int64_t n, float* normOut, float* zOut)
{
#if INTENTIONALRL_AVX2
    const __m256 va = _mm256_set1_ps(a);
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 vbias = _mm256_set1_ps(bias);
    const __m256 veps = _mm256_set1_ps(eps);
    const __m256 vtd = _mm256_set1_ps(trace_decay);
    __m256 nacc0 = _mm256_setzero_ps();
    __m256 nacc1 = _mm256_setzero_ps();
    __m256 zacc0 = _mm256_setzero_ps();
    __m256 zacc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        __m256 vv0 = _mm256_loadu_ps(v + i);
        __m256 vv1 = _mm256_loadu_ps(v + i + 8);
        __m256 gg0 = _mm256_loadu_ps(g + i);
        __m256 gg1 = _mm256_loadu_ps(g + i + 8);
        __m256 ee0 = _mm256_loadu_ps(e + i);
        __m256 ee1 = _mm256_loadu_ps(e + i + 8);
        vv0 = _mm256_fmadd_ps(va, vv0, _mm256_mul_ps(vb, _mm256_mul_ps(gg0, gg0)));
        vv1 = _mm256_fmadd_ps(va, vv1, _mm256_mul_ps(vb, _mm256_mul_ps(gg1, gg1)));
        __m256 vh0 = _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv0, vbias)), veps);
        __m256 vh1 = _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv1, vbias)), veps);
        _mm256_storeu_ps(v + i, vv0);
        _mm256_storeu_ps(v + i + 8, vv1);
        ee0 = _mm256_fmadd_ps(vtd, ee0, gg0);
        ee1 = _mm256_fmadd_ps(vtd, ee1, gg1);
        _mm256_storeu_ps(e + i, ee0);
        _mm256_storeu_ps(e + i + 8, ee1);
        nacc0 = _mm256_fmadd_ps(gg0, _mm256_div_ps(gg0, vh0), nacc0);
        nacc1 = _mm256_fmadd_ps(gg1, _mm256_div_ps(gg1, vh1), nacc1);
        zacc0 = _mm256_fmadd_ps(ee0, _mm256_div_ps(ee0, vh0), zacc0);
        zacc1 = _mm256_fmadd_ps(ee1, _mm256_div_ps(ee1, vh1), zacc1);
    }
    for (; i + 8 <= n; i += 8)
    {
        __m256 vv = _mm256_loadu_ps(v + i);
        __m256 gg = _mm256_loadu_ps(g + i);
        __m256 ee = _mm256_loadu_ps(e + i);
        vv = _mm256_fmadd_ps(va, vv, _mm256_mul_ps(vb, _mm256_mul_ps(gg, gg)));
        __m256 vh = _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps);
        _mm256_storeu_ps(v + i, vv);
        ee = _mm256_fmadd_ps(vtd, ee, gg);
        _mm256_storeu_ps(e + i, ee);
        nacc0 = _mm256_fmadd_ps(gg, _mm256_div_ps(gg, vh), nacc0);
        zacc0 = _mm256_fmadd_ps(ee, _mm256_div_ps(ee, vh), zacc0);
    }
    alignas(32) float tn[8];
    alignas(32) float tz[8];
    _mm256_storeu_ps(tn, _mm256_add_ps(nacc0, nacc1));
    _mm256_storeu_ps(tz, _mm256_add_ps(zacc0, zacc1));
    float norm = ((tn[0] + tn[1]) + (tn[2] + tn[3])) + ((tn[4] + tn[5]) + (tn[6] + tn[7]));
    float z = ((tz[0] + tz[1]) + (tz[2] + tz[3])) + ((tz[4] + tz[5]) + (tz[6] + tz[7]));
    for (; i < n; i++)
    {
        v[i] = a * v[i] + b * (g[i] * g[i]);
        const float vh = std::sqrt(v[i] / bias) + eps;
        norm += (g[i] * g[i]) / vh;
        e[i] = trace_decay * e[i] + g[i];
        z += (e[i] * e[i]) / vh;
    }
    *normOut = norm;
    *zOut = z;
#else
    float norm = 0.0f, z = 0.0f;
    for (int64_t i = 0; i < n; i++)
    {
        v[i] = a * v[i] + b * (g[i] * g[i]);
        const float vh = std::sqrt(v[i] / bias) + eps;
        norm += (g[i] * g[i]) / vh;
        e[i] = trace_decay * e[i] + g[i];
        z += (e[i] * e[i]) / vh;
    }
    *normOut = norm;
    *zOut = z;
#endif
}

// dst[i] += alpha * e[i] / (sqrt(v[i] / bias) + eps)   (parameter update)
void PlaneFmaSqrtDivInto(float* dst, const float* e, const float* v, float bias, float alpha,
                         int64_t n)
{
#if INTENTIONALRL_AVX2
    const __m256 vbias = _mm256_set1_ps(bias);
    const __m256 va = _mm256_set1_ps(alpha);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        __m256 ee = _mm256_loadu_ps(e + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        __m256 dd = _mm256_loadu_ps(dst + i);
        dd = _mm256_fmadd_ps(va, _mm256_div_ps(ee, _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps)), dd);
        _mm256_storeu_ps(dst + i, dd);
        ee = _mm256_loadu_ps(e + i + 8);
        vv = _mm256_loadu_ps(v + i + 8);
        dd = _mm256_loadu_ps(dst + i + 8);
        dd = _mm256_fmadd_ps(va, _mm256_div_ps(ee, _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps)), dd);
        _mm256_storeu_ps(dst + i + 8, dd);
        ee = _mm256_loadu_ps(e + i + 16);
        vv = _mm256_loadu_ps(v + i + 16);
        dd = _mm256_loadu_ps(dst + i + 16);
        dd = _mm256_fmadd_ps(va, _mm256_div_ps(ee, _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps)), dd);
        _mm256_storeu_ps(dst + i + 16, dd);
        ee = _mm256_loadu_ps(e + i + 24);
        vv = _mm256_loadu_ps(v + i + 24);
        dd = _mm256_loadu_ps(dst + i + 24);
        dd = _mm256_fmadd_ps(va, _mm256_div_ps(ee, _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps)), dd);
        _mm256_storeu_ps(dst + i + 24, dd);
    }
    for (; i + 8 <= n; i += 8)
    {
        __m256 ee = _mm256_loadu_ps(e + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        __m256 dd = _mm256_loadu_ps(dst + i);
        dd = _mm256_fmadd_ps(va, _mm256_div_ps(ee, _mm256_add_ps(_mm256_sqrt_ps(_mm256_div_ps(vv, vbias)), veps)), dd);
        _mm256_storeu_ps(dst + i, dd);
    }
    for (; i < n; i++)
    {
        dst[i] += alpha * e[i] / (std::sqrt(v[i] / bias) + 1e-8f);
    }
#else
    for (int64_t i = 0; i < n; i++)
    {
        dst[i] += alpha * e[i] / (std::sqrt(v[i] / bias) + 1e-8f);
    }
#endif
}

} // namespace

class IntentionalOptimizer
{
public:
    IntentionalOptimizer(double gammaInit = 0.99, double lamdaInit = 0.0, double etaInit = 0.5,
                         double beta2Init = 0.999, bool normalizeDeltaInit = false,
                         double clipMultInit = 20.0, double betaClipInit = 0.9998,
                         double betaNormInit = 0.9998, bool useAdaptiveClipInit = true,
                         bool useRmspropInit = true, bool useSigmaInit = true);

    // Register one parameter tensor and its gradient tensor, like passing a
    // torch parameter to the optimizer (in `params` order).
    void AddParam(Tensor* paramInit, Tensor* gradInit);

    void ZeroGrad();                          // optimizer.zero_grad() equivalent
    void Step(double deltaInit, bool reset = false);

    // Driver/test helpers (mirror p.grad = ..., p, and optimizer.state[p]).
    void SetGrad(int64_t index, const std::vector<float>& valuesInit);
    std::vector<float> Param(int64_t index) const;
    std::vector<float> Trace(int64_t index) const;
    std::vector<float> RmspropVHat(int64_t index) const;

    // Scalar state (reference attributes).
    double Sigma() const;
    double SafeDelta() const;
    int64_t StepCount() const;   // t_step
    int64_t ClipCount() const;   // clip_t
    double ClipEmaSq() const;    // clip_ema_sq (delta^2 EMA)
    int64_t NormCount() const;   // norm_t
    double DeltaAbsEma() const;  // delta_abs_ema
    int64_t NumParams() const;

private:
    // _process_delta: clip delta and optionally normalize it.
    double ProcessDelta(double delta);

    struct ParamState
    {
        Tensor* values; // registered parameter tensor (owned by its layer/driver)
        Tensor* grads;  // registered gradient tensor (owned by its layer/driver)
        Tensor trace;   // eligibility_trace state
        Tensor sqGrad;  // entrywise_squared_grad state (RMSProp)
        Tensor vHat;    // rmsprop_v_hat state (ones when use_rmsprop is false)
    };

    double gamma;
    double lamda;
    double eta;
    double beta2;
    bool normalizeDelta;

    // Ablation flags (all true for the full algorithm).
    bool useAdaptiveClip;
    bool useRmsprop;
    bool useSigma;

    double sigma;
    int64_t tStep;

    // Delta-clipping state (only advanced when use_adaptive_clip is true).
    double clipMult;   // C in the algorithm
    double betaClip;   // beta_clip in the algorithm
    int64_t clipT;
    double clipEmaSq;  // delta-hat EMA of delta^2

    // Delta-normalization state (only advanced when normalize_delta is true).
    double betaNorm;      // beta_norm in the algorithm
    int64_t normT;
    double deltaAbsEma;   // EMA of |clipped|
    double safeDelta;

    std::vector<ParamState> params;
};

// Intentional optimizer configured for policy networks (with delta
// normalization), like optimizer.py IntentionalOptimizerPolicy.
IntentionalOptimizer IntentionalOptimizerPolicy(double gamma = 0.99, double lamda = 0.0, double eta = 0.05,
                                                double beta2 = 0.999, double clipMult = 20.0,
                                                double betaClip = 0.9998, double betaNorm = 0.9998,
                                                bool normalizeDelta = true, bool useAdaptiveClip = true,
                                                bool useRmsprop = true, bool useSigma = true);

// Intentional optimizer configured for value networks (without delta
// normalization), like optimizer.py IntentionalOptimizerValue.
IntentionalOptimizer IntentionalOptimizerValue(double gamma = 0.99, double lamda = 0.0, double eta = 0.5,
                                               double beta2 = 0.999, double clipMult = 20.0,
                                               double betaClip = 0.9998, bool normalizeDelta = false,
                                               bool useAdaptiveClip = true, bool useRmsprop = true,
                                               bool useSigma = true);

IntentionalOptimizer::IntentionalOptimizer(double gammaInit, double lamdaInit, double etaInit,
                                           double beta2Init, bool normalizeDeltaInit,
                                           double clipMultInit, double betaClipInit,
                                           double betaNormInit, bool useAdaptiveClipInit,
                                           bool useRmspropInit, bool useSigmaInit)
    : gamma(gammaInit), lamda(lamdaInit), eta(etaInit), beta2(beta2Init),
      normalizeDelta(normalizeDeltaInit), useAdaptiveClip(useAdaptiveClipInit), useRmsprop(useRmspropInit),
      useSigma(useSigmaInit), sigma(0.0), tStep(0), clipMult(clipMultInit), betaClip(betaClipInit),
      clipT(0), clipEmaSq(0.0), betaNorm(betaNormInit), normT(0), deltaAbsEma(0.0), safeDelta(1.0)
{
    if (this->gamma < 0.0 || this->gamma > 1.0)
    {
        throw std::invalid_argument("IntentionalOptimizer: gamma must be in [0,1]");
    }
    if (this->lamda < 0.0 || this->lamda > 1.0)
    {
        throw std::invalid_argument("IntentionalOptimizer: lamda must be in [0,1]");
    }
    if (this->beta2 <= 0.0 || this->beta2 >= 1.0)
    {
        throw std::invalid_argument("IntentionalOptimizer: beta2 must be in (0,1)");
    }
}

void IntentionalOptimizer::AddParam(Tensor* paramInit, Tensor* gradInit)
{
    if (paramInit->shape != gradInit->shape
        || paramInit->Numel() != static_cast<int64_t>(paramInit->values.size())
        || gradInit->Numel() != static_cast<int64_t>(gradInit->values.size()))
    {
        throw std::invalid_argument("IntentionalOptimizer::AddParam: param and grad shapes must match");
    }
    ParamState state;
    state.values = paramInit;
    state.grads = gradInit;
    state.trace = Tensor(paramInit->shape);   // torch.zeros_like
    state.sqGrad = Tensor(paramInit->shape);  // torch.zeros_like
    state.vHat = Tensor(paramInit->shape);
    if (!this->useRmsprop)
    {
        // state["rmsprop_v_hat"] = torch.ones_like(p.data); v_hat stays ones.
        state.vHat.values.assign(state.vHat.values.size(), 1.0f);
    }
    this->params.push_back(std::move(state));
}

void IntentionalOptimizer::ZeroGrad()
{
    for (ParamState& state : this->params)
    {
        state.grads->Zero();
    }
}

double IntentionalOptimizer::ProcessDelta(double delta)
{
    double clipped;
    if (this->useAdaptiveClip)
    {
        // Update the EMA with the raw squared value, then clip with the
        // bias-corrected cap.
        this->clipT += 1;
        this->clipEmaSq = this->betaClip * this->clipEmaSq + (1.0 - this->betaClip) * delta * delta;
        const double cap = this->clipMult
                           * std::sqrt(this->clipEmaSq
                                       / (1.0 - std::pow(this->betaClip, static_cast<double>(this->clipT))));
        clipped = std::copysign(std::min(std::abs(delta), cap), delta);
    }
    else
    {
        // Base algorithm: simple [-1, 1] clipping.
        clipped = std::max(-1.0, std::min(1.0, delta));
    }

    if (!this->normalizeDelta)
    {
        return clipped;
    }

    // Normalize delta (for policy).
    this->normT += 1;
    this->deltaAbsEma = this->betaNorm * this->deltaAbsEma + (1.0 - this->betaNorm) * std::abs(clipped);
    const double deltaAbsEmaCorrected =
        this->deltaAbsEma / (1.0 - std::pow(this->betaNorm, static_cast<double>(this->normT)));
    return clipped / std::max(deltaAbsEmaCorrected, 1e-12);
}

void IntentionalOptimizer::Step(double deltaInit, bool reset)
{
    this->tStep += 1;

    // Scalar versions of the double hyperparameters used in tensor math
    // (torch casts the python-float scalars to the tensor's real dtype).
    const float traceDecay = static_cast<float>(this->gamma * this->lamda);
    const float beta2R = static_cast<float>(this->beta2);
    const float oneMinusBeta2 = static_cast<float>(1.0 - this->beta2);
    const float beta2Bias =
        static_cast<float>(1.0 - std::pow(this->beta2, static_cast<double>(this->tStep)));

    // 1+2) Fused per-parameter passes (two AVX2 passes total; v_hat is a pure
    // function of v and t, so it is computed on the fly instead of stored —
    // value-identical to the reference's stored state):
    //   (a) v = a*v + b*g^2 ; v_hat = sqrt(v*inv_b) + eps ;
    //       norm_grad += g^2/v_hat ; e = trace_decay*e + g ; z_sum += e^2/v_hat
    //   (b) p += alpha * e / v_hat ; reset zeroes e afterwards
    //   (no RMSProp: v stays zero, v_hat = 1 + eps-term folded, same formulas)
    double normGrad = 0.0;
    double zSum = 0.0;
    for (ParamState& state : this->params)
    {
        const size_t n = state.values->values.size();
        float* v = state.sqGrad.values.data();
        const float* g = state.grads->values.data();
        float* e = state.trace.values.data();
        float normF = 0.0f, zF = 0.0f;
        if (this->useRmsprop)
        {
            FusedVENorm(v, e, g, beta2R, oneMinusBeta2, beta2Bias, 1e-8f, traceDecay, n,
                        &normF, &zF);
        }
        else
        {
            // v stays zero, v_hat = 1: norm_grad = sum(g^2), z_sum = sum(e^2)
            normF = PlaneDot(g, g, n);
            zF = PlaneDot(e, e, n);
        }
        normGrad += static_cast<double>(normF);
        zSum += static_cast<double>(zF);
    }

    // 3) Global normalizer (sigma) and step size.
    double u;
    if (this->useSigma)
    {
        const double traceDecayD = this->gamma * this->lamda;
        this->sigma += (1.0 - traceDecayD) * (normGrad - this->sigma);
        const double sigmaBc =
            this->sigma / (1.0 - std::pow(traceDecayD, static_cast<double>(this->tStep)));
        u = std::sqrt(sigmaBc * zSum);
    }
    else
    {
        // Base algorithm: step_size = eta / ||z||.
        u = zSum;
    }
    const double stepSize = this->eta / std::max(u, 1e-8);

    // 4) Delta clipping (and optional normalization).
    this->safeDelta = this->ProcessDelta(deltaInit);

    // 5) Apply update; reset=True zeroes the traces after the update.
    //    v_hat is recomputed from v (pure function of v and t).
    const float alpha = static_cast<float>(this->safeDelta * stepSize);
    for (ParamState& state : this->params)
    {
        const size_t n = state.values->values.size();
        float* p = state.values->values.data();
        const float* e = state.trace.values.data();
        const float* v = state.sqGrad.values.data();
        if (this->useRmsprop)
        {
            PlaneFmaSqrtDivInto(p, e, v, beta2Bias, alpha, n);
        }
        else
        {
            // v_hat = 1: p += alpha * e
            for (size_t i = 0; i < n; i++)
            {
                p[i] += alpha * e[i];
            }
        }
        if (reset)
        {
            state.trace.Zero();
        }
    }
}

void IntentionalOptimizer::SetGrad(int64_t index, const std::vector<float>& valuesInit)
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::invalid_argument("IntentionalOptimizer::SetGrad: parameter index out of range");
    }
    Tensor* grads = this->params[static_cast<size_t>(index)].grads;
    if (static_cast<int64_t>(valuesInit.size()) != grads->Numel())
    {
        throw std::invalid_argument("IntentionalOptimizer::SetGrad: values size does not match grad");
    }
    grads->values = valuesInit;
}

std::vector<float> IntentionalOptimizer::Param(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::invalid_argument("IntentionalOptimizer::Param: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].values->values;
}

std::vector<float> IntentionalOptimizer::Trace(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::invalid_argument("IntentionalOptimizer::Trace: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].trace.values;
}

std::vector<float> IntentionalOptimizer::RmspropVHat(int64_t index) const
{
    if (index < 0 || index >= static_cast<int64_t>(this->params.size()))
    {
        throw std::invalid_argument("IntentionalOptimizer::RmspropVHat: parameter index out of range");
    }
    return this->params[static_cast<size_t>(index)].vHat.values;
}

double IntentionalOptimizer::Sigma() const
{
    return this->sigma;
}

double IntentionalOptimizer::SafeDelta() const
{
    return this->safeDelta;
}

int64_t IntentionalOptimizer::StepCount() const
{
    return this->tStep;
}

int64_t IntentionalOptimizer::ClipCount() const
{
    return this->clipT;
}

double IntentionalOptimizer::ClipEmaSq() const
{
    return this->clipEmaSq;
}

int64_t IntentionalOptimizer::NormCount() const
{
    return this->normT;
}

double IntentionalOptimizer::DeltaAbsEma() const
{
    return this->deltaAbsEma;
}

int64_t IntentionalOptimizer::NumParams() const
{
    return static_cast<int64_t>(this->params.size());
}

// ----------------------------------------------------------- factories --

IntentionalOptimizer IntentionalOptimizerPolicy(double gamma, double lamda, double eta, double beta2,
                                                double clipMult, double betaClip, double betaNorm,
                                                bool normalizeDelta, bool useAdaptiveClip,
                                                bool useRmsprop, bool useSigma)
{
    return IntentionalOptimizer(gamma, lamda, eta, beta2, normalizeDelta, clipMult, betaClip, betaNorm,
                                useAdaptiveClip, useRmsprop, useSigma);
}

IntentionalOptimizer IntentionalOptimizerValue(double gamma, double lamda, double eta, double beta2,
                                               double clipMult, double betaClip, bool normalizeDelta,
                                               bool useAdaptiveClip, bool useRmsprop, bool useSigma)
{
    return IntentionalOptimizer(gamma, lamda, eta, beta2, normalizeDelta, clipMult, betaClip,
                                /*betaNorm=*/0.9998, useAdaptiveClip, useRmsprop, useSigma);
}

} // namespace intentionalrl
