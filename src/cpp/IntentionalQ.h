//
// Intentional-RL: Intentional-Q agent (benchmark-independent).
//
// Converted from the shared agent of intentional_q_minatar.py /
// intentional_q_minatar.py's sibling intentional_q_atari.py: both define the
// same algorithm over different benchmark towers, so the algorithm here is
// parameterized by a generic conv-tower spec instead of a benchmark:
//
//   network(x):  for each conv block b:  x = LeakyReLU(LayerNorm(Conv2d_b(x)))
//                x = Flatten(x)                       (start_dim=0)
//                x = LeakyReLU(LayerNorm(fc(x)))
//                q = head(x)                          ({n_actions})
//
// Conv2d: square kernel, stride, no padding/dilation (torch.nn.Conv2d).
// LayerNorm normalizes the whole tensor as one group (F.layer_norm with
// elementwise_affine=False, torch default eps 1e-5); LeakyReLU slope 0.01.
// initialize_weights: every Conv2d/Linear weight re-initialized by
// sparse_init(sparsity=0.9, uniform), biases zero-filled.
//
// Mirrors the reference exactly:
//   - epsilon = max(slope * time_step + epsilon_start, epsilon_target),
//     slope = (epsilon_target - epsilon_start) /
//             (exploration_fraction * total_steps); time_step increments on
//     every sample_action call.
//   - sample_action: explore with probability epsilon (uniform draw); the
//     random action is returned with is_nongreedy=True unless it EQUALS the
//     greedy action (then False) - the trace reset depends on action
//     identity, not on the explore roll. Greedy: argmax q.
//   - update_params(s, a, r, s_prime, done, is_nongreedy):
//       done_mask = done ? 0 : 1
//       delta = r + gamma * max q(s') * done_mask - q(s)[a]   (float32 math)
//       zero_grad, backward from q(s)[a],
//       optimizer.step(delta, reset=(done or is_nongreedy))
//     with optimizer = IntentionalOptimizerValue(gamma, lamda, eta_value).
//
// Benchmark-specific parts (MinAtar vs Atari conv specs, HWC -> CHW layout
// move, env wrappers, dtypes) live in the tests/examples that construct this
// agent; the class itself only sees {C,H,W} channels-first states.
//
// The internal RNG (mt19937_64) drives only the exploration draws; a fixed
// seed also seeds the per-layer sparse init for reproducible runs. For
// deterministic parity testing inject weights via SetFlatParams and drive
// actions externally.
//
// The layer / optimizer / Tensor types are declared in their respective
// implementation files; the unity build merges the translation units in the
// CMakeLists source order (Layers.cpp and Optimizer.cpp come first), so they
// are visible here.
//
// Precision: float (float32); delta and the optimizer scalar pipeline run in
// double (the reference's Python-float math).
//

#ifndef INTENTIONALRL_INTENTIONAL_Q_H
#define INTENTIONALRL_INTENTIONAL_Q_H

#include <cstdint>
#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace intentionalrl
{

// One conv tower block spec: Conv2d(in -> outChannels, kernelSize, stride),
// followed by LayerNorm and LeakyReLU (the reference's benchmark towers:
// MinAtar = one (16, 3, 1) block on 10x10x4 inputs; Atari = (32, 8, 5),
// (64, 4, 3), (64, 3, 2) on 84x84x4 frame stacks).
struct ConvSpec
{
    int64_t outChannels;
    int64_t kernelSize;
    int64_t stride;
};

class IntentionalQ
{
public:
    IntentionalQ(int64_t nChannelsInit, int64_t inputHeightInit, int64_t inputWidthInit,
                 int64_t nActionsInit, const std::vector<ConvSpec>& convSpecsInit,
                 int64_t hiddenSizeInit = 128,
                 double gammaInit = 0.99, double lamdaInit = 0.8, double etaValueInit = 0.5,
                 double epsilonTargetInit = 0.01, double epsilonStartInit = 1.0,
                 double explorationFractionInit = 0.2, int64_t totalStepsInit = 1000000,
                 std::optional<uint64_t> seedInit = std::nullopt);

    // Action values for a channels-first state {C,H,W}.
    Tensor Q(const Tensor& s);
    // Epsilon-greedy action; returns {action, is_nongreedy}.
    std::pair<int64_t, bool> SampleAction(const Tensor& s);
    // One learning step; returns delta.
    double UpdateParams(const Tensor& s, int64_t a, float r, const Tensor& sPrime,
                        bool done, bool isNongreedy);

    float Epsilon() const;
    int64_t TimeStep() const;
    int64_t NActions() const;

    // Optimizer state accessors (debug/parity; fc = param index 2*n_conv + 0).
    double Sigma() const;
    double SafeDelta() const;
    std::vector<float> Trace(int64_t index) const;
    std::vector<float> RmspropVHat(int64_t index) const;

    // Flat parameter snapshot / injection in registration order
    // [conv0.w, conv0.b, ..., fc.w, fc.b, head.w, head.b] (parity testing).
    std::vector<float> FlatParams();
    void SetFlatParams(const std::vector<float>& valuesInit);

private:
    Tensor TowerForward(const Tensor& s);
    void CacheTowerState();
    void RestoreTowerState();

    int64_t nChannels;
    int64_t inputHeight;
    int64_t inputWidth;
    int64_t nActions;
    int64_t hiddenSize;
    double gamma;
    double epsilonStart;
    double epsilonTarget;
    double epsilon;
    double explorationFraction;
    int64_t totalSteps;
    int64_t timeStep;

    std::vector<Conv2d> convs;
    std::vector<LayerNorm> convLns;
    std::vector<LeakyReLU> convActs;
    Flatten flatten;
    Linear fc;
    LayerNorm fcLn;
    LeakyReLU fcAct;
    Linear head;

    IntentionalOptimizer optimizer;
    std::mt19937_64 rng;

    // forward-reuse cache: SampleAction's tower activations for state s are
    // restored in UpdateParams, cutting three tower forwards to two
    bool cacheValid_ = false;
    std::vector<float> cacheQ_;
    std::vector<Tensor> cacheInputs_;
    std::vector<float> cacheLnStats_;
    std::vector<std::vector<float>> cacheConvSubs_;
    std::vector<int64_t> cacheConvSubDims_;
};

} // namespace intentionalrl

#endif // INTENTIONALRL_INTENTIONAL_Q_H
