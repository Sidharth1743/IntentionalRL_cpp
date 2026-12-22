//
// Intentional-RL: Intentional-AC agent (converted from intentional_ac.py).
//
// End-to-end continuous-control actor-critic: actor and critic towers
// (Linear -> LayerNorm -> LeakyReLU -> Linear -> LayerNorm -> LeakyReLU,
// actor head = linear_mu + softplus(linear_std)), sparse-initialized with
// sparsity 0.9 (uniform) and zero biases exactly like the reference's
// initialize_weights, IntentionalOptimizerPolicy on the actor and
// IntentionalOptimizerValue on the critic.
//
// Mirrors the reference exactly:
//   - pi(x): policy trunk -> mu = linear_mu(x), std = softplus(linear_std(x))
//   - v(x): value trunk -> linear_layer(x)
//   - sample_action: mu_i + std_i * N(0,1) per action (Normal.sample)
//   - update_params(s, a, r, s', done, terminated, entropy_coeff):
//       termination_mask = terminated ? 0 : 1
//       delta = r + gamma * v(s') * termination_mask - v(s)     (float32 math,
//         like the torch tensor ops; returned as delta.item())
//       zero_grad (both optimizers)
//       v_s.backward()                                          -> critic grads
//       (log_prob_pi + entropy_pi).backward()                   -> actor grads
//         log_prob_pi = sum_i log N(a_i; mu_i, std_i)
//         entropy_pi = entropy_coeff * sum_i entropy_i * sign(delta)
//       optimizer_policy.step(delta, reset=done)
//       optimizer_value.step(delta, reset=done)
//     The analytic autograd equivalents used here:
//       d log_prob / d mu_i = (a_i - mu_i) / std_i^2
//       d log_prob / d std_i = (a_i - mu_i)^2 / std_i^3 - 1 / std_i
//       d entropy / d std_i = 1 / std_i   (entropy_i = log std_i + const)
//       d std / d pre_std = softplus'(pre_std) = sigmoid(pre_std) (ATen form)
//
// Layer order (and the constructor's sparse init) matches the reference's
// module definition order, which is also the order torch's parameters() and
// therefore the optimizers register: fc_layer, hidden_layer, then the heads.
//
// The internal RNG (mt19937_64) drives only the action-sampling noise; a
// fixed seed also seeds the per-layer sparse init for reproducible runs. For
// deterministic parity testing inject weights via SetPolicyFlatParams /
// SetValueFlatParams and drive actions externally.
//
// The layer / optimizer / Tensor types are declared in their respective
// implementation files; the unity build merges the translation units in the
// CMakeLists source order (Layers.cpp and Optimizer.cpp come first), so they
// are visible here.
//
// Precision: float (float32); delta and the optimizer
// scalar pipeline run in double in both builds.
//

#ifndef INTENTIONALRL_INTENTIONAL_AC_H
#define INTENTIONALRL_INTENTIONAL_AC_H

#include <cstdint>

#include <optional>
#include <random>
#include <utility>
#include <vector>

namespace intentionalrl
{

class IntentionalAC
{
public:
    IntentionalAC(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit = 128,
                  double gammaInit = 0.99, double lamdaInit = 0.8, double etaPolicyInit = 0.05,
                  double etaValueInit = 0.5, std::optional<uint64_t> seedInit = std::nullopt);

    // Policy distribution parameters: {mu, std}.
    std::pair<Tensor, Tensor> Pi(const Tensor& s);
    // State value.
    float V(const Tensor& s);
    // One action sampled from N(mu, std).
    std::vector<float> SampleAction(const Tensor& s);
    // One learning step; returns delta (delta.item() of the reference).
    double UpdateParams(const Tensor& s, const std::vector<float>& a, float r, const Tensor& sPrime,
                        bool done, bool terminated, double entropyCoeff);

    int64_t NActions() const;

    // Flat parameter snapshot / injection in registration order
    // [fc.w, fc.b, hidden.w, hidden.b, mu.w, mu.b, std.w, std.b] for the
    // actor and [fc.w, fc.b, hidden.w, hidden.b, head.w, head.b] for the
    // critic (parity testing).
    std::vector<float> PolicyFlatParams();
    std::vector<float> ValueFlatParams();
    void SetPolicyFlatParams(const std::vector<float>& valuesInit);
    void SetValueFlatParams(const std::vector<float>& valuesInit);

private:
    Tensor PolicyTrunkForward(const Tensor& s);
    Tensor ValueTrunkForward(const Tensor& s);

    int64_t nObs;
    int64_t nActions;
    int64_t hiddenSize;
    double gamma;

    // Actor (policy) tower.
    Linear fcPolicy;
    Linear hiddenPolicy;
    Linear linearMu;
    Linear linearStd;
    LayerNorm policyLn1;
    LayerNorm policyLn2;
    LeakyReLU policyAct1;
    LeakyReLU policyAct2;
    Softplus softplus;

    // Critic (value) tower.
    Linear fcValue;
    Linear hiddenValue;
    Linear linearValue;
    LayerNorm valueLn1;
    LayerNorm valueLn2;
    LeakyReLU valueAct1;
    LeakyReLU valueAct2;

    IntentionalOptimizer optimizerPolicy;
    IntentionalOptimizer optimizerValue;
    std::mt19937_64 rng;
};

} // namespace intentionalrl

#endif // INTENTIONALRL_INTENTIONAL_AC_H
