//
// Intentional-RL: Intentional-AC agent (intentional_ac.py).
//

#include "IntentionalAC.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace intentionalrl
{

namespace
{
// Runs one tower's sparse init + registration pass exactly like the
// reference's initialize_weights: every Linear weight re-initialized by
// sparse_init(sparsity=0.9, uniform), biases zero-filled.
void InitializeLayer(Linear& layer, uint64_t layerSeed)
{
    SparseInit(*layer.WeightTensor(), static_cast<float>(0.9), "uniform", layerSeed);
    layer.BiasTensor()->Zero();
}
} // namespace

IntentionalAC::IntentionalAC(int64_t nObsInit, int64_t nActionsInit, int64_t hiddenSizeInit,
                             double gammaInit, double lamdaInit, double etaPolicyInit,
                             double etaValueInit, std::optional<uint64_t> seedInit)
    : nObs(nObsInit), nActions(nActionsInit), hiddenSize(hiddenSizeInit), gamma(gammaInit),
      fcPolicy(nObsInit, hiddenSizeInit), hiddenPolicy(hiddenSizeInit, hiddenSizeInit),
      linearMu(hiddenSizeInit, nActionsInit), linearStd(hiddenSizeInit, nActionsInit),
      policyLn1(1e-5f), policyLn2(1e-5f), policyAct1(0.01f), policyAct2(0.01f), softplus(1.0f, 20.0f),
      fcValue(nObsInit, hiddenSizeInit), hiddenValue(hiddenSizeInit, hiddenSizeInit),
      linearValue(hiddenSizeInit, 1), valueLn1(1e-5f), valueLn2(1e-5f), valueAct1(0.01f),
      valueAct2(0.01f),
      optimizerPolicy(IntentionalOptimizerPolicy(gammaInit, lamdaInit, etaPolicyInit)),
      optimizerValue(IntentionalOptimizerValue(gammaInit, lamdaInit, etaValueInit)),
      rng(seedInit.has_value() ? *seedInit : std::random_device{}())
{
    if (this->nObs <= 0 || this->nActions <= 0 || this->hiddenSize <= 0)
    {
        throw std::invalid_argument("IntentionalAC: sizes must be positive");
    }

    // initialize_weights: sparse init on every weight (bias zero-filled by
    // the layers). A per-layer seed offset keeps runs reproducible while
    // giving every layer its own stream.
    uint64_t baseSeed = seedInit.has_value() ? *seedInit : this->rng();
    uint64_t layerIndex = 0;
    InitializeLayer(this->fcPolicy, baseSeed + layerIndex++);
    InitializeLayer(this->hiddenPolicy, baseSeed + layerIndex++);
    InitializeLayer(this->linearMu, baseSeed + layerIndex++);
    InitializeLayer(this->linearStd, baseSeed + layerIndex++);
    InitializeLayer(this->fcValue, baseSeed + layerIndex++);
    InitializeLayer(this->hiddenValue, baseSeed + layerIndex++);
    InitializeLayer(this->linearValue, baseSeed + layerIndex++);

    // net.parameters() registration order: fc, hidden, then the heads.
    this->optimizerPolicy.AddParam(this->fcPolicy.WeightTensor(), this->fcPolicy.WeightGradTensor());
    this->optimizerPolicy.AddParam(this->fcPolicy.BiasTensor(), this->fcPolicy.BiasGradTensor());
    this->optimizerPolicy.AddParam(this->hiddenPolicy.WeightTensor(), this->hiddenPolicy.WeightGradTensor());
    this->optimizerPolicy.AddParam(this->hiddenPolicy.BiasTensor(), this->hiddenPolicy.BiasGradTensor());
    this->optimizerPolicy.AddParam(this->linearMu.WeightTensor(), this->linearMu.WeightGradTensor());
    this->optimizerPolicy.AddParam(this->linearMu.BiasTensor(), this->linearMu.BiasGradTensor());
    this->optimizerPolicy.AddParam(this->linearStd.WeightTensor(), this->linearStd.WeightGradTensor());
    this->optimizerPolicy.AddParam(this->linearStd.BiasTensor(), this->linearStd.BiasGradTensor());

    this->optimizerValue.AddParam(this->fcValue.WeightTensor(), this->fcValue.WeightGradTensor());
    this->optimizerValue.AddParam(this->fcValue.BiasTensor(), this->fcValue.BiasGradTensor());
    this->optimizerValue.AddParam(this->hiddenValue.WeightTensor(), this->hiddenValue.WeightGradTensor());
    this->optimizerValue.AddParam(this->hiddenValue.BiasTensor(), this->hiddenValue.BiasGradTensor());
    this->optimizerValue.AddParam(this->linearValue.WeightTensor(), this->linearValue.WeightGradTensor());
    this->optimizerValue.AddParam(this->linearValue.BiasTensor(), this->linearValue.BiasGradTensor());
}

Tensor IntentionalAC::PolicyTrunkForward(const Tensor& s)
{
    // fc_layer -> LN -> leaky_relu -> hidden_layer -> LN -> leaky_relu
    if (s.shape.size() != 1 || s.Numel() != this->nObs)
    {
        throw std::invalid_argument("IntentionalAC: state must be 1-D of size n_obs");
    }
    this->fcPolicy.Forward(s);
    this->policyLn1.Forward(this->fcPolicy.Output());
    this->policyAct1.Forward(this->policyLn1.Output());
    this->hiddenPolicy.Forward(this->policyAct1.Output());
    this->policyLn2.Forward(this->hiddenPolicy.Output());
    this->policyAct2.Forward(this->policyLn2.Output());
    return this->policyAct2.Output();
}

Tensor IntentionalAC::ValueTrunkForward(const Tensor& s)
{
    if (s.shape.size() != 1 || s.Numel() != this->nObs)
    {
        throw std::invalid_argument("IntentionalAC: state must be 1-D of size n_obs");
    }
    this->fcValue.Forward(s);
    this->valueLn1.Forward(this->fcValue.Output());
    this->valueAct1.Forward(this->valueLn1.Output());
    this->hiddenValue.Forward(this->valueAct1.Output());
    this->valueLn2.Forward(this->hiddenValue.Output());
    this->valueAct2.Forward(this->valueLn2.Output());
    return this->valueAct2.Output();
}

std::pair<Tensor, Tensor> IntentionalAC::Pi(const Tensor& s)
{
    const Tensor& trunk = this->PolicyTrunkForward(s);
    this->linearMu.Forward(trunk);
    this->linearStd.Forward(trunk);
    this->softplus.Forward(this->linearStd.Output());
    return {this->linearMu.Output(), this->softplus.Output()};
}

float IntentionalAC::V(const Tensor& s)
{
    const Tensor& trunk = this->ValueTrunkForward(s);
    this->linearValue.Forward(trunk);
    return this->linearValue.Output().values[0];
}

std::vector<float> IntentionalAC::SampleAction(const Tensor& s)
{
    const std::pair<Tensor, Tensor> dist = this->Pi(s);
    const std::vector<float>& mu = dist.first.values;
    const std::vector<float>& stdv = dist.second.values;
    std::normal_distribution<float> noise(0.0f, 1.0f);
    std::vector<float> action(mu.size());
    for (size_t i = 0; i < mu.size(); i++)
    {
        action[i] = mu[i] + stdv[i] * noise(this->rng); // Normal(mu, std).sample()
    }
    return action;
}

double IntentionalAC::UpdateParams(const Tensor& s, const std::vector<float>& a, float r,
                                   const Tensor& sPrime, bool done, bool terminated,
                                   double entropyCoeff)
{
    if (static_cast<int64_t>(a.size()) != this->nActions)
    {
        throw std::invalid_argument("IntentionalAC::UpdateParams: action must have n_actions entries");
    }

    const float terminationMask = terminated ? 0.0f : 1.0f;

    // v_prime first, then v_s, so the critic's saved activations are the
    // ones for s when we backpropagate (the torch graph keeps both).
    this->ValueTrunkForward(sPrime);
    this->linearValue.Forward(this->valueAct2.Output());
    const float vPrime = this->linearValue.Output().values[0];
    this->ValueTrunkForward(s);
    this->linearValue.Forward(this->valueAct2.Output());
    const float vS = this->linearValue.Output().values[0];

    // delta = r + gamma * v_prime * termination_mask - v_s, in float32 like
    // the torch tensor ops, surfaced as delta.item().
    const float gammaF = static_cast<float>(this->gamma);
    const float tdTarget = r + gammaF * vPrime * terminationMask;
    const float deltaF = tdTarget - vS;
    const double delta = static_cast<double>(deltaF);

    this->optimizerValue.ZeroGrad();
    this->optimizerPolicy.ZeroGrad();

    // ---- v_s.backward(): d v_s / d critic params, with grad output 1. ----
    Tensor gradV({1.0f}, {1});
    this->linearValue.Backward(gradV);
    this->valueAct2.Backward(this->linearValue.InputGrad());
    this->valueLn2.Backward(this->valueAct2.InputGrad());
    this->hiddenValue.Backward(this->valueLn2.InputGrad());
    this->valueAct1.Backward(this->hiddenValue.InputGrad());
    this->valueLn1.Backward(this->valueAct1.InputGrad());
    this->fcValue.Backward(this->valueLn1.InputGrad());

    // ---- (log_prob_pi + entropy_pi).backward(): policy grads. ----
    this->PolicyTrunkForward(s);
    this->linearMu.Forward(this->policyAct2.Output());
    this->linearStd.Forward(this->policyAct2.Output());
    this->softplus.Forward(this->linearStd.Output());
    const std::vector<float>& mu = this->linearMu.Output().values;
    const std::vector<float>& stdv = this->softplus.Output().values;

    // Analytic gradients of (sum log N(a; mu, std)
    //                       + entropy_coeff * sign(delta) * sum entropy)
    // w.r.t. mu and std; sign(delta) is a constant, like the reference.
    const float signDelta = deltaF > 0.0f ? 1.0f : (deltaF < 0.0f ? -1.0f : 0.0f);
    const float coeffSign = static_cast<float>(entropyCoeff) * signDelta;
    Tensor gradMu(std::vector<float>(static_cast<size_t>(this->nActions), 0.0f), {this->nActions});
    Tensor gradStd(std::vector<float>(static_cast<size_t>(this->nActions), 0.0f), {this->nActions});
    for (int64_t i = 0; i < this->nActions; i++)
    {
        const float ai = a[static_cast<size_t>(i)];
        const float mui = mu[static_cast<size_t>(i)];
        const float stdi = stdv[static_cast<size_t>(i)];
        const float diff = ai - mui;
        const float std2 = stdi * stdi;
        gradMu.values[static_cast<size_t>(i)] = diff / std2;                        // d log_prob / d mu
        gradStd.values[static_cast<size_t>(i)] = diff * diff / (std2 * stdi) - 1.0f / stdi
                                                 + coeffSign / stdi;                // d log_prob / d std + d entropy / d std
    }

    // std = softplus(pre_std): push gradStd through softplus first.
    this->softplus.Backward(gradStd);
    this->linearMu.Backward(gradMu);
    this->linearStd.Backward(this->softplus.InputGrad());

    // Both heads feed the same trunk: d trunk = d from mu head + d from std head.
    Tensor gradTrunk(this->policyAct2.Output());
    const std::vector<float>& fromMu = this->linearMu.InputGrad().values;
    const std::vector<float>& fromStd = this->linearStd.InputGrad().values;
    for (int64_t i = 0; i < this->hiddenSize; i++)
    {
        gradTrunk.values[static_cast<size_t>(i)] = fromMu[static_cast<size_t>(i)] + fromStd[static_cast<size_t>(i)];
    }
    this->policyAct2.Backward(gradTrunk);
    this->policyLn2.Backward(this->policyAct2.InputGrad());
    this->hiddenPolicy.Backward(this->policyLn2.InputGrad());
    this->policyAct1.Backward(this->hiddenPolicy.InputGrad());
    this->policyLn1.Backward(this->policyAct1.InputGrad());
    this->fcPolicy.Backward(this->policyLn1.InputGrad());

    // ---- Optimizer steps (policy first, like the reference). ----
    this->optimizerPolicy.Step(delta, done);
    this->optimizerValue.Step(delta, done);
    return delta;
}

int64_t IntentionalAC::NActions() const
{
    return this->nActions;
}

namespace
{
// Flat snapshot / injection over (layer, param) pairs in registration order.
std::vector<float> GatherParams(const std::vector<std::pair<Tensor*, Tensor*>>& layers)
{
    std::vector<float> flat;
    for (const auto& pair : layers)
    {
        const std::vector<float>& w = pair.first->values;
        const std::vector<float>& b = pair.second->values;
        flat.insert(flat.end(), w.begin(), w.end());
        flat.insert(flat.end(), b.begin(), b.end());
    }
    return flat;
}

void ScatterParams(const std::vector<std::pair<Tensor*, Tensor*>>& layers,
                   const std::vector<float>& valuesInit)
{
    size_t offset = 0;
    for (const auto& pair : layers)
    {
        Tensor* w = pair.first;
        Tensor* b = pair.second;
        const size_t count = w->values.size() + b->values.size();
        if (offset + count > valuesInit.size())
        {
            throw std::invalid_argument("flat params: values size does not match the network");
        }
        std::copy(valuesInit.begin() + static_cast<long>(offset),
                  valuesInit.begin() + static_cast<long>(offset + w->values.size()), w->values.begin());
        offset += w->values.size();
        std::copy(valuesInit.begin() + static_cast<long>(offset),
                  valuesInit.begin() + static_cast<long>(offset + b->values.size()), b->values.begin());
        offset += b->values.size();
    }
    if (offset != valuesInit.size())
    {
        throw std::invalid_argument("flat params: values size does not match the network");
    }
}
} // namespace

std::vector<float> IntentionalAC::PolicyFlatParams()
{
    return GatherParams({{this->fcPolicy.WeightTensor(), this->fcPolicy.BiasTensor()},
                         {this->hiddenPolicy.WeightTensor(), this->hiddenPolicy.BiasTensor()},
                         {this->linearMu.WeightTensor(), this->linearMu.BiasTensor()},
                         {this->linearStd.WeightTensor(), this->linearStd.BiasTensor()}});
}

std::vector<float> IntentionalAC::ValueFlatParams()
{
    return GatherParams({{this->fcValue.WeightTensor(), this->fcValue.BiasTensor()},
                         {this->hiddenValue.WeightTensor(), this->hiddenValue.BiasTensor()},
                         {this->linearValue.WeightTensor(), this->linearValue.BiasTensor()}});
}

void IntentionalAC::SetPolicyFlatParams(const std::vector<float>& valuesInit)
{
    ScatterParams({{this->fcPolicy.WeightTensor(), this->fcPolicy.BiasTensor()},
                   {this->hiddenPolicy.WeightTensor(), this->hiddenPolicy.BiasTensor()},
                   {this->linearMu.WeightTensor(), this->linearMu.BiasTensor()},
                   {this->linearStd.WeightTensor(), this->linearStd.BiasTensor()}},
                  valuesInit);
}

void IntentionalAC::SetValueFlatParams(const std::vector<float>& valuesInit)
{
    ScatterParams({{this->fcValue.WeightTensor(), this->fcValue.BiasTensor()},
                   {this->hiddenValue.WeightTensor(), this->hiddenValue.BiasTensor()},
                   {this->linearValue.WeightTensor(), this->linearValue.BiasTensor()}},
                  valuesInit);
}

} // namespace intentionalrl
