//
// Intentional-RL: Intentional-Q agent (benchmark-independent).
//

#include "IntentionalQ.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace intentionalrl
{

namespace
{
// initialize_weights: sparse init on every conv/linear weight (bias
// zero-filled by the layers). A per-layer seed offset keeps runs reproducible
// while giving every layer its own stream. (Q-network variant of the helper
// in IntentionalAC.cpp; separate names because the unity build merges the
// anonymous namespaces of all translation units into one.)
void InitializeLayerQ(Linear& layer, uint64_t layerSeed)
{
    SparseInit(*layer.WeightTensor(), 0.9f, "uniform", layerSeed);
    layer.BiasTensor()->Zero();
}

void InitializeLayerQ(Conv2d& layer, uint64_t layerSeed)
{
    SparseInit(*layer.WeightTensor(), 0.9f, "uniform", layerSeed);
    layer.BiasTensor()->Zero();
}

// Flat size of the conv tower output for an input of {C, H, W}.
int64_t TowerFlatSize(int64_t inChannels, int64_t h, int64_t w, const std::vector<ConvSpec>& specs)
{
    for (const ConvSpec& spec : specs)
    {
        if (h < spec.kernelSize || w < spec.kernelSize)
        {
            throw std::invalid_argument("IntentionalQ: input smaller than a kernel size");
        }
        h = (h - spec.kernelSize) / spec.stride + 1;
        w = (w - spec.kernelSize) / spec.stride + 1;
        inChannels = spec.outChannels;
    }
    return inChannels * h * w;
}

// Flat snapshot / injection over (weight, bias) pairs in registration order.
std::vector<float> GatherQParams(const std::vector<std::pair<Tensor*, Tensor*>>& layers)
{
    std::vector<float> flat;
    for (const auto& pair : layers)
    {
        flat.insert(flat.end(), pair.first->values.begin(), pair.first->values.end());
        flat.insert(flat.end(), pair.second->values.begin(), pair.second->values.end());
    }
    return flat;
}

void ScatterQParams(const std::vector<std::pair<Tensor*, Tensor*>>& layers,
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

IntentionalQ::IntentionalQ(int64_t nChannelsInit, int64_t inputHeightInit, int64_t inputWidthInit,
                           int64_t nActionsInit, const std::vector<ConvSpec>& convSpecsInit,
                           int64_t hiddenSizeInit, double gammaInit, double lamdaInit,
                           double etaValueInit, double epsilonTargetInit, double epsilonStartInit,
                           double explorationFractionInit, int64_t totalStepsInit,
                           std::optional<uint64_t> seedInit)
    : nChannels(nChannelsInit), inputHeight(inputHeightInit), inputWidth(inputWidthInit),
      nActions(nActionsInit), hiddenSize(hiddenSizeInit), gamma(gammaInit),
      epsilonStart(epsilonStartInit), epsilonTarget(epsilonTargetInit),
      epsilon(epsilonStartInit), explorationFraction(explorationFractionInit),
      totalSteps(totalStepsInit), timeStep(0),
      flatten(), fc(TowerFlatSize(nChannelsInit, inputHeightInit, inputWidthInit, convSpecsInit),
                    hiddenSizeInit),
      fcLn(1e-5f), fcAct(0.01f), head(hiddenSizeInit, nActionsInit),
      optimizer(IntentionalOptimizerValue(gammaInit, lamdaInit, etaValueInit)),
      rng(seedInit.has_value() ? *seedInit : std::random_device{}())
{
    if (this->nChannels <= 0 || this->inputHeight <= 0 || this->inputWidth <= 0
        || this->nActions <= 0 || this->hiddenSize <= 0 || convSpecsInit.empty())
    {
        throw std::invalid_argument("IntentionalQ: sizes must be positive and conv specs non-empty");
    }
    int64_t currentChannels = this->nChannels;
    for (const ConvSpec& spec : convSpecsInit)
    {
        this->convs.emplace_back(currentChannels, spec.outChannels, spec.kernelSize, spec.stride);
        this->convLns.emplace_back(1e-5f);
        this->convActs.emplace_back(0.01f);
        currentChannels = spec.outChannels;
    }

    // initialize_weights: sparse init on every conv/linear weight, biases
    // zero. A per-layer seed offset keeps runs reproducible.
    uint64_t baseSeed = seedInit.has_value() ? *seedInit : this->rng();
    uint64_t layerIndex = 0;
    for (Conv2d& conv : this->convs)
    {
        InitializeLayerQ(conv, baseSeed + layerIndex++);
    }
    InitializeLayerQ(this->fc, baseSeed + layerIndex++);
    InitializeLayerQ(this->head, baseSeed + layerIndex++);

    // nn.Sequential parameters() order: conv blocks first, then fc, then head.
    for (Conv2d& conv : this->convs)
    {
        this->optimizer.AddParam(conv.WeightTensor(), conv.WeightGradTensor());
        this->optimizer.AddParam(conv.BiasTensor(), conv.BiasGradTensor());
    }
    this->optimizer.AddParam(this->fc.WeightTensor(), this->fc.WeightGradTensor());
    this->optimizer.AddParam(this->fc.BiasTensor(), this->fc.BiasGradTensor());
    this->optimizer.AddParam(this->head.WeightTensor(), this->head.WeightGradTensor());
    this->optimizer.AddParam(this->head.BiasTensor(), this->head.BiasGradTensor());
}

Tensor IntentionalQ::TowerForward(const Tensor& s)
{
    // conv -> LN -> LeakyReLU per block, then Flatten -> fc -> LN -> act -> head
    if (s.shape.size() != 3 || s.shape[0] != this->nChannels)
    {
        throw std::invalid_argument("IntentionalQ: state must be {C,H,W} with C == n_channels");
    }
    Tensor x = s;
    for (size_t i = 0; i < this->convs.size(); i++)
    {
        this->convs[i].Forward(x);
        this->convLns[i].Forward(this->convs[i].Output());
        this->convActs[i].Forward(this->convLns[i].Output());
        x = this->convActs[i].Output();
    }
    this->flatten.Forward(x);
    this->fc.Forward(this->flatten.Output());
    this->fcLn.Forward(this->fc.Output());
    this->fcAct.Forward(this->fcLn.Output());
    this->head.Forward(this->fcAct.Output());
    return this->head.Output();
}

Tensor IntentionalQ::Q(const Tensor& s)
{
    return this->TowerForward(s);
}

void IntentionalQ::CacheTowerState()
{
    this->cacheInputs_.clear();
    this->cacheLnStats_.clear();
    this->cacheConvSubs_.clear();
    this->cacheConvSubDims_.clear();
    for (size_t i = 0; i < this->convs.size(); i++)
    {
        this->cacheInputs_.push_back(this->convs[i].Input());
        int64_t ph = 0, pw = 0;
        this->cacheConvSubs_.push_back(this->convs[i].InputSubs(&ph, &pw));
        this->cacheConvSubDims_.push_back(ph);
        this->cacheConvSubDims_.push_back(pw);
        this->cacheInputs_.push_back(this->convLns[i].Input());
        this->cacheLnStats_.push_back(this->convLns[i].Mean());
        this->cacheLnStats_.push_back(this->convLns[i].Rstd());
        this->cacheInputs_.push_back(this->convActs[i].Input());
    }
    this->cacheInputs_.push_back(Tensor(this->convs.back().OutputShapeHolder().shape)); // flatten input shape
    this->cacheInputs_.push_back(this->fc.Input());
    this->cacheInputs_.push_back(this->fcLn.Input());
    this->cacheLnStats_.push_back(this->fcLn.Mean());
    this->cacheLnStats_.push_back(this->fcLn.Rstd());
    this->cacheInputs_.push_back(this->fcAct.Input());
    this->cacheInputs_.push_back(this->head.Input());
    this->cacheValid_ = true;
}

void IntentionalQ::RestoreTowerState()
{
    size_t inputIdx = 0, statIdx = 0, subIdx = 0, dimIdx = 0;
    for (size_t i = 0; i < this->convs.size(); i++)
    {
        const int64_t ph = this->cacheConvSubDims_[dimIdx++];
        const int64_t pw = this->cacheConvSubDims_[dimIdx++];
        const Tensor convIn = this->cacheInputs_[inputIdx++];
        const std::vector<float> convSubs = this->cacheConvSubs_[subIdx++];
        this->convs[i].RestoreBackwardState(convIn, convSubs, true, ph, pw);
        const Tensor lnIn = this->cacheInputs_[inputIdx++];
        const float lnMean = this->cacheLnStats_[statIdx++];
        const float lnRstd = this->cacheLnStats_[statIdx++];
        this->convLns[i].RestoreState(lnIn, lnMean, lnRstd);
        this->convActs[i].RestoreInput(this->cacheInputs_[inputIdx++]);
    }
    this->flatten.RestoreInput(this->cacheInputs_[inputIdx++]);
    this->fc.RestoreInput(this->cacheInputs_[inputIdx++]);
    const Tensor fcLnIn = this->cacheInputs_[inputIdx++];
    const float fcLnMean = this->cacheLnStats_[statIdx++];
    const float fcLnRstd = this->cacheLnStats_[statIdx++];
    this->fcLn.RestoreState(fcLnIn, fcLnMean, fcLnRstd);
    this->fcAct.RestoreInput(this->cacheInputs_[inputIdx++]);
    this->head.RestoreInput(this->cacheInputs_[inputIdx++]);
}

std::pair<int64_t, bool> IntentionalQ::SampleAction(const Tensor& s)
{
    this->timeStep += 1;
    const double slope = (this->epsilonTarget - this->epsilonStart)
                         / (this->explorationFraction * static_cast<double>(this->totalSteps));
    this->epsilon = std::max(slope * static_cast<double>(this->timeStep) + this->epsilonStart,
                             this->epsilonTarget);

    // greedy action; the tower activations for s are cached so UpdateParams
    // can backprop q(s)[a] without recomputing the forward (2 forwards per
    // training step instead of 3, like activation-caching DQN runners)
    const Tensor qValues = this->TowerForward(s);
    this->cacheQ_.assign(qValues.values.begin(), qValues.values.end());
    this->CacheTowerState();
    int64_t greedyAction = 0;
    float best = qValues.values[0];
    for (int64_t i = 1; i < this->nActions; i++)
    {
        if (qValues.values[static_cast<size_t>(i)] > best)
        {
            best = qValues.values[static_cast<size_t>(i)];
            greedyAction = i;
        }
    }

    std::uniform_real_distribution<double> explore(0.0, 1.0);
    if (explore(this->rng) < this->epsilon)
    {
        std::uniform_int_distribution<int64_t> randomAction(0, this->nActions - 1);
        const int64_t action = randomAction(this->rng);
        return {action, action != greedyAction};
    }
    return {greedyAction, false};
}

double IntentionalQ::UpdateParams(const Tensor& s, int64_t a, float r, const Tensor& sPrime,
                                  bool done, bool isNongreedy)
{
    if (a < 0 || a >= this->nActions)
    {
        throw std::invalid_argument("IntentionalQ::UpdateParams: action out of range");
    }

    const float doneMask = done ? 0.0f : 1.0f;

    // q(s') first — only its VALUE is needed (max), no backward through s'
    float maxQPrime = 0.0f;
    if (doneMask != 0.0f)
    {
        const Tensor qPrime = this->TowerForward(sPrime);
        maxQPrime = qPrime.values[0];
        for (int64_t i = 1; i < this->nActions; i++)
        {
            maxQPrime = std::max(maxQPrime, qPrime.values[static_cast<size_t>(i)]);
        }
    }

    // q(s)[a] from the cached forward of sample_action when available
    float qSa;
    if (this->cacheValid_)
    {
        qSa = this->cacheQ_[static_cast<size_t>(a)];
    }
    else
    {
        const Tensor qS = this->TowerForward(s);
        qSa = qS.values[static_cast<size_t>(a)];
    }

    // delta = r + gamma * max q(s') * done_mask - q(s)[a], in float32 like
    // the torch tensor ops, surfaced as delta.item().
    const float gammaF = static_cast<float>(this->gamma);
    const float tdTarget = r + gammaF * maxQPrime * doneMask;
    const double delta = static_cast<double>(tdTarget - qSa);

    this->optimizer.ZeroGrad();

    // restore s's cached tower activations (or recompute) for q_sa.backward()
    if (this->cacheValid_)
    {
        this->RestoreTowerState();
    }
    else
    {
        this->TowerForward(s);
    }
    this->cacheValid_ = false;

    // q_sa.backward(): gradient 1 at action a, 0 elsewhere.
    Tensor gradQ(std::vector<float>(static_cast<size_t>(this->nActions), 0.0f), {this->nActions});
    gradQ.values[static_cast<size_t>(a)] = 1.0f;
    this->head.Backward(gradQ);
    this->fcAct.Backward(this->head.InputGrad());
    this->fcLn.Backward(this->fcAct.InputGrad());
    this->fc.Backward(this->fcLn.InputGrad());
    this->flatten.Backward(this->fc.InputGrad());
    Tensor gradTower = this->flatten.InputGrad();
    for (size_t i = this->convs.size(); i-- > 0;)
    {
        this->convActs[i].Backward(gradTower);
        this->convLns[i].Backward(this->convActs[i].InputGrad());
        this->convs[i].Backward(this->convLns[i].InputGrad());
        gradTower = this->convs[i].InputGrad();
    }

    // optimizer.step(delta, reset=(done or is_nongreedy))
    this->optimizer.Step(delta, done || isNongreedy);
    return delta;
}

float IntentionalQ::Epsilon() const
{
    return static_cast<float>(this->epsilon);
}

int64_t IntentionalQ::TimeStep() const
{
    return this->timeStep;
}

int64_t IntentionalQ::NActions() const
{
    return this->nActions;
}

double IntentionalQ::Sigma() const
{
    return this->optimizer.Sigma();
}

double IntentionalQ::SafeDelta() const
{
    return this->optimizer.SafeDelta();
}

std::vector<float> IntentionalQ::Trace(int64_t index) const
{
    return this->optimizer.Trace(index);
}

std::vector<float> IntentionalQ::RmspropVHat(int64_t index) const
{
    return this->optimizer.RmspropVHat(index);
}

std::vector<float> IntentionalQ::FlatParams()
{
    std::vector<std::pair<Tensor*, Tensor*>> layers;
    for (Conv2d& conv : this->convs)
    {
        layers.emplace_back(conv.WeightTensor(), conv.BiasTensor());
    }
    layers.emplace_back(this->fc.WeightTensor(), this->fc.BiasTensor());
    layers.emplace_back(this->head.WeightTensor(), this->head.BiasTensor());
    return GatherQParams(layers);
}

void IntentionalQ::SetFlatParams(const std::vector<float>& valuesInit)
{
    std::vector<std::pair<Tensor*, Tensor*>> layers;
    for (Conv2d& conv : this->convs)
    {
        layers.emplace_back(conv.WeightTensor(), conv.BiasTensor());
    }
    layers.emplace_back(this->fc.WeightTensor(), this->fc.BiasTensor());
    layers.emplace_back(this->head.WeightTensor(), this->head.BiasTensor());
    ScatterQParams(layers, valuesInit);
}

} // namespace intentionalrl
