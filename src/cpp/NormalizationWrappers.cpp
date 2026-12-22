//
// Intentional-RL: observation and reward transforms, converted from
// normalization_wrappers.py.
//
// Only the math/state classes are ported; the gym.Wrapper plumbing (step/reset
// delegation, vector-env bookkeeping) stays driver-side, exactly like the
// streamx port of the sibling reference.
//
// SampleMeanStd: running mean and SAMPLE variance per element.
//   first update (count == 0): mean <- x, p <- 0, then the moment update
//   every update:              new_count = count + 1
//                              new_mean  = mean + (x - mean) / new_count
//                              p         = p + (x - mean) * (x - new_mean)
//                              var       = 1 if new_count < 2 else p / (new_count - 1)
//   (p is the M2 moment; var is the unbiased sample variance. The reference
//   seeds p with ones, but the count==0 branch always rewrites it to zeros
//   before any use - mirrored here for faithfulness.)
//
// NormalizeObservation: running per-element observation normalization.
//   normalize(x) updates the stats FIRST, then returns
//   (x - mean) / sqrt(var + epsilon), epsilon default 1e-8 (gym default).
//   The reference wraps single observations in a batch of one
//   (np.array([obs])) and lets the stats grow a leading 1-axis through numpy
//   rebinding; the per-element math is identical to normalizing an
//   observation of the stats shape directly, which is what this class does.
//
// ScaleReward: discounted-return-trace reward scaling with one trace per env.
//   trace  = trace * gamma * (1 - terminated) + reward   (BEFORE the update)
//   stats.update(trace)
//   scaled = reward / sqrt(var + epsilon)                (RAW reward, not trace)
//   Termination masks the trace through (1 - terminated); truncation does NOT
//   reset anything (unlike the streaming-drl variant of this wrapper). The
//   reference creates scalar stats and lets numpy rebinding grow them to one
//   stat per env on the first update; the element-wise values are identical
//   to per-env stats from the start, which is what this class keeps.
//
// Precision: float (float32) project-wide.
//

#include <algorithm>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace intentionalrl
{

class SampleMeanStd
{
public:
    explicit SampleMeanStd(const std::vector<int64_t>& shapeInit = {});

    void Update(const Tensor& x);
    Tensor Mean() const;
    Tensor Var() const;
    int64_t Count() const;

private:
    Tensor mean; // zeros
    Tensor var;  // ones
    Tensor p;    // M2 moment; reference seeds ones, rewritten to zeros on the first update
    int64_t count;
};

class NormalizeObservation
{
public:
    NormalizeObservation(const std::vector<int64_t>& obsShapeInit, float epsilonInit = 1e-8f);

    Tensor Normalize(const Tensor& obs);

    Tensor Mean() const;
    Tensor Var() const;
    int64_t Count() const;
    float Epsilon() const;

private:
    std::vector<int64_t> obsShape;
    float epsilon;
    SampleMeanStd stats;
};

class ScaleReward
{
public:
    explicit ScaleReward(float gammaInit = 0.99f, float epsilonInit = 1e-8f, int64_t numEnvsInit = 1);

    // One env step's reward transform: update the per-env traces with the
    // termination mask, update the stats with the traces, and return
    // rewards / sqrt(var + epsilon). Both vectors must have num_envs entries;
    // terminateds entries are 1.0 (terminated) or 0.0.
    std::vector<float> Scale(const std::vector<float>& rewards, const std::vector<float>& terminateds);

    std::vector<float> RewardTrace() const;
    std::vector<float> Var() const;
    std::vector<float> Mean() const;
    int64_t Count() const;

private:
    SampleMeanStd stats; // one stat per env ({num_envs})
    std::vector<float> rewardTrace;
    float gamma;
    float epsilon;
    int64_t numEnvs;
};

// ------------------------------------------------------------ SampleMeanStd --

SampleMeanStd::SampleMeanStd(const std::vector<int64_t>& shapeInit)
    : mean(shapeInit), var(shapeInit), p(shapeInit), count(0)
{
    // Reference seeds: mean zeros, var ones, p ones (p is rewritten to zeros
    // by the count==0 branch of the first Update before any use).
    this->var.values.assign(this->var.values.size(), 1.0f);
    this->p.values.assign(this->p.values.size(), 1.0f);
}

void SampleMeanStd::Update(const Tensor& x)
{
    if (x.shape != this->mean.shape)
    {
        throw std::invalid_argument("SampleMeanStd::Update: input shape does not match stats shape");
    }
    if (this->count == 0)
    {
        this->mean.values = x.values;
        this->p.Zero(); // zeros_like(x) in the reference
    }
    const int64_t newCount = this->count + 1;
    const int64_t n = this->mean.Numel();
    for (int64_t i = 0; i < n; i++)
    {
        const float meanOld = this->mean.values[static_cast<size_t>(i)];
        const float xi = x.values[static_cast<size_t>(i)];
        const float newMean = meanOld + (xi - meanOld) / static_cast<float>(newCount);
        const float pNew = this->p.values[static_cast<size_t>(i)] + (xi - meanOld) * (xi - newMean);
        const float newVar = newCount < 2 ? 1.0f : pNew / static_cast<float>(newCount - 1);
        this->mean.values[static_cast<size_t>(i)] = newMean;
        this->p.values[static_cast<size_t>(i)] = pNew;
        this->var.values[static_cast<size_t>(i)] = newVar;
    }
    this->count = newCount;
}

Tensor SampleMeanStd::Mean() const
{
    return this->mean;
}

Tensor SampleMeanStd::Var() const
{
    return this->var;
}

int64_t SampleMeanStd::Count() const
{
    return this->count;
}

// ------------------------------------------------------ NormalizeObservation --

NormalizeObservation::NormalizeObservation(const std::vector<int64_t>& obsShapeInit, float epsilonInit)
    : obsShape(obsShapeInit), epsilon(epsilonInit), stats(obsShapeInit)
{
    if (this->epsilon < 0.0f)
    {
        throw std::invalid_argument("NormalizeObservation: epsilon must be non-negative");
    }
}

Tensor NormalizeObservation::Normalize(const Tensor& obs)
{
    if (obs.shape != this->obsShape)
    {
        throw std::invalid_argument("NormalizeObservation::Normalize: observation shape mismatch");
    }
    // Stats are updated FIRST, then the normalized observation is returned.
    this->stats.Update(obs);
    Tensor out(this->obsShape);
    const std::vector<float>& mean = this->stats.Mean().values;
    const std::vector<float>& var = this->stats.Var().values;
    for (int64_t i = 0; i < out.Numel(); i++)
    {
        out.values[static_cast<size_t>(i)] =
            (obs.values[static_cast<size_t>(i)] - mean[static_cast<size_t>(i)])
            / std::sqrt(var[static_cast<size_t>(i)] + this->epsilon);
    }
    return out;
}

Tensor NormalizeObservation::Mean() const
{
    return this->stats.Mean();
}

Tensor NormalizeObservation::Var() const
{
    return this->stats.Var();
}

int64_t NormalizeObservation::Count() const
{
    return this->stats.Count();
}

float NormalizeObservation::Epsilon() const
{
    return this->epsilon;
}

// ---------------------------------------------------------------- ScaleReward --

ScaleReward::ScaleReward(float gammaInit, float epsilonInit, int64_t numEnvsInit)
    : stats({numEnvsInit}), rewardTrace(static_cast<size_t>(numEnvsInit), 0.0f), gamma(gammaInit),
      epsilon(epsilonInit), numEnvs(numEnvsInit)
{
    if (this->gamma < 0.0f || this->gamma > 1.0f)
    {
        throw std::invalid_argument("ScaleReward: gamma must be in [0,1]");
    }
    if (this->epsilon < 0.0f)
    {
        throw std::invalid_argument("ScaleReward: epsilon must be non-negative");
    }
    if (this->numEnvs <= 0)
    {
        throw std::invalid_argument("ScaleReward: num_envs must be positive");
    }
}

std::vector<float> ScaleReward::Scale(const std::vector<float>& rewards, const std::vector<float>& terminateds)
{
    if (static_cast<int64_t>(rewards.size()) != this->numEnvs
        || terminateds.size() != rewards.size())
    {
        throw std::invalid_argument("ScaleReward::Scale: rewards and terminateds must have num_envs entries");
    }

    // trace = trace * gamma * (1 - terminated) + reward
    for (int64_t i = 0; i < this->numEnvs; i++)
    {
        const float term = terminateds[static_cast<size_t>(i)];
        this->rewardTrace[static_cast<size_t>(i)] =
            this->rewardTrace[static_cast<size_t>(i)] * this->gamma * (1.0f - term) + rewards[static_cast<size_t>(i)];
    }

    // Stats are updated with the TRACES; the RAW rewards are scaled.
    Tensor traceTensor(this->rewardTrace, {this->numEnvs});
    this->stats.Update(traceTensor);
    const std::vector<float>& var = this->stats.Var().values;
    std::vector<float> scaled(rewards.size());
    for (int64_t i = 0; i < this->numEnvs; i++)
    {
        scaled[static_cast<size_t>(i)] =
            rewards[static_cast<size_t>(i)] / std::sqrt(var[static_cast<size_t>(i)] + this->epsilon);
    }
    return scaled;
}

std::vector<float> ScaleReward::RewardTrace() const
{
    return this->rewardTrace;
}

std::vector<float> ScaleReward::Var() const
{
    return this->stats.Var().values;
}

std::vector<float> ScaleReward::Mean() const
{
    return this->stats.Mean().values;
}

int64_t ScaleReward::Count() const
{
    return this->stats.Count();
}

} // namespace intentionalrl
