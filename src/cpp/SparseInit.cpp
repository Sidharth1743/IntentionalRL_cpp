//
// Intentional-RL: sparse weight initialization.
// Converted from sparse_init.py.
//
// Algorithm (exactly as in the reference):
//   2-D weight {fan_out, fan_in} (torch.nn.Linear):
//     1. num_zeros = ceil(sparsity * fan_in)
//     2. re-initialize every element to uniform(-1/sqrt(fan_in), +1/sqrt(fan_in))
//        (initType "uniform") or normal(0, 1/sqrt(fan_in)) (initType "normal")
//     3. for every ROW, zero a uniform random subset of num_zeros positions
//        (torch.randperm(fan_in)[:num_zeros] in the reference)
//   4-D weight {c_out, c_in, h, w} (torch.nn.Conv2d):
//     same with fan_in = c_in*h*w and fan_out = c_out*h*w; each "row" is one
//     output channel viewed as a flat c_in*h*w vector.
//   Any other rank raises; unknown initType raises (before anything is
//   written, like the reference). The tensor is modified in place and
//   returned, exactly like the reference.
//
// Only the RNG differs from the reference by design (std::mt19937_64 with a
// Fisher-Yates std::shuffle vs torch's generator): shuffling an index vector
// draws the same uniform random subset as randperm[:num_zeros], and the drawn
// VALUES follow the same distributions. A fixed `seed` makes the result
// deterministic. Adds a sparsity range check ([0,1]) the reference lacks;
// in-range behavior is unchanged.
//
// Precision: float (float32) project-wide.
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace intentionalrl
{

// Re-initialize a 2-D or 4-D weight tensor in place and zero a uniform random
// subset of ceil(sparsity * fan_in) positions in every row (2-D) or every
// output channel (4-D). Returns the same tensor, like the reference.
// initType: "uniform" (U(-1/sqrt(fan_in), +1/sqrt(fan_in))) or
// "normal" (N(0, 1/sqrt(fan_in))); `seed` omitted = random.
Tensor& SparseInit(Tensor& tensor, float sparsity, const std::string& initType = "uniform",
                   std::optional<uint64_t> seed = std::nullopt);

Tensor& SparseInit(Tensor& tensor, float sparsity, const std::string& initType,
                   std::optional<uint64_t> seed)
{
    if (!(sparsity >= 0.0f && sparsity <= 1.0f))
    {
        throw std::invalid_argument("sparsity must be in [0,1]");
    }
    if (tensor.Numel() != static_cast<int64_t>(tensor.values.size()))
    {
        throw std::invalid_argument("SparseInit: values size does not match shape");
    }

    // fan_out and fan_in per the reference: Linear uses the raw shape, Conv2d
    // counts each output channel as one row of c_in*h*w weights.
    int64_t rows = 0;
    int64_t fanIn = 0;
    if (tensor.shape.size() == 2)
    {
        rows = tensor.shape[0];
        fanIn = tensor.shape[1];
    }
    else if (tensor.shape.size() == 4)
    {
        const int64_t h = tensor.shape[2];
        const int64_t w = tensor.shape[3];
        rows = tensor.shape[0];
        fanIn = tensor.shape[1] * h * w;
    }
    else
    {
        throw std::invalid_argument("Only tensors with 2 or 4 dimensions are supported");
    }

    std::mt19937_64 rng(seed.has_value() ? *seed : std::random_device{}());

    const float scale = std::sqrt(1.0f / static_cast<float>(fanIn));
    if (initType == "uniform")
    {
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (float& v : tensor.values)
        {
            v = dist(rng);
        }
    }
    else if (initType == "normal")
    {
        std::normal_distribution<float> dist(0.0f, scale);
        for (float& v : tensor.values)
        {
            v = dist(rng);
        }
    }
    else
    {
        throw std::invalid_argument("Unknown initialization type");
    }

    const int64_t numZeros = static_cast<int64_t>(std::ceil(sparsity * static_cast<float>(fanIn)));

    // randperm(fan_in)[:num_zeros] equivalent: shuffle an index vector and
    // take the first numZeros entries as the positions to zero. Rows (or
    // output channels) are contiguous, so a flat pointer walks each one.
    std::vector<int64_t> perm(static_cast<size_t>(fanIn));
    for (int64_t r = 0; r < rows; r++)
    {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        float* row = tensor.values.data() + static_cast<size_t>(r * fanIn);
        for (int64_t z = 0; z < numZeros; z++)
        {
            row[perm[static_cast<size_t>(z)]] = 0.0f;
        }
    }
    return tensor;
}

} // namespace intentionalrl
