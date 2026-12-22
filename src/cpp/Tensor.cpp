//
// Intentional-RL: dense row-major float32 tensor with an explicit shape.
//
// Same semantics as the streamx Tensor: zero-filled from a shape, Numel(),
// Zero() and Resize(). The later Intentional-RL components (layers,
// optimizer, agents) build on this class, mirroring how the reference uses
// torch tensors.
//
// The core stores tensors and computes updates in float32 project-wide.
//

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace intentionalrl
{

class Tensor
{
public:
    std::vector<float> values;
    std::vector<int64_t> shape;

    Tensor();
    explicit Tensor(std::vector<int64_t> shapeInit); // zero-filled
    Tensor(std::vector<float> valuesInit, std::vector<int64_t> shapeInit);

    int64_t Numel() const;
    void Zero();                                   // keep shape, fill with zeros
    void Resize(std::vector<int64_t> shapeInit);   // set shape and fill with zeros
};

namespace
{
int64_t NumelOf(const std::vector<int64_t>& shape)
{
    int64_t numel = 1;
    for (int64_t dim : shape)
    {
        numel *= dim;
    }
    return numel;
}
} // namespace

Tensor::Tensor()
{
}

Tensor::Tensor(std::vector<int64_t> shapeInit)
    : shape(std::move(shapeInit))
{
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), 0.0f);
}

Tensor::Tensor(std::vector<float> valuesInit, std::vector<int64_t> shapeInit)
    : values(std::move(valuesInit)), shape(std::move(shapeInit))
{
    if (static_cast<int64_t>(this->values.size()) != NumelOf(this->shape))
    {
        throw std::invalid_argument("Tensor: values size does not match shape");
    }
}

int64_t Tensor::Numel() const
{
    return NumelOf(this->shape);
}

void Tensor::Zero()
{
    std::fill(this->values.begin(), this->values.end(), 0.0f);
}

void Tensor::Resize(std::vector<int64_t> shapeInit)
{
    this->shape = std::move(shapeInit);
    this->values.assign(static_cast<size_t>(NumelOf(this->shape)), 0.0f);
}

} // namespace intentionalrl
