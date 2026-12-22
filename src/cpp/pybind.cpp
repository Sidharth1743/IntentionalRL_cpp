#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace intentionalrl;

// The component declarations (Tensor, SparseInit, IntentionalOptimizer and
// factories, SampleMeanStd / NormalizeObservation / ScaleReward) live in
// their respective implementation files; the unity build merges every
// translation unit of this target into one, in the CMakeLists source order
// (declarations first, pybind.cpp last), so they are visible here without
// headers.

namespace
{
// Fast python boundary: numpy float32 C-contiguous arrays go straight into
// Tensor buffers (one memcpy) instead of per-element Python lists.
Tensor TensorFromFloat32Array(const py::array_t<float, py::array::c_style | py::array::forcecast>& arr)
{
    auto info = arr.request();
    Tensor t(std::vector<int64_t>(info.shape.begin(), info.shape.end()));
    const float* data = static_cast<const float*>(info.ptr);
    std::copy(data, data + t.values.size(), t.values.begin());
    return t;
}

py::array_t<float> Float32ArrayFromTensor(const Tensor& t)
{
    py::array_t<float> out(std::vector<py::ssize_t>(t.shape.begin(), t.shape.end()));
    std::copy(t.values.begin(), t.values.end(), out.mutable_data());
    return out;
}
} // namespace

// All bindings are float32 (float): the core runs in float precision
// project-wide. The optimizer's scalar pipeline stays in double, like the
// reference's Python-float math.

namespace
{
void BindTensor(py::module_& m, const char* name)
{
    py::class_<Tensor>(m, name)
        .def(py::init<std::vector<int64_t>>(), "Create a zero-filled tensor", py::arg("shape"))
        .def(py::init<std::vector<float>, std::vector<int64_t>>(), "Create a tensor from values and a shape",
             py::arg("values"), py::arg("shape"))
        .def_readwrite("values", &Tensor::values)
        .def_readwrite("shape", &Tensor::shape)
        .def("numel", &Tensor::Numel, "Total number of elements")
        .def("zero", &Tensor::Zero, "Fill values with zeros, keeping the shape")
        .def("resize", &Tensor::Resize, "Set the shape and fill with zeros", py::arg("shape"));
}

void BindIntentionalOptimizer(py::module_& m, const char* name)
{
    py::class_<IntentionalOptimizer>(m, name)
        .def(py::init<double, double, double, double, bool, double, double, double, bool, bool, bool>(),
             "Unified intentional-update optimizer (optimizer.py IntentionalOptimizer) for policy and "
             "value networks: eligibility traces, entrywise RMSProp, a sigma normalizer, and "
             "EMA-based adaptive delta clipping with optional delta normalization. Registered tensors "
             "must outlive the optimizer.",
             py::arg("gamma") = 0.99, py::arg("lamda") = 0.0, py::arg("eta") = 0.5,
             py::arg("beta2") = 0.999, py::arg("normalize_delta") = false, py::arg("clip_mult") = 20.0,
             py::arg("beta_clip") = 0.9998, py::arg("beta_norm") = 0.9998,
             py::arg("use_adaptive_clip") = true, py::arg("use_rmsprop") = true,
             py::arg("use_sigma") = true)
        .def("add_param", &IntentionalOptimizer::AddParam,
             "Register a (parameter, gradient) tensor pair, like passing a torch parameter to the "
             "optimizer; inline Tensor temporaries passed from Python are kept alive automatically "
             "(raw C++ pointers must still be kept alive by the caller)",
             py::arg("param"), py::arg("grad"),
             py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("zero_grad", &IntentionalOptimizer::ZeroGrad, "Zero every registered gradient")
        .def("step", &IntentionalOptimizer::Step,
             "One optimizer step; reset=True zeroes the eligibility traces after the update",
             py::arg("delta"), py::arg("reset") = false)
        .def("set_grad", &IntentionalOptimizer::SetGrad,
             "Overwrite the gradient of registered parameter `index` (like p.grad = ...)",
             py::arg("index"), py::arg("values"))
        .def("set_grad_array", [](IntentionalOptimizer& opt, int64_t index,
                                  py::array_t<float, py::array::c_style | py::array::forcecast> values) {
            opt.SetGrad(index, TensorFromFloat32Array(values).values);
        }, "Overwrite the gradient of registered parameter `index` from a float32 numpy array (fast path)",
           py::arg("index"), py::arg("values"))
        .def("param", &IntentionalOptimizer::Param, "Copy of registered parameter `index` values",
             py::arg("index"))
        .def("trace", &IntentionalOptimizer::Trace,
             "Copy of the eligibility trace of registered parameter `index`", py::arg("index"))
        .def("rmsprop_v_hat", &IntentionalOptimizer::RmspropVHat,
             "Copy of the rmsprop_v_hat state of registered parameter `index`", py::arg("index"))
        .def("sigma", &IntentionalOptimizer::Sigma, "The global sigma normalizer state")
        .def("safe_delta", &IntentionalOptimizer::SafeDelta,
             "The clipped (and possibly normalized) delta of the last step")
        .def("step_count", &IntentionalOptimizer::StepCount, "Number of steps taken (t_step)")
        .def("clip_count", &IntentionalOptimizer::ClipCount, "Number of adaptive-clip updates (clip_t)")
        .def("clip_ema_sq", &IntentionalOptimizer::ClipEmaSq, "The delta-squared EMA (clip_ema_sq)")
        .def("norm_count", &IntentionalOptimizer::NormCount,
             "Number of delta-normalization updates (norm_t)")
        .def("delta_abs_ema", &IntentionalOptimizer::DeltaAbsEma, "The |delta| EMA (delta_abs_ema)")
        .def("num_params", &IntentionalOptimizer::NumParams, "Number of registered parameter tensors");
}

void BindSampleMeanStd(py::module_& m, const char* name)
{
    py::class_<SampleMeanStd>(m, name)
        .def(py::init<std::vector<int64_t>>(),
             "Running mean and sample variance per element (normalization_wrappers.py SampleMeanStd)",
             py::arg("shape") = std::vector<int64_t>{})
        .def("update", &SampleMeanStd::Update, "Update the running statistics with a sample", py::arg("x"))
        .def("mean", &SampleMeanStd::Mean, "Current running mean")
        .def("var", &SampleMeanStd::Var, "Current running sample variance")
        .def("count", &SampleMeanStd::Count, "Number of updates so far");
}

void BindNormalizeObservation(py::module_& m, const char* name)
{
    py::class_<NormalizeObservation>(m, name)
        .def(py::init<std::vector<int64_t>, float>(),
             "Running per-element observation normalization (normalization_wrappers.py "
             "NormalizeObservation; the gym wrapper plumbing stays driver-side). Updates the stats "
             "first, then returns (obs - mean) / sqrt(var + epsilon).",
             py::arg("obs_shape"), py::arg("epsilon") = 1e-8f)
        .def("normalize", &NormalizeObservation::Normalize,
             "Update the stats and return the normalized observation", py::arg("obs"))
        .def("normalize_array", [](NormalizeObservation& n,
                                   py::array_t<float, py::array::c_style | py::array::forcecast> obs) {
            return Float32ArrayFromTensor(n.Normalize(TensorFromFloat32Array(obs)));
        }, "Update the stats and return the normalized observation (float32 numpy array in/out)",
           py::arg("obs"))
        .def("mean", &NormalizeObservation::Mean, "Current observation mean")
        .def("var", &NormalizeObservation::Var, "Current observation variance")
        .def("count", &NormalizeObservation::Count, "Number of updates so far")
        .def("epsilon", &NormalizeObservation::Epsilon, "The epsilon used in the normalization");
}

void BindScaleReward(py::module_& m, const char* name)
{
    py::class_<ScaleReward>(m, name)
        .def(py::init<float, float, int64_t>(),
             "Discounted-return-trace reward scaling, one trace per env "
             "(normalization_wrappers.py ScaleReward; the gym wrapper plumbing stays driver-side). "
             "Termination masks the trace via (1 - terminated); truncation does not reset it.",
             py::arg("gamma") = 0.99f, py::arg("epsilon") = 1e-8f, py::arg("num_envs") = 1)
        .def("scale", &ScaleReward::Scale,
             "Update the traces with the termination mask, update the stats with the traces, and "
             "return rewards / sqrt(var + epsilon); entries are 1.0/0.0 for terminated/not",
             py::arg("rewards"), py::arg("terminateds"))
        .def("reward_trace", &ScaleReward::RewardTrace, "Current per-env return traces")
        .def("var", &ScaleReward::Var, "Current per-env return-trace variance")
        .def("mean", &ScaleReward::Mean, "Current per-env return-trace mean")
        .def("count", &ScaleReward::Count, "Number of updates so far");
}

void BindLinear(py::module_& m, const char* name)
{
    py::class_<Linear>(m, name)
        .def(py::init<int64_t, int64_t>(), "y = x W^T + b, like torch.nn.Linear (zero-filled)",
             py::arg("in_features"), py::arg("out_features"))
        .def("set_weight", &Linear::SetWeight, "Set weights, row-major {out, in}", py::arg("weight"))
        .def("set_bias", &Linear::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Linear::Weight, "Get weights as a flat row-major list")
        .def("bias", &Linear::Bias, "Get biases")
        .def("zero_grad", &Linear::ZeroGrad, "Reset parameter gradients (like optimizer.zero_grad())")
        .def("forward", &Linear::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Linear::Backward, "Backpropagate a gradient tensor (gradients accumulate)",
             py::arg("grad_output"))
        .def("output", &Linear::Output, "The output tensor of the last forward")
        .def("input_grad", &Linear::InputGrad, "The input gradient of the last backward");
}

void BindLayerNorm(py::module_& m, const char* name)
{
    py::class_<LayerNorm>(m, name)
        .def(py::init<float>(), "Whole-tensor layer normalization (elementwise_affine=False, eps 1e-5)",
             py::arg("eps") = 1e-5f)
        .def("zero_grad", &LayerNorm::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LayerNorm::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LayerNorm::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LayerNorm::Output, "The output tensor of the last forward")
        .def("input_grad", &LayerNorm::InputGrad, "The input gradient of the last backward");
}

void BindLeakyReLU(py::module_& m, const char* name)
{
    py::class_<LeakyReLU>(m, name)
        .def(py::init<float>(), "LeakyReLU activation (torch default slope 0.01)",
             py::arg("negative_slope") = 0.01f)
        .def("zero_grad", &LeakyReLU::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &LeakyReLU::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &LeakyReLU::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &LeakyReLU::Output, "The output tensor of the last forward")
        .def("input_grad", &LeakyReLU::InputGrad, "The input gradient of the last backward");
}

void BindSoftplus(py::module_& m, const char* name)
{
    py::class_<Softplus>(m, name)
        .def(py::init<float, float>(), "Softplus activation (torch.nn.Softplus)",
             py::arg("beta") = 1.0f, py::arg("threshold") = 20.0f)
        .def("zero_grad", &Softplus::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Softplus::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Softplus::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Softplus::Output, "The output tensor of the last forward")
        .def("input_grad", &Softplus::InputGrad, "The input gradient of the last backward");
}

void BindIntentionalAC(py::module_& m, const char* name)
{
    py::class_<IntentionalAC>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, double, double, double, double, std::optional<uint64_t>>(),
             "Intentional-AC agent (intentional_ac.py): actor/critic towers "
             "(Linear -> LN -> LeakyReLU x2), sparse init 0.9 with zero biases, "
             "IntentionalOptimizerPolicy/Value; update_params backprops v(s) and "
             "log_prob + entropy, then steps both optimizers with delta. seed omitted = random.",
             py::arg("n_obs"), py::arg("n_actions"), py::arg("hidden_size") = 128,
             py::arg("gamma") = 0.99, py::arg("lamda") = 0.8, py::arg("eta_policy") = 0.05,
             py::arg("eta_value") = 0.5, py::arg("seed") = std::nullopt)
        .def("pi", &IntentionalAC::Pi, "Policy distribution parameters, returns (mu, std)", py::arg("s"))
        .def("v", &IntentionalAC::V, "State value", py::arg("s"))
        .def("sample_action", &IntentionalAC::SampleAction,
             "One action sampled from N(mu, std)", py::arg("s"))
        .def("update_params", &IntentionalAC::UpdateParams,
             "One learning step; returns delta", py::arg("s"), py::arg("a"), py::arg("r"),
             py::arg("s_prime"), py::arg("done"), py::arg("terminated"), py::arg("entropy_coeff"))
        .def("n_actions", &IntentionalAC::NActions, "Number of actions")
        .def("policy_flat_params", &IntentionalAC::PolicyFlatParams,
             "Flat actor parameter snapshot [fc.w, fc.b, hidden.w, hidden.b, mu.w, mu.b, std.w, std.b]")
        .def("value_flat_params", &IntentionalAC::ValueFlatParams,
             "Flat critic parameter snapshot [fc.w, fc.b, hidden.w, hidden.b, head.w, head.b]")
        .def("set_policy_flat_params", &IntentionalAC::SetPolicyFlatParams,
             "Overwrite all actor parameters from a flat snapshot", py::arg("values"))
        .def("set_value_flat_params", &IntentionalAC::SetValueFlatParams,
             "Overwrite all critic parameters from a flat snapshot", py::arg("values"));
}
void BindConv2d(py::module_& m, const char* name)
{
    py::class_<Conv2d>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, int64_t>(),
             "Cross-correlation conv, square kernel, stride, no padding/dilation (torch.nn.Conv2d, zero-filled)",
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride"))
        .def("set_weight", &Conv2d::SetWeight, "Set weights, row-major {out_c, in_c, k, k}", py::arg("weight"))
        .def("set_bias", &Conv2d::SetBias, "Set biases", py::arg("bias"))
        .def("weight", &Conv2d::Weight, "Get weights as a flat row-major list")
        .def("bias", &Conv2d::Bias, "Get biases")
        .def("weight_shape", &Conv2d::WeightShape, "Shape of the weight tensor, {out_c, in_c, k, k}")
        .def("zero_grad", &Conv2d::ZeroGrad, "Reset parameter gradients")
        .def("forward", &Conv2d::Forward, "Run the layer on a {C, H, W} tensor", py::arg("input"))
        .def("backward", &Conv2d::Backward, "Backpropagate a gradient tensor (gradients accumulate)",
             py::arg("grad_output"))
        .def("output", &Conv2d::Output, "The output tensor of the last forward")
        .def("input_grad", &Conv2d::InputGrad, "The input gradient of the last backward");
}

void BindFlatten(py::module_& m, const char* name)
{
    py::class_<Flatten>(m, name)
        .def(py::init<>(), "Collapse every dimension into one (torch.nn.Flatten(start_dim=0))")
        .def("zero_grad", &Flatten::ZeroGrad, "No-op: this layer has no parameters")
        .def("forward", &Flatten::Forward, "Run the layer on an input tensor", py::arg("input"))
        .def("backward", &Flatten::Backward, "Backpropagate a gradient tensor", py::arg("grad_output"))
        .def("output", &Flatten::Output, "The output tensor of the last forward")
        .def("input_grad", &Flatten::InputGrad, "The input gradient of the last backward");
}

void BindIntentionalQ(py::module_& m, const char* name)
{
    py::class_<ConvSpec>(m, "ConvSpec")
        .def(py::init<int64_t, int64_t, int64_t>(),
             "One conv tower block: Conv2d(in -> out_channels, kernel_size, stride) + LayerNorm + LeakyReLU",
             py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride"))
        .def_readwrite("out_channels", &ConvSpec::outChannels)
        .def_readwrite("kernel_size", &ConvSpec::kernelSize)
        .def_readwrite("stride", &ConvSpec::stride);

    py::class_<IntentionalQ>(m, name)
        .def(py::init<int64_t, int64_t, int64_t, int64_t, std::vector<ConvSpec>, int64_t,
                      double, double, double, double, double, double, int64_t, std::optional<uint64_t>>(),
             "Benchmark-independent Intentional-Q agent (intentional_q_minatar/atari.py shared algorithm): "
             "sparse-initialized conv tower (Conv->LN->LeakyReLU blocks) + fc + head, linear epsilon schedule, "
             "IntentionalOptimizerValue, non-greedy trace-reset rule (reset = done or is_nongreedy). "
             "States are channels-first {C,H,W}. seed omitted = random.",
             py::arg("n_channels"), py::arg("input_height"), py::arg("input_width"), py::arg("n_actions"),
             py::arg("conv_specs"), py::arg("hidden_size") = 128, py::arg("gamma") = 0.99,
             py::arg("lamda") = 0.8, py::arg("eta_value") = 0.5, py::arg("epsilon_target") = 0.01,
             py::arg("epsilon_start") = 1.0, py::arg("exploration_fraction") = 0.2,
             py::arg("total_steps") = 1000000, py::arg("seed") = std::nullopt)
        .def("q", &IntentionalQ::Q, "Action values for a channels-first state", py::arg("s"))
        .def("sample_action", &IntentionalQ::SampleAction,
             "Epsilon-greedy action; returns (action, is_nongreedy)", py::arg("s"))
        .def("update_params", &IntentionalQ::UpdateParams,
             "One learning step; returns delta", py::arg("s"), py::arg("a"), py::arg("r"),
             py::arg("s_prime"), py::arg("done"), py::arg("is_nongreedy"))
        .def("q_array", [](IntentionalQ& qg, py::array_t<float, py::array::c_style | py::array::forcecast> s) {
            return Float32ArrayFromTensor(qg.Q(TensorFromFloat32Array(s)));
        }, "Action values from a float32 C-contiguous {C,H,W} numpy array", py::arg("s"))
        .def("sample_action_array", [](IntentionalQ& qg,
                                       py::array_t<float, py::array::c_style | py::array::forcecast> s) {
            return qg.SampleAction(TensorFromFloat32Array(s));
        }, "Epsilon-greedy action from a float32 numpy state; returns (action, is_nongreedy)", py::arg("s"))
        .def("update_params_array",
             [](IntentionalQ& qg, py::array_t<float, py::array::c_style | py::array::forcecast> s,
                int64_t a, float r, py::array_t<float, py::array::c_style | py::array::forcecast> sPrime,
                bool done, bool isNongreedy) {
                 return qg.UpdateParams(TensorFromFloat32Array(s), a, r,
                                        TensorFromFloat32Array(sPrime), done, isNongreedy);
             },
             "One learning step from float32 numpy states; returns delta",
             py::arg("s"), py::arg("a"), py::arg("r"), py::arg("s_prime"), py::arg("done"),
             py::arg("is_nongreedy"))
        .def("epsilon", &IntentionalQ::Epsilon, "Current epsilon")
        .def("time_step", &IntentionalQ::TimeStep, "Number of sample_action calls so far")
        .def("n_actions", &IntentionalQ::NActions, "Number of actions")
        .def("sigma", &IntentionalQ::Sigma, "The optimizer's global sigma normalizer state")
        .def("safe_delta", &IntentionalQ::SafeDelta,
             "The clipped/normalized delta of the last step")
        .def("trace", &IntentionalQ::Trace,
             "Copy of the eligibility trace of registered parameter `index`", py::arg("index"))
        .def("rmsprop_v_hat", &IntentionalQ::RmspropVHat,
             "Copy of the rmsprop_v_hat state of registered parameter `index`", py::arg("index"))
        .def("flat_params", &IntentionalQ::FlatParams,
             "Flat parameter snapshot [conv0.w, conv0.b, ..., fc.w, fc.b, head.w, head.b]")
        .def("set_flat_params", &IntentionalQ::SetFlatParams,
             "Overwrite all parameters from a flat snapshot", py::arg("values"));
}
} // namespace

PYBIND11_MODULE(intentionalrl_core, m)
{
    m.doc() = "C++ core of the Intentional Updates streaming reinforcement learning algorithms"; // Module docstring

    m.def("avx2_enabled", &Avx2Enabled,
          "True when the AVX2+FMA SIMD kernels are compiled into this build");

    // ---- Tensor ----
    BindTensor(m, "Tensor");

    // ---- Sparse init ----
    m.def("sparse_init", &SparseInit,
          "Sparse weight initialization (sparse_init.py): re-initializes a 2-D or 4-D weight tensor "
          "in place (uniform(-1/sqrt(fan_in), +1/sqrt(fan_in)) or normal(0, 1/sqrt(fan_in))) and zeroes "
          "ceil(sparsity * fan_in) random positions in every row (2-D) or output channel (4-D). Returns "
          "the same tensor. `seed` omitted = random.",
          py::arg("tensor"), py::arg("sparsity"), py::arg("init_type") = "uniform",
          py::arg("seed") = std::nullopt, py::return_value_policy::reference_internal);

    // ---- Intentional optimizer ----
    BindIntentionalOptimizer(m, "IntentionalOptimizer");

    m.def("IntentionalOptimizerPolicy", &IntentionalOptimizerPolicy,
          "Intentional optimizer configured for policy networks (with delta normalization)",
          py::arg("gamma") = 0.99, py::arg("lamda") = 0.0, py::arg("eta") = 0.05,
          py::arg("beta2") = 0.999, py::arg("clip_mult") = 20.0, py::arg("beta_clip") = 0.9998,
          py::arg("beta_norm") = 0.9998, py::arg("normalize_delta") = true,
          py::arg("use_adaptive_clip") = true, py::arg("use_rmsprop") = true, py::arg("use_sigma") = true);

    m.def("IntentionalOptimizerValue", &IntentionalOptimizerValue,
          "Intentional optimizer configured for value networks (without delta normalization)",
          py::arg("gamma") = 0.99, py::arg("lamda") = 0.0, py::arg("eta") = 0.5,
          py::arg("beta2") = 0.999, py::arg("clip_mult") = 20.0, py::arg("beta_clip") = 0.9998,
          py::arg("normalize_delta") = false, py::arg("use_adaptive_clip") = true,
          py::arg("use_rmsprop") = true, py::arg("use_sigma") = true);

    // ---- Observation / reward transforms ----
    BindSampleMeanStd(m, "SampleMeanStd");
    BindNormalizeObservation(m, "NormalizeObservation");
    BindScaleReward(m, "ScaleReward");

    // ---- Layers (manual autograd for the Intentional towers) ----
    BindLinear(m, "Linear");
    BindLayerNorm(m, "LayerNorm");
    BindLeakyReLU(m, "LeakyReLU");
    BindSoftplus(m, "Softplus");
    BindConv2d(m, "Conv2d");
    BindFlatten(m, "Flatten");

    // ---- Intentional-AC agent ----
    BindIntentionalAC(m, "IntentionalAC");

    // ---- Intentional-Q agent (benchmark-independent) ----
    BindIntentionalQ(m, "IntentionalQ");
}
