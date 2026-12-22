# IntentionalRL

C++ port of the [Intentional_RL](https://github.com/sharifnassab/Intentional_RL) reference [ICML 2026,
_Intentional Updates for Streaming Reinforcement Learning_](https://arxiv.org/pdf/2604.19033)

## Layout

```
IntentionalRL/
├── src/cpp/                          C++ core (namespace intentionalrl, float32, AVX2 kernels)
│   ├── Tensor.cpp / Layers.cpp       tensor + Linear / Conv2d / LayerNorm / LeakyReLU /
│   │                                 Softplus / Flatten with manual autograd
│   ├── Optimizer.cpp                 IntentionalOptimizer (+ Policy / Value factories)
│   ├── NormalizationWrappers.cpp     observation / reward transforms
│   ├── SparseInit.cpp                sparse weight initialization
│   ├── IntentionalAC.h / .cpp        Intentional-AC agent (actor-critic, continuous control)
│   ├── IntentionalQ.h / .cpp         Intentional-Q agent (benchmark-independent)
│   └── pybind.cpp                    Python bindings
├── src/intentionalrl/                Python package re-exporting the bindings
├── examples/
│   └── run_intentional_ac.py         HalfCheetah-v4 training driver (stats + curves)
├── tests/
│   ├── test_intentional_q.py         parity tests + MinAtar/Atari benchmark specs
│   ├── bench_intentional_q.py        benchmark driver (C++ vs Python, stats)
│   ├── plot_legitimate_runs.py       all-runs comparison figure + significance
│   └── plot_all_runs.py              per-benchmark learning curves
└── runs/                             experiment outputs (episodes, stats, figures)
```

## Install

```bash
python -m pip install ./IntentionalRL
```

Requires CMake >= 3.21, a C++23 compiler (g++ >= 13) and pybind11 (fetched
automatically by the build isolation).

## Usage

Building blocks:

```python
import intentionalrl as irl

w = irl.Tensor([128, 256])                # 2-D Linear weight, zero-filled
irl.sparse_init(w, sparsity=0.9)          # in place; returns the same tensor
w = irl.Tensor([64, 32, 3, 3])            # 4-D Conv2d weight
irl.sparse_init(w, 0.9, init_type="normal", seed=0)

opt = irl.IntentionalOptimizerPolicy()    # or IntentionalOptimizerValue()
opt.add_param(weights, weight_grads)      # tensors must outlive the optimizer
opt.set_grad(0, [...])                    # like p.grad = ...
opt.step(delta, reset=done)
```

### Intentional-Q (benchmark-independent)

The agent takes channels-first `{C, H, W}` states and a generic conv-tower
spec, so it runs on any pixel-based or vector observation:

```python
import intentionalrl as irl

# MinAtar tower (10x10x4 observations, 3 actions)
q = irl.IntentionalQ(
    n_channels=4, input_height=10, input_width=10, n_actions=3,
    conv_specs=[irl.ConvSpec(16, 3, 1)], hidden_size=128,
    gamma=0.99, lamda=0.8, eta_value=0.25,
    epsilon_target=0.01, epsilon_start=1.0, exploration_fraction=0.2,
    total_steps=1_000_000, seed=0)

# Atari tower (84x84x4 frame stacks, 4 actions)
q = irl.IntentionalQ(
    n_channels=4, input_height=84, input_width=84, n_actions=4,
    conv_specs=[irl.ConvSpec(32, 8, 5), irl.ConvSpec(64, 4, 3), irl.ConvSpec(64, 3, 2)],
    hidden_size=256, seed=0)

a, is_nongreedy = q.sample_action(state_chw)     # epsilon-greedy
delta = q.update_params(state_chw, a, reward, next_state_chw, done, is_nongreedy)
```

### Intentional-AC (continuous control)

```python
ac = irl.IntentionalAC(n_obs=17, n_actions=6, hidden_size=128,
                       gamma=0.99, lamda=0.8, eta_policy=0.05, eta_value=0.5, seed=0)
action = ac.sample_action(state)
delta = ac.update_params(state, action, reward, next_state, done, terminated, entropy_coeff)
```

### Benchmark drivers (MinAtar / Atari / HalfCheetah)

Full training runs with wrapper chains, per-seed episode logs, compute stats
and comparison figures:

```bash
# C++ core vs Python reference, 100k steps per seed, single CPU thread
python tests/bench_intentional_q.py --benchmark minatar --backend cpp   --seed 0 --steps 100000
python tests/bench_intentional_q.py --benchmark minatar --backend python --seed 0 --steps 100000
python tests/bench_intentional_q.py --benchmark atari   --backend cpp   --seed 0 --steps 100000

# aggregate all runs into comparison figures + significance tests
python tests/plot_legitimate_runs.py
python tests/plot_all_runs.py

# Intentional-AC on HalfCheetah-v4
python examples/run_intentional_ac.py --seed 0 --steps 100000
```

Outputs land in `runs/` (one folder per benchmark, per-seed episode CSVs,
compute stats, `learning_curves.png`, `comparison_stats.json` and the
all-runs comparison figure).

## License

Apache 2.0 — see [LICENSE](LICENSE).
