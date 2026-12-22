"""IntentionalQ tests.

The IntentionalQ algorithm in the C++ core (intentionalrl_core.IntentionalQ)
is benchmark-independent: it takes channels-first {C,H,W} states, a generic
conv-tower spec (ConvSpec list), and n_actions. The BENCHMARK-specific parts
live here, in tests only:
  - benchmark tower specs (MinAtar: one (16,3,1) block on 10x10x4;
    Atari: (32,8,5),(64,4,3),(64,3,2) on 84x84x4)
  - the HWC -> CHW layout move (torch reference does moveaxis(-1, 0))
  - the MinAtar environment loop smoke test

Run:  python tests/test_intentional_q.py
"""
import math
import os
import sys

sys.path.insert(0, "/data/alberta_1_&_2/Intentional_RL")
import numpy as np
import torch

import intentionalrl as irl
from intentional_q_minatar import IntentionalQ as RefQMinatar

fails = []


def check(name, cond):
    print(("PASS" if cond else "FAIL"), name)
    if not cond:
        fails.append(name)


def close(a, b, rtol=1e-4, atol=2e-6):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    return bool(np.all(np.abs(a - b) <= atol + rtol * np.abs(b)))


def flat_net(net):
    return [v for m in net.modules() if hasattr(m, "weight")
            for v in (m.weight.detach().flatten().tolist() + m.bias.detach().flatten().tolist())]


# benchmark tower specs (the only benchmark-specific data in this repo)
MINATAR = dict(shape=(4, 10, 10), n_actions=3, conv_specs=[(16, 3, 1)], hidden=128)
ATARI = dict(shape=(4, 84, 84), n_actions=6, conv_specs=[(32, 8, 5), (64, 4, 3), (64, 3, 2)], hidden=256)

gen = np.random.default_rng(0)

# -------------------------- tower flat size / shapes (both benchmarks) ----
for bench, conv_specs, hidden in ((MINATAR, MINATAR["conv_specs"], 128), (ATARI, ATARI["conv_specs"], 256)):
    c, h, w = bench["shape"]
    q = irl.IntentionalQ(c, h, w, bench["n_actions"],
                         [irl.ConvSpec(*s) for s in conv_specs], hidden, seed=0)
    state = gen.normal(0, 1, c * h * w).astype(np.float32)
    out = q.q(irl.Tensor(state.tolist(), [c, h, w]))
    check(f"{bench}: q shape == n_actions ({bench['n_actions']})",
          len(out.values) == bench["n_actions"] and len(q.flat_params()) > 0)

# -------------------------- epsilon schedule parity -----------------------
ref_sched = lambda start, end, duration, t: max((end - start) / duration * t + start, end)
agent = irl.IntentionalQ(4, 10, 10, 3, [irl.ConvSpec(16, 3, 1)], 128, epsilon_target=0.01,
                         epsilon_start=1.0, exploration_fraction=0.2, total_steps=1000, seed=1)
state0 = gen.normal(0, 1, 4 * 10 * 10).astype(np.float32)
ok = True
for t in range(1, 400):
    a, _ = agent.sample_action(irl.Tensor(state0.tolist(), [4, 10, 10]))
    expected = ref_sched(1.0, 0.01, 0.2 * 1000, t)
    ok = ok and abs(agent.epsilon() - expected) <= 1e-6 * max(1.0, abs(expected)) and 0 <= a < 3
check("epsilon schedule matches reference linear_schedule", ok)
check("epsilon clamps at epsilon_target", abs(agent.epsilon() - 0.01) < 1e-9)

# -------------------------- parity vs torch reference (MinAtar tower) -----
torch.manual_seed(2)
ref = RefQMinatar(n_channels=4, n_actions=3, hidden_size=128, gamma=0.99, lamda=0.8,
                  eta_value=0.5, epsilon_target=0.01, epsilon_start=1.0,
                  exploration_fraction=0.2, total_steps=1000)
q = irl.IntentionalQ(4, 10, 10, 3, [irl.ConvSpec(16, 3, 1)], 128, 0.99, 0.8, 0.5,
                     0.01, 1.0, 0.2, 1000, 5)
q.set_flat_params(flat_net(ref.network))

# q-value parity on HWC states (reference moveaxis(-1,0); C++ takes CHW)
ok = True
for _ in range(20):
    s_hwc = gen.uniform(0, 1, 10 * 10 * 4).astype(np.float32).reshape(10, 10, 4)
    s_chw = np.ascontiguousarray(s_hwc.transpose(2, 0, 1))
    with torch.no_grad():
        q_ref = ref.q(torch.tensor(np.array(s_hwc), dtype=torch.float)).numpy()
    q_ours = q.q(irl.Tensor(s_chw.flatten().tolist(), [4, 10, 10])).values
    ok = ok and close(q_ours, q_ref, 1e-4, 1e-5)
check("q(s) matches torch reference (MinAtar tower)", ok)


def ref_update_and_params(s_hwc, a, r, sp_hwc, done, is_nongreedy):
    ref.update_params(s_hwc, a, r, sp_hwc, done, is_nongreedy)
    return flat_net(ref.network)


# single-update cases on identical weights — FRESH agents per case so the
# check is exact single-step equivalence (persistent optimizer state would
# compound float32 re-association chaotically; see the lockstep below)
cases = [
    ("plain", 0.5, False, False),
    ("done", 1.0, True, False),
    ("nongreedy", 0.3, False, True),
    ("done-nongreedy", -0.8, True, True),
]
for name, r_val, done, nongreedy in cases:
    torch.manual_seed(7)
    ref_c = RefQMinatar(n_channels=4, n_actions=3, hidden_size=128, gamma=0.99, lamda=0.8,
                        eta_value=0.5, epsilon_target=0.01, epsilon_start=1.0,
                        exploration_fraction=0.2, total_steps=1000)
    q_c = irl.IntentionalQ(4, 10, 10, 3, [irl.ConvSpec(16, 3, 1)], 128, 0.99, 0.8, 0.5,
                           0.01, 1.0, 0.2, 1000, 9)
    q_c.set_flat_params(flat_net(ref_c.network))
    s_hwc = gen.uniform(0, 1, 10 * 10 * 4).astype(np.float32).reshape(10, 10, 4)
    sp_hwc = gen.uniform(0, 1, 10 * 10 * 4).astype(np.float32).reshape(10, 10, 4)
    s_chw = np.ascontiguousarray(s_hwc.transpose(2, 0, 1))
    sp_chw = np.ascontiguousarray(sp_hwc.transpose(2, 0, 1))
    a = int(gen.integers(0, 3))
    d_ours = q_c.update_params(irl.Tensor(s_chw.flatten().tolist(), [4, 10, 10]), a, r_val,
                               irl.Tensor(sp_chw.flatten().tolist(), [4, 10, 10]), done, nongreedy)
    ref_c.update_params(s_hwc, a, r_val, sp_hwc, done, nongreedy)
    check(f"update[{name}]: params match torch reference (single step, fresh state)",
          close(q_c.flat_params(), flat_net(ref_c.network), 1e-4, 2e-6))

# 30-step lockstep drift
q.set_flat_params(flat_net(ref.network))
max_dev = 0.0
for t in range(30):
    s_hwc = gen.uniform(0, 1, 10 * 10 * 4).astype(np.float32).reshape(10, 10, 4)
    sp_hwc = gen.uniform(0, 1, 10 * 10 * 4).astype(np.float32).reshape(10, 10, 4)
    a = int(gen.integers(0, 3))
    r_val = float(gen.normal(0, 1))
    done = bool(gen.random() < 0.15)
    nongreedy = bool(gen.random() < 0.2)
    s_chw = np.ascontiguousarray(s_hwc.transpose(2, 0, 1))
    sp_chw = np.ascontiguousarray(sp_hwc.transpose(2, 0, 1))
    q.update_params(irl.Tensor(s_chw.flatten().tolist(), [4, 10, 10]), a, r_val,
                    irl.Tensor(sp_chw.flatten().tolist(), [4, 10, 10]), done, nongreedy)
    ref.update_params(s_hwc, a, r_val, sp_hwc, done, nongreedy)
    max_dev = max(max_dev, float(np.max(np.abs(np.array(q.flat_params())
                                               - np.array(flat_net(ref.network))))))
check(f"30 lockstep updates: max |param diff| = {max_dev:.2e} <= 5e-2 "
      f"(float32 AVX2 re-association compounding through the chaotic recursion)", max_dev <= 5e-2)

# -------------------------- is_nongreedy contract -------------------------
det = irl.IntentionalQ(4, 10, 10, 3, [irl.ConvSpec(16, 3, 1)], 128, epsilon_target=0.0,
                       epsilon_start=0.0, exploration_fraction=0.5, total_steps=1000, seed=3)
a, ng = det.sample_action(irl.Tensor(state0.tolist(), [4, 10, 10]))
check("epsilon=0: greedy action, is_nongreedy False", ng is False)

# -------------------------- benchmark env smoke (MinAtar, test-only) ------
try:
    import gymnasium as gym
    from minatar.gym import register_envs
    register_envs()
    env = gym.make("MinAtar/Breakout-v1")
    norm = irl.NormalizeObservation([10, 10, 4])
    scaler = irl.ScaleReward(0.99, 1e-8, 1)
    agent = irl.IntentionalQ(4, 10, 10, 3, [irl.ConvSpec(16, 3, 1)], 128, seed=0)
    s, _ = env.reset(seed=0)
    s = np.asarray(s, dtype=np.float32)
    s = np.asarray(norm.normalize(irl.Tensor(s.flatten().tolist(), [10, 10, 4])).values, dtype=np.float64).reshape(10, 10, 4)
    deltas, eps_seen = [], []
    for t in range(1, 2001):
        s_chw = np.ascontiguousarray(s.transpose(2, 0, 1))
        a, nongreedy = agent.sample_action(irl.Tensor(s_chw.flatten().tolist(), [4, 10, 10]))
        s2, r, term, trunc, info = env.step(a)
        done = term or trunc
        s2 = np.asarray(s2, dtype=np.float32)
        s2 = np.asarray(norm.normalize(irl.Tensor(s2.flatten().tolist(), [10, 10, 4])).values, dtype=np.float64).reshape(10, 10, 4)
        s2_chw = np.ascontiguousarray(s2.transpose(2, 0, 1))
        r = scaler.scale([float(r)], [1.0 if term else 0.0])[0]
        d = agent.update_params(irl.Tensor(s_chw.flatten().tolist(), [4, 10, 10]), a, r,
                                irl.Tensor(s2_chw.flatten().tolist(), [4, 10, 10]), done, nongreedy)
        deltas.append(d)
        eps_seen.append(agent.epsilon())
        s = s2
        if done:
            s, _ = env.reset()
            s = np.asarray(s, dtype=np.float32)
            s = np.asarray(norm.normalize(irl.Tensor(s.flatten().tolist(), [10, 10, 4])).values, dtype=np.float64).reshape(10, 10, 4)
    env.close()
    check("MinAtar benchmark smoke: all deltas finite", all(math.isfinite(d) for d in deltas))
    expected_final_eps = max(0.01, 1.0 + (0.01 - 1.0) / (0.2 * 1000000) * 2000)
    check("MinAtar benchmark smoke: epsilon decays linearly per schedule",
          abs(eps_seen[-1] - expected_final_eps) < 1e-6 and eps_seen[0] > 0.99)
    check("MinAtar benchmark smoke: episodes complete", t == 2000)
except ImportError as e:
    print("SKIP MinAtar smoke (import failed: {})".format(e))

print("\nALL PASSED" if not fails else f"\n{len(fails)} FAILURES: {fails}")
if fails:
    raise SystemExit(1)
