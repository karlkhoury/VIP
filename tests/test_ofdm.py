"""
tests/test_ofdm.py: tests of the OFDM extension (tokenalloc/ofdm.py).

    python -m tests.test_ofdm

Checks: (1) the frequency-domain model y_f = H_f x_f + n_f equals a full time-domain OFDM
chain (IFFT, cyclic prefix, 8-tap multipath, CP removal, FFT), so simulating the frequency
domain is exact; (2) E|H|^2 = 1 on both grids; (3) placement: sent tokens get distinct real
sub-channels, frame order follows the literature mapping, sorted puts the most important token
on the strongest sub-channel, no slot shares a cell; (4) the joint allocator receives gradients
through the sorted rule, and its score is non-decreasing in its own priority.
"""

import math

import torch
from torch import nn

from tokenalloc.allocator import hard_counts, soft_counts
from tokenalloc.ofdm import (OFDM_CP, OFDM_DECAY, OFDM_TAPS, JointAllocator, csi_features, draw_ofdm,
                             equal_counts, ofdm_forward, ofdm_place, ofdm_time_domain)
from tokenalloc.placement import subchannel_quality

S, L, J, T = 16, 4, 8, 3


def _cn(shape, g):
    return torch.complex(torch.randn(shape, generator=g), torch.randn(shape, generator=g)) / math.sqrt(2)


def test_time_domain_equivalence():
    g = torch.Generator().manual_seed(0)
    B, N = 32, S * L
    p = torch.exp(-torch.arange(OFDM_TAPS, dtype=torch.float32) / OFDM_DECAY)
    taps = _cn((B, OFDM_TAPS), g) * torch.sqrt(p / p.sum())
    x_f = _cn((B, N), g)
    noise_t = 0.3 * _cn((B, N + OFDM_CP), g)
    y_td = ofdm_time_domain(x_f, taps, noise_t)
    H = torch.fft.fft(taps, n=N, dim=-1)                             # what draw_ofdm('tdl') uses
    n_f = torch.fft.fft(noise_t[:, OFDM_CP:], dim=-1, norm="ortho")
    err = (y_td - (H * x_f + n_f)).abs().max().item()
    assert err < 1e-4, err
    print(f"PASS time-domain OFDM (IFFT, CP {OFDM_CP}, {OFDM_TAPS} taps, FFT) == H_f x_f + n_f  (max err {err:.1e})")


def test_grid_power():
    g = torch.Generator().manual_seed(1)
    for grid in ("tdl", "block"):
        h, n0 = draw_ofdm(4000, S, 24, grid, g)
        assert h.shape == (4000, S + 24, L)
        pw = (h[:, :S].abs() ** 2).mean().item()
        assert abs(pw - 1) < 0.05, (grid, pw)
    print("PASS E|H|^2 = 1 on the tdl and block grids")


def _case():
    k = torch.tensor([[3., 2., 4.], [6., 5., 5.], [1., 1., 1.], [8., 1., 2.]])
    w = torch.tensor([[0.2, 0.2, 0.6], [1 / 3, 1 / 3, 1 / 3], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    h, n0 = draw_ofdm(4, S, T * J, "block", torch.Generator().manual_seed(2))
    return k, w, h, n0, subchannel_quality(h[:, :S])


def test_placement():
    k, w, h, n0, q = _case()
    for rule in ("frame", "random", "sorted"):
        idx = ofdm_place(rule, k, w, q, J, torch.Generator().manual_seed(3))
        assert idx.shape == (4, T, J, L)
        for b in range(4):
            cells = idx[b].reshape(-1)
            assert cells.unique().numel() == cells.numel(), (rule, "two slots share a cell")
            assert int(cells.max()) < (S + T * J) * L
            sent = [idx[b, t, j, 0].item() // L for t in range(T) for j in range(int(k[b, t]))]
            assert max(sent) < S, (rule, "a sent token on a virtual sub-channel")
    idx = ofdm_place("frame", k, w, q, J)
    b = 1                                                               # 6/5/5: S on 0..5, F on 6..10, E on 11..15
    assert [idx[b, 0, j, 0].item() // L for j in range(6)] == list(range(6))
    assert [idx[b, 1, j, 0].item() // L for j in range(5)] == list(range(6, 11))
    assert [idx[b, 2, j, 0].item() // L for j in range(5)] == list(range(11, 16))
    idx = ofdm_place("sorted", k, w, q, J)
    for b in range(4):
        best = int(q[b].argmax())
        t_star = int(w[b].argmax()) if w[b].max() - w[b].min() > 1e-6 else 0
        assert idx[b, t_star, 0, 0].item() // L == best, b
        n = int(k[b].sum())                                             # the n strongest are used
        used = sorted(idx[b, t, j, 0].item() // L for t in range(T) for j in range(int(k[b, t])))
        assert used == sorted(q[b].argsort(descending=True)[:n].tolist()), b
    print("PASS placement: distinct cells, literature frame order, sorted uses the strongest sub-channels")


class _TinyPipe(nn.Module):
    """Just enough of TokenAllocSystem for OFDMReceiver (hidden 32)."""

    def __init__(self, H=32):
        super().__init__()
        from tokenalloc.model import MaskedAttentionPool, PerTaskMLP
        self.T, self.J, self.tau = T, J, 0.3
        self.encoder = nn.Module()
        self.encoder.hidden = H
        self.ch_encoder = PerTaskMLP(T, H, 256, 2 * L)
        self.ch_decoder = PerTaskMLP(T, 2 * L, 256, H)
        self.pool = MaskedAttentionPool(T, H)
        self.heads = nn.ModuleList([nn.Linear(H, 3), nn.Linear(H, 3), nn.Linear(H, 4)])


def test_gradients_and_monotone():
    from tokenalloc.ofdm import OFDMReceiver, allocate
    torch.manual_seed(0)
    H, B, cap = 32, 8, 16
    rx = OFDMReceiver(_TinyPipe(H), J)
    for p_ in rx.parameters():
        p_.requires_grad = False
    al = JointAllocator(H, 3, S)
    nn.init.normal_(al.count_head.weight, std=0.5)                     # move away from the zero init
    cls, z = torch.randn(B, H), torch.randn(B, T, J, H)
    y = torch.stack([torch.randint(0, 3, (B,)), torch.randint(0, 3, (B,)), torch.randint(0, 4, (B,))], -1)
    h, n0 = draw_ofdm(B, S, T * J, "tdl", torch.Generator().manual_seed(4))
    snr = torch.full((B,), 5.0)
    w = torch.tensor([0.2, 0.3, 0.5]).expand(B, 3)
    c, k = allocate(al, cls, snr, h, w, cap, J, S)
    assert int(k.sum(-1).max()) <= cap and int(k.min()) >= 1
    out = ofdm_forward(rx, z, snr, h, n0, k, w, "sorted", S, c_soft=c)
    loss = sum(nn.functional.cross_entropy(l, y[:, t]) for t, l in enumerate(out["logits"])) + 0.01 * c.sum()
    loss.backward()
    gn = al.count_head.weight.grad.abs().sum().item()
    assert gn > 0, "no gradient reached the allocator"
    assert csi_features(h, S).shape == (B, S)
    # monotone in own priority (Proposition 1): raise w_E, score_E must not fall
    with torch.no_grad():
        s1 = al(cls, snr, csi_features(h, S), w)
        w2 = w.clone(); w2[:, 2] += 0.3
        s2 = al(cls, snr, csi_features(h, S), w2)
    assert (s2[:, 2] >= s1[:, 2] - 1e-6).all()
    eq = equal_counts(16, 2, 8, "cpu")
    assert eq[0].tolist() == [6.0, 5.0, 5.0]
    print(f"PASS joint allocator: gradient through the sorted rule ({gn:.2e}), monotone in its own priority, "
          f"equal split 6/5/5")


if __name__ == "__main__":
    test_time_domain_equivalence()
    test_grid_power()
    test_placement()
    test_gradients_and_monotone()
    print("ALL OFDM TESTS PASSED")
