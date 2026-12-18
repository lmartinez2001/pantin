"""The optimizer-step lr factor: warmup, plateau, cosine tail, and no tail."""

import math

from src.model.model_trainer import lr_schedule


def test_warmup_plateau_and_tail_endpoints():
    f = lr_schedule(
        warmup_steps=100, total_steps=1000, decay_steps=200, final_ratio=0.1
    )
    assert f(0) == 0.01 and f(99) == 1.0
    assert f(100) == 1.0 and f(799) == 1.0 and f(800) == 1.0
    assert abs(f(900) - 0.55) < 1e-12  # halfway: 0.1 + 0.9 * 0.5
    assert abs(f(1000) - 0.1) < 1e-12 and f(5000) == 0.1  # clamped past the end
    tail = [f(s) for s in range(800, 1001)]
    assert all(a >= b for a, b in zip(tail, tail[1:]))


def test_no_tail_is_constant_after_warmup():
    f = lr_schedule(warmup_steps=10, total_steps=1000, decay_steps=0, final_ratio=0.1)
    assert f(10) == 1.0 and f(999) == 1.0 and f(10**6) == 1.0


def test_tail_is_a_cosine():
    f = lr_schedule(0, 1000, 400, 0.0)
    for s in (600, 700, 800, 900, 1000):
        t = (s - 600) / 400
        assert abs(f(s) - 0.5 * (1 + math.cos(math.pi * t))) < 1e-12
