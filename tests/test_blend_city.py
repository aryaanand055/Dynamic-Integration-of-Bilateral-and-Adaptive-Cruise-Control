"""BlendCity must reproduce City exactly for ACC, BCC and the SAE rule (ACC+BCC)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluation.heldout_eval as he  # noqa: E402
from evaluation.heldout_scenarios import get_heldout_scenarios  # noqa: E402
from simulation.blend_city import BlendCity  # noqa: E402


def _roll(city, sc, dt=0.1):
    out = []
    for _ in range(int(sc['dur'] / dt)):
        city.run(dt)
        out.append([c.pos for c in city.cars] + [c.velocity for c in city.cars])
    return np.array(out)


def test_blend_city_matches_city():
    scs = get_heldout_scenarios(n_random=2)
    for sc in [scs[1], scs[8], scs[9], scs[11]]:
        for ref, ctl in [('BCC', 'BCC'), ('ACC+BCC', 'SAE'), ('ACC', 'ACC')]:
            c1, _ = he.build_city(ref, sc)
            orig = he.City
            he.City = lambda: BlendCity(ctl)
            try:
                c2, _ = he.build_city(ref, sc)
            finally:
                he.City = orig
            assert np.abs(_roll(c1, sc) - _roll(c2, sc)).max() < 1e-6, (sc['id'], ref)


if __name__ == '__main__':
    test_blend_city_matches_city()
    print('ok')
