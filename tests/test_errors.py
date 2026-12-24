import numpy as np
import pandas as pd

from src.errors import copy_flags, dispersion


def test_copy_flags_need_same_start_and_close_id():
    pop = pd.DataFrame(
        {
            "Id": [11, 10, 500, 12, 20],
            "t_min": [1.0, 1.0, 1.0, 2.0, np.nan],
            "t_max": [5.0, 3.0, 4.0, 6.0, np.nan],
        }
    )
    f = copy_flags(pop)
    # 10 and 11 are a pair; 500 is too far away; 12 starts later; 20 has no start time
    assert f.is_repeat.tolist() == [True, False, False, False, False]
    assert f.has_repeat.tolist() == [False, True, False, False, False]


def test_dispersion_separates_bursts_from_random_failures():
    rng = np.random.default_rng(0)
    t = np.arange(20_000)
    random = (rng.random(20_000) < 0.01).astype(int)
    burst = np.zeros(20_000, dtype=int)
    burst[4_000:4_200] = 1
    value, (low, high) = dispersion(random, t, 500)
    assert low <= value <= high
    value, (_, high) = dispersion(burst, t, 500)
    assert value > 10 * high
    order = rng.permutation(20_000)  # the input order must not matter
    assert dispersion(burst[order], t[order], 500)[0] == value
