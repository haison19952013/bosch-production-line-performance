import json

import numpy as np
import pandas as pd
import pytest

from src.model.calibration import odds_correction
from src.research.comparison import load_draws, same_parts


def test_draws_are_averaged_and_then_corrected_once(tmp_path):
    share = 0.1
    raw = np.array([[0.2, 0.6], [0.4, 0.2]])  # draws by parts
    for k in range(1, 5):
        folder = tmp_path / f"fold_{k}"
        folder.mkdir()
        (folder / "info.json").write_text(json.dumps({"pass_share": share}), encoding="utf-8")
        pd.DataFrame({"Id": [k * 10, k * 10 + 1], "Response": [0, 1]}).to_parquet(
            folder / "scores.parquet"
        )
        for d, p in enumerate(raw):
            np.savez(
                folder / f"kumo_small_draw_{d}.npz",
                p=p, fit_seconds=1.0, seconds_per_1000=0.5, peak_gib=2.0,
            )  # fmt: skip
    df, costs, single = load_draws(tmp_path, "small", 2)
    np.testing.assert_allclose(df.kumo[:2], odds_correction(np.array([0.3, 0.4]), share, 1.0))
    assert df.fold.tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    assert len(costs) == 8 and (costs.parts == 2).all()
    np.testing.assert_allclose(single[:, 2:4], odds_correction(raw, share, 1.0))


def test_tables_of_other_parts_are_refused():
    a = pd.DataFrame({"Id": [1, 2], "Response": [0, 1]})
    same_parts(a, a.copy())
    with pytest.raises(ValueError, match="other parts"):
        same_parts(a, a[::-1].reset_index(drop=True))
    with pytest.raises(ValueError, match="other parts"):
        same_parts(a, a.assign(Response=0))
