"""Reproduce the post hoc comparison from the frozen image-level scores."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "docs" / "results" / "selector"


def compare(data, observer, condition, level):
    x = data.pivot(index="image", columns="method", values="f1")
    assert x.shape == (20, 4) and x.notna().all().all()
    fixed = x[["none", "he", "clahe"]]
    best = fixed.max(axis=1)
    assert (x.adaptive <= best).all()
    delta = x.adaptive - x.clahe
    return dict(observer=observer, condition=condition, level=level,
                images=len(x), **x.mean().to_dict(), ceiling=best.mean(),
                available_gain=(best-x.clahe).mean(), achieved_gain=delta.mean(),
                wins=int((delta>0).sum()), ties=int((delta==0).sum()),
                losses=int((delta<0).sum()),
                **{m+"_at_max":int((fixed[m]==best).sum()) for m in fixed})


if __name__ == "__main__":
    ah = pd.read_csv(ROOT / "runs.csv")
    vk = pd.read_csv(ROOT / "observer_vk.csv")
    assert set(ah.image)==set(vk.image) and len(ah)==560 and len(vk)==80
    rows = [compare(g, "AH", c, l) for (c,l),g in ah.groupby(["condition","level"])]
    rows.append(compare(vk, "VK", "original", "original"))
    pd.DataFrame(rows).to_csv(ROOT / "comparison.csv", index=False, float_format="%.8f")
