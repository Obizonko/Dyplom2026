"""S11: підсумок ручної категоризації помилок найкращої моделі (без нових обчислень моделей).

Запуск:  python -I scripts/s11_errors.py [--dir results/11_final]
Читає errors_fp.csv, errors_fn.csv (їх пише s11_final.py) і error_categories.csv (категорії виставлено вручну одним розмітником, не сліпо щодо прогнозу).
Пише error_summary.csv (кількість за типом помилки і категорією, мова, середня p) і error_channels.csv (розподіл за каналами).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "11_final"))
    args = ap.parse_args(argv)
    d = Path(args.dir)
    err = pd.concat([pd.read_csv(d / "errors_fp.csv").assign(error_type="FP"), pd.read_csv(d / "errors_fn.csv").assign(error_type="FN")], ignore_index=True)
    cat = pd.read_csv(d / "error_categories.csv")
    t = err.merge(cat[["key", "error_type", "category"]], on=["key", "error_type"], how="left")
    if t["category"].isna().any():
        raise SystemExit("є помилки без категорії")
    s = (t.groupby(["error_type", "category"]).agg(n=("key", "size"), n_ru=("lang", lambda x: int((x == "ru").sum())), n_uk=("lang", lambda x: int((x == "uk").sum())), p_mean=("p", "mean")).reset_index())
    s.to_csv(d / "error_summary.csv", index=False)
    ch = t.groupby(["error_type", "channel_id"]).size().rename("n").reset_index().sort_values(["error_type", "n"], ascending=[True, False])
    ch.to_csv(d / "error_channels.csv", index=False)
    tot = t.groupby("error_type").agg(n=("key", "size"), n_channels=("channel_id", "nunique"), n_ru=("lang", lambda x: int((x == "ru").sum())), p_mean=("p", "mean"))
    top = ch.groupby("error_type").head(3)
    print(s.round(3).to_string(index=False))
    print(tot.round(3).to_string())
    print(top.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
