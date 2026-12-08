"""Відновлення відповідності повідомлення -> кластер HDBSCAN 25 для прототипу S12 (перший запуск s10_cascades.py її не зберіг).

Запуск:  python -I scripts/s10_message_clusters.py
Бере кеш UMAP (data/interim/features/umap15.npy), повторює HDBSCAN(min_cluster_size=25) з тими ж параметрами, перенумеровує так само, як s10_cascades.py,
і перевіряє збіг розмірів кластерів з results/10_cascades/clusters_hdbscan_25.csv (інакше зупиняється). Пише results/10_cascades/message_clusters.parquet (key, hdbscan_25).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from narr import cascades as cs  # noqa: E402


def main() -> int:
    from sklearn.cluster import HDBSCAN

    U = np.load(ROOT / "data" / "interim" / "features" / "umap15.npy")
    keys = pd.read_parquet(ROOT / "data" / "interim" / "embeddings" / "bge_m3_index.parquet")["key"].to_numpy()
    lab = cs.relabel_min_size(HDBSCAN(min_cluster_size=25).fit_predict(U), 1)
    sizes = pd.Series(lab[lab >= 0]).value_counts().sort_index()
    ref = pd.read_csv(ROOT / "results" / "10_cascades" / "clusters_hdbscan_25.csv", index_col="cluster")["size"]
    if len(sizes) != len(ref) or not (sizes.to_numpy() == ref.sort_index().to_numpy()).all():
        raise SystemExit("кластери не збіглися з results/10_cascades/clusters_hdbscan_25.csv")
    pd.DataFrame({"key": keys, "hdbscan_25": lab}).to_parquet(ROOT / "results" / "10_cascades" / "message_clusters.parquet", index=False)
    print(f"кластерів {len(sizes)}, у кластерах {int((lab >= 0).sum())}, збіг розмірів з clusters_hdbscan_25.csv: так")
    return 0


if __name__ == "__main__":
    sys.exit(main())
