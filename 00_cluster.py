"""Regenerate the `cluster` column of expansion_log_scaled.csv from the SMILES.

The 651 clusters group the cross-validation folds. No molecule family straddles
the fit/validation boundary, so a fold measures generalisation to new chemistry
rather than memorisation of a series.

Clustering is BitBIRCH-Lean at its default settings, following the best-practices
notebook at https://github.com/mqcomplab/bblean. The threshold is not a free
parameter. It is estimated from the data as the mean iSIM Jaccard-Tanimoto
similarity plus four standard deviations, measured over a stratified sample.

Running this script on the shipped CSV reproduces the stored labels exactly
(adjusted Rand index 1.0), so the column is a derived quantity, not a fixture.

    python 00_cluster.py --check      # verify the stored column
    python 00_cluster.py --write      # rewrite it
"""

import argparse

import numpy as np
import pandas as pd

import config as cfg

# Defaults from the bblean best-practices notebook.
N_FEATURES = 2048
FP_KIND = "ecfp4"
N_SAMPLES_FOR_STD = 50
STD_MULTIPLIER = 4
BRANCHING_FACTOR = 50
RECLUSTER_ITERATIONS = 5


def assign_clusters(smiles: pd.Series) -> np.ndarray:
    """Cluster ids for a series of SMILES, one per row, in input order."""
    import bblean
    import bblean.similarity as isim

    fps = bblean.fps_from_smiles(smiles, pack=True, n_features=N_FEATURES, kind=FP_KIND)

    # The threshold comes from the similarity distribution of this data set, so a
    # different data set gets a different threshold rather than a borrowed one.
    average_sim = isim.jt_isim_packed(fps)
    sample = isim.jt_stratified_sampling(fps, n_samples=N_SAMPLES_FOR_STD)
    sim_matrix = isim.jt_sim_matrix_packed(fps[sample])
    sim_matrix = sim_matrix[~np.eye(sim_matrix.shape[0], dtype=bool)]  # drop self-similarity
    std = float(np.std(sim_matrix))

    tree = bblean.BitBirch(
        branching_factor=BRANCHING_FACTOR,
        threshold=average_sim + STD_MULTIPLIER * std,
        merge_criterion="diameter",
    )
    tree.fit(fps)
    tree.recluster_inplace(
        iterations=RECLUSTER_ITERATIONS,
        extra_threshold=std,
        shuffle=False,
        verbose=False,
    )
    return np.asarray(tree.get_assignments())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite the cluster column in place")
    parser.add_argument("--check", action="store_true", help="compare against the stored column")
    opts = parser.parse_args()
    if not (opts.write or opts.check):
        parser.error("choose --check or --write")

    df = pd.read_csv(cfg.RAW_CSV)
    ids = assign_clusters(df[cfg.SMILES_COL])
    sizes = pd.Series(ids).value_counts()
    print(f"{len(sizes)} clusters, largest {sizes.iloc[0]}, {int((sizes == 1).sum())} singletons")

    if opts.check:
        from sklearn.metrics import adjusted_rand_score

        # Compare the partitions, not the labels: ids are arbitrary names for groups.
        score = adjusted_rand_score(df[cfg.CLUSTER_COL], ids)
        print(f"adjusted Rand index against the stored column: {score:.6f}")
        if score < 1.0:
            raise SystemExit("clustering does not reproduce the stored labels")
        print("stored labels reproduced exactly")

    if opts.write:
        df[cfg.CLUSTER_COL] = ids
        df.to_csv(cfg.RAW_CSV, index=False)
        print(f"wrote {cfg.RAW_CSV}")


if __name__ == "__main__":
    main()
