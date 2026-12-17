"""
Customer segmentation with K-means.

    python src/segmentation.py

200 mall customers, each with age, annual income and a spending score the shop
assigns from 1 to 100. There is no target column - the job is to find groups
that behave alike, then describe them well enough to act on.

Steps
    1. load the data and check it
    2. standardise the features, because K-means measures straight-line
       distance and income (15-137) would otherwise drown spending (1-99)
    3. choose the number of clusters with the elbow and the silhouette score
    4. fit the final model and profile each segment
"""

from pathlib import Path
import urllib.request

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "Mall_Customers.csv"
RESULTS = ROOT / "results"
URL = ("https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/"
       "master/Machine%20Learning%20A-Z%20Template%20Folder/"
       "Part%204%20-%20Clustering/Section%2024%20-%20K-Means%20Clustering/"
       "Mall_Customers.csv")

FEATURES = ["Income", "Spending"]
K = 5
RANDOM_STATE = 42

# Named after the profile each cluster turned out to have.
SEGMENT_NAMES = {
    0: "Standard",
    1: "Premium",
    2: "Young Spenders",
    3: "Untapped",
    4: "Frugal",
}


def load_data() -> pd.DataFrame:
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        print("downloading the dataset ...")
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA)
    df.columns = ["CustomerID", "Gender", "Age", "Income", "Spending"]
    return df


def choose_k(X, k_range=range(2, 11)) -> pd.DataFrame:
    """Fit K-means for each k and record both selection measures.

    inertia     - total squared distance to the nearest centre. Always falls
                  as k rises, so we look for the elbow, not the minimum.
    silhouette  - how much closer a point sits to its own cluster than to the
                  next one, from -1 to 1. Higher is better, and it does have
                  a maximum, so it settles what the elbow only suggests.
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k,
                     "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("k")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = load_data()
    print(f"{len(df)} customers | missing values: {df.isna().sum().sum()} "
          f"| duplicates: {df.duplicated().sum()}")
    print(df[["Age", "Income", "Spending"]].describe().round(1).to_string())
    print(f"\ngender split: {df['Gender'].value_counts().to_dict()}")

    scaler = StandardScaler().fit(df[FEATURES])
    X = scaler.transform(df[FEATURES])

    scores = choose_k(X)
    print("\n--- choosing k ---")
    print(scores.round(3).to_string())
    best = scores["silhouette"].idxmax()
    print(f"best silhouette at k={best} ({scores.loc[best, 'silhouette']:.3f})")

    # Age was left out of the features on purpose: adding it drops the best
    # silhouette from 0.56 to 0.43, because age varies smoothly and blurs the
    # boundaries. It is still worth profiling afterwards.
    X3 = StandardScaler().fit_transform(df[["Age"] + FEATURES])
    print("with age included, best silhouette: "
          f"{choose_k(X3)['silhouette'].max():.3f}")

    km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(X)
    df["Cluster"] = km.labels_
    df["Segment"] = df["Cluster"].map(SEGMENT_NAMES)

    profile = df.groupby("Segment").agg(
        Customers=("CustomerID", "count"),
        MeanAge=("Age", "mean"),
        MeanIncome=("Income", "mean"),
        MeanSpending=("Spending", "mean")).round(1)
    profile["Female %"] = (df.groupby("Segment")["Gender"]
                           .apply(lambda s: (s == "Female").mean() * 100)
                           .round(0))
    profile = profile.sort_values("MeanSpending", ascending=False)
    print("\n--- segment profiles ---")
    print(profile.to_string())
    print(f"\nsilhouette at k={K}: {silhouette_score(X, km.labels_):.3f}")

    scores.round(4).to_csv(RESULTS / "k_selection.csv")
    profile.to_csv(RESULTS / "segment_profiles.csv")
    df.to_csv(RESULTS / "customers_labelled.csv", index=False)
    print(f"\nwrote the tables into {RESULTS}")


if __name__ == "__main__":
    main()
