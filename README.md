# Customer Segmentation with K-Means

An unsupervised machine learning project on 200 mall customers. Each record has
an age, an annual income, and a spending score from 1 to 100 that the shop
assigns from purchase history.

There is no target column. The job is to find groups of customers who behave
alike, then describe them clearly enough that a marketing team can act on them.

---

## The five segments

K-means finds five well-separated groups, with a silhouette score of **0.555**.

| Segment | Customers | Mean income | Mean spending | Mean age |
|---|---|---|---|---|
| **Premium** | 39 | $86.5k | 82 | 33 |
| **Young Spenders** | 22 | $25.7k | 79 | 25 |
| **Standard** | 81 | $55.3k | 50 | 43 |
| **Frugal** | 23 | $26.3k | 21 | 45 |
| **Untapped** | 35 | $88.2k | 17 | 41 |

![The five segments](figures/fig3_segments.png)

*Each panel highlights one segment against the other customers in grey.*

**The finding worth acting on is "Untapped": 35 customers with the highest
average income in the dataset ($88.2k) and the lowest spending score (17).**
That is 18% of the customer base earning well and spending almost nothing. They
are a different marketing problem from the "Frugal" group, who spend little
because they earn little — and the segmentation is what separates the two.

"Young Spenders" are the mirror image: the lowest incomes but the second-highest
spending, and the youngest group at a mean age of 25.

---

## Choosing the number of clusters

K-means needs `k` in advance, so it has to be justified rather than guessed.

![Choosing k](figures/fig2_choosing_k.png)

**Inertia** (total squared distance to the nearest centre) always falls as `k`
rises, so its minimum is meaningless — you look for the elbow, where the gain
flattens. **Silhouette** measures how much closer a point sits to its own
cluster than to the next one, and it does have a genuine maximum.

| k | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette | 0.321 | 0.467 | 0.494 | **0.555** | 0.540 | 0.528 | 0.455 |

Both agree on **k = 5**.

---

## Two decisions worth explaining

**Features were standardised first.** K-means measures straight-line distance.
Income runs from 15 to 137 and the spending score from 1 to 99, so without
scaling, income would dominate the distance calculation purely because its
numbers are bigger.

**Age was left out of the clustering.** Adding it drops the best silhouette from
0.555 to 0.428. Age varies smoothly across the customers rather than falling
into groups, so it blurs boundaries that income and spending draw cleanly. It is
still reported in each segment's profile, where it turns out to be informative —
the Young Spenders average 25 against the Frugal group's 45.

---

## The data

![Data overview](figures/fig1_data_overview.png)

200 customers, no missing values and no duplicate rows. 112 women and 88 men.
Age and spending are weakly correlated (−0.33); income and spending are
essentially independent (0.01), which is exactly why clustering on both is
informative.

---

## Running it

```bash
git clone https://github.com/utkarshagrawal1604-cmyk/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt
python src/segmentation.py   # fits the model and prints every number above
python src/figures.py        # regenerates the three figures
```

The dataset downloads itself on the first run. The random seed is fixed at 42,
so the numbers reproduce exactly.

`notebook.ipynb` walks through the same steps cell by cell.

---

## Repository layout

```
.
├── src/
│   ├── segmentation.py     scaling, choosing k, fitting, profiling
│   └── figures.py          the three figures
├── results/
│   ├── k_selection.csv         inertia and silhouette for k = 2..10
│   ├── segment_profiles.csv    the table above
│   └── customers_labelled.csv  every customer with its segment
├── figures/
├── notebook.ipynb
└── requirements.txt
```

---

## Limitations

- **200 customers is small.** Segments of 22 and 23 rest on few people, so their
  averages move easily.
- **The spending score is not money.** It is an index the shop constructed, and
  the dataset does not document how. Conclusions about revenue would need the
  actual spend.
- **K-means assumes round, similarly sized clusters.** It worked here because the
  groups genuinely are compact. Gaussian mixtures or DBSCAN would handle
  elongated or uneven groups better.
- **No stability check.** Re-running on bootstrap samples would show how firm the
  five-way split really is. That is the natural next step.
