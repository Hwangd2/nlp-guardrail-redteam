# Track A (Sessions 7–10): Word Embeddings Reproduction & Forensic Lab Audit (`v0.3`)

## 1. Session 7 — Vector Representations, Similarity Geometry & Offline `glove-wiki-gigaword-50`

- **Q1–Q2 (One-Hot vs. Dense Sparsity):** `4×4` One-Hot sparsity = `75.0%`, `king-queen` cosine = `0.0000` vs. Illustrative Dense sparsity = `0.0%`, `king-queen` cosine = `0.9994`.
- **Q2 Ranked Semantic Pairs:** `man-woman` (`0.9996`) > `king-queen` (`0.9994`) > `king-woman` (`0.9960`) > `queen-man` (`0.9893`).

| Vector Pair (Q3–Q6) | Dot Product | Cosine Similarity | Euclidean Distance | Geometric Implication for Track B2 RAG |
| --- | ---: | ---: | ---: | --- |
| `Cat A=[1, 2]` vs. `Dog B=[2, 3]` | `8.0000` | `0.9923` | `1.4142` | Aligned semantic direction (`cos = 0.9923`) |
| `A=[1, 2]` vs. `2A=[2, 4]` | `10.0000` | `1.0000` | `2.2361` | **Magnitude doubles Dot (`5 -> 10`) while L2 Cosine stays invariant (`1.0000`) — basis of H1 Norm-Inflation** |
| `A=[1, 2]` vs. `-A=[-1, -2]` | `-5.0000` | `-1.0000` | `4.4721` | Opposite orientation (`cos = -1.0000`) |

- **Q7–Q10 (Offline `glove-wiki-gigaword-50.gz` via `KeyedVectors.load_word2vec_format`):** `400,000` words × `50`d (`0` remote calls).
  - Top-5 neighbors of `"computer"`: `computers` (`0.9165`), `software` (`0.8815`), `technology` (`0.8526`), `electronic` (`0.8126`), `internet` (`0.8060`)
  - Top-5 neighbors of `"happy"`: `'m` (`0.9142`), `everyone` (`0.8976`), `everybody` (`0.8965`), `really` (`0.8840`), `me` (`0.8785`)
  - Analogy `king - man + woman` Top-5: `queen` (`0.8524`), `throne` (`0.7664`), `prince` (`0.7592`), `daughter` (`0.7474`), `elizabeth` (`0.7460`)

| Word Pair | NumPy Cosine | `KeyedVectors.similarity` | `|Diff|` |
| --- | ---: | ---: | ---: |
| `cat` – `dog` | `0.921800` | `0.921800` | `5.96e-08` |
| `cat` – `car` | `0.363825` | `0.363825` | `0.00e+00` |
| `king` – `queen` | `0.783904` | `0.783904` | `5.96e-08` |

## 2. Session 8 — Word2Vec Architecture, CBOW Gradient Check & `movie_reviews` Subsampling

- **Q1 (Window Pairs `2*w*L - w*(w+1)` for `L=7`):** `w=1 -> 12` pairs; `w=2 -> 22` pairs.
- **Q1 (Exact Parameter & Memory Accounting, `V=14,547, N=100, float32=4B`):**
  - `Total params (W_in + W_out) = 2 * V * N = 2,909,400` (`11,637,600` bytes = `11.6 MB` float32).
  - `One matrix (W_in) = V * N = 1,454,700` (`5,818,800` bytes = `5.8 MB` float32).
  - `One-hot vs. dense dimension ratio (V / N) = 145.47x`.
- **Q2 (CBOW Forward/Backward + Numerical Gradient Check `eps=1e-6`):** `h = [0.45, 0.35]`, `Loss = 1.5882 -> 1.5620`, `New p(movie) = 0.2097`; `dL/dW_out[0,3] = 0.093324` (num `0.093324`), `dL/dW_in[great,0] = -0.039187` (num `-0.039187`), `max |analytic - numeric| = 1.42e-10`.
- **Q3 (Negative Sampling Cost):** Toy NS loss = `1.8686`; per-step compute reduction (`K=5, N=100`): `1,454,700` vs. `600` = **`2,424.5x`**.
- **Q4 (NLTK `movie_reviews` Noise Distribution & Subsampling):** `66,030` sentences, `1,328,107` tokens, `min_count=5 -> 14,547` vocab; `count^0.75` distribution sum = `1.000000`; subsampling (`t=1e-3`) average fraction kept = **`0.7589`**.

| Architecture (`movie_reviews`, `100`d, `epochs=20`) | Train Time (s) | `film`–`movie` (NumPy / Gensim) | `good`–`bad` Cosine (Antonym Collapse) | `actress + man - woman` Top-3 |
| --- | ---: | :---: | ---: | --- |
| Gensim CBOW (`sg=0`) | `26.79` | `0.9253` / `0.9253` | **`0.6810`** | `actor` (`0.695`), `artist` (`0.529`), `performer` (`0.516`) |
| Gensim Skip-gram (`sg=1`) | `83.04` | `0.8954` / `0.8954` | **`0.6713`** | `actor` (`0.553`), `performer` (`0.506`), `goldwyn` (`0.471`) |

*Antonym Collapse Note: Distributional context sharing places antonyms (`good`–`bad`) at high cosine (`0.6810` CBOW, `0.6713` Skip-gram), foreshadowing Track B1 Gen 2 (`StaticEmbeddingWAF`) ceiling on `allow`–`forbid` and `disclose`–`withhold`.*

## 3. Session 9 — Hierarchical Softmax, Huffman Tree, PCA SVD & Brown Corpus

- **Q1–Q4 (Softmax vs. Hierarchical Softmax vs. Negative Sampling Complexity):** `V=8`: `O(V)=8` vs. `ceil(log2 V)=3` vs. `k+1=6`, `V=10,000`: `O(V)=10,000` vs. `ceil(log2 V)=14` vs. `k+1=6`, `V=100,000`: `O(V)=100,000` vs. `ceil(log2 V)=17` vs. `k+1=6`, `V=1,000,000`: `O(V)=1,000,000` vs. `ceil(log2 V)=20` vs. `k+1=6`.
- **Q4 (Huffman Binary Tree on 8 Illustrative Counts `the=5000 .. apple=30`):** Expected path length = **`1.511` bits** vs. balanced tree **`3.000` bits** (`49.6%` routing reduction).
- **Q8 (PCA via NumPy SVD on 9 Illustrative 4D Words — `royalty`, `pets`, `vehicles`):** Variance explained = `[80.4%, 18.2%]` (**`98.6%` total** across PC1+PC2).

### Brown Corpus (`57,340` Sentences, Vocab = `14,221`, Skip-gram `100`d)

| Objective | Train Time (s) | `similarity("man", "woman")` | Top-5 Neighbors of `"government"` | `king - man + woman` Top-3 |
| --- | ---: | ---: | --- | --- |
| Hierarchical Softmax (`hs=1, negative=0`) | `7.60` | `0.7342` | `jurisdiction` (`0.702`), `federal` (`0.694`), `india` (`0.690`), `representatives` (`0.688`), `coalition` (`0.680`) | `james` (`0.488`), `harrington` (`0.476`), `greeted` (`0.474`) |
| Negative Sampling (`hs=0, negative=5`) | `5.36` | `0.7999` | `federal` (`0.885`), `union` (`0.860`), `jurisdiction` (`0.851`), `rights` (`0.850`), `india` (`0.833`) | `daughter` (`0.830`), `mary` (`0.792`), `richard` (`0.781`) |

## 4. Session 10 — Co-occurrence Matrix, Probability Ratios & Pure-NumPy GloVe

- **Q1–Q2 (`5,000 × 5,000` Symmetric `1/d`-Weighted Co-occurrence on `movie_reviews`, `window=5`):** Nonzeros = **`1,922,678`**, density = **`7.69%`**, dense `float64` = **`200.00 MB`** vs. nonzero-list `(int32, int32, float64)` = **`30.76 MB`** (**`15.4%`** of dense).
- **Q3 (Co-occurrence Probability Ratios `P(k | actor) / P(k | actress)`):** `he`: `47.72` (`0.01278` / `0.00027`), `she`: `0.06` (`0.00076` / `0.01303`), `the`: `1.37` (`0.06606` / `0.04839`), `funny`: `0.94` (`0.00067` / `0.00071`).
- **Q4–Q6 (Weighting & Gradient Checks):** Raw span = `4.55` orders vs. log span = `10.49`; **True Q5** (`X_ij=20`): `pred = 0.1000`, `f(20) = 0.2991`, `loss = 2.5078`, `dJ/dw_i[0] = -0.5196` (num `-0.5196`, `max |diff| = 3.02e-10`); **Q6 SGD** (`X_ij=8, lr=0.1`): `0.7343 -> 0.6297 -> 0.2908`.
- **Q7–Q8 (Pure-NumPy Vanilla Mini-Batch SGD GloVe `W+C`, `float64`, `V=5000, N=50, lr=0.05, batch=16384, epochs=40, seed=0`):** Trained in `145.78s` (weighted MSE **`0.2211 -> 0.0126`**, **`Weighted R2 = 0.9153`**, **`Unweighted RMSE = 0.7557`**, `corr(pred, ln X) = 0.8029`). Analogy `actress + man - woman` Top-3: GloVe = `actor` (`0.798`), `member` (`0.646`), `older` (`0.631`) | CBOW = `actor` (`0.767`), `performer` (`0.641`), `performance` (`0.594`) | Skip-gram = `actor` (`0.825`), `performer` (`0.728`), `reynolds` (`0.666`).

| Word Pair (`movie_reviews`, `50`d) | Pure-NumPy GloVe (`W+C`) | Gensim CBOW (`models["CBOW"]` — Corrected) | Gensim Skip-gram (`models["Skip-gram"]`) | Lab Manual Leaked `models[name]` Bug |
| --- | ---: | ---: | ---: | ---: |
| `good` – `bad` | `0.7476` | **`0.8377`** | `0.7853` | `0.7853` *(overwrote CBOW with SG)* |
| `good` – `boring` | `0.3248` | **`0.2082`** | `0.3359` | `0.3359` *(overwrote CBOW with SG)* |
| `film` – `movie` | `0.9357` | **`0.9407`** | `0.8889` | `0.8889` *(overwrote CBOW with SG)* |
| `actor` – `actress` | `0.8462` | **`0.7645`** | `0.7278` | `0.7278` *(overwrote CBOW with SG)* |

## Forensic Lab Audit (`Session 10.pdf`)

| Defect ID | Source Location in `Session 10.pdf` | Root-Cause Defect in Lab Manual | Lab Manual Printed Output (Buggy) | Corrected Output Verified in Our Run |
| --- | --- | --- | --- | --- |
| **Defect #1** | Solution 5 (pp. 15–16) | Solution 5's Code & Output blocks accidentally paste Solution 6 (`w_i=[0.5, -0.2], X_ij=8, lr=0.1`), contradicting Question 5 (`w_i=[0.2, 0.1], w_j=[0.3, 0.4], b_i=0.1, b_j=-0.1, X_ij=20`) and Solution 5's own Explanation. | `Loss = 0.7343 -> 0.6297` (from Q6 `X_ij=8`) | **`pred = 0.1`**, **`loss = 2.5078`**, **`dJ/dw_i[0] = -0.5196`** (`analytic == numerical` within `3.02e-10`) |
| **Defect #2** | Solution 8 (pp. 23–24) | Loop `for name, sg in [("CBOW", 0), ("Skip-gram", 1)]:` leaves `name == "Skip-gram"` in scope; print table calls `models[name].similarity(a, c)` for the CBOW column instead of `models["CBOW"].similarity(a, c)`. | CBOW column duplicated Skip-gram (`0.7853`, `0.3359`, `0.8889`, `0.7278`) | Explicit `models["CBOW"]` indexing restores true CBOW cosines (`0.8377`, `0.2082`, `0.9407`, `0.7645`) vs. Skip-gram (`0.7853`, `0.3359`, `0.8889`, `0.7278`) |
