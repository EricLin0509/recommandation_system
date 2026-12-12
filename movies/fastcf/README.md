# fastcf — ItemCF implemented as a hand-written CPython extension

A Python C API extension written by hand in C++, implementing ItemCF (Item-based Collaborative Filtering) on top of CSR sparse matrices.

No numpy matmul, no sklearn, no third-party math library — every sparse operation is a hand-written three-pass scan or a double-pointer traversal.

[中文文档](./README_CN.md)

---

## Table of Contents

- [1. What ItemCF Answers](#1-what-itemcf-answers)
- [2. Step One: Turning "Bought Together" Into Numbers](#2-step-one-turning-bought-together-into-numbers)
- [3. Problem One: Popular Items Swallow Everything](#3-problem-one-popular-items-swallow-everything)
- [4. That Formula Is Cosine Similarity](#4-that-formula-is-cosine-similarity)
- [5. Problem Two: Hyperactive Users Swallow Everything](#5-problem-two-hyperactive-users-swallow-everything)
- [6. The Final Similarity Formula](#6-the-final-similarity-formula)
- [7. The Recommendation Score Formula](#7-the-recommendation-score-formula)
- [8. Worked Example by Hand](#8-worked-example-by-hand)
- [9. From COO to CSR: Why This Storage Layout](#9-from-coo-to-csr-why-this-storage-layout)
- [10. Why We Must Transpose First](#10-why-we-must-transpose-first)
- [11. Code Structure](#11-code-structure)
- [12. Implementation Details](#12-implementation-details)
- [13. Verification and Measurements](#13-verification-and-measurements)
- [14. Known Pitfalls](#14-known-pitfalls)
- [15. API and Roadmap](#15-api-and-roadmap)

---

## 1. What ItemCF Answers

In one sentence: **"People who watched A usually also watched what?"**

Take a supermarket basket as an example:

```
Customer 1 bought: beer, diapers, chips
Customer 2 bought: beer, diapers
Customer 3 bought: diapers, baby formula
```

Question: someone who bought **beer** — what else might they want?

Answer: **diapers**. Because customers 1 and 2 both bought the two together.

> **Core intuition: things chosen by the same group of people are "similar" to each other.**

That is the entire idea behind ItemCF. Every formula that follows merely makes this intuition precise.

---

## 2. Step One: Turning "Bought Together" Into Numbers

Since "similar" means "chosen by the same group of people", the most direct measure is **counting how many people chose both**:

```
sim(beer, diapers)      = number of people who bought both = 2  (customers 1, 2)
sim(beer, chips)        = 1                                     (only customer 1)
sim(diapers, formula)   = 1                                     (only customer 3)
```

This count is called the **co-occurrence count**. In mathematical notation:

```
|U_i ∩ U_j|
```

- `U_i` = the set of all people who bought item i
- `∩` = intersection
- `|...|` = cardinality of the set

So `U_beer ∩ U_diapers` = people who bought both = {customer 1, customer 2}, size 2.

**This is the numerator of the similarity formula.**

---

## 3. Problem One: Popular Items Swallow Everything

Suppose the supermarket sells **bottled water** and everyone buys it:

```
sim(water, diapers) = 3   ← every customer bought water
sim(water, beer)    = 2
sim(water, formula) = 1
```

Bottled water co-occurs heavily with **everything**, purely because it sells well. But nobody would claim "water is similar to diapers" — they have nothing to do with each other.

**The problem: the co-occurrence count is an absolute number, polluted by item popularity.**

### The Fix: Divide by Popularity

Divide the co-occurrence count by the popularity of each item, turning it into a **ratio**:

```
                       co-occurrence count
sim(i, j) = ─────────────────────────────────────
            √(buyers of i × buyers of j)
```

Compare:

```
water: 3 buyers   beer: 2   diapers: 3   chips: 1   formula: 1

sim(water, diapers) = 2 / √(3×3) = 0.667   ← many buyers, ratio gets pushed down
sim(water, chips)   = 1 / √(3×1) = 0.577
sim(formula, diapers) = 1 / √(1×3) = 0.577
```

**The denominator penalises the popular side.** Water co-occurs with everything, but its base is large, so the ratio is depressed; two unpopular items with just one shared user still get a respectable ratio.

> **What normalisation does: it turns absolute counts into comparable ratios.**

---

## 4. That Formula Is Cosine Similarity

The denominator `√(buyers of i × buyers of j)` is not arbitrary — it has a clear geometric meaning.

Think of **each item as a vector**, one dimension per customer: 1 if bought, 0 if not:

```
              cust1  cust2  cust3
water    =  [   1,     1,     1  ]
diapers  =  [   1,     1,     1  ]
beer     =  [   1,     1,     0  ]
chips    =  [   1,     0,     0  ]
formula  =  [   0,     0,     1  ]
```

### Numerator = Dot Product

The dot product of two vectors (multiply position-wise, then sum):

```
water · diapers = 1×1 + 1×1 + 1×1 = 3
```

**Exactly the co-occurrence count.** Because a term only contributes 1 when the same customer has a 1 on both items (bought both).

> **Co-occurrence count = dot product of the two item vectors.**

### Denominator = Vector Length

```
|water| = √(1² + 1² + 1²) = √3
|beer|  = √(1² + 1² + 0²) = √2
```

**The squared length equals the number of 1s, which equals the number of buyers**, therefore:

```
|i| = √(buyers of i)     ← where that √|U_i| in the denominator comes from
```

### Cosine Similarity

```
             a · b
cos(a, b) = ─────────
            |a| × |b|
```

Substituting:

```
                    co-occurrence count                    co-occurrence count
cos(i, j) = ────────────────────────────────  =  ─────────────────────────────────
            √(buyers of i) × √(buyers of j)       √(buyers of i × buyers of j)
```

**Identical to the "divide by popularity" formula from section 3.**

> **ItemCF similarity is, fundamentally, "treat each item as a user vector and compute the cosine of the angle between two vectors".**

- Angle 0° (same direction) → cos = 1 → chosen by exactly the same people, **most similar**
- Angle 90° (orthogonal) → cos = 0 → no shared users at all, **completely dissimilar**

The square root comes from vector length in geometry, not from a hand-tuned hyperparameter.

---

## 5. Problem Two: Hyperactive Users Swallow Everything

A second source of pollution: **if a person has bought thousands of things, they co-occur with everything.**

In MovieLens ml-1m there is a user who rated **3428 movies** (the whole dataset has only 3952). That single user alone can make any two movies "look similar".

### The Fix: Inverse User Frequency (IUF)

The more active a user is, the less say they get:

```
            1
w(u) = ──────────────
       log(1 + |N(u)|)
```

`|N(u)|` = how many things user u has rated.

| Items rated | `w(u) = 1/log(1+n)` | Intuition |
|---|---|---|
| 2 | `1/log(3) = 0.910` | Highly selective, **very informative** |
| 10 | `1/log(11) = 0.417` | Moderate |
| 104 (ml-1m median) | `1/log(105) = 0.215` | Average |
| 3428 | `1/log(3429) = 0.123` | Watches everything, **say cut to 1/8** |

Using `log` instead of `1/n` matters because `1/n` crushes too hard (a 3428-item user would drop to 0.0003, effectively ignored). `log` is a **gentle dampening**: broad experience is acknowledged, but one vote cannot count as eight.

---

## 6. The Final Similarity Formula

Put the weight into the numerator (each shared user contributes `w(u)` rather than 1):

```
                  Σ           w(u)
           u ∈ U_i ∩ U_j
sim(i, j) = ────────────────────────
                √(|U_i| × |U_j|)
```

Read it as: **for every shared user u of i and j, add up their weight, then divide by the geometric mean of the two items' popularity.**

There is exactly one formula, not two.

---

## 7. The Recommendation Score Formula

With pairwise item similarities, how do we recommend to a user?

Suppose user B rated: Star Wars **5 stars**, Star Trek **5 stars**. Predict their interest in **Terminator**:

```
score(u, j) = Σ  sim(i, j) × (r_ui − 3)
             i ∈ items rated by user u
```

Substituting (using the similarity values from earlier):

```
Star Wars 5 stars → sim = 0.3607, contribution 0.3607 × (5−3) = +0.7214
Star Trek 5 stars → sim = 0.3607, contribution 0.3607 × (5−3) = +0.7214
─────────────────────────────────────────────────────────────────────
score = +1.4428     ← high score, should recommend
```

### Why `(r − 3)` and Not `r`

This is the most easily overlooked and **most critical** step. Look at the counterexample.

User A rated: Star Wars 5 stars, Star Trek 4 stars, **Terminator 2 stars**. Predict their interest in **Titanic**:

```
sim(Star Wars, Titanic) = 0
sim(Star Trek, Titanic) = 0
sim(Terminator, Titanic) = 0.6436

score = 0 × (5−3) + 0 × (4−3) + 0.6436 × (2−3)
      = 0 + 0 − 0.6436
      = −0.6436              ← negative, do not recommend ✓
```

With raw ratings instead:

```
score = 0 × 5 + 0 × 4 + 0.6436 × 2 = +1.287   ← positive, recommended ✗
```

What went wrong? A gave Terminator only **2 stars** (below the midpoint 3), meaning they **disliked** it. Titanic is similar to Terminator, so A will probably dislike it too. **Raw ratings propagate "I hate it" as if it were "I love it" — the sign is completely inverted.**

The meaning of `(r − 3)`:

| Rating | `r − 3` | Effect |
|---|---|---|
| 5 | +2 | Loved it → **strong positive** push toward similar items |
| 4 | +1 | Liked it → positive |
| 3 | 0 | Neutral → **no influence at all** |
| 2 | −1 | Disliked it → negative |
| 1 | −2 | Hated it → **strong negative**, do not push similar items |

**3 stars is the "zero influence" neutral point.** This lets the system learn "dislike", not just "like".

> Note: `3` is the median of the ml-1m rating scale (the middle of 1..5 stars). With a different scale, use the midpoint of that scale instead.

---

## 8. Worked Example by Hand

Using the test case from the code: 3 users, 4 movies.

```
u0 rated: movie 0, movie 1
u1 rated: movie 1, movie 2
u2 rated: movie 0, movie 1, movie 2
movie 3: no ratings
```

### Step 1: The weight of each user

```
|N(u0)| = 2  →  w(u0) = 1/log(3) = 0.910239
|N(u1)| = 2  →  w(u1) = 1/log(3) = 0.910239
|N(u2)| = 3  →  w(u2) = 1/log(4) = 0.721348
```

### Step 2: How many users rated each movie

```
|U_0| = 2  (u0, u2)      |U_2| = 2  (u1, u2)
|U_1| = 3  (u0, u1, u2)  |U_3| = 0  (nobody)
```

### Step 3: sim(movie 0, movie 1)

```
shared users = U_0 ∩ U_1 = {u0, u2}
numerator   = w(u0) + w(u2) = 0.910239 + 0.721348 = 1.631587
denominator = √(|U_0| × |U_1|) = √(2×3) = √6 = 2.449490

sim(0,1) = 1.631587 / 2.449490 = 0.666093
```

### Step 4: sim(movie 0, movie 2)

```
shared users = U_0 ∩ U_2 = {u2}
numerator   = w(u2) = 0.721348
denominator = √(2×2) = 2

sim(0,2) = 0.721348 / 2 = 0.360674
```

### Against the program output

```
row 0: (j=1, 0.666093) (j=2, 0.360674)
```

`0.666093` and `0.360674` are **identical to the hand computation** (bit-for-bit under single-precision float).

**Movie 3 never appears in the output**: `|U_3| = 0`, the denominator is zero, so it is skipped entirely — hence `row 3` is an empty row.

---

## 9. From COO to CSR: Why This Storage Layout

ml-1m has 6040 users × 3952 movies = **23.86 million cells**, but only **1 million non-zeros** (4.2%). A dense `float32` matrix would need 91 MB, more than 95% of it zeros — pure waste.

The first instinct with a sparse matrix is "store only the non-zeros". But "only the non-zeros" is merely the lower bound on memory; *how* you store them decides whether you can compute fast. Start with the most intuitive approach.

### COO First: The Most Intuitive Sparse Layout

COO (Coordinate Format) records one triple per non-zero: **(row, column, value)**.

A single line of `ratings.dat` is naturally one triple:

```
user 1, movie 1193, 5.0   →   (row=0, col=1192, value=5.0)
```

Splitting all triples by column gives three arrays of equal length:

```
rows    = [0, 0, 0, 1, 2]
cols    = [0, 2, 1, 0, 2]
values  = [5.0, 4.0, 3.0, 2.0, 5.0]
```

All three have length `nnz = 5`. Read it as "the k-th non-zero sits at row `rows[k]`, column `cols[k]`, with value `values[k]`":

```
k=0 → (0, 0) = 5.0      k=3 → (2, 0) = 2.0
k=1 → (0, 2) = 4.0      k=4 → (2, 2) = 5.0
k=2 → (1, 1) = 3.0
```

Reconstructing the matrix:

```
        col0  col1  col2
row0  [ 5.0    0    4.0 ]
row1  [  0    3.0    0  ]
row2  [ 2.0    0    5.0 ]
```

**This is exactly the format the Python entry `ItemCF_Build(rows, cols, values, n_users, n_items, top_k)` receives** — the triples Django pulls from MySQL are COO as-is.

#### Why COO Is Attractive

1. **Insertion is O(1)**: a new rating is just one value appended to each of the three arrays
2. **Best possible compression**: only `nnz` elements, zero extra indexing overhead

For the 1 million ml-1m ratings, COO is three arrays of length 1 million: `int32 × 2 + float × 1 = 12 MB`. Against the 91 MB dense matrix, that is already a 7× saving.

#### But COO Cannot Be Computed On

**Problem one: "which elements are in row r" requires a full scan.**

Elements of the same row are **not guaranteed to be contiguous** in `rows`. Finding every element of row 0 means walking from the beginning to the end:

```
for (k = 0; k < nnz; k++)
    if (rows[k] == r) ...      // 1 million comparisons to pick out 53
```

`O(nnz)` per row. ItemCF needs this for every movie, so the total cost is `O(n_items × nnz)` = 3952 × 1 million ≈ **4 billion comparisons**. Not viable.

**Problem two: poor memory locality.**

For one row, the column indices and the values live in two arrays a million elements apart. Walking a row becomes dozens of cross-array random jumps, and the CPU prefetcher cannot help at all.

### CSR: Turning "One Row" Into One Contiguous Range

CSR (Compressed Sparse Row) also stores only the non-zeros, but it additionally guarantees that **the elements of a row are contiguous inside `col_idx` / `data_list`** — `row_ptr` records each row's start, so "walk a row" degenerates into "walk a contiguous stretch of memory".

The price is that the import must know where rows switch, so `parse_csr` requires `rows` to be **monotonically non-decreasing**:

```cpp
while (curr_row < rows[k])      // a new row id appeared, fill row_ptr up to it
{
    curr_row++;
    csr->row_ptr[curr_row] = k;     // row curr_row starts at the k-th non-zero
}
```

This is also why `Rating.objects.order_by("user_id", ...)` on the Django side is not optional — the sort is what makes the COO satisfy that precondition.

### The Three Arrays

```
row_ptr  = [0, 2, 3, 3, 4]      length n_rows + 1, boundary values
col_idx  = [0, 2, 1, 4]         length nnz, the column of each non-zero
data_list= [5, 4, 3, 2]         length nnz, the value of each non-zero
```

### The Core Idea: row_ptr Holds Boundaries, Not Counts

`row_ptr` has `n_rows + 1` values, and **two adjacent values bracket one row as a half-open interval**:

```
          row_ptr[0]=0   row_ptr[1]=2   row_ptr[2]=3  row_ptr[3]=3  row_ptr[4]=4
              │               │             │            │            │
              ▼               ▼             ▼            ▼            ▼
         ┌─────────┐   ┌──────────┐   ┌────────┐   ┌────────┐
interval:│  row 0  │   │  row 1   │   │ row 2  │   │ row 3  │
         │  [0, 2) │   │  [2, 3)  │   │ [3, 3) │   │ [3, 4) │
         └─────────┘   └──────────┘   └────────┘   └────────┘
           length 2       length 1      length 0     length 1
```

**Every boundary value is shared by two neighbouring rows**: `row_ptr[1] = 2` is both the end of row 0 and the start of row 1. That is why `n_rows + 1` values suffice instead of `2 × n_rows`.

The elements of row r live in the slice `col_idx[row_ptr[r] .. row_ptr[r+1])`:

```cpp
for (int32_t p = row_ptr[r]; p < row_ptr[r + 1]; ++p)
{
    int32_t col   = col_idx[p];     // element p is in column col
    float   value = data_list[p];   // value of element p
}
```

### Why Half-Open Intervals

- Length = `end − start`, **no ±1 fiddling**
- An empty row is naturally expressed as `start == end` (e.g. row 2's `[3, 3)`), no special marker needed

### The Four Invariants

```
1. len(row_ptr) == n_rows + 1
2. row_ptr[0] == 0
3. row_ptr[-1] == n_nonzero
4. row_ptr[r] <= row_ptr[r+1]   (monotone non-decreasing → non-negative lengths)
```

If invariant 4 is violated, some row "has -3 elements" and the structure is corrupt.

### Memory Locality

Elements of the same row are **adjacent** in memory, so walking a row is one contiguous scan and the CPU prefetcher works perfectly. This is why CSR is an order of magnitude faster than COO (where row and column indices live in two separate arrays).

### Two Layouts

| | Standard CSR | Compressed CSR |
|---|---|---|
| Function | `parse_csr` | `parse_compressed_csr` |
| `row_ptr` length | `n_users + 1` | `compact rows + 1` |
| Empty rows | Expressed as length 0 via a repeated adjacent value | Kept as a compact row of length 0 |
| Rows that never appear | Kept | **Dropped**, rows renumbered |
| Row mapping | row index == original id | `row_ids[compact row] = original id` |
| Zero values | Stored as-is | Dropped |

The compressed layout stays invertible through `row_ids`:

```
original row id = row_ids[compact row index]
```

Example: `rows={0,0,1,3}`, `n_users=4`

```
standard:   row_ptr=[0,2,3,3,4]                  ← user 2 missing, appears as [3,3]
compressed: row_ptr=[0,2,3,4]  row_ids=[0,1,3]   ← user 2 dropped, only the table reveals it
```

**The cost**: in the compressed layout `n_rows != n_users`, so no loop that iterates over users may use `csr->n_rows`, and reaching a given user requires a binary search in `row_ids` first.

---

## 10. Why We Must Transpose First

The outer loop of the similarity computation asks "**who rated movie i**". But the raw data is "**which movies did user u rate**" (`user_items`, rows = users).

"Who rated movie i" is **column i** of `user_items`. CSR gives fast access to rows, never to columns.

So transpose first:

```
user_items (rows = users, cols = movies)  ──csr_transpose──▶  item_users (rows = movies, cols = users)
                                                                    ↑
                                              "who rated movie i" becomes row i, directly walkable
```

**Transposing is not an algorithmic requirement, it is a data-structure requirement.**

### The Three Passes of csr_transpose

Transposition has an unknown destination position (walking the original by row, element (r,c) must land in row c of the new matrix, but "where in that row" is not known in advance), so it cannot be done in a single pass like `parse_csr`.

```
Pass 1  count:      row_ptr[col + 1]++        ← column index = transposed row index
Pass 2  prefix sum: row_ptr[r] += row_ptr[r-1]
Pass 3  scatter:    cursor[col]++ for the slot, write col_idx = original row
```

**The `+ 1` is the key trick**: counts are written one slot ahead, so the prefix sum directly produces row-start offsets and saves a whole-array shift.

**`cursor` is mandatory**: `row_ptr` is the final result and must not be mutated while filling, so a copy serves as the write pointer.

**The value written is the original row id, not the compact one**: Pass 3 reads the source row index. In the standard layout that index already is the original id, so it can be written as is; in the compact layout it is a `0..n_rows-1` renumbering and has to be mapped back through `row_ids`:

```cpp
const int32_t orig_u = csr->row_ids.empty() ? u : csr->row_ids[u];
out->col_idx[pos] = orig_u;
```

Without the mapping the transposed `col_idx` would hold compact indices while downstream lookups index the weight table by the original user id — every entry shifts and nothing reports an error, because the two matrices would sit in different id spaces.

### Transposition "Sorts" Elements Within a Row

Pass 3 walks original row indices in **ascending** order, so after transposition each row's elements are ascending by (transposed) column index:

```
original row 2:    col_idx = [3, 1, 7]      ← out of order
transpose twice:   col_idx = [1, 3, 7]      ← ascending
```

The content and count are unchanged; only the in-row order is normalised. **This is not a bug**, and it has a benefit: an ordered `col_idx` enables binary search for "did user u rate movie i", and makes deduplication easier.

So self-checks must compare in an "order-insensitive" way (sort by `(col, data)` before comparing).

---

## 11. Code Structure

```
main.cpp
├── CSR                      sparse matrix struct (SOA layout)
├── BufferGuard              RAII guard that releases Py_buffer on error paths
├── parse_csr                COO → standard CSR
├── parse_compressed_csr     COO → compressed CSR (with row_ids)
├── to_numpy_i32             vector<int32_t> → numpy array
├── to_numpy_f32             vector<float>   → numpy array
├── require_type             buffer type checks
├── validate_csr             CSR invariant checks (used by the recommend entry)
├── csr_capsule              CSR → PyCapsule, handed to Python for safekeeping
├── csr_vector_view          CSR vector → zero-copy read-only numpy view (holds the capsule)
├── csr_transpose            three-pass transposition (maps back through row_ids for the compact layout)
├── itemcf_similarity        co-occurrence counting + cosine normalisation + top_k truncation
├── itemcf_recommend         per-user scoring + TopN truncation
├── ItemCF_Build             Python entry: build the model
└── ItemCF_Recommend         Python entry: produce recommendations
```

### How itemcf_similarity Maps to the Formula

```cpp
for (int32_t i = 0; i < n_items; ++i)                        // ① for each movie i
{
    for (int32_t p = item_users->row_ptr[i]; ...; ++p)      // ② who rated i  → U_i
    {
        int32_t u = item_users->col_idx[p];
        float w = uuf[u];                                    // ③ the weight w(u)
        for (int32_t q = user_items->row_ptr[u]; ...; ++q)   // ④ what else did u rate, j
        {
            int32_t j = user_items->col_idx[q];
            if (j == i) continue;                            // ⑤ skip the diagonal
            acc[j] += w;                                     // ⑥ numerator Σw(u)
        }
    }
    sim = acc[t] / sqrtf((float)deg_i * (float)deg_j);       // ⑦ divide by the denominator
}
```

| Code | Role in the formula |
|---|---|
| ① outer `for i` | Compute "movie i versus every other movie" |
| ② `item_users` row i | **`U_i`** = everyone who rated movie i |
| ③ `uuf[u]` | **`w(u) = 1/log(1+|N(u)|)`** |
| ④ `user_items` row u | Every movie user u rated, i.e. candidate j |
| ⑥ `acc[j] += w` | Accumulating the **numerator** `Σ w(u)` |
| ⑦ `sqrtf(deg_i * deg_j)` | The **denominator** `√(|U_i| × |U_j|)` |

### The Intersection Happens Automatically

The formula says "sum over every u in `U_i ∩ U_j`", yet the code performs **no intersection operation whatsoever**.

Because **reaching the `acc[j] += w` line already means u rated both i (outer) and j (inner)** — that "both at once" is the definition of intersection.

> **The path through the double loop is the intersection.** No explicit `U_i ∩ U_j` is needed; the traversal enumerates it.

This is also why the algorithm is fast: the intersection is folded into pointer walking.

---

## 12. Implementation Details

### 1. Lazy Clearing

The naive approach memsets `acc` to zero for every movie: `memset(acc, 0, n_items * 4)`. For 3952 movies that is 3952 full-array clears — pure waste.

Instead a `stamp` array records "which movie last touched this slot":

```cpp
if (stamp[j] != i)      // not the current movie → logically zero
{
    stamp[j] = i;       // mark it
    acc[j] = 0.0f;      // actually clear
    touched.push_back(j);   // remember it, scan only these later
}
acc[j] += w;
```

Clearing cost drops from `O(n_items)` to `O(1)`. `touched` also lets Step 2 iterate only the candidates that were actually hit (usually a few hundred) instead of all 3952.

### 2. A Dense Accumulator Instead of a Map

`acc` is `float[3952]` (15.8 KB) rather than `std::map`. Each movie may have over a thousand candidate j, and a map would allocate a node and do a tree lookup on every insertion; a dense array is one random access, and 15.8 KB fits comfortably in L2 cache.

> **A sparse data structure is a pessimisation when the candidate set nearly covers the universe** — a counterintuitive but common conclusion in sparse computing.

### 3. Min-Heap for top_k

```cpp
if (!limited || (int32_t)heap.size() < top_k)
    heap.emplace_back(sim, t);
else if (sim > heap.front().first)    // better than the current weakest?
{
    std::pop_heap(heap.begin(), heap.end(), std::greater<>());
    heap.back() = std::make_pair(sim, t);
    std::push_heap(heap.begin(), heap.end(), std::greater<>());
}
```

A **min-heap**: the top is "the worst entry currently in top_k", so a new candidate needs one comparison against the top to decide whether it gets in. Complexity `O(m log k)`, which is essentially `O(m)` at `k=50`.

"Collect everything then sort" would mean 3952 movies × 2861 candidates on average = 11.3 million comparisons to sort, noticeably slower.

### 4. Boundary Protection

```cpp
const int32_t deg_i = item_users->row_ptr[i + 1] - item_users->row_ptr[i];
...
if (deg_i <= 0 || deg_j <= 0)
    continue;       // denominator zero → skip, avoid NaN
```

In ml-1m, 246 movies have not a single record in `ratings.dat` (max `movie_id` is 3952, but only 3706 actually have ratings). Without this guard the code would compute `0/0 = NaN`.

---

## 13. Verification and Measurements

### Hand-Crafted Case (3 users / 4 movies)

```
u0:{0,1}  u1:{1,2}  u2:{0,1,2}

similarity:
  row 0: (j=1, 0.666093) (j=2, 0.360674)
  row 1: (j=2, 0.666093) (j=0, 0.666093)
  row 2: (j=1, 0.666093) (j=0, 0.360674)
  row 3: (empty, because movie 3 has no ratings)
```

Matches the hand computation in section 8.

### 800 Randomised Cross-Checks

Against an independently written naive implementation (dense bool matrix plus explicit loops):

```
numeric mismatches     = 0
symmetry violations    = 0     (sim(i,j) == sim(j,i))
structural violations  = 0     (row_ptr monotone, no self loops, no negatives, rows descending)
```

### 3000 Cross-Checks of csr_transpose

```
element-wise (r,c) → (c,r) all correct
transpose twice == original (ignoring in-row order)
```

### Full Real ml-1m (6040 users / 3952 movies / 1,000,209 ratings)

| | top_k = 0 (keep all) | top_k = 50 |
|---|---|---|
| **Time** | 1279 ms | **358 ms** |
| Similarity nnz | 11,309,948 | 185,018 |
| Memory | 86.3 MB | **1.4 MB** |
| Mean neighbours | 2861.8 | 46.8 |
| Max neighbours | 3659 | 50 |

`top_k=50` uses only 1.4 MB, **60× less memory** than keeping everything, while the top-5 results are **identical** (`movie 0` gives `3113, 1264, 587, 33, 2354` in both cases) — the truncation only cuts the weak long tail, not a single strong edge.

**358 ms is perfectly acceptable**: it is computed once at service start and then cached; a single recommendation request is a pure lookup.

### Data Distribution (Justifying the 246 Empty Rows)

```
Rating-count quantiles: p10 = 2, p50 = 104, p90 = 700, max = 3428
Movies with no ratings = 246, movies with exactly 1 rating = 114
Movies with 0 neighbours after ItemCF = 246   ← exactly matches the unrated count
```

---

## 14. Known Pitfalls

### 1. `sort_heap` Points the Opposite Way From Intuition

```cpp
std::push_heap(..., std::greater<>());   // builds a min-heap, smallest on top
std::sort_heap(..., std::greater<>());   // produces descending order, largest first
```

The first version was written as:

```cpp
std::sort_heap(heap.begin(), heap.end(), std::greater<>());
for (auto it = heap.rbegin(); it != heap.rend(); ++it)   // ✗ pointless reversal
```

which flipped the output to ascending. Measurement confirms `sort_heap(greater)` already yields descending order (`0.90 0.66 0.36`), so the extra `rbegin` was wrong.

> `push_heap` with `greater` builds a min-heap, but `sort_heap` with `greater` sorts descending — the two "sense of direction" are opposite.

### 2. `-Wall -Werror` Breaks Unregistered static Functions

```
error: 'void csr_transpose(CSR*, const CSR*)' defined but not used
cc1plus: all warnings being treated as errors
```

Fix: add `__maybe_unused` (same as `parse_compressed_csr`).

### 3. numpy's `.data()` Is `nullptr` for Empty Input

```cpp
// ✗ wrong: empty input treated as invalid input
if (rows == nullptr || cols == nullptr || values == nullptr)
    return;
```

An empty numpy array has `.data()` equal to `nullptr`, which makes `parse_csr` return immediately on 0 records and leaves `row_ptr` empty. A 4×5 all-zero matrix should have `row_ptr = [0,0,0,0,0]`.

```cpp
// ✓ right: reject null pointers only when there is data
if (n_coo > 0 && (rows == nullptr || cols == nullptr || values == nullptr))
    return;
```

### 4. `PyBUF_WRITEABLE` Does Not Include `PyBUF_FORMAT`

Requesting a buffer with `PyBUF_WRITEABLE` leaves `buf.format` as `NULL`, and `strncmp(format, "i", 1)` segfaults immediately.

Use `PyBUF_C_CONTIGUOUS | PyBUF_FORMAT` instead.

### 5. ml-1m Ids Are 1-Based

In `ratings.dat` users are `1..6040` and movies are `1..3952`. They must be decremented before feeding `ItemCF_Build`, otherwise the bounds check rejects them.

### 6. Compressed CSR Transposition Must Map Back to the Original Row Id

Transposition writes the "original row index" into `col_idx`. In the standard layout the row index already is the original id, so it can be used directly; in the compact layout it is a `0..n_rows-1` renumbering and must go through `row_ids`:

```cpp
// ✗ wrong: writes the compact row index
out->col_idx[pos] = u;

// ✓ right: map back in the compact layout, use the index as is in the standard one
const int32_t orig_u = csr->row_ids.empty() ? u : csr->row_ids[u];
out->col_idx[pos] = orig_u;
```

This hole was introduced by the compact layout itself: only `parse_compressed_csr` fills `row_ids`, so a transpose that ignores it turns `item_users`' `col_idx` into compact indices while the weight table `uuf` is still indexed by original user id — both sides shift and nothing reports an error.

**The current implementation performs this mapping** (Pass 3 of `csr_transpose`). One dimension detail remains unfixed: after transposition `out->n_cols` equals the input's compact row count, while `col_idx` holds original ids that may exceed it. Both agree as long as only the standard layout is used; before exposing `layout="compressed"`, `CSR` needs to remember the original row count.

---

## 15. API and Roadmap

### Implemented

| Function | Description |
|---|---|
| `parse_csr` | COO → standard CSR |
| `parse_compressed_csr` | COO → compressed CSR (with `row_ids`) |
| `csr_transpose` | Three-pass transposition (maps back through `row_ids` for the compact layout) |
| `itemcf_similarity` | Similarity computation |
| `itemcf_recommend` | Per-user scoring and TopN truncation |
| `ItemCF_Build(rows, cols, values, n_users, n_items, top_k, min_sim=0.0)` | Python entry, one call for COO → CSR → transpose → similarity; returns `{sim, row_ptr, col_idx, data_list}`, where the three arrays are read-only views of the memory owned by the capsule; a `FASTCF_DEBUG` build also returns `n_rows`, `n_cols` and `n_nonzero` |
| `ItemCF_Recommend(sim, rated_items, rated_values, top_n=10, offset=3.0)` | Python entry, takes the capsule returned by `ItemCF_Build` as its first argument; returns `[(item_id, score), ...]` |
| `movies/recommender.py` | DB → CSR → similarity → recommendation bridge with an in-process cache |
| Home page "Recommended for you" / detail page "Related movies" | Fall back to top-rated or same-genre popular on cold start |

### The Division of Labour Between the Two Entries

```python
# offline: build once, reuse for a long time
model = fastcf.ItemCF_Build(rows, cols, values, n_users, n_items, top_k=50)

# online: each request sends only this user's own ratings
recs = fastcf.ItemCF_Recommend(
    model["sim"],
    user_items, user_values, top_n=10, offset=3.0,
)
```

`ItemCF_Build` keeps the whole similarity matrix on the C heap and hands Python a `PyCapsule` to hold on to. It also returns three numpy arrays that are **read-only views of that same memory**: `PyArray_SetBaseObject` makes each array own a reference to the capsule, so the transfer is zero-copy and the arrays can never dangle once the capsule would be freed. `ItemCF_Recommend` then needs only the capsule plus a user's few dozen ratings — **it does not even take the three arrays**.

This is what "keep the model in C, shrink the request" means: the ml-1m similarity matrix has 185k edges, and passing a single capsule pointer across the boundary beats shipping three numpy arrays.

Both calls run inside `Py_BEGIN_ALLOW_THREADS`, so Django's threads are not blocked by the 358 ms similarity computation.

### Not Yet Implemented

| Function | Description |
|---|---|
| `ItemCF_Build(..., layout="compressed")` | Expose the compressed CSR and `row_ids` for comparing the two layouts |

> `parse_compressed_csr` is already implemented and cross-checked; it simply is not exposed as a Python entry yet. With the current design, a keyword argument on `ItemCF_Build` is cheaper than growing a whole `CSR_Build*` family.

### Building

```bash
cd movies/fastcf

# release
python3 setup.py build_ext --inplace

# debug: keeps the CSR invariant checks, exposes the dimension metadata,
# and uses -Og so gdb can step through the code
FASTCF_DEBUG=1 python3 setup.py build_ext --inplace --force
```

`setup.py` reads the `FASTCF_DEBUG` environment variable and switches the build, and both builds export the same API:

| Build | Macro | Flags | `validate_csr` | Keys from `ItemCF_Build` | `fastcf.DEBUG` |
|---|---|---|---|---|---|
| Release | — | `-O3 -Werror` | empty stub, `return true` | 4 | `False` |
| Debug | `FASTCF_DEBUG=1` | `-Og -g3` | full validation | 7 | `True` |

Two things worth noting:

- **Python has no preprocessor**, so `PyInit_fastcf` publishes the mode as the module constant `fastcf.DEBUG`. `recommender.py` branches on it at runtime (it only adds one log line about the matrix size) instead of trying to detect the mode by making the import fail.
- **Switching modes requires `--force`**: setuptools decides whether to rebuild from source timestamps, so flipping only the environment variable without touching any source leaves the old `.so` in place. `--force` is what actually produces the matching binary.

Release flags: `-O3 -Werror -std=c++17 -Wall -fno-strict-aliasing`, with the include path supplied by `numpy.get_include()`

Possible additions later: `-fopenmp` (parallelise the similarity outer loop over movies), `-march=native` (enable AVX2/FMA auto-vectorisation)

### Notes on Integrating With Django

1. **Decrement by 1**: ml-1m is 1-based
2. **Caching is mandatory**: rebuilding the CSR and computing similarity takes seconds, so it cannot run per request; Django's default local-memory cache is not shared across processes, so a module-level singleton or an on-disk dump is advisable
3. **Release the GIL**: holding it for 358 ms would stall the entire Django process
4. **Call `recommender.invalidate()` after writing ratings**: the model is a snapshot and will not notice that the rating table changed
</content>