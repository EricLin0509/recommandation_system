#include "itemcf.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace fastcf {

void ItemCF::build(
    int32_t n_coo,
    int32_t n_users,
    int32_t n_items,
    const int32_t *rows,
    const int32_t *cols,
    const float *values)
{
    user_items.parse_csr(n_coo, n_users, n_items, rows, cols, values);
    item_users = user_items.csr_transpose();
}

// ItemCF similarity: turn the user-item interaction matrix into a sparse
// item-item similarity matrix.
//
// The two members describe the SAME interaction matrix from two angles:
//   user_items : rows = users, cols = items  (standard layout)
//   item_users : rows = items, cols = users  (obtained via csr_transpose)
// They must be kept consistent; only `item_users` drives the outer loop.
//
// Formula (cosine over the user sets, weighted by inverse user frequency):
//   sim(i, j) = sum_{u in U_i cap U_j} 1/log(1+|N(u)|)
//               ----------------------------------------------
//                       sqrt(|U_i| * |U_j|)
//
// The IUF weight damps users who rated thousands of items, otherwise they
// would dominate every co-occurrence count and make blockbusters look
// similar to everything.
//
// top_k <= 0 means "keep all neighbours"; min_sim filters weak edges.
// The result is a CSR with rows = items, cols = items, where every row holds
// at most top_k entries ordered from best to worst.
CSRMatrix ItemCF::similarity(int32_t top_k, float min_sim) const
{
    const CSR &ui = user_items.get_csr();
    const CSR &iu = item_users.get_csr();

    const int32_t n_items = iu.n_rows;
    const int32_t n_users = ui.n_rows;
    const bool limited = top_k > 0;

    unique_ptr<CSR> out = std::make_unique<CSR>();

    out->n_rows = n_items;
    out->n_cols = n_items;
    out->n_nonzero = 0;
    out->row_ptr.assign(n_items + 1, 0);
    out->col_idx.clear();
    out->data_list.clear();
    out->row_ids.clear();

    if (n_items <= 0 || n_users <= 0)
        return CSRMatrix{std::move(out)};

    out->col_idx.reserve((size_t)n_items * (size_t)(limited ? top_k : 1));
    out->data_list.reserve(out->col_idx.capacity());

    /* Precompute the IUF weight of every user once: 1 / log(1 + |N(u)|).
       |N(u)| is the number of items user u rated, i.e. the length of row u */
    vector<float> uuf(n_users, 0.0f);
    for (int32_t u = 0; u < n_users; ++u)
    {
        const int32_t deg = ui.row_ptr[u + 1] - ui.row_ptr[u];
        uuf[u] = 1.0f / log1pf((float)deg);
    }

    /* Dense accumulators reused across all items. `stamp` implements lazy
       clearing: a slot counts as zero unless its stamp equals the current
       item id, so we never memset the whole array n_items times */
    vector<float> acc(n_items, 0.0f);
    vector<int32_t> stamp(n_items, -1);
    vector<int32_t> touched;
    touched.reserve(n_items);

    /* Min-heap holding the best `top_k` candidates seen so far for item i */
    vector<std::pair<float, int32_t>> heap;
    heap.reserve((size_t)(limited ? top_k : 1));

    int32_t n_nnz = 0;

    for (int32_t i = 0; i < n_items; ++i)
    {
        touched.clear();
        heap.clear();

        const int32_t deg_i = iu.row_ptr[i + 1] - iu.row_ptr[i];

        /* Walk every user who rated item i, then every item that user rated */
        for (int32_t p = iu.row_ptr[i]; p < iu.row_ptr[i + 1]; ++p)
        {
            const int32_t u = iu.col_idx[p];
            const float w = uuf[u];
            for (int32_t q = ui.row_ptr[u]; q < ui.row_ptr[u + 1]; ++q)
            {
                const int32_t j = ui.col_idx[q];
                /* Skip the diagonal: an item is not its own neighbour */
                if (j == i)
                    continue;
                /* First time this item is touched for the current i:
                   reset its accumulator and remember it for the final scan */
                if (stamp[j] != i)
                {
                    stamp[j] = i;
                    acc[j] = 0.0f;
                    touched.push_back(j);
                }
                acc[j] += w;
            }
        }

        /* Normalize every touched candidate and keep the strongest top_k */
        for (int32_t t : touched)
        {
            const int32_t deg_j = iu.row_ptr[t + 1] - iu.row_ptr[t];
            if (deg_i <= 0 || deg_j <= 0)
                continue;

            const float sim = acc[t] / sqrtf((float)deg_i * (float)deg_j);
            if (sim < min_sim)
                continue;

            if (!limited || (int32_t)heap.size() < top_k)
            {
                heap.emplace_back(sim, t);
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            }
            else if (sim > heap.front().first)
            {
                /* Replace the current weakest neighbour, then restore the heap */
                std::pop_heap(heap.begin(), heap.end(), std::greater<>());
                heap.back() = std::make_pair(sim, t);
                std::push_heap(heap.begin(), heap.end(), std::greater<>());
            }
        }

        /* The heap is a min-heap (built with greater<>), so sort_heap with the
           same comparator yields a DESCENDING sequence: strongest first.
           Emit it as-is, no reversal needed */
        std::sort_heap(heap.begin(), heap.end(), std::greater<>());
        for (const auto &e : heap)
        {
            out->col_idx.push_back(e.second);
            out->data_list.push_back(e.first);
            n_nnz++;
        }
        out->row_ptr[i + 1] = n_nnz;
    }

    out->n_nonzero = n_nnz;
    return CSRMatrix{std::move(out)};
}

// Score every candidate item for one user and keep the best top_n.
//
//   score(j) = sum over items i the user rated:  sim(i, j) * (r_ui - offset)
//
// The `offset` (normally the middle of the rating scale, 3 for 1..5 stars)
// is what lets the model learn DISLIKES: a rating below the middle turns the
// contribution negative, so items similar to something the user hated get
// pushed down instead of up.
//
// Items the user already rated are excluded from the output, and only strictly
// positive scores are returned (a negative score means "do not recommend").
// Results are ordered from best to worst.
vector<std::pair<float, int32_t>> ItemCF::recommend(
    const CSR &sim,
    const int32_t *items,
    const float *ratings,
    int32_t n_rated,
    int32_t top_n,
    float offset)
{
    vector<std::pair<float, int32_t>> out;
    out.clear();

    const int32_t n_items = sim.n_rows;
    if (n_items <= 0 || n_rated <= 0 || top_n <= 0)
        return out;

    /* Dense accumulators: n_items floats plus a byte per item, both tiny for
       a catalogue in the thousands, so no hashing is needed */
    vector<float> acc(n_items, 0.0f);
    vector<int8_t> excluded(n_items, 0);

    for (int32_t k = 0; k < n_rated; ++k)
        if (items[k] >= 0 && items[k] < n_items)
            excluded[items[k]] = 1;

    /* Accumulate the weighted similarity over every rated item */
    for (int32_t k = 0; k < n_rated; ++k)
    {
        const int32_t i = items[k];
        if (i < 0 || i >= n_items)
            continue;

        const float delta = ratings[k] - offset;
        /* A neutral rating carries no preference, so it contributes nothing */
        if (delta == 0.0f)
            continue;

        for (int32_t p = sim.row_ptr[i]; p < sim.row_ptr[i + 1]; ++p)
        {
            const int32_t j = sim.col_idx[p];
            if (excluded[j])
                continue;
            acc[j] += sim.data_list[p] * delta;
        }
    }

    /* Min-heap keeps the best top_n positive scores seen so far */
    vector<std::pair<float, int32_t>> heap;
    heap.reserve((size_t)top_n);

    for (int32_t j = 0; j < n_items; ++j)
    {
        const float score = acc[j];
        if (score <= 0.0f)
            continue;

        if ((int32_t)heap.size() < top_n)
        {
            heap.emplace_back(score, j);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
        else if (score > heap.front().first)
        {
            std::pop_heap(heap.begin(), heap.end(), std::greater<>());
            heap.back() = std::make_pair(score, j);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
    }

    /* sort_heap with greater<> yields descending order: best first */
    std::sort_heap(heap.begin(), heap.end(), std::greater<>());
    out.swap(heap);
    return out;
}

};