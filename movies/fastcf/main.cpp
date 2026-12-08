#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#ifndef __maybe_unused
#define __maybe_unused [[maybe_unused]]
#endif

template <typename T>
using vector = std::vector<T>;

template <typename T>
using shared_ptr = std::shared_ptr<T>;

// Using SOA layout for CSR struct

typedef struct {
    int32_t n_rows;
    int32_t n_cols;
    int32_t n_nonzero;
    vector<int32_t> row_ptr;    // n_rows + 1
    vector<int32_t> col_idx;    // n_nonzero
    vector<float> data_list;    // n_nonzero
    // Compact row index -> original row id. Filled only by
    // parse_compressed_csr. Left empty by the standard layout, where the
    // row index already is the original row id.
    vector<int32_t> row_ids;    // n_rows
} CSR;

typedef struct BufferGuard {
    Py_buffer bufs[5];
    uint32_t got_buf = 0;

    bool acquire(PyObject *obj)
    {
        if (PyObject_GetBuffer(obj, &bufs[got_buf], PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            return false;
        got_buf++;
        return true;
    }

    ~BufferGuard()
    {
        for (uint32_t i = 0; i < got_buf; ++i)
            PyBuffer_Release(&bufs[i]);
    }

} BufferGuard;

// Compressed CSR: rows that never appear in the COO input are dropped and the
// remaining ones are renumbered 0 .. n_rows-1. `row_ids` stores the original
// row id of every compact row, which keeps the layout invertible: original
// row id = row_ids[compact_row]. row_ptr therefore has length n_rows + 1
// (instead of n_users + 1) and is still monotone non-decreasing.
//
// Precondition: rows are non-decreasing and 0 <= rows[i] < n_users.
__maybe_unused
static void parse_compressed_csr(
    CSR *csr,
    int32_t n_coo,
    int32_t n_users,
    int32_t n_movies,
    const int32_t *rows,
    const int32_t *cols,
    const float *values)
{
    /* Only reject null pointers when there is data to read; an empty input
       is legal and must still produce a valid (all-zero) row_ptr */
    if (n_coo > 0 && (rows == nullptr || cols == nullptr || values == nullptr))
        return;

    int32_t n_rows = 0;
    int32_t n_nonzero = 0;
    int32_t curr_row = INT_MIN; // sentinel: real row ids are always >= 0

    /* Number of compact rows is bounded by min(n_coo, n_users) */
    csr->row_ptr.assign((n_coo < n_users ? n_coo : n_users) + 1, 0);
    csr->row_ids.clear();
    csr->row_ids.reserve(csr->row_ptr.size() - 1);
    csr->col_idx.resize(n_coo);
    csr->data_list.resize(n_coo);

    for (int32_t i = 0; i < n_coo; i++)
    {
        /* A new original row starts here: remember its id and record where
           its data begins in the compact layout */
        if (rows[i] != curr_row)
        {
            curr_row = rows[i];
            csr->row_ids.push_back(curr_row);
            csr->row_ptr[n_rows] = n_nonzero;
            n_rows++;
        }

        /* Zero values are not stored, but the row itself is kept: a row whose
           values are all zero simply becomes a compact row of length 0 */
        if (values[i] != 0.0f)
        {
            csr->col_idx[n_nonzero] = cols[i];
            csr->data_list[n_nonzero] = values[i];
            n_nonzero++;
        }
    }

    /* Seal the last compact row, then shrink every array to its final size */
    csr->row_ptr[n_rows] = n_nonzero;
    csr->row_ptr.resize(n_rows + 1);
    csr->row_ids.resize(n_rows);
    csr->col_idx.resize(n_nonzero);
    csr->data_list.resize(n_nonzero);

    csr->n_rows = n_rows;
    csr->n_cols = n_movies;
    csr->n_nonzero = n_nonzero;
}

// Standard CSR: row_ptr has length n_users + 1 and every original row keeps
// its own slot, so an empty row is encoded as two adjacent equal values
// (i.e. its length is 0). Row index == original row id, no mapping needed.
//
// Precondition: rows are non-decreasing and 0 <= rows[i] < n_users.
static void parse_csr(
    CSR *csr,
    int32_t n_coo,
    int32_t n_users,
    int32_t n_movies,
    const int32_t *rows,
    const int32_t *cols,
    const float *values)
{
    /* Same guard as the compressed layout: empty input is still valid */
    if (n_coo > 0 && (rows == nullptr || cols == nullptr || values == nullptr))
        return;

    csr->n_rows = n_users;
    csr->n_cols = n_movies;
    csr->n_nonzero = n_coo;

    csr->row_ptr.assign(n_users + 1, 0);
    csr->row_ids.clear();
    csr->col_idx.resize(n_coo);
    csr->data_list.resize(n_coo);

    int32_t curr_row = 0;

    for (int32_t k = 0; k < n_coo; k++)
    {
        /* Advance to the row this entry belongs to; every skipped empty row
           gets length 0 because it shares its offset with the next row */
        while (curr_row < rows[k])
        {
            curr_row++;
            csr->row_ptr[curr_row] = k;
        }
        csr->col_idx[k] = cols[k];
        csr->data_list[k] = values[k];
    }

    /* Tail: every remaining trailing empty row ends at n_coo */
    while (curr_row < n_users)
    {
        curr_row++;
        csr->row_ptr[curr_row] = n_coo;
    }
}

static PyObject *to_pylist(const vector<int32_t> &v)
{
    PyObject *list = PyList_New((Py_ssize_t)v.size());
    if (list == nullptr)
        return nullptr;
    for (Py_ssize_t i = 0; i < (Py_ssize_t)v.size(); ++i)
    {
        PyObject *item = PyLong_FromLong(v[(size_t)i]);
        if (item == nullptr)
        {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, i, item);
    }
    return list;
}

static PyObject *to_pylist(const vector<float> &v)
{
    PyObject *list = PyList_New((Py_ssize_t)v.size());
    if (list == nullptr)
        return nullptr;
    for (Py_ssize_t i = 0; i < (Py_ssize_t)v.size(); ++i)
    {
        PyObject *item = PyFloat_FromDouble((double)v[(size_t)i]);
        if (item == nullptr)
        {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, i, item);
    }
    return list;
}

/* Wrap a vector into a fresh numpy array. A copy is unavoidable here because
   the vector owns its storage and numpy needs to own the returned buffer */
static PyObject *to_numpy_i32(const vector<int32_t> &v)
{
    npy_intp dims[1] = {(npy_intp)v.size()};
    PyObject *arr = PyArray_SimpleNew(1, dims, NPY_INT32);
    if (arr == nullptr)
        return nullptr;
    if (!v.empty())
        memcpy((void *)PyArray_DATA((PyArrayObject *)arr), v.data(), v.size() * sizeof(int32_t));
    return arr;
}

static PyObject *to_numpy_f32(const vector<float> &v)
{
    npy_intp dims[1] = {(npy_intp)v.size()};
    PyObject *arr = PyArray_SimpleNew(1, dims, NPY_FLOAT32);
    if (arr == nullptr)
        return nullptr;
    if (!v.empty())
        memcpy((void *)PyArray_DATA((PyArrayObject *)arr), v.data(), v.size() * sizeof(float));
    return arr;
}

/* Require a C-contiguous int32 buffer, otherwise raise TypeError */
static bool require_i32(const Py_buffer &b, const char *name)
{
    if (b.format == nullptr || b.itemsize != 4 || strncmp(b.format, "i", 1) != 0)
    {
        PyErr_Format(PyExc_TypeError, "%s must be a C-contiguous int32 array", name);
        return false;
    }
    return true;
}

/* Require a C-contiguous float32 buffer, otherwise raise TypeError */
static bool require_f32(const Py_buffer &b, const char *name)
{
    if (b.format == nullptr || b.itemsize != 4 || strncmp(b.format, "f", 1) != 0)
    {
        PyErr_Format(PyExc_TypeError, "%s must be a C-contiguous float32 array", name);
        return false;
    }
    return true;
}

/* Validate the structural invariants of a CSR handed over from Python:
   row_ptr must be monotone, start at 0 and end at the number of entries */
static bool check_csr_arrays(const Py_buffer &rp, const Py_buffer &ci, int32_t &n_rows, int32_t &n_nnz)
{
    if (rp.len % (Py_ssize_t)sizeof(int32_t) != 0 || ci.len % (Py_ssize_t)sizeof(int32_t) != 0)
    {
        PyErr_SetString(PyExc_ValueError, "array length is not a multiple of 4 bytes");
        return false;
    }
    if (rp.len < (Py_ssize_t)sizeof(int32_t))
    {
        PyErr_SetString(PyExc_ValueError, "row_ptr must hold at least one element");
        return false;
    }

    n_rows = (int32_t)(rp.len / (Py_ssize_t)sizeof(int32_t)) - 1;
    n_nnz = (int32_t)(ci.len / (Py_ssize_t)sizeof(int32_t));

    const int32_t *ptr = (const int32_t *)rp.buf;
    if (ptr[0] != 0 || ptr[n_rows] != n_nnz)
    {
        PyErr_Format(PyExc_ValueError, "row_ptr[0]=%d row_ptr[last]=%d, expected 0 and %d",
                     ptr[0], ptr[n_rows], n_nnz);
        return false;
    }
    for (int32_t r = 1; r <= n_rows; ++r)
    {
        if (ptr[r] < ptr[r - 1])
        {
            PyErr_Format(PyExc_ValueError, "row_ptr must be non-decreasing, violated at %d", r);
            return false;
        }
    }
    return true;
}

static PyObject *CSR_Build(PyObject *self, PyObject *args)
{
    PyObject *rows_obj, *cols_obj, *values_obj;
    int n_users, n_movies;

    if (!PyArg_ParseTuple(args, "OOOii", &rows_obj, &cols_obj, &values_obj, &n_users, &n_movies))
        return NULL;

    if (n_users <= 0 || n_movies <= 0)
    {
        PyErr_SetString(PyExc_ValueError, "n_users and n_movies must be positive");
        return NULL;
    }

    /* Get buffer from rows_obj, cols_obj and values_obj */
    BufferGuard guard;
    if (!guard.acquire(rows_obj) || !guard.acquire(cols_obj) || !guard.acquire(values_obj))
        return NULL;

    /* Require C-contiguous int32/int32/float32 buffers (itemsize 4 each) */
    if (!guard.bufs[0].format || !guard.bufs[1].format || !guard.bufs[2].format ||
        guard.bufs[0].itemsize != 4 || guard.bufs[1].itemsize != 4 || guard.bufs[2].itemsize != 4 ||
        strncmp(guard.bufs[0].format, "i", 1) != 0 ||
        strncmp(guard.bufs[1].format, "i", 1) != 0 ||
        strncmp(guard.bufs[2].format, "f", 1) != 0)
    {
        PyErr_SetString(PyExc_TypeError, "expect (int32, int32, float32) arrays");
        return NULL;
    }

    Py_ssize_t n = guard.bufs[0].len / (Py_ssize_t)sizeof(int32_t);

    /* All three arrays must have the same length */
    if (guard.bufs[1].len / (Py_ssize_t)sizeof(int32_t) != n ||
        guard.bufs[2].len / (Py_ssize_t)sizeof(float) != n)
    {
        PyErr_SetString(PyExc_ValueError, "array lengths mismatch");
        return NULL;
    }

    if (n > INT32_MAX)
    {
        PyErr_SetString(PyExc_ValueError, "too many records");
        return NULL;
    }

    /* Get the data from the buffer */
    int32_t *rows = (int32_t *)guard.bufs[0].buf;
    int32_t *cols = (int32_t *)guard.bufs[1].buf;
    float *values = (float *)guard.bufs[2].buf;

    /* Validate bounds and the non-decreasing row order both layouts rely on */
    for (Py_ssize_t k = 0; k < n; k++)
    {
        if (rows[k] < 0 || rows[k] >= n_users || cols[k] < 0 || cols[k] >= n_movies)
        {
            PyErr_Format(PyExc_ValueError,
                         "index out of range at %zd: (%d, %d), bounds (%d, %d)",
                         k, rows[k], cols[k], n_users, n_movies);
            return NULL;
        }
        if (k > 0 && rows[k] < rows[k - 1])
        {
            PyErr_Format(PyExc_ValueError,
                         "rows must be non-decreasing, violated at %zd: %d after %d",
                         k, rows[k], rows[k - 1]);
            return NULL;
        }
    }

    /* Build the standard layout (empty rows are kept as zero-length rows) */
    CSR csr{};
    parse_csr(&csr, (int32_t)n, n_users, n_movies, rows, cols, values);

    PyObject *row_ptr = to_pylist(csr.row_ptr);
    PyObject *col_idx = to_pylist(csr.col_idx);
    PyObject *data_list = to_pylist(csr.data_list);
    if (row_ptr == nullptr || col_idx == nullptr || data_list == nullptr)
    {
        Py_XDECREF(row_ptr);
        Py_XDECREF(col_idx);
        Py_XDECREF(data_list);
        return NULL;
    }

    return Py_BuildValue("{s:i,s:i,s:i,s:N,s:N,s:N}",
                         "n_rows", csr.n_rows,
                         "n_cols", csr.n_cols,
                         "n_nonzero", csr.n_nonzero,
                         "row_ptr", row_ptr,
                         "col_idx", col_idx,
                         "data_list", data_list);
}

// Transpose a CSR matrix in place-free fashion: out becomes the transposed
// view of in, so out->n_rows == in->n_cols and out->n_cols == in->n_rows.
// Works on both the standard and the compressed layout, because the mapping
// between rows and columns is purely structural (row_ids is not carried over).
static void csr_transpose(CSR *out, const CSR *in)
{
    if (out == nullptr || in == nullptr)
        return;

    if (in->n_rows == 0 || in->n_cols == 0)
        return;

    out->n_rows = in->n_cols;
    out->n_cols = in->n_rows;
    out->n_nonzero = in->n_nonzero;

    out->row_ptr.assign(in->n_cols + 1, 0);
    out->col_idx.resize(in->n_nonzero);
    out->data_list.resize(in->n_nonzero);
    out->row_ids.clear();

    /* Pass 1: count how many entries each column holds. The count is written
       one slot ahead (col + 1) so that the prefix sum below turns it into the
       row boundary directly, without shifting afterwards */
    for (int32_t k = 0; k < in->n_nonzero; k++)
        out->row_ptr[in->col_idx[k] + 1]++;

    /* Pass 2: prefix sum, so row_ptr[r] is the start offset of row r */
    for (int32_t r = 1; r <= in->n_cols; r++)
        out->row_ptr[r] += out->row_ptr[r - 1];

    /* Pass 3: scatter every entry into its transposed slot. cursor tracks the
       next free position inside each row, because row_ptr itself is the final
       result and must not be modified while filling */
    vector<int32_t> cursor(out->row_ptr.begin(), out->row_ptr.end() - 1);
    for (int32_t u = 0; u < in->n_rows; u++)
    {
        for (int32_t p = in->row_ptr[u]; p < in->row_ptr[u + 1]; p++)
        {
            int32_t pos = cursor[in->col_idx[p]]++;
            out->col_idx[pos] = u;
            out->data_list[pos] = in->data_list[p];
        }
    }
}

// ItemCF similarity: turn the user-item interaction matrix into a sparse
// item-item similarity matrix.
//
// Both CSR arguments describe the SAME interaction matrix from two angles:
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
// The result is written into `out` as a CSR with rows = items, cols = items,
// where every row holds at most top_k entries ordered from best to worst.
static void itemcf_similarity(CSR *out, const CSR *user_items, const CSR *item_users,
                              int32_t top_k, float min_sim)
{
    if (out == nullptr || user_items == nullptr || item_users == nullptr)
        return;

    const int32_t n_items = item_users->n_rows;
    const int32_t n_users = user_items->n_rows;
    const bool limited = top_k > 0;

    out->n_rows = n_items;
    out->n_cols = n_items;
    out->n_nonzero = 0;
    out->row_ptr.assign(n_items + 1, 0);
    out->col_idx.clear();
    out->data_list.clear();
    out->row_ids.clear();

    if (n_items <= 0 || n_users <= 0)
        return;

    out->col_idx.reserve((size_t)n_items * (size_t)(limited ? top_k : 1));
    out->data_list.reserve(out->col_idx.capacity());

    /* Precompute the IUF weight of every user once: 1 / log(1 + |N(u)|).
       |N(u)| is the number of items user u rated, i.e. the length of row u */
    vector<float> uuf(n_users, 0.0f);
    for (int32_t u = 0; u < n_users; ++u)
    {
        const int32_t deg = user_items->row_ptr[u + 1] - user_items->row_ptr[u];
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

        const int32_t deg_i = item_users->row_ptr[i + 1] - item_users->row_ptr[i];

        /* Walk every user who rated item i, then every item that user rated */
        for (int32_t p = item_users->row_ptr[i]; p < item_users->row_ptr[i + 1]; ++p)
        {
            const int32_t u = item_users->col_idx[p];
            const float w = uuf[u];
            for (int32_t q = user_items->row_ptr[u]; q < user_items->row_ptr[u + 1]; ++q)
            {
                const int32_t j = user_items->col_idx[q];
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
            const int32_t deg_j = item_users->row_ptr[t + 1] - item_users->row_ptr[t];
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
static void itemcf_recommend(vector<std::pair<float, int32_t>> &out,
                             const CSR *sim,
                             const int32_t *items, const float *ratings, int32_t n_rated,
                             int32_t top_n, float offset)
{
    out.clear();

    const int32_t n_items = sim->n_rows;
    if (n_items <= 0 || n_rated <= 0 || top_n <= 0)
        return;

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

        for (int32_t p = sim->row_ptr[i]; p < sim->row_ptr[i + 1]; ++p)
        {
            const int32_t j = sim->col_idx[p];
            if (excluded[j])
                continue;
            acc[j] += sim->data_list[p] * delta;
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
}

// Python entry: build the item-item similarity model from COO triples.
//
//   ItemCF_Build(rows, cols, values, n_users, n_items, top_k, min_sim=0.0)
//       -> {"row_ptr", "col_idx", "data_list", "n_rows", "n_cols", "n_nonzero"}
//
// rows/cols/values must be C-contiguous int32/int32/float32 numpy arrays and
// rows must be non-decreasing (sort the triples by user id beforehand).
static PyObject *ItemCF_Build(PyObject *self, PyObject *args)
{
    PyObject *rows_obj, *cols_obj, *values_obj;
    int n_users, n_items, top_k;
    float min_sim = 0.0f;

    if (!PyArg_ParseTuple(args, "OOOiii|f", &rows_obj, &cols_obj, &values_obj,
                          &n_users, &n_items, &top_k, &min_sim))
        return NULL;

    if (n_users <= 0 || n_items <= 0)
    {
        PyErr_SetString(PyExc_ValueError, "n_users and n_items must be positive");
        return NULL;
    }

    BufferGuard guard;
    if (!guard.acquire(rows_obj) || !guard.acquire(cols_obj) || !guard.acquire(values_obj))
        return NULL;

    if (!require_i32(guard.bufs[0], "rows") ||
        !require_i32(guard.bufs[1], "cols") ||
        !require_f32(guard.bufs[2], "values"))
        return NULL;

    Py_ssize_t n = guard.bufs[0].len / (Py_ssize_t)sizeof(int32_t);

    if (guard.bufs[1].len / (Py_ssize_t)sizeof(int32_t) != n ||
        guard.bufs[2].len / (Py_ssize_t)sizeof(float) != n)
    {
        PyErr_SetString(PyExc_ValueError, "array lengths mismatch");
        return NULL;
    }
    if (n > INT32_MAX)
    {
        PyErr_SetString(PyExc_ValueError, "too many records");
        return NULL;
    }

    const int32_t *rows = (const int32_t *)guard.bufs[0].buf;
    const int32_t *cols = (const int32_t *)guard.bufs[1].buf;
    const float *values = (const float *)guard.bufs[2].buf;

    /* Bounds and row ordering are both required by parse_csr */
    for (Py_ssize_t k = 0; k < n; k++)
    {
        if (rows[k] < 0 || rows[k] >= n_users || cols[k] < 0 || cols[k] >= n_items)
        {
            PyErr_Format(PyExc_ValueError,
                         "index out of range at %zd: (%d, %d), bounds (%d, %d)",
                         k, rows[k], cols[k], n_users, n_items);
            return NULL;
        }
        if (k > 0 && rows[k] < rows[k - 1])
        {
            PyErr_Format(PyExc_ValueError,
                         "rows must be non-decreasing, violated at %zd: %d after %d",
                         k, rows[k], rows[k - 1]);
            return NULL;
        }
    }

    /* The three steps below touch no Python objects, so drop the GIL and let
       other Django threads keep serving while this runs */
    CSR user_items{};
    CSR item_users{};
    CSR sim{};

    Py_BEGIN_ALLOW_THREADS
    parse_csr(&user_items, (int32_t)n, n_users, n_items, rows, cols, values);
    csr_transpose(&item_users, &user_items);
    itemcf_similarity(&sim, &user_items, &item_users, top_k, min_sim);
    Py_END_ALLOW_THREADS

    PyObject *row_ptr = to_numpy_i32(sim.row_ptr);
    PyObject *col_idx = to_numpy_i32(sim.col_idx);
    PyObject *data_list = to_numpy_f32(sim.data_list);
    if (row_ptr == nullptr || col_idx == nullptr || data_list == nullptr)
    {
        Py_XDECREF(row_ptr);
        Py_XDECREF(col_idx);
        Py_XDECREF(data_list);
        return NULL;
    }

    return Py_BuildValue("{s:i,s:i,s:i,s:N,s:N,s:N}",
                         "n_rows", sim.n_rows,
                         "n_cols", sim.n_cols,
                         "n_nonzero", sim.n_nonzero,
                         "row_ptr", row_ptr,
                         "col_idx", col_idx,
                         "data_list", data_list);
}

// Python entry: recommend for a single user.
//
//   ItemCF_Recommend(sim_row_ptr, sim_col_idx, sim_data,
//                    rated_items, rated_values, top_n, offset=3.0)
//       -> [(item_id, score), ...]  ordered from best to worst
//
// Only the user's own ratings are needed, so a request never has to ship the
// whole interaction matrix across the boundary: the model stays on the Python
// side and the per-request payload is a few hundred numbers.
static PyObject *ItemCF_Recommend(PyObject *self, PyObject *args)
{
    PyObject *rp_obj, *ci_obj, *dv_obj, *items_obj, *values_obj;
    int top_n = 10;
    float offset = 3.0f;

    if (!PyArg_ParseTuple(args, "OOOOO|if", &rp_obj, &ci_obj, &dv_obj, &items_obj, &values_obj,
                          &top_n, &offset))
        return NULL;

    BufferGuard guard;
    if (!guard.acquire(rp_obj) || !guard.acquire(ci_obj) || !guard.acquire(dv_obj) ||
        !guard.acquire(items_obj) || !guard.acquire(values_obj))
        return NULL;

    if (!require_i32(guard.bufs[0], "sim_row_ptr") ||
        !require_i32(guard.bufs[1], "sim_col_idx") ||
        !require_f32(guard.bufs[2], "sim_data") ||
        !require_i32(guard.bufs[3], "rated_items") ||
        !require_f32(guard.bufs[4], "rated_values"))
        return NULL;

    int32_t n_rows = 0, n_nnz = 0;
    if (!check_csr_arrays(guard.bufs[0], guard.bufs[1], n_rows, n_nnz))
        return NULL;

    if (guard.bufs[2].len / (Py_ssize_t)sizeof(float) != (Py_ssize_t)n_nnz)
    {
        PyErr_SetString(PyExc_ValueError, "sim_data length must equal len(sim_col_idx)");
        return NULL;
    }

    Py_ssize_t n_rated = guard.bufs[3].len / (Py_ssize_t)sizeof(int32_t);
    if (guard.bufs[4].len / (Py_ssize_t)sizeof(float) != n_rated)
    {
        PyErr_SetString(PyExc_ValueError, "rated_items and rated_values length mismatch");
        return NULL;
    }
    if (n_rated > INT32_MAX)
    {
        PyErr_SetString(PyExc_ValueError, "too many rated items");
        return NULL;
    }

    /* Rebuild a lightweight CSR view over the arrays owned by Python. The
       vectors below copy, which is cheap for an item-item model of this size */
    CSR sim{};
    sim.n_rows = n_rows;
    sim.n_cols = n_rows;
    sim.n_nonzero = n_nnz;
    {
        const int32_t *ptr = (const int32_t *)guard.bufs[0].buf;
        const int32_t *idx = (const int32_t *)guard.bufs[1].buf;
        const float *dat = (const float *)guard.bufs[2].buf;
        sim.row_ptr.assign(ptr, ptr + n_rows + 1);
        sim.col_idx.assign(idx, idx + n_nnz);
        sim.data_list.assign(dat, dat + n_nnz);
    }

    const int32_t *items = (const int32_t *)guard.bufs[3].buf;
    const float *values = (const float *)guard.bufs[4].buf;

    vector<std::pair<float, int32_t>> result;
    Py_BEGIN_ALLOW_THREADS
    itemcf_recommend(result, &sim, items, values, (int32_t)n_rated, top_n, offset);
    Py_END_ALLOW_THREADS

    PyObject *list = PyList_New((Py_ssize_t)result.size());
    if (list == nullptr)
        return NULL;
    for (Py_ssize_t i = 0; i < (Py_ssize_t)result.size(); ++i)
    {
        PyObject *item = Py_BuildValue("(if)", result[(size_t)i].second, result[(size_t)i].first);
        if (item == nullptr)
        {
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, i, item);
    }
    return list;
}

static PyMethodDef FastCFMethods[] = {
    {"CSR_Build", CSR_Build, METH_VARARGS,
     "CSR_Build(rows, cols, values, n_users, n_movies) -> dict"},
    {"ItemCF_Build", ItemCF_Build, METH_VARARGS,
     "ItemCF_Build(rows, cols, values, n_users, n_items, top_k, min_sim=0.0) -> dict"},
    {"ItemCF_Recommend", ItemCF_Recommend, METH_VARARGS,
     "ItemCF_Recommend(sim_row_ptr, sim_col_idx, sim_data, rated_items, rated_values, "
     "top_n, offset=3.0) -> [(item_id, score), ...]"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fastcfmodule = {
    PyModuleDef_HEAD_INIT,
    "fastcf",
    "CSR / ItemCF kernels for the MovieLens recommendation system.",
    -1,
    FastCFMethods
};

PyMODINIT_FUNC PyInit_fastcf(void)
{
    PyObject *m = PyModule_Create(&fastcfmodule);
    if (m == nullptr)
        return nullptr;

    /* numpy must be initialised before any PyArray_* call is made */
    import_array();
    if (PyErr_Occurred())
    {
        Py_DECREF(m);
        return nullptr;
    }

    return m;
}
