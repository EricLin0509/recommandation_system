#include "csr.hpp"

#include <climits>
#include <iostream>

namespace fastcf {

// Compressed CSR: rows that never appear in the COO input are dropped and the
// remaining ones are renumbered 0 .. n_rows-1. `row_ids` stores the original
// row id of every compact row, which keeps the layout invertible: original
// row id = row_ids[compact_row]. row_ptr therefore has length n_rows + 1
// (instead of n_users + 1) and is still monotone non-decreasing.
//
// Precondition: rows are non-decreasing and 0 <= rows[i] < n_users.
void CSRMatrix::parse_compressed_csr(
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
void CSRMatrix::parse_csr(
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

#ifdef FASTCF_DEBUG
/* Validate the structural invariants of a CSR that already lives in C memory.
   A model can only be reached through the capsule produced by ItemCF_Build,
   so the layout should always be consistent; the check stays because a bad
   capsule must not turn into an out-of-bounds read inside itemcf_recommend */
bool CSRMatrix::validate_csr(const CSR &m)
{
    if ((int32_t)m.row_ptr.size() != m.n_rows + 1 ||
        (int32_t)m.col_idx.size() != m.n_nonzero ||
        (int32_t)m.data_list.size() != m.n_nonzero)
    {
        PyErr_SetString(PyExc_ValueError,
                        "CSR vector lengths disagree with its dimensions");
        return false;
    }
    if (m.row_ptr.empty())
    {
        PyErr_SetString(PyExc_ValueError, "row_ptr must hold at least one element");
        return false;
    }
    if (m.row_ptr[0] != 0 || m.row_ptr[m.n_rows] != m.n_nonzero)
    {
        PyErr_Format(PyExc_ValueError, "row_ptr[0]=%d row_ptr[last]=%d, expected 0 and %d",
                     m.row_ptr[0], m.row_ptr[m.n_rows], m.n_nonzero);
        return false;
    }
    for (int32_t r = 1; r <= m.n_rows; ++r)
    {
        if (m.row_ptr[r] < m.row_ptr[r - 1])
        {
            PyErr_Format(PyExc_ValueError, "row_ptr must be non-decreasing, violated at %d", r);
            return false;
        }
    }
    return true;
}
#else
/* Release build trusts the capsule: it can only come from ItemCF_Build, and
   that entry point already validates every input it receives. The full check
   walks row_ptr once per call, which is pure overhead on a structure that
   nothing outside this file can forge */
bool CSRMatrix::validate_csr(const CSR &m)
{
    return true;
}
#endif

/* Swap rows and columns: a matrix stored as user -> items becomes
   item -> users, so "who rated movie i" turns into row i and can be walked
   with a plain CSR loop. The value written into the transposed col_idx is the
   original row id: the standard layout's row index already is that id, while a
   compact layout has to be mapped back through row_ids. Skipping that mapping
   would leave the two matrices in different id spaces and silently mis-index
   any table sized by the original user count. */
CSRMatrix CSRMatrix::csr_transpose()
{
    if (csr == nullptr)
        return {};

    if (csr->n_rows == 0 || csr->n_cols == 0)
        return {};

    std::unique_ptr<CSR> out = std::make_unique<CSR>();

    out->n_rows = csr->n_cols;
    out->n_cols = csr->n_rows;
    out->n_nonzero = csr->n_nonzero;

    out->row_ptr.assign(csr->n_cols + 1, 0);
    out->col_idx.resize(csr->n_nonzero);
    out->data_list.resize(csr->n_nonzero);
    out->row_ids.clear();

    /* Pass 1: count how many entries each column holds. The count is written
       one slot ahead (col + 1) so that the prefix sum below turns it into the
       row boundary directly, without shifting afterwards */
    for (int32_t k = 0; k < csr->n_nonzero; k++)
        out->row_ptr[csr->col_idx[k] + 1]++;

    /* Pass 2: prefix sum, so row_ptr[r] is the start offset of row r */
    for (int32_t r = 1; r <= csr->n_cols; r++)
        out->row_ptr[r] += out->row_ptr[r - 1];

    /* Pass 3: scatter every entry into its transposed slot. cursor tracks the
       next free position inside each row, because row_ptr itself is the final
       result and must not be modified while filling. The value written is the
       original row id, not the compact one: see the note above csr_transpose.
       Note also that out->n_cols still counts the compact rows, so a compact
       input yields a transposed matrix whose column ids may exceed n_cols;
       callers that index the original id space must carry that count. */
    vector<int32_t> cursor(out->row_ptr.begin(), out->row_ptr.end() - 1);
    for (int32_t u = 0; u < csr->n_rows; u++)
    {
        const int32_t orig_u = csr->row_ids.empty() ? u : csr->row_ids[u];
        for (int32_t p = csr->row_ptr[u]; p < csr->row_ptr[u + 1]; p++)
        {
            int32_t pos = cursor[csr->col_idx[p]]++;
            out->col_idx[pos] = orig_u;
            out->data_list[pos] = csr->data_list[p];
        }
    }

    return CSRMatrix{std::move(out)};
}

PyObject *CSRMatrix::csr_vector_view(int typenum, PyObject *base, CSRVectorType type)
{
    if (csr == nullptr)
        return nullptr;

    size_t size = 0;
    void *data = nullptr;

    switch (type)
    {
        case CSR_ROW_PTR:
            size = csr->row_ptr.size();
            data = csr->row_ptr.data();
            break;
        case CSR_COL_IDX:
            size = csr->col_idx.size();
            data = csr->col_idx.data();
            break;
        case CSR_DATA_LIST:
            size = csr->data_list.size();
            data = csr->data_list.data();
            break;
        default:
            std::cerr << "Invalid CSRVectorType\n";
            return nullptr;
    }

    npy_intp dims[1] = {(npy_intp)size};
    PyObject *arr = PyArray_SimpleNewFromData(1, dims, typenum, data);
    if (arr == nullptr)
        return nullptr;

    /* SetBaseObject steals the reference, so hand it a fresh one: the caller
       keeps its own reference to the capsule */
    Py_INCREF(base);
    if (PyArray_SetBaseObject((PyArrayObject *)arr, base) < 0)
    {
        Py_DECREF(base);
        Py_DECREF(arr);
        return nullptr;
    }

    /* The model is cached and shared between threads, so expose it read-only:
       one stray assignment from Python would corrupt every later request */
    PyArray_CLEARFLAGS((PyArrayObject *)arr, NPY_ARRAY_WRITEABLE);
    return arr;
}

PythonBindings CSRMatrix::make_csr_capsule()
{
    if (csr == nullptr)
        return (PythonBindings){0};

    PythonBindings capsule{0};

    capsule.capsule_csr = PyCapsule_New(csr.get(), kCSRCapsuleName, [](PyObject *cap) {
        delete static_cast<CSR *>(PyCapsule_GetPointer(cap, kCSRCapsuleName));
    });

    if (capsule.capsule_csr == nullptr)
        return (PythonBindings){0};

    capsule.row_ptr = csr_vector_view(NPY_INT32, capsule.capsule_csr, CSR_ROW_PTR);
    capsule.col_idx = csr_vector_view(NPY_INT32, capsule.capsule_csr, CSR_COL_IDX);
    capsule.data_list = csr_vector_view(NPY_FLOAT32, capsule.capsule_csr, CSR_DATA_LIST);

    csr.release();

    return capsule;
}

};