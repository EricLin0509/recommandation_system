#include <Python.h>

#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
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
    Py_buffer bufs[3];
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

static PyMethodDef FastCFMethods[] = {
    {"CSR_Build", CSR_Build, METH_VARARGS,
     "CSR_Build(rows, cols, values, n_users, n_movies) -> dict"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fastcfmodule = {
    PyModuleDef_HEAD_INIT,
    "fastcf",
    "CSR builder for the MovieLens recommendation system.",
    -1,
    FastCFMethods
};

PyMODINIT_FUNC PyInit_fastcf(void)
{
    return PyModule_Create(&fastcfmodule);
}
