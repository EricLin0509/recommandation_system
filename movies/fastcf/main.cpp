#define PY_SSIZE_T_CLEAN
/* This is the one translation unit that owns numpy's shared API table and
   calls import_array(); see the explanation in csr.hpp */
#define FASTCF_NUMPY_IMPORT
#include <Python.h>

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "csr.hpp"
#include "itemcf.hpp"
#include "python_thread.hpp"

/* Holds the numpy buffers borrowed from Python and releases them on every
   exit path, including the early returns below. */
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

/* Require a C-contiguous specified type buffer, otherwise raise TypeError */
static bool require_type(const Py_buffer &b, const char *name, const char *type)
{
    if (b.format == nullptr || b.itemsize != 4 || strncmp(b.format, type, 1) != 0)
    {
        PyErr_Format(PyExc_TypeError, "%s must be a C-contiguous %s array, but got %s array",
            name, type, b.format ? b.format : "NULL");
        return false;
    }
    return true;
}

// Python entry: build the item-item similarity model from COO triples.
//
//   ItemCF_Build(rows, cols, values, n_users, n_items, top_k, min_sim=0.0)
//       -> {"sim", "row_ptr", "col_idx", "data_list"}
//          plus {"n_rows", "n_cols", "n_nonzero"} when built with FASTCF_DEBUG
//
// rows/cols/values must be C-contiguous int32/int32/float32 numpy arrays and
// rows must be non-decreasing (sort the triples by user id beforehand).
//
// The whole pipeline lives in itemcf.cpp now; this entry only validates the
// Python arguments, drops the GIL around the kernel, and hands the result
// back as read-only numpy views.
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

    if (!require_type(guard.bufs[0], "rows", "i") ||
        !require_type(guard.bufs[1], "cols", "i") ||
        !require_type(guard.bufs[2], "values", "f"))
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

    /* Bounds and row ordering are both required by CSRMatrix::parse_csr */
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

    /* The kernel touches no Python objects, so drop the GIL and let other
       Django threads keep serving while this runs */
    fastcf::ItemCF model;
    fastcf::CSRMatrix sim;

    try {
        fastcf::PythonThread thread;
        model.build((int32_t)n, n_users, n_items, rows, cols, values);
        sim = model.similarity(top_k, min_sim);
    }
    catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    }
    catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }

    /* Read the dimensions before make_csr_capsule(): it releases ownership of
       the CSR into the capsule, after which the matrix is an empty shell.
       Only a FASTCF_DEBUG build reports them, hence the guard. */
#ifdef FASTCF_DEBUG
    const int32_t n_rows = sim.get_n_rows();
    const int32_t n_cols = sim.get_n_cols();
    const int32_t n_nonzero = sim.get_n_nonzero();
#endif

    fastcf::PythonBindings capsule = sim.make_csr_capsule();

    /* Views borrow the vectors owned by the capsule, so exposing them costs
       nothing. They serve row-oriented queries such as "neighbours of movie
       X"; ItemCF_Recommend takes the capsule itself and never looks at these */
    if (capsule.capsule_csr == nullptr || capsule.row_ptr == nullptr ||
        capsule.col_idx == nullptr || capsule.data_list == nullptr)
    {
        /* Deliberately no cleanup: csr.cpp only releases ownership after all
           three views are built, so decref'ing the capsule here would let its
           destructor and the CSRMatrix destructor delete the same CSR. This
           path is OOM-only, and leaking beats double-freeing. */
        return NULL;
    }

    /* The three views are part of the contract: similar_movies() walks them
       to answer "neighbours of movie X". Only the dimension metadata is
       optional, because len(row_ptr) - 1 already recovers n_rows */
#ifdef FASTCF_DEBUG
    return Py_BuildValue("{s:N,s:N,s:N,s:N,s:i,s:i,s:i}",
                         "sim", capsule.capsule_csr,
                         "row_ptr", capsule.row_ptr,
                         "col_idx", capsule.col_idx,
                         "data_list", capsule.data_list,
                         "n_rows", n_rows,
                         "n_cols", n_cols,
                         "n_nonzero", n_nonzero);
#else
    return Py_BuildValue("{s:N,s:N,s:N,s:N}",
                         "sim", capsule.capsule_csr,
                         "row_ptr", capsule.row_ptr,
                         "col_idx", capsule.col_idx,
                         "data_list", capsule.data_list);
#endif
}

// Python entry: recommend for a single user.
//
//   ItemCF_Recommend(sim,
//                    rated_items, rated_values, top_n, offset=3.0)
//       -> [(item_id, score), ...]  ordered from best to worst
//
// Only the user's own ratings are needed, so a request never has to ship the
// whole interaction matrix across the boundary: the model stays on the Python
// side and the per-request payload is a few hundred numbers.
static PyObject *ItemCF_Recommend(PyObject *self, PyObject *args)
{
    PyObject *sim_obj, *items_obj, *values_obj;
    int top_n = 10;
    float offset = 3.0f;

    if (!PyArg_ParseTuple(args, "OOO|if", &sim_obj, &items_obj, &values_obj,
                          &top_n, &offset))
        return NULL;

    fastcf::CSR *sim = static_cast<fastcf::CSR *>(
        PyCapsule_GetPointer(sim_obj, fastcf::kCSRCapsuleName));
    if (sim == nullptr)
    {
        PyErr_SetString(PyExc_TypeError,
                        "sim must be the capsule returned by ItemCF_Build");
        return NULL;
    }

    if (!fastcf::CSRMatrix::validate_csr(*sim))
        return NULL;

    BufferGuard guard;
    if (!guard.acquire(items_obj) || !guard.acquire(values_obj))
        return NULL;

    if (!require_type(guard.bufs[0], "rated_items", "i") ||
        !require_type(guard.bufs[1], "rated_values", "f"))
        return NULL;

    Py_ssize_t n_rated = guard.bufs[0].len / (Py_ssize_t)sizeof(int32_t);
    if (guard.bufs[1].len / (Py_ssize_t)sizeof(float) != n_rated)
    {
        PyErr_SetString(PyExc_ValueError, "rated_items and rated_values length mismatch");
        return NULL;
    }
    if (n_rated > INT32_MAX)
    {
        PyErr_SetString(PyExc_ValueError, "too many rated items");
        return NULL;
    }

    const int32_t *items = (const int32_t *)guard.bufs[0].buf;
    const float *values = (const float *)guard.bufs[1].buf;

    /* The capsule is referenced by the argument tuple, so the model cannot be
       freed while this call runs; no copy of the similarity matrix is needed */
    std::vector<std::pair<float, int32_t>> result;

    try {
        fastcf::PythonThread thread;
        result = fastcf::ItemCF::recommend(*sim, items, values,
                                           (int32_t)n_rated, top_n, offset);
    }
    catch (const std::bad_alloc &) {
        return PyErr_NoMemory();
    }
    catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }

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
    {"ItemCF_Build", ItemCF_Build, METH_VARARGS,
     "ItemCF_Build(rows, cols, values, n_users, n_items, top_k, min_sim=0.0) -> dict\n"
     "Returns {'sim', 'row_ptr', 'col_idx', 'data_list'}; the arrays are\n"
     "read-only views backed by the capsule. A FASTCF_DEBUG build also\n"
     "returns n_rows, n_cols and n_nonzero."},
    {"ItemCF_Recommend", ItemCF_Recommend, METH_VARARGS,
     "ItemCF_Recommend(sim, rated_items, rated_values, top_n, offset=3.0) "
     "-> [(item_id, score), ...]"},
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

    /* Python has no preprocessor, so publish the compile mode as a module
       constant: recommender.py reads fastcf.DEBUG to decide whether the
       extra dimension metadata it logs is available */
    PyObject *debug_flag = PyBool_FromLong(
#ifdef FASTCF_DEBUG
        1
#else
        0
#endif
    );
    if (debug_flag == nullptr || PyModule_AddObject(m, "DEBUG", debug_flag) < 0)
    {
        Py_XDECREF(debug_flag);
        Py_DECREF(m);
        return nullptr;
    }

    return m;
}