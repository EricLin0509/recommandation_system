#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

/* numpy keeps one API table per translation unit unless told otherwise, and
   import_array() only fills the table of the unit that calls it. Since
   csr.cpp now owns the PyArray_* calls, a shared table is mandatory: without
   PY_ARRAY_UNIQUE_SYMBOL the table in csr.cpp stays NULL and the first
   PyArray_SimpleNewFromData crashes. main.cpp defines FASTCF_NUMPY_IMPORT to
   be the single unit that owns the definition and runs import_array();
   every other unit sees an extern. */
#define PY_ARRAY_UNIQUE_SYMBOL fastcf_ARRAY_API
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#ifndef FASTCF_NUMPY_IMPORT
#define NO_IMPORT_ARRAY
#endif
#include <numpy/arrayobject.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace fastcf {

/* The capsule name is the contract between ItemCF_Build, which hands the
   similarity matrix to Python, and ItemCF_Recommend, which takes it back.
   inline constexpr gives the whole module a single entity; a `static const`
   here would silently copy one instance into every translation unit. */
inline constexpr char kCSRCapsuleName[] = "fastcf.CSR";

template <typename T>
using vector = std::vector<T>;

template <typename T>
using unique_ptr = std::unique_ptr<T>;

typedef enum {
    CSR_ROW_PTR,
    CSR_COL_IDX,
    CSR_DATA_LIST,
} CSRVectorType;

typedef struct {
    PyObject *capsule_csr;

    /* CSR data */
    PyObject *row_ptr;
    PyObject *col_idx;
    PyObject *data_list;
} PythonBindings;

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

class CSRMatrix {
    public:
        CSRMatrix()
        {
            csr = std::make_unique<CSR>();
        }

        CSRMatrix(unique_ptr<CSR> &&csr)
            : csr(std::move(csr)) { }

        /* csr_transpose() and ItemCF::build() hand ownership from one matrix
           to another, so moving must not fall back to the (deleted) copy path.
           The user-declared destructor below suppresses the implicit moves,
           hence they are spelled out here. */
        CSRMatrix(CSRMatrix &&) = default;
        CSRMatrix &operator=(CSRMatrix &&) = default;

        ~CSRMatrix() = default;

        int32_t get_n_rows() const { return csr->n_rows; }
        int32_t get_n_cols() const { return csr->n_cols; }
        int32_t get_n_nonzero() const { return csr->n_nonzero; }

        /* Raw access for the kernels in itemcf.cpp, which walk row_ptr,
           col_idx and data_list directly and must not pay for a copy. */
        CSR &get_csr() { return *csr; }
        const CSR &get_csr() const { return *csr; }

        void parse_compressed_csr(
                int32_t n_coo,
                int32_t n_users,
                int32_t n_movies,
                const int32_t *rows,
                const int32_t *cols,
                const float *values);

        void parse_csr(
                int32_t n_coo,
                int32_t n_users,
                int32_t n_movies,
                const int32_t *rows,
                const int32_t *cols,
                const float *values);

        /* Pure check of the CSR invariants, no instance state involved, so
           main.cpp can validate the CSR reached through the capsule without
           owning a CSRMatrix. */
        static bool validate_csr(const CSR &m);

        CSRMatrix csr_transpose();

        PythonBindings make_csr_capsule();

    private:
        unique_ptr<CSR> csr;

        PyObject *csr_vector_view(int typenum, PyObject *base, CSRVectorType type);
};

};