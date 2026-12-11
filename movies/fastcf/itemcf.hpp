#pragma once

#include <cstdint>
#include <utility>

#include "csr.hpp"

namespace fastcf {

class ItemCF {
    public:
        ItemCF() = default;
        ~ItemCF() = default;

        /* Fill user_items from the COO triples and keep item_users as its
           transpose. Precondition: rows are non-decreasing and in range. */
        void build(
                int32_t n_coo,
                int32_t n_users,
                int32_t n_items,
                const int32_t *rows,
                const int32_t *cols,
                const float *values);

        /* item-item cosine similarity with IUF weighting. top_k <= 0 keeps
           every neighbour; min_sim drops weak edges. */
        CSRMatrix similarity(int32_t top_k, float min_sim) const;

        /* Score every candidate item for one user and keep the best top_n.
           Pure function of the similarity matrix, hence static. */
        static vector<std::pair<float, int32_t>> recommend(
                const CSR &sim,
                const int32_t *items,
                const float *ratings,
                int32_t n_rated,
                int32_t top_n,
                float offset);

    private:
        CSRMatrix user_items;
        CSRMatrix item_users;
};

};