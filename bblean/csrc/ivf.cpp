// Routing of queries to coarse clusters with summaries (bblean.ivf)
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.hpp"

namespace py = pybind11;

template <typename T>
using CArrayForcecast =
    py::array_t<T, py::array::c_style | py::array::forcecast>;

// Summaries are scored in blocks of this many, so that the accumulators of a
// block stay in the L1 cache while the frequencies of all query bits are added
constexpr size_t kSummaryBlockSize = 2048;

// Score of each coarse cluster, the max score of its summaries. Equivalent to
// bblean.ivf._py_calc_coarse_cluster_summary_scores.
//
// summary_bit_freqs has shape (num_bits, num_summaries), row b holds the
// frequencies of feature b (np.unpackbits order) quantized to uint8
// (255 = 1.0). Summaries of coarse cluster j are
// summary_offsets[j]:summary_offsets[j + 1]
py::array_t<double> calc_coarse_cluster_summary_scores(
    const CArrayForcecast<uint8_t>& query_fp_packed,
    const CArrayForcecast<uint8_t>& summary_bit_freqs,
    const CArrayForcecast<int64_t>& summary_sizes,
    const CArrayForcecast<float>& summary_mean_popcounts,
    const CArrayForcecast<int64_t>& summary_offsets,
    double margin_std_devs_num, double extra_margin_weight) {
    if (query_fp_packed.ndim() != 1) {
        throw std::runtime_error("query_fp_packed must be 1-dimensional");
    }
    if (summary_bit_freqs.ndim() != 2) {
        throw std::runtime_error("summary_bit_freqs must be 2-dimensional");
    }
    const size_t n_bytes = static_cast<size_t>(query_fp_packed.shape(0));
    const size_t num_summaries =
        static_cast<size_t>(summary_bit_freqs.shape(1));
    if (static_cast<size_t>(summary_bit_freqs.shape(0)) != 8 * n_bytes) {
        throw std::runtime_error(
            "summary_bit_freqs must have one row per query bit");
    }
    if (summary_sizes.ndim() != 1 || summary_mean_popcounts.ndim() != 1 ||
        static_cast<size_t>(summary_sizes.shape(0)) != num_summaries ||
        static_cast<size_t>(summary_mean_popcounts.shape(0)) !=
            num_summaries) {
        throw std::runtime_error(
            "summary_sizes and summary_mean_popcounts must have one value per"
            " summary");
    }
    if (summary_offsets.ndim() != 1 || summary_offsets.shape(0) < 1) {
        throw std::runtime_error("summary_offsets must be a non-empty 1D array");
    }
    const size_t num_coarse_clusters =
        static_cast<size_t>(summary_offsets.shape(0)) - 1;
    const int64_t* offsets = summary_offsets.data();
    if (offsets[0] != 0 ||
        offsets[num_coarse_clusters] != static_cast<int64_t>(num_summaries) ||
        !std::is_sorted(offsets, offsets + num_coarse_clusters + 1)) {
        throw std::runtime_error(
            "summary_offsets must be non-decreasing, from 0 to num_summaries");
    }

    const uint8_t* query = query_fp_packed.data();
    const uint8_t* bit_freqs = summary_bit_freqs.data();
    const int64_t* sizes = summary_sizes.data();
    const float* mean_popcounts = summary_mean_popcounts.data();

    const uint32_t query_popcount = bblean::popcount(query, n_bytes);
    // for_each_set_bit gives bit p of the little endian words, bit p % 8 of
    // byte p / 8, which is feature p ^ 7 (np.packbits uses big bit order)
    std::vector<size_t> query_features;
    query_features.reserve(query_popcount);
    bblean::for_each_set_bit(query, n_bytes, [&](int p) {
        query_features.push_back(static_cast<size_t>(p ^ 7));
    });

    std::vector<double> summary_scores(num_summaries);
    // Sums of f and of f * (255 - f) over the query features, for the
    // quantized frequencies f. Bounded by 255 * 255 / 4 * num_bits, which fits
    // in uint32 for up to ~260k bits
    std::vector<uint32_t> freq_sums(kSummaryBlockSize);
    std::vector<uint32_t> freq_var_sums(kSummaryBlockSize);
    {
        py::gil_scoped_release release;
        for (size_t start = 0; start < num_summaries;
             start += kSummaryBlockSize) {
            const size_t block_size =
                std::min(kSummaryBlockSize, num_summaries - start);
            std::fill_n(freq_sums.begin(), block_size, 0);
            std::fill_n(freq_var_sums.begin(), block_size, 0);
            for (size_t feature : query_features) {
                const uint8_t* freqs =
                    bit_freqs + feature * num_summaries + start;
                for (size_t i = 0; i < block_size; ++i) {
                    const uint32_t f = freqs[i];
                    freq_sums[i] += f;
                    freq_var_sums[i] += f * (255 - f);
                }
            }
            for (size_t i = 0; i < block_size; ++i) {
                const size_t s = start + i;
                const double intersection_mean = freq_sums[i] / 255.0;
                const double intersection_var =
                    freq_var_sums[i] / (255.0 * 255.0);
                // sqrt(2 ln n) approximates the expected max of n standard
                // normal samples, the 2 is part of that approximation
                const double log_term = std::sqrt(
                    2 * std::log(static_cast<double>(
                            std::max<int64_t>(sizes[s], 1))));
                const double margin =
                    margin_std_devs_num + extra_margin_weight * log_term;
                const double intersection =
                    std::min(intersection_mean +
                                 margin * std::sqrt(intersection_var),
                             static_cast<double>(query_popcount));
                const double union_ = query_popcount +
                                      static_cast<double>(mean_popcounts[s]) -
                                      intersection;
                summary_scores[s] = union_ > 0 ? intersection / union_ : 0.0;
            }
        }
    }

    py::array_t<double> out(num_coarse_clusters);
    double* coarse_cluster_scores = out.mutable_data();
    for (size_t j = 0; j < num_coarse_clusters; ++j) {
        double best = -std::numeric_limits<double>::infinity();
        for (int64_t s = offsets[j]; s < offsets[j + 1]; ++s) {
            best = std::max(best, summary_scores[s]);
        }
        coarse_cluster_scores[j] = best;
    }
    return out;
}

// Tanimoto similarities of n rows (of n_bytes bytes each) to the query. The
// popcount of each row and its intersection with the query are computed in the
// same pass over the row, so each row is read only once
void jt_sims_single_pass(const uint8_t* rows, size_t n, size_t n_bytes,
                         const uint8_t* query, uint32_t query_pop,
                         double* out) {
    const size_t n_words = n_bytes / 8;
    const size_t n_tail = n_bytes % 8;
    const uint64_t query_tail =
        n_tail != 0 ? bblean::load_tail(query + 8 * n_words, n_tail) : 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* r = rows + i * n_bytes;
        uint32_t intersection = 0;
        uint32_t pop = 0;
        for (size_t k = 0; k < n_words; ++k) {
            const uint64_t w = bblean::load_word(r + 8 * k);
            intersection += static_cast<uint32_t>(
                POPCOUNT_64(w & bblean::load_word(query + 8 * k)));
            pop += static_cast<uint32_t>(POPCOUNT_64(w));
        }
        if (n_tail != 0) {
            const uint64_t w = bblean::load_tail(r + 8 * n_words, n_tail);
            intersection += static_cast<uint32_t>(POPCOUNT_64(w & query_tail));
            pop += static_cast<uint32_t>(POPCOUNT_64(w));
        }
        out[i] = bblean::jt_sim(intersection, pop, query_pop);
    }
}

// Candidates (original fp indices) and their Tanimoto similarities to the query,
// over the selected coarse clusters, in the order they are selected.
// Equivalent to bblean.ivf._py_calc_query_candidates_and_sims. The fps of coarse
// cluster j are coarse_cluster_ordered_fps[offsets[j]:offsets[j + 1]], and the
// arrays may be memory-mapped (they are read in place)
py::tuple calc_query_candidates_and_sims(
    const CArrayForcecast<uint8_t>& coarse_cluster_ordered_fps,
    const CArrayForcecast<int64_t>& original_fp_idxs,
    const CArrayForcecast<int64_t>& coarse_cluster_offsets,
    const CArrayForcecast<int64_t>& selected_coarse_clusters,
    const CArrayForcecast<uint8_t>& query_fp_packed) {
    if (coarse_cluster_ordered_fps.ndim() != 2 ||
        original_fp_idxs.ndim() != 1 || coarse_cluster_offsets.ndim() != 1 ||
        selected_coarse_clusters.ndim() != 1 || query_fp_packed.ndim() != 1) {
        throw std::runtime_error(
            "coarse_cluster_ordered_fps must be 2D, the other arrays 1D");
    }
    const size_t n_bytes = static_cast<size_t>(query_fp_packed.shape(0));
    const size_t num_fps =
        static_cast<size_t>(coarse_cluster_ordered_fps.shape(0));
    if (static_cast<size_t>(coarse_cluster_ordered_fps.shape(1)) != n_bytes) {
        throw std::runtime_error(
            "Shapes should be (N, F) for the fps and (F,) for the query");
    }
    if (static_cast<size_t>(original_fp_idxs.shape(0)) != num_fps) {
        throw std::runtime_error("original_fp_idxs must have one index per fp");
    }
    if (coarse_cluster_offsets.shape(0) < 1) {
        throw std::runtime_error("coarse_cluster_offsets must not be empty");
    }
    const int64_t num_coarse_clusters = coarse_cluster_offsets.shape(0) - 1;
    const int64_t* offsets = coarse_cluster_offsets.data();
    if (offsets[0] != 0 ||
        offsets[num_coarse_clusters] != static_cast<int64_t>(num_fps) ||
        !std::is_sorted(offsets, offsets + num_coarse_clusters + 1)) {
        throw std::runtime_error(
            "coarse_cluster_offsets must be non-decreasing, from 0 to N");
    }
    const size_t num_selected =
        static_cast<size_t>(selected_coarse_clusters.shape(0));
    const int64_t* selected = selected_coarse_clusters.data();
    size_t num_candidates = 0;
    for (size_t i = 0; i < num_selected; ++i) {
        const int64_t j = selected[i];
        if (j < 0 || j >= num_coarse_clusters) {
            throw std::runtime_error("Selected coarse cluster out of range");
        }
        num_candidates += static_cast<size_t>(offsets[j + 1] - offsets[j]);
    }

    py::array_t<double> sims_out(num_candidates);
    py::array_t<int64_t> candidates_out(num_candidates);
    double* sims = sims_out.mutable_data();
    int64_t* candidates = candidates_out.mutable_data();
    const uint8_t* fps = coarse_cluster_ordered_fps.data();
    const int64_t* idxs = original_fp_idxs.data();
    const uint8_t* query = query_fp_packed.data();
    {
        py::gil_scoped_release release;
        const uint32_t query_pop = bblean::popcount(query, n_bytes);
        size_t pos = 0;
        for (size_t i = 0; i < num_selected; ++i) {
            const size_t lo = static_cast<size_t>(offsets[selected[i]]);
            const size_t n = static_cast<size_t>(offsets[selected[i] + 1]) - lo;
            jt_sims_single_pass(fps + lo * n_bytes, n, n_bytes, query, query_pop,
                                sims + pos);
            std::copy(idxs + lo, idxs + lo + n, candidates + pos);
            pos += n;
        }
    }
    return py::make_tuple(candidates_out, sims_out);
}

// Checks that offsets (1D) are non-decreasing, from 0 to total
void check_offsets(const CArrayForcecast<int64_t>& offsets, size_t total,
                   const char* name) {
    if (offsets.ndim() != 1 || offsets.shape(0) < 1) {
        throw std::runtime_error(std::string(name) +
                                 " must be a non-empty 1D array");
    }
    const int64_t* data = offsets.data();
    const size_t last = static_cast<size_t>(offsets.shape(0)) - 1;
    if (data[0] != 0 || data[last] != static_cast<int64_t>(total) ||
        !std::is_sorted(data, data + last + 1)) {
        throw std::runtime_error(std::string(name) +
                                 " must be non-decreasing, from 0 to " +
                                 std::to_string(total));
    }
}

// Same as calc_query_candidates_and_sims, for fps stored as the gaps between
// their on bits (see bblean.ivf._encode_fps_as_gaps). Equivalent to
// bblean.ivf._py_calc_query_candidates_and_sims_compact
py::tuple calc_query_candidates_and_sims_compact(
    const CArrayForcecast<uint8_t>& fp_gaps,
    const CArrayForcecast<uint16_t>& fp_gap_escapes,
    const CArrayForcecast<uint16_t>& fp_popcounts,
    const CArrayForcecast<int64_t>& fp_gap_offsets,
    const CArrayForcecast<int64_t>& fp_gap_escape_offsets,
    const CArrayForcecast<int64_t>& original_fp_idxs,
    const CArrayForcecast<int64_t>& coarse_cluster_offsets,
    const CArrayForcecast<int64_t>& selected_coarse_clusters,
    const CArrayForcecast<uint8_t>& query_fp_packed) {
    if (fp_gaps.ndim() != 1 || fp_gap_escapes.ndim() != 1 ||
        fp_popcounts.ndim() != 1 || original_fp_idxs.ndim() != 1 ||
        selected_coarse_clusters.ndim() != 1 || query_fp_packed.ndim() != 1) {
        throw std::runtime_error("All arrays must be 1D");
    }
    const size_t num_fps = static_cast<size_t>(fp_popcounts.shape(0));
    if (static_cast<size_t>(original_fp_idxs.shape(0)) != num_fps) {
        throw std::runtime_error("original_fp_idxs must have one index per fp");
    }
    check_offsets(coarse_cluster_offsets, num_fps, "coarse_cluster_offsets");
    const size_t num_coarse_clusters =
        static_cast<size_t>(coarse_cluster_offsets.shape(0)) - 1;
    check_offsets(fp_gap_offsets, static_cast<size_t>(fp_gaps.shape(0)),
                  "fp_gap_offsets");
    check_offsets(fp_gap_escape_offsets,
                  static_cast<size_t>(fp_gap_escapes.shape(0)),
                  "fp_gap_escape_offsets");
    if (static_cast<size_t>(fp_gap_offsets.shape(0)) != num_coarse_clusters + 1 ||
        static_cast<size_t>(fp_gap_escape_offsets.shape(0)) !=
            num_coarse_clusters + 1) {
        throw std::runtime_error(
            "Gap offsets must have one value per coarse cluster, plus one");
    }
    const int64_t* offsets = coarse_cluster_offsets.data();
    const size_t num_selected =
        static_cast<size_t>(selected_coarse_clusters.shape(0));
    const int64_t* selected = selected_coarse_clusters.data();
    size_t num_candidates = 0;
    for (size_t i = 0; i < num_selected; ++i) {
        const int64_t j = selected[i];
        if (j < 0 || j >= static_cast<int64_t>(num_coarse_clusters)) {
            throw std::runtime_error("Selected coarse cluster out of range");
        }
        num_candidates += static_cast<size_t>(offsets[j + 1] - offsets[j]);
    }

    // The query as one byte (0 or 1) per feature, in np.unpackbits order.
    // for_each_set_bit gives bit p of the little endian words, which is
    // feature p ^ 7 (np.packbits uses big bit order)
    const size_t n_bytes = static_cast<size_t>(query_fp_packed.shape(0));
    const size_t num_bits = 8 * n_bytes;
    std::vector<uint8_t> query_bits(num_bits, 0);
    bblean::for_each_set_bit(query_fp_packed.data(), n_bytes, [&](int p) {
        query_bits[static_cast<size_t>(p ^ 7)] = 1;
    });
    const uint32_t query_pop = bblean::popcount(query_fp_packed.data(), n_bytes);

    py::array_t<double> sims_out(num_candidates);
    py::array_t<int64_t> candidates_out(num_candidates);
    double* sims = sims_out.mutable_data();
    int64_t* candidates = candidates_out.mutable_data();
    const int64_t* idxs = original_fp_idxs.data();
    const uint16_t* popcounts = fp_popcounts.data();
    bool is_corrupt = false;
    {
        py::gil_scoped_release release;
        size_t pos = 0;
        for (size_t i = 0; i < num_selected && !is_corrupt; ++i) {
            const int64_t j = selected[i];
            const uint8_t* gap = fp_gaps.data() + fp_gap_offsets.data()[j];
            const uint8_t* gaps_end = fp_gaps.data() + fp_gap_offsets.data()[j + 1];
            const uint16_t* escape =
                fp_gap_escapes.data() + fp_gap_escape_offsets.data()[j];
            const uint16_t* escapes_end =
                fp_gap_escapes.data() + fp_gap_escape_offsets.data()[j + 1];
            const size_t lo = static_cast<size_t>(offsets[j]);
            const size_t hi = static_cast<size_t>(offsets[j + 1]);
            size_t num_gaps = 0;
            for (size_t r = lo; r < hi; ++r) {
                num_gaps += popcounts[r];
            }
            if (num_gaps != static_cast<size_t>(gaps_end - gap)) {
                is_corrupt = true;
                break;
            }
            for (size_t r = lo; r < hi; ++r) {
                uint32_t intersection = 0;
                size_t position = static_cast<size_t>(-1);
                for (uint32_t t = 0; t < popcounts[r]; ++t) {
                    uint32_t step = *gap++;
                    if (step == 0) {
                        if (escape == escapes_end) {
                            is_corrupt = true;
                            break;
                        }
                        step = *escape++;
                    }
                    position += step;
                    if (position >= num_bits) {
                        is_corrupt = true;
                        break;
                    }
                    intersection += query_bits[position];
                }
                if (is_corrupt) {
                    break;
                }
                sims[pos] = bblean::jt_sim(intersection, popcounts[r], query_pop);
                candidates[pos] = idxs[r];
                ++pos;
            }
        }
    }
    if (is_corrupt) {
        throw std::runtime_error(
            "Invalid compact fps: inconsistent gaps, or fps longer than the query");
    }
    return py::make_tuple(candidates_out, sims_out);
}

PYBIND11_MODULE(_cpp_ivf, m) {
    m.doc() = "IVF index routing";
    m.def("calc_coarse_cluster_summary_scores",
          &calc_coarse_cluster_summary_scores,
          "Score of each coarse cluster, the max score of its summaries",
          py::arg("query_fp_packed"), py::arg("summary_bit_freqs"),
          py::arg("summary_sizes"), py::arg("summary_mean_popcounts"),
          py::arg("summary_offsets"), py::arg("margin_std_devs_num"),
          py::arg("extra_margin_weight"));
    m.def("calc_query_candidates_and_sims", &calc_query_candidates_and_sims,
          "Candidates and their similarities to the query, over the selected"
          " coarse clusters",
          py::arg("coarse_cluster_ordered_fps"), py::arg("original_fp_idxs"),
          py::arg("coarse_cluster_offsets"),
          py::arg("selected_coarse_clusters"), py::arg("query_fp_packed"));
    m.def("calc_query_candidates_and_sims_compact",
          &calc_query_candidates_and_sims_compact,
          "Candidates and their similarities to the query, over the selected"
          " coarse clusters, for fps in compact format",
          py::arg("fp_gaps"), py::arg("fp_gap_escapes"), py::arg("fp_popcounts"),
          py::arg("fp_gap_offsets"), py::arg("fp_gap_escape_offsets"),
          py::arg("original_fp_idxs"), py::arg("coarse_cluster_offsets"),
          py::arg("selected_coarse_clusters"), py::arg("query_fp_packed"));
}
