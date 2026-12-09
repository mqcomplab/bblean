// Routing of queries to coarse clusters with summaries, search of the coarse
// clusters, and writing of the index files (bblean.ivf)
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "kernels.hpp"

namespace py = pybind11;
namespace fs = std::filesystem;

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

// Each worker thread processes this many coarse clusters per batch (on
// average), the outputs of a batch are written once all of them are processed
constexpr size_t kCoarseClustersPerThreadInBatch = 4;

// Room is reserved in the headers of streamed .npy files for this many rows,
// same as bblean.utils._NpyStreamWriter
constexpr uint64_t kNpyMaxRows = 10000000000000000000ULL;

template <typename T>
const char* npy_descr();
template <>
const char* npy_descr<uint8_t>() {
    return "|u1";
}
template <>
const char* npy_descr<uint16_t>() {
    return "<u2";
}
template <>
const char* npy_descr<int64_t>() {
    return "<i8";
}
template <>
const char* npy_descr<float>() {
    return "<f4";
}

// Header dict of a .npy file of a C-ordered array
std::string npy_header_dict(const char* descr,
                            const std::vector<uint64_t>& shape) {
    std::string shape_str = "(" + std::to_string(shape[0]);
    for (size_t i = 1; i < shape.size(); ++i) {
        shape_str += ", " + std::to_string(shape[i]);
    }
    shape_str += shape.size() == 1 ? ",)" : ")";
    return std::string("{'descr': '") + descr +
           "', 'fortran_order': False, 'shape': " + shape_str + ", }";
}

// Length of a header (a multiple of 64 bytes) with room for header_dict
size_t npy_header_len(const std::string& header_dict) {
    return 64 * ((header_dict.size() + 11 + 63) / 64);
}

// NPY format 1.0 header: magic string, version, little endian uint16 length of
// the rest, header_dict padded with spaces to header_len, newline
std::string npy_header(const std::string& header_dict, size_t header_len) {
    const size_t rest_len = header_len - 10;
    std::string header = "\x93NUMPY";
    header += '\x01';
    header += '\x00';
    header += static_cast<char>(rest_len & 0xff);
    header += static_cast<char>(rest_len >> 8);
    header += header_dict;
    header.append(rest_len - 1 - header_dict.size(), ' ');
    header += '\n';
    return header;
}

// Writes a .npy file chunk by chunk, without knowing its length beforehand.
// Same as bblean.utils._NpyStreamWriter: the header is written with room for
// any number of rows, and rewritten with the actual shape on close(). Chunks
// are concatenated along the first axis, row_shape is the shape of each row
// (empty for 1D arrays)
template <typename T>
class NpyStreamWriter {
   public:
    explicit NpyStreamWriter(const fs::path& path,
                             std::vector<uint64_t> row_shape = {})
        : path_(path), row_shape_(std::move(row_shape)) {
        for (uint64_t dim : row_shape_) {
            row_size_ *= dim;
        }
        header_len_ = npy_header_len(header_dict(kNpyMaxRows));
        file_.open(path_, std::ios::binary);
        file_ << npy_header(header_dict(0), header_len_);
        check();
    }

    uint64_t num_values() const { return num_values_; }

    void write(const std::vector<T>& values) {
        file_.write(reinterpret_cast<const char*>(values.data()),
                    static_cast<std::streamsize>(values.size() * sizeof(T)));
        check();
        num_values_ += values.size();
    }

    void close() {
        if (num_values_ % row_size_ != 0) {
            throw std::runtime_error("Incomplete row written to " +
                                     path_.string());
        }
        file_.seekp(0);
        file_ << npy_header(header_dict(num_values_ / row_size_), header_len_);
        file_.close();
        check();
    }

   private:
    std::string header_dict(uint64_t num_rows) const {
        std::vector<uint64_t> shape{num_rows};
        shape.insert(shape.end(), row_shape_.begin(), row_shape_.end());
        return npy_header_dict(npy_descr<T>(), shape);
    }

    void check() const {
        if (!file_) {
            throw std::runtime_error("Failed to write " + path_.string());
        }
    }

    fs::path path_;
    std::vector<uint64_t> row_shape_;
    uint64_t row_size_ = 1;
    uint64_t num_values_ = 0;
    size_t header_len_;
    std::ofstream file_;
};

// Writes the .npy file of the (num_bits, num_summaries) uint8 summary bit
// frequencies, one block of consecutive summaries (columns) at a time
class SummaryBitFreqsWriter {
   public:
    SummaryBitFreqsWriter(const fs::path& path, uint64_t num_bits,
                          uint64_t num_summaries)
        : path_(path), num_bits_(num_bits), num_summaries_(num_summaries) {
        const std::string header_dict =
            npy_header_dict("|u1", {num_bits, num_summaries});
        header_len_ = npy_header_len(header_dict);
        file_.open(path_, std::ios::binary);
        file_ << npy_header(header_dict, header_len_);
        if (num_bits * num_summaries != 0) {
            file_.seekp(static_cast<std::streamoff>(
                header_len_ + num_bits * num_summaries - 1));
            file_.put('\0');
        }
        check();
    }

    // block holds the frequencies of summaries first:first + block_size, with
    // shape (num_bits, block_size)
    void write(const std::vector<uint8_t>& block, uint64_t first,
               uint64_t block_size) {
        for (uint64_t b = 0; b < num_bits_; ++b) {
            file_.seekp(static_cast<std::streamoff>(
                header_len_ + b * num_summaries_ + first));
            file_.write(reinterpret_cast<const char*>(block.data()) +
                            b * block_size,
                        static_cast<std::streamsize>(block_size));
        }
        check();
    }

    void close() {
        file_.close();
        check();
    }

   private:
    void check() const {
        if (!file_) {
            throw std::runtime_error("Failed to write " + path_.string());
        }
    }

    fs::path path_;
    uint64_t num_bits_;
    uint64_t num_summaries_;
    size_t header_len_;
    std::ofstream file_;
};

template <typename T>
void write_npy(const fs::path& path, const std::vector<T>& values) {
    NpyStreamWriter<T> writer(path);
    writer.write(values);
    writer.close();
}

// How the index files of the coarse clusters are built, see
// write_coarse_cluster_files
struct CoarseClusterFilesConfig {
    size_t n_bytes;
    bool compact_index;
    bool central_is_medoid;
    size_t summaries_per_coarse_cluster;
    size_t fps_per_fine_summary;
    size_t summary_sample_size_factor;
    size_t summary_num_passes;
};

bool uses_summaries(const CoarseClusterFilesConfig& config) {
    return config.summaries_per_coarse_cluster != 0 ||
           config.fps_per_fine_summary != 0;
}

// Number of summaries of a unit with unit_size fps. Equivalent to
// bblean.ivf._num_unit_summaries
size_t num_unit_summaries(size_t unit_size,
                          const CoarseClusterFilesConfig& config) {
    if (config.fps_per_fine_summary != 0) {
        return (unit_size + config.fps_per_fine_summary - 1) /
               config.fps_per_fine_summary;
    }
    return std::min(unit_size, config.summaries_per_coarse_cluster);
}

// Index data of one coarse cluster. Only the fields used by the config are
// filled
struct CoarseClusterData {
    std::vector<uint8_t> fps;
    std::vector<uint8_t> gaps;
    std::vector<uint16_t> gap_escapes;
    std::vector<uint16_t> popcounts;
    std::vector<uint8_t> central;
    // Shape (num_bits, num_summaries)
    std::vector<uint8_t> summary_bit_freqs;
    std::vector<int64_t> summary_sizes;
    std::vector<float> summary_mean_popcounts;
};

// Encodes the n fps as the gaps between their on bits. Equivalent to
// bblean.ivf._encode_fps_as_gaps
void encode_fps_as_gaps(const uint8_t* fps, size_t n, size_t n_bytes,
                        CoarseClusterData& data) {
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* row = fps + i * n_bytes;
        int64_t prev_position = -1;
        uint16_t popcount = 0;
        for (size_t k = 0; k < n_bytes; ++k) {
            if (row[k] == 0) {
                continue;
            }
            // np.unpackbits order, the highest bit of a byte comes first
            for (int b = 7; b >= 0; --b) {
                if (((row[k] >> b) & 1) == 0) {
                    continue;
                }
                const int64_t position = static_cast<int64_t>(8 * k) + 7 - b;
                const int64_t gap = position - prev_position;
                prev_position = position;
                ++popcount;
                if (gap > std::numeric_limits<uint8_t>::max()) {
                    data.gaps.push_back(0);
                    data.gap_escapes.push_back(static_cast<uint16_t>(gap));
                } else {
                    data.gaps.push_back(static_cast<uint8_t>(gap));
                }
            }
        }
        data.popcounts.push_back(popcount);
    }
}

// Counts of the bits of the fps of each label, with shape
// (num_labels, 8 * n_bytes), and number of fps of each label. Bits are indexed
// by their position p in bblean::for_each_set_bit
std::pair<std::vector<uint64_t>, std::vector<int64_t>> label_bit_counts(
    const uint8_t* fps, size_t n, size_t n_bytes, const int64_t* labels,
    size_t num_labels) {
    const size_t num_bits = 8 * n_bytes;
    std::vector<uint64_t> counts(num_labels * num_bits, 0);
    std::vector<int64_t> sizes(num_labels, 0);
    for (size_t i = 0; i < n; ++i) {
        uint64_t* label_counts = counts.data() + labels[i] * num_bits;
        bblean::for_each_set_bit(fps + i * n_bytes, n_bytes,
                                 [&](int p) { ++label_counts[p]; });
        ++sizes[labels[i]];
    }
    return {counts, sizes};
}

// Packed majority vote centroid of n fps, from the counts of their bits
// (indexed as in label_bit_counts). Equivalent to
// bblean.similarity.centroid_from_sum
std::vector<uint8_t> centroid_from_counts(const uint64_t* counts, int64_t n,
                                          size_t n_bytes) {
    std::vector<uint8_t> centroid(n_bytes, 0);
    for (size_t p = 0; p < 8 * n_bytes; ++p) {
        if (bblean::centroid_value(counts[p], n) != 0) {
            centroid[p >> 3] |= static_cast<uint8_t>(1 << (p & 7));
        }
    }
    return centroid;
}

// Packed iSIM medoid of n fps. Equivalent to bblean.similarity.jt_isim_medoid
std::vector<uint8_t> isim_medoid(const uint8_t* fps, size_t n,
                                 size_t n_bytes) {
    if (n == 0) {
        throw std::invalid_argument("Size of fingerprints set must be > 0");
    }
    size_t medoid_idx = 0;
    if (n >= 3) {
        const std::vector<int64_t> labels(n, 0);
        const std::vector<uint64_t> counts =
            label_bit_counts(fps, n, n_bytes, labels.data(), 1).first;
        uint64_t sum_kq = 0;
        uint64_t sum_kqsq = 0;
        for (uint64_t count : counts) {
            sum_kq += count;
            sum_kqsq += count * count;
        }
        // The complementary iSIM of fp i is the iSIM of the counts without the
        // bits of fp i, sum((c - b)^2) = sum(c^2) - 2 * sum(c * b) + sum(b)
        double min_compl_isim = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) {
            uint64_t pop = 0;
            uint64_t counts_dot_bits = 0;
            bblean::for_each_set_bit(fps + i * n_bytes, n_bytes, [&](int p) {
                ++pop;
                counts_dot_bits += counts[p];
            });
            const double compl_isim =
                bblean::isim(sum_kq - pop, sum_kqsq - 2 * counts_dot_bits + pop,
                             static_cast<int64_t>(n) - 1);
            if (compl_isim < min_compl_isim) {
                min_compl_isim = compl_isim;
                medoid_idx = i;
            }
        }
    }
    const uint8_t* medoid = fps + medoid_idx * n_bytes;
    return std::vector<uint8_t>(medoid, medoid + n_bytes);
}

// Label of the summary of each of the n fps. Equivalent to
// bblean.ivf._split_into_summaries
std::vector<int64_t> split_into_summaries(const uint8_t* fps, size_t n,
                                          size_t n_bytes, size_t num_summaries,
                                          size_t sample_size_factor,
                                          size_t num_passes) {
    std::vector<int64_t> labels(n, 0);
    if (num_summaries == 1) {
        return labels;
    }
    const size_t sample_size = std::min(n, num_summaries * sample_size_factor);
    const size_t sample_stride = std::max<size_t>(1, n / sample_size);
    std::vector<uint8_t> sample(sample_size * n_bytes);
    for (size_t i = 0; i < sample_size; ++i) {
        std::memcpy(sample.data() + i * n_bytes,
                    fps + i * sample_stride * n_bytes, n_bytes);
    }
    std::vector<uint32_t> sample_pops(sample_size);
    bblean::popcounts(sample.data(), sample_size, n_bytes, sample_pops.data());

    // Farthest-first selection of the initial centers over the sample
    std::vector<uint8_t> centers(num_summaries * n_bytes);
    std::memcpy(centers.data(), fps, n_bytes);
    std::vector<double> nearest_sims(sample_size, -1.0);
    std::vector<double> sims(n);
    for (size_t c = 1; c < num_summaries; ++c) {
        bblean::jt_sims(sample.data(), sample_pops.data(), sample_size, n_bytes,
                        centers.data() + (c - 1) * n_bytes, sims.data());
        for (size_t i = 0; i < sample_size; ++i) {
            nearest_sims[i] = std::max(nearest_sims[i], sims[i]);
        }
        const size_t farthest =
            bblean::first_min_idx(nearest_sims.data(), sample_size);
        std::memcpy(centers.data() + c * n_bytes,
                    sample.data() + farthest * n_bytes, n_bytes);
    }

    // Passes of assignment and majority vote center update
    std::vector<uint32_t> pops(n);
    bblean::popcounts(fps, n, n_bytes, pops.data());
    std::vector<double> best_sims(n);
    for (size_t pass = 0; pass < num_passes; ++pass) {
        std::fill(best_sims.begin(), best_sims.end(), -1.0);
        for (size_t c = 0; c < num_summaries; ++c) {
            bblean::jt_sims(fps, pops.data(), n, n_bytes,
                            centers.data() + c * n_bytes, sims.data());
            for (size_t i = 0; i < n; ++i) {
                if (sims[i] > best_sims[i]) {
                    labels[i] = static_cast<int64_t>(c);
                    best_sims[i] = sims[i];
                }
            }
        }
        const auto [counts, sizes] =
            label_bit_counts(fps, n, n_bytes, labels.data(), num_summaries);
        for (size_t c = 0; c < num_summaries; ++c) {
            if (sizes[c] != 0) {
                const std::vector<uint8_t> center = centroid_from_counts(
                    counts.data() + c * 8 * n_bytes, sizes[c], n_bytes);
                std::copy(center.begin(), center.end(),
                          centers.begin() + c * n_bytes);
            }
        }
    }
    return labels;
}

// Summaries of the units of a coarse cluster, the fps of unit u are rows
// unit_starts[u]:unit_starts[u + 1] of fps. Equivalent to
// bblean.ivf._CoarseClusterSummariesWriter.write
void calc_summaries(const uint8_t* fps, const std::vector<size_t>& unit_starts,
                    const CoarseClusterFilesConfig& config,
                    CoarseClusterData& data) {
    const size_t n_bytes = config.n_bytes;
    const size_t num_bits = 8 * n_bytes;
    size_t total_num_summaries = 0;
    for (size_t u = 0; u + 1 < unit_starts.size(); ++u) {
        total_num_summaries +=
            num_unit_summaries(unit_starts[u + 1] - unit_starts[u], config);
    }
    data.summary_bit_freqs.assign(num_bits * total_num_summaries, 0);
    data.summary_sizes.assign(total_num_summaries, 0);
    data.summary_mean_popcounts.assign(total_num_summaries, 0.0f);
    size_t first = 0;
    for (size_t u = 0; u + 1 < unit_starts.size(); ++u) {
        const size_t n = unit_starts[u + 1] - unit_starts[u];
        const size_t num_summaries = num_unit_summaries(n, config);
        if (num_summaries == 0) {
            continue;
        }
        const uint8_t* unit_fps = fps + unit_starts[u] * n_bytes;
        const std::vector<int64_t> labels = split_into_summaries(
            unit_fps, n, n_bytes, num_summaries,
            config.summary_sample_size_factor, config.summary_num_passes);
        const auto [counts, sizes] = label_bit_counts(
            unit_fps, n, n_bytes, labels.data(), num_summaries);
        for (size_t s = 0; s < num_summaries; ++s) {
            if (sizes[s] == 0) {
                continue;
            }
            const uint64_t* summary_counts = counts.data() + s * num_bits;
            uint64_t popcounts_sum = 0;
            for (size_t p = 0; p < num_bits; ++p) {
                popcounts_sum += summary_counts[p];
                const double freq = static_cast<double>(summary_counts[p]) /
                                    static_cast<double>(sizes[s]);
                // Rows are in np.unpackbits order, bit p is feature p ^ 7. The
                // rounding of nearbyint is half to even, same as np.round
                data.summary_bit_freqs[(p ^ 7) * total_num_summaries + first +
                                       s] =
                    static_cast<uint8_t>(std::nearbyint(freq * 255));
            }
            data.summary_sizes[first + s] = sizes[s];
            data.summary_mean_popcounts[first + s] =
                static_cast<float>(static_cast<double>(popcounts_sum) /
                                   static_cast<double>(sizes[s]));
        }
        first += num_summaries;
    }
}

// Reads the n fps of a coarse cluster (at rows idxs of fps) and calculates
// its index data. unit_starts are the offsets of its units (only used by
// summaries), from 0 to n
CoarseClusterData process_coarse_cluster(const uint8_t* fps, size_t num_fps,
                                         const int64_t* idxs, size_t n,
                                         const std::vector<size_t>& unit_starts,
                                         const CoarseClusterFilesConfig& config) {
    const size_t n_bytes = config.n_bytes;
    std::vector<uint8_t> coarse_fps(n * n_bytes);
    for (size_t i = 0; i < n; ++i) {
        if (idxs[i] < 0 || static_cast<uint64_t>(idxs[i]) >= num_fps) {
            throw std::out_of_range("coarse_idxs out of range of the fps");
        }
        std::memcpy(coarse_fps.data() + i * n_bytes,
                    fps + static_cast<size_t>(idxs[i]) * n_bytes, n_bytes);
    }
    CoarseClusterData data;
    if (config.compact_index) {
        encode_fps_as_gaps(coarse_fps.data(), n, n_bytes, data);
    }
    if (!uses_summaries(config) && config.central_is_medoid) {
        data.central = isim_medoid(coarse_fps.data(), n, n_bytes);
    } else if (!uses_summaries(config)) {
        const std::vector<int64_t> labels(n, 0);
        const std::vector<uint64_t> counts =
            label_bit_counts(coarse_fps.data(), n, n_bytes, labels.data(), 1)
                .first;
        data.central = centroid_from_counts(counts.data(),
                                            static_cast<int64_t>(n), n_bytes);
    } else {
        calc_summaries(coarse_fps.data(), unit_starts, config, data);
    }
    if (!config.compact_index) {
        data.fps = std::move(coarse_fps);
    }
    return data;
}

// Calls fn(j) for each j in [start, end) from num_threads threads, each thread
// takes the next j. The first exception thrown by fn is rethrown, after all
// threads finish
template <typename F>
void parallel_for(size_t start, size_t end, size_t num_threads, F&& fn) {
    std::atomic<size_t> next{start};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto work = [&]() {
        try {
            for (size_t j = next++; j < end; j = next++) {
                fn(j);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
            next = end;
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < num_threads; ++t) {
        threads.emplace_back(work);
    }
    work();
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

// Writes the fps of the coarse clusters (contiguous, one coarse cluster after
// the other) and the data used for routing queries (centrals or summaries) to
// the index files in idx_dir. Equivalent to
// bblean.ivf._py_write_coarse_cluster_files.
//
// The fps of coarse cluster j are fps[coarse_idxs[coarse_offsets[j]:
// coarse_offsets[j + 1]]]. The units of the coarse clusters, which are split
// into summaries, are given by unit_offsets (into coarse_idxs), which must
// include all coarse_offsets. fps may be memory-mapped: the coarse clusters are
// processed by num_io_threads threads at the same time, so the reads of
// scattered rows of fps from disk are done concurrently
void write_coarse_cluster_files(
    const fs::path& idx_dir, const CArrayForcecast<uint8_t>& fps,
    const CArrayForcecast<int64_t>& coarse_idxs,
    const CArrayForcecast<int64_t>& coarse_offsets, bool compact_index,
    const std::string& coarse_central_kind,
    const CArrayForcecast<int64_t>& unit_offsets,
    size_t summaries_per_coarse_cluster, size_t fps_per_fine_summary,
    size_t summary_sample_size_factor, size_t summary_num_passes,
    size_t num_io_threads) {
    if (fps.ndim() != 2 || coarse_idxs.ndim() != 1) {
        throw std::runtime_error("fps must be 2D, and coarse_idxs 1D");
    }
    check_offsets(coarse_offsets, static_cast<size_t>(coarse_idxs.shape(0)),
                  "coarse_offsets");
    check_offsets(unit_offsets, static_cast<size_t>(coarse_idxs.shape(0)),
                  "unit_offsets");
    if (coarse_central_kind != "centroid" && coarse_central_kind != "medoid") {
        throw std::invalid_argument(
            "coarse_central_kind must be 'centroid' or 'medoid'");
    }
    if ((summaries_per_coarse_cluster != 0 || fps_per_fine_summary != 0) &&
        summary_sample_size_factor == 0) {
        throw std::invalid_argument("summary_sample_size_factor must be > 0");
    }
    if (num_io_threads == 0) {
        throw std::invalid_argument("num_io_threads must be > 0");
    }
    const CoarseClusterFilesConfig config{
        static_cast<size_t>(fps.shape(1)),
        compact_index,
        coarse_central_kind == "medoid",
        summaries_per_coarse_cluster,
        fps_per_fine_summary,
        summary_sample_size_factor,
        summary_num_passes};
    const size_t n_bytes = config.n_bytes;
    const size_t num_bits = 8 * n_bytes;
    const size_t num_fps = static_cast<size_t>(fps.shape(0));
    const size_t num_coarse_clusters =
        static_cast<size_t>(coarse_offsets.shape(0)) - 1;
    const uint8_t* fps_data = fps.data();
    const int64_t* idxs = coarse_idxs.data();
    const int64_t* offsets = coarse_offsets.data();
    const int64_t* units = unit_offsets.data();
    const size_t num_units = static_cast<size_t>(unit_offsets.shape(0)) - 1;
    // Index of the first unit of each coarse cluster
    std::vector<size_t> coarse_first_units(num_coarse_clusters + 1);
    for (size_t j = 0; j <= num_coarse_clusters; ++j) {
        coarse_first_units[j] = static_cast<size_t>(
            std::lower_bound(units, units + num_units + 1, offsets[j]) - units);
        if (coarse_first_units[j] > num_units ||
            units[coarse_first_units[j]] != offsets[j]) {
            throw std::runtime_error(
                "unit_offsets must include all coarse_offsets");
        }
    }

    py::gil_scoped_release release;
    std::optional<NpyStreamWriter<uint8_t>> fps_writer;
    std::optional<NpyStreamWriter<uint8_t>> gaps_writer;
    std::optional<NpyStreamWriter<uint16_t>> gap_escapes_writer;
    std::optional<NpyStreamWriter<uint16_t>> popcounts_writer;
    std::vector<int64_t> gap_offsets{0};
    std::vector<int64_t> gap_escape_offsets{0};
    if (compact_index) {
        gaps_writer.emplace(idx_dir / "global-cluster-fps-gaps.npy");
        gap_escapes_writer.emplace(idx_dir /
                                   "global-cluster-fps-gap-escapes.npy");
        popcounts_writer.emplace(idx_dir / "global-cluster-fps-popcounts.npy");
    } else {
        fps_writer.emplace(idx_dir / "global-cluster-fps-packed.npy",
                           std::vector<uint64_t>{n_bytes});
    }
    std::optional<NpyStreamWriter<uint8_t>> centrals_writer;
    std::optional<SummaryBitFreqsWriter> bit_freqs_writer;
    std::optional<NpyStreamWriter<int64_t>> summary_sizes_writer;
    std::optional<NpyStreamWriter<float>> summary_mean_popcounts_writer;
    std::vector<int64_t> summary_offsets{0};
    if (!uses_summaries(config)) {
        centrals_writer.emplace(idx_dir / "global-cluster-centrals-packed.npy",
                                std::vector<uint64_t>{n_bytes});
    } else {
        for (size_t j = 0; j < num_coarse_clusters; ++j) {
            size_t num_summaries = 0;
            for (size_t u = coarse_first_units[j];
                 u < coarse_first_units[j + 1]; ++u) {
                num_summaries += num_unit_summaries(
                    static_cast<size_t>(units[u + 1] - units[u]), config);
            }
            summary_offsets.push_back(summary_offsets.back() +
                                      static_cast<int64_t>(num_summaries));
        }
        bit_freqs_writer.emplace(
            idx_dir / "global-cluster-summary-bit-freqs.npy", num_bits,
            static_cast<uint64_t>(summary_offsets.back()));
        summary_sizes_writer.emplace(idx_dir /
                                     "global-cluster-summary-sizes.npy");
        summary_mean_popcounts_writer.emplace(
            idx_dir / "global-cluster-summary-mean-popcounts.npy");
    }

    const size_t batch_size = kCoarseClustersPerThreadInBatch * num_io_threads;
    for (size_t batch_start = 0; batch_start < num_coarse_clusters;
         batch_start += batch_size) {
        const size_t batch_end =
            std::min(batch_start + batch_size, num_coarse_clusters);
        std::vector<CoarseClusterData> batch(batch_end - batch_start);
        parallel_for(batch_start, batch_end, num_io_threads, [&](size_t j) {
            std::vector<size_t> unit_starts;
            for (size_t u = coarse_first_units[j];
                 u <= coarse_first_units[j + 1]; ++u) {
                unit_starts.push_back(static_cast<size_t>(units[u] - offsets[j]));
            }
            batch[j - batch_start] = process_coarse_cluster(
                fps_data, num_fps, idxs + offsets[j],
                static_cast<size_t>(offsets[j + 1] - offsets[j]), unit_starts,
                config);
        });

        for (const CoarseClusterData& data : batch) {
            if (compact_index) {
                gaps_writer->write(data.gaps);
                gap_escapes_writer->write(data.gap_escapes);
                popcounts_writer->write(data.popcounts);
                gap_offsets.push_back(
                    static_cast<int64_t>(gaps_writer->num_values()));
                gap_escape_offsets.push_back(
                    static_cast<int64_t>(gap_escapes_writer->num_values()));
            } else {
                fps_writer->write(data.fps);
            }
            if (!uses_summaries(config)) {
                centrals_writer->write(data.central);
            } else {
                summary_sizes_writer->write(data.summary_sizes);
                summary_mean_popcounts_writer->write(
                    data.summary_mean_popcounts);
            }
        }
        if (uses_summaries(config)) {
            // The bit frequencies of the summaries of the batch, side by side
            const size_t first =
                static_cast<size_t>(summary_offsets[batch_start]);
            const size_t block_size =
                static_cast<size_t>(summary_offsets[batch_end]) - first;
            std::vector<uint8_t> block(num_bits * block_size);
            size_t column = 0;
            for (const CoarseClusterData& data : batch) {
                const size_t num_summaries = data.summary_sizes.size();
                for (size_t b = 0; b < num_bits; ++b) {
                    const uint8_t* freqs =
                        data.summary_bit_freqs.data() + b * num_summaries;
                    std::copy(freqs, freqs + num_summaries,
                              block.begin() + b * block_size + column);
                }
                column += num_summaries;
            }
            bit_freqs_writer->write(block, first, block_size);
        }
    }

    if (compact_index) {
        gaps_writer->close();
        gap_escapes_writer->close();
        popcounts_writer->close();
        write_npy(idx_dir / "global-cluster-fps-gap-offsets.npy", gap_offsets);
        write_npy(idx_dir / "global-cluster-fps-gap-escape-offsets.npy",
                  gap_escape_offsets);
    } else {
        fps_writer->close();
    }
    if (!uses_summaries(config)) {
        centrals_writer->close();
    } else {
        bit_freqs_writer->close();
        summary_sizes_writer->close();
        summary_mean_popcounts_writer->close();
        write_npy(idx_dir / "global-cluster-summary-offsets.npy",
                  summary_offsets);
    }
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
    m.def("write_coarse_cluster_files", &write_coarse_cluster_files,
          "Write the fps of the coarse clusters and their routing data to the"
          " index files",
          py::arg("idx_dir"), py::arg("fps"), py::arg("coarse_idxs"),
          py::arg("coarse_offsets"), py::arg("compact_index"),
          py::arg("coarse_central_kind"), py::arg("unit_offsets"),
          py::arg("summaries_per_coarse_cluster"),
          py::arg("fps_per_fine_summary"),
          py::arg("summary_sample_size_factor"), py::arg("summary_num_passes"),
          py::arg("num_io_threads"));
}
