// BitBirch tree. It must build exactly the same tree as the python tree
// (bblean.bitbirch._PyTree).
//
// Fingerprints are rows of 64 bit words, zero padded to whole words, read from
// bblean's packed bytes on a little endian machine: bit p of a row is bit p % 8
// of byte p / 8, which is feature p ^ 7 (np.packbits uses big bit order).
// Linear sums are kept in this bit order, and converted to feature order on
// import / export.
//
// Batched fits (BitBirch(..., batch_size=...)) build the tree with a different,
// multithreaded algorithm (BatchedFit).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#include "kernels.hpp"

namespace py = pybind11;

namespace bblean {
namespace {

// ------------------------------------------------------------ merge criteria

enum class MergeKind {
    kDiameter,
    kRadius,
    kToleranceDiameter,
    kFlexibleToleranceDiameter,
    kToleranceRadius,
    kToleranceLegacy,
    kNever,
};

// Parameters of a builtin merge criterion (set by the python BitBirch)
struct MergeCriterion {
    MergeKind kind = MergeKind::kNever;
    double threshold = 0.0;
    double tolerance = 0.0;
    double decay = 0.0;  // size dependent tolerance (tolerance-* except legacy)
    double offset = 0.0;

    double tolerance_for(uint64_t old_n) const {
        const double t =
            tolerance *
            (std::exp(-decay * static_cast<double>(old_n)) - offset);
        return (0.0 > t) ? 0.0 : t;
    }
};

// Complement of the iSIM radius of n objects (n >= 2) with column sums ls,
// given sum_kq, sum_kqsq, the popcount cent_pop of their centroid and cent_sum
// = sum_{j in centroid} ls_j. Adding the centroid to the objects gives sums
// sum_kq + cent_pop and sum_kqsq + 2 cent_sum + cent_pop.
double radius_complement(uint64_t sum_kq, uint64_t sum_kqsq, uint64_t n,
                         uint64_t cent_pop, uint64_t cent_sum) {
    const double jt = isim(sum_kq, sum_kqsq, static_cast<int64_t>(n));
    const double jt1 =
        isim(sum_kq + cent_pop, sum_kqsq + 2 * cent_sum + cent_pop,
             static_cast<int64_t>(n + 1));
    return (jt1 * static_cast<double>(n + 1) -
            jt * static_cast<double>(n - 1)) /
           2;
}

// Sizes and sums of the old cluster, the nominee and the merged cluster. The
// radius complements are only computed when the criterion needs them
// (new_rc() of the merged cluster, old_rc() of the old one).
struct MergeSums {
    uint64_t old_n = 0, nom_n = 0, new_n = 0;
    uint64_t old_sum_kq = 0, old_sum_kqsq = 0, new_sum_kq = 0, new_sum_kqsq = 0;
};

// Same as check_merge of the builtin criteria of bblean.merges
template <typename NewRc, typename OldRc>
bool check_merge(const MergeCriterion& c, const MergeSums& s, NewRc&& new_rc,
                 OldRc&& old_rc) {
    const double thr = c.threshold;
    switch (c.kind) {
        case MergeKind::kDiameter:
            return isim(s.new_sum_kq, s.new_sum_kqsq,
                        static_cast<int64_t>(s.new_n)) >= thr;
        case MergeKind::kRadius:
            return new_rc() >= thr;
        case MergeKind::kToleranceDiameter:
        case MergeKind::kFlexibleToleranceDiameter: {
            const double new_dc = isim(s.new_sum_kq, s.new_sum_kqsq,
                                       static_cast<int64_t>(s.new_n));
            if (new_dc < thr) {
                return false;
            }
            if (s.old_n == 1) {
                return true;
            }
            const double old_dc = isim(s.old_sum_kq, s.old_sum_kqsq,
                                       static_cast<int64_t>(s.old_n));
            double ref = old_dc;
            if (c.kind == MergeKind::kFlexibleToleranceDiameter &&
                thr < old_dc) {
                ref = thr;  // min(old_dc, thr)
            }
            return new_dc >= ref - c.tolerance_for(s.old_n);
        }
        case MergeKind::kToleranceRadius: {
            const double new_rc_value = new_rc();
            if (new_rc_value < thr) {
                return false;
            }
            if (s.old_n == 1) {
                return true;
            }
            return new_rc_value >= old_rc() - c.tolerance_for(s.old_n);
        }
        case MergeKind::kToleranceLegacy: {
            const double new_dc = isim(s.new_sum_kq, s.new_sum_kqsq,
                                       static_cast<int64_t>(s.new_n));
            if (new_dc < thr) {
                return false;
            }
            if (s.old_n == 1 || s.nom_n != 1) {
                return true;
            }
            const double old_dc = isim(s.old_sum_kq, s.old_sum_kqsq,
                                       static_cast<int64_t>(s.old_n));
            return (new_dc * static_cast<double>(s.new_n) -
                    old_dc * static_cast<double>(s.old_n - 1)) /
                       2 >=
                   old_dc - c.tolerance;
        }
        case MergeKind::kNever:
        default:
            return false;
    }
}

// -------------------------------------------------------------------- tree

// Linear sum of a subcluster, stored with the smallest unsigned type that holds
// its n_samples. Not stored (std::monostate) for subclusters of one, possibly
// weighted, fingerprint: it is n_samples * centroid.
using LinearSum =
    std::variant<std::monostate, std::vector<uint8_t>, std::vector<uint16_t>,
                 std::vector<uint32_t>, std::vector<uint64_t>>;

// Calls f with a pointer to the values of a linear sum, unless it has none
// (monostate)
template <typename L, typename F>
void with_stored_linear_sum(L& linear_sum, F&& f) {
    std::visit(
        [&](auto& values) {
            using T = std::decay_t<decltype(values)>;
            if constexpr (!std::is_same_v<T, std::monostate>) {
                f(values.data());
            }
        },
        linear_sum);
}

// Index in LinearSum of the smallest type that holds n
size_t linear_sum_type_index(uint64_t n) {
    if (n <= std::numeric_limits<uint8_t>::max()) {
        return 1;
    }
    if (n <= std::numeric_limits<uint16_t>::max()) {
        return 2;
    }
    if (n <= std::numeric_limits<uint32_t>::max()) {
        return 3;
    }
    return 4;
}

// count zeros, with the smallest type that holds n
LinearSum zero_linear_sum(uint64_t n, size_t count) {
    switch (linear_sum_type_index(n)) {
        case 1:
            return std::vector<uint8_t>(count);
        case 2:
            return std::vector<uint16_t>(count);
        case 3:
            return std::vector<uint32_t>(count);
        default:
            return std::vector<uint64_t>(count);
    }
}

// count values as a numpy array of the smallest uint dtype that holds n
py::array smallest_uint_array(const uint64_t* values, size_t count,
                              uint64_t n) {
    auto make = [&](auto tag) -> py::array {
        using V = decltype(tag);
        py::array_t<V> a(static_cast<py::ssize_t>(count));
        auto* p = a.mutable_data();
        for (size_t j = 0; j < count; ++j) {
            p[j] = static_cast<V>(values[j]);
        }
        return std::move(a);
    };
    switch (linear_sum_type_index(n)) {
        case 1:
            return make(uint8_t{});
        case 2:
            return make(uint16_t{});
        case 3:
            return make(uint32_t{});
        default:
            return make(uint64_t{});
    }
}

struct Subcluster {
    uint64_t n_samples = 0;
    uint64_t sum_kq = 0;    // sum of the linear sum
    uint64_t sum_kqsq = 0;  // sum of squares of the linear sum
    int32_t child = -1;
    LinearSum linear_sum;
    int64_t mol_indices_head = -1,
            mol_indices_tail =
                -1;  // molecule index chain (leaf subclusters only)
};

struct Node {
    int branching_factor = 0;
    bool is_leaf = false;
    int32_t prev_leaf = -1,
            next_leaf = -1;  // leaf chain, prev_leaf == -1 means "first leaf"
    std::vector<int32_t> subclusters;
    // Centroids of the subclusters (rows of w64 words) and their popcounts.
    // Space for branching_factor + 1 rows is reserved, but only the rows in use
    // are written, so the memory of large nodes is not touched up front.
    std::vector<uint64_t> centroids;
    std::vector<uint32_t> centroid_popcounts;
};

// A subcluster about to be inserted: either one (weighted) fingerprint, whose
// linear sum is n * fp, or a dense linear sum (uint64, internal bit order).
struct Nominee {
    // Centroid (the fingerprint itself if single)
    const uint64_t* centroid = nullptr;
    uint32_t centroid_popcount = 0;
    uint64_t n_samples = 0, sum_kq = 0, sum_kqsq = 0;
    bool dense = false;
    const uint64_t* dense_ls = nullptr;
    int64_t mol_indices_head = -1, mol_indices_tail = -1;
};

// Node and subcluster ids are int32_t, which keeps nodes small
void check_id_space(size_t count) {
    if (count >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("too many BitBirch subclusters");
    }
}

class BatchedFit;

class Tree {
    // BatchedFit builds the nodes and subclusters of an empty tree directly.
    // While it runs: nodes_ and subclusters_ only move in its serial phases,
    // each of its threads only changes the subclusters and centroid rows it
    // owns, and the scratch members below are not used. Its finish() sets the
    // root, the leaf chain and the molecule index chains.
    friend class BatchedFit;

   public:
    explicit Tree(int n_features) {
        if (n_features <= 0 || n_features % 8 != 0) {
            throw std::invalid_argument(
                "n_features must be a positive multiple of 8");
        }
        n_features_ = n_features;
        n_bytes_ = n_features / 8;
        w64_ = (n_bytes_ + 7) / 8;
        n_bits_ = w64_ * 64;
        scratch_sum_a_.assign(n_bits_, 0);
        scratch_centroid_.assign(w64_, 0);
        scratch_fp_.assign(w64_, 0);
    }

    int n_features() const { return n_features_; }
    int n_bytes() const { return n_bytes_; }
    // Bytes per row of 64 bit words (n_bytes_ zero padded to whole words), as
    // the kernels read them
    size_t row_bytes() const { return 8 * static_cast<size_t>(w64_); }
    bool only_has_leaves() const { return root_ < 0 && first_leaf_ >= 0; }
    bool is_empty() const { return root_ < 0 && first_leaf_ < 0; }

    // ------------------------------------------------------------- fitting

    // Fit packed fingerprints (rows of n_features / 8 bytes). Molecule indices
    // are ids[i] if given, else start + i; weights (optional) per row.
    void fit(const uint8_t* X, int64_t rows, const int64_t* ids, int64_t start,
             const uint64_t* weights, const MergeCriterion& merge,
             int branching_factor) {
        start_fit(merge, branching_factor);
        for (int64_t i = 0; i < rows; ++i) {
            uint64_t* fp = scratch_fp_.data();
            fp[w64_ - 1] = 0;
            std::memcpy(fp, X + i * n_bytes_, n_bytes_);
            const uint64_t w = weights ? weights[i] : 1;
            Nominee nominee;
            nominee.centroid = fp;
            nominee.centroid_popcount = popcount(bytes(fp), row_bytes());
            nominee.n_samples = w;
            nominee.sum_kq = w * nominee.centroid_popcount;
            nominee.sum_kqsq = w * w * nominee.centroid_popcount;
            nominee.mol_indices_head = nominee.mol_indices_tail =
                new_mol_index(ids ? ids[i] : start + i);
            insert_root(nominee, branching_factor);
        }
    }

    // Fit buffers: rows of n_features + 1 unsigned values (linear sum in
    // feature order, then n_samples). Molecule indices: idx[offs[i]:offs[i+1]]
    // (offs may be null: no indices).
    template <typename T>
    void fit_buffers(const T* X, int64_t rows, const int64_t* idx,
                     const int64_t* offs, const MergeCriterion& merge,
                     int branching_factor) {
        start_fit(merge, branching_factor);
        std::vector<uint64_t> dense_ls(n_bits_, 0);
        std::vector<uint64_t> cent(w64_, 0);
        for (int64_t i = 0; i < rows; ++i) {
            const T* buf = X + i * (n_features_ + 1);
            for (int p = 0; p < n_features_; ++p) {
                dense_ls[p] = static_cast<uint64_t>(buf[p ^ 7]);
            }
            Nominee nominee;
            nominee.n_samples = static_cast<uint64_t>(buf[n_features_]);
            centroid_and_sums(dense_ls.data(), nominee.n_samples, cent.data(),
                              nominee.centroid_popcount, nominee.sum_kq,
                              nominee.sum_kqsq);
            nominee.centroid = cent.data();
            nominee.dense = true;
            nominee.dense_ls = dense_ls.data();
            if (offs != nullptr) {
                for (int64_t k = offs[i]; k < offs[i + 1]; ++k) {
                    const int64_t m = new_mol_index(idx[k]);
                    if (nominee.mol_indices_head < 0) {
                        nominee.mol_indices_head = m;
                    } else {
                        mol_indices_next_[nominee.mol_indices_tail] = m;
                    }
                    nominee.mol_indices_tail = m;
                }
            }
            insert_root(nominee, branching_factor);
        }
    }

    void delete_internal_nodes() {
        if (root_ < 0 || nodes_[root_].is_leaf) {
            return;
        }
        std::vector<char> is_leaf(nodes_.size(), 0);
        for (int32_t l = first_leaf_; l >= 0; l = nodes_[l].next_leaf) {
            is_leaf[l] = 1;
        }
        for (size_t node_id = 0; node_id < nodes_.size(); ++node_id) {
            if (is_leaf[node_id]) {
                continue;
            }
            for (const int32_t e : nodes_[node_id].subclusters) {
                free_subcluster(e);
            }
            Node empty;
            std::swap(nodes_[node_id], empty);
        }
        root_ = -1;
    }

    // -------------------------------------------------------------- export

    // Molecule indices of the leaf subclusters
    py::list get_cluster_mol_ids(bool sort) const {
        const auto order = leaf_subclusters(sort);
        py::list out(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            py::list mol_ids;
            for (int64_t m = subclusters_[order[i]].mol_indices_head; m >= 0;
                 m = mol_indices_next_[m]) {
                mol_ids.append(mol_indices_[m]);
            }
            out[i] = mol_ids;
        }
        return out;
    }

    // Cluster label (1-based, in the order of the leaf subclusters) of each of
    // the n_mols molecules, 0 for discarded molecules
    py::array_t<uint64_t> get_assignments(int64_t n_mols, bool sort) const {
        const auto order = leaf_subclusters(sort);
        py::array_t<uint64_t> out(static_cast<py::ssize_t>(n_mols));
        auto* labels = out.mutable_data();
        std::fill(labels, labels + n_mols, 0);
        for (size_t i = 0; i < order.size(); ++i) {
            for (int64_t m = subclusters_[order[i]].mol_indices_head; m >= 0;
                 m = mol_indices_next_[m]) {
                const int64_t id = mol_indices_[m];
                if (id < 0 || id >= n_mols) {
                    throw py::index_error(
                        "molecule index out of bounds for assignments");
                }
                labels[id] = static_cast<uint64_t>(i + 1);
            }
        }
        return out;
    }

    // Packed centroids of the leaf subclusters
    py::array_t<uint8_t> get_centroids(bool sort) const {
        const auto order = leaf_subclusters(sort);
        const auto where = leaf_centroids(order);
        py::array_t<uint8_t> out({static_cast<py::ssize_t>(order.size()),
                                  static_cast<py::ssize_t>(n_bytes_)});
        auto* p = out.mutable_data();
        for (size_t i = 0; i < order.size(); ++i) {
            std::memcpy(p + i * n_bytes_, where[i], n_bytes_);
        }
        return out;
    }

    // Linear sum + n_samples buffers of the leaf subclusters, with the smallest
    // uint dtype that holds n_samples
    py::list get_leaf_buffers(bool sort) const {
        const auto order = leaf_subclusters(sort);
        const auto where = leaf_centroids(order);
        std::vector<uint64_t> internal_order(n_bits_);
        std::vector<uint64_t> buffer(n_features_ + 1);
        py::list out(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            const Subcluster& subcluster = subclusters_[order[i]];
            expand_linear_sum(subcluster, where[i], internal_order.data());
            for (int j = 0; j < n_features_; ++j) {
                buffer[j] = internal_order[j ^ 7];
            }
            buffer[n_features_] = subcluster.n_samples;
            out[i] = smallest_uint_array(buffer.data(), buffer.size(),
                                         subcluster.n_samples);
        }
        return out;
    }

    // ----------------------------------------------------------- pickling

    std::string serialize() const;
    static Tree deserialize(const std::string& s);

   private:
    // Leaf subclusters in leaf order, or sorted by n_samples (descending,
    // stable)
    std::vector<int32_t> leaf_subclusters(bool sort) const {
        std::vector<int32_t> out;
        for (int32_t l = first_leaf_; l >= 0; l = nodes_[l].next_leaf) {
            out.insert(out.end(), nodes_[l].subclusters.begin(),
                       nodes_[l].subclusters.end());
        }
        if (sort) {
            std::stable_sort(out.begin(), out.end(),
                             [this](int32_t a, int32_t b) {
                                 return subclusters_[a].n_samples >
                                        subclusters_[b].n_samples;
                             });
        }
        return out;
    }

    std::vector<const uint64_t*> leaf_centroids(
        const std::vector<int32_t>& order) const {
        std::vector<const uint64_t*> where(subclusters_.size(), nullptr);
        for (int32_t l = first_leaf_; l >= 0; l = nodes_[l].next_leaf) {
            for (size_t i = 0; i < nodes_[l].subclusters.size(); ++i) {
                where[nodes_[l].subclusters[i]] =
                    nodes_[l].centroids.data() + i * w64_;
            }
        }
        std::vector<const uint64_t*> out(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            out[i] = where[order[i]];
        }
        return out;
    }

    void start_fit(const MergeCriterion& merge, int branching_factor) {
        if (only_has_leaves()) {
            throw std::runtime_error(
                "Internal nodes were released, call reset() before fit()");
        }
        if (branching_factor < 1) {
            throw std::invalid_argument("branching_factor must be >= 1");
        }
        merge_ = merge;
        if (root_ < 0) {
            root_ = new_node(branching_factor, true);
            first_leaf_ = root_;
        }
    }

    int64_t new_mol_index(int64_t id) {
        mol_indices_.push_back(id);
        mol_indices_next_.push_back(-1);
        return static_cast<int64_t>(mol_indices_.size()) - 1;
    }

    int32_t new_node(int branching_factor, bool leaf) {
        Node node;
        node.branching_factor = branching_factor;
        node.is_leaf = leaf;
        node.subclusters.reserve(branching_factor + 1);
        node.centroids.reserve(static_cast<size_t>(branching_factor + 1) *
                               w64_);
        node.centroid_popcounts.reserve(branching_factor + 1);
        check_id_space(nodes_.size());
        nodes_.push_back(std::move(node));
        return static_cast<int32_t>(nodes_.size()) - 1;
    }

    int32_t new_subcluster() {
        if (!free_subclusters_.empty()) {
            const int32_t e = free_subclusters_.back();
            free_subclusters_.pop_back();
            subclusters_[e] = Subcluster();
            return e;
        }
        check_id_space(subclusters_.size());
        subclusters_.emplace_back();
        return static_cast<int32_t>(subclusters_.size()) - 1;
    }

    void free_subcluster(int32_t e) {
        subclusters_[e] = Subcluster();
        free_subclusters_.push_back(e);
    }

    uint64_t* centroid_row(int32_t node_id, int idx) {
        return nodes_[node_id].centroids.data() +
               static_cast<size_t>(idx) * w64_;
    }

    // c: w64_ words, at any alignment
    void set_centroid_row(int32_t node_id, int idx, const void* c,
                          uint32_t pop) {
        std::memcpy(centroid_row(node_id, idx), c, sizeof(uint64_t) * w64_);
        nodes_[node_id].centroid_popcounts[idx] = pop;
    }

    void append_subcluster(int32_t node_id, int32_t e, const void* c,
                           uint32_t pop) {
        Node& node = nodes_[node_id];
        const int idx = static_cast<int>(node.subclusters.size());
        if (idx > node.branching_factor) {
            throw std::runtime_error("node overflow");
        }
        node.subclusters.push_back(e);
        const size_t rows = static_cast<size_t>(idx) + 1;
        if (node.centroids.size() < rows * w64_) {
            node.centroids.resize(rows * w64_);
            node.centroid_popcounts.resize(rows);
        }
        set_centroid_row(node_id, idx, c, pop);
    }

    // f(get_ls) with get_ls(p) = L_p, specialized for the storage of subcluster
    template <typename F>
    void with_linear_sum(const Subcluster& subcluster, const uint64_t* cent,
                         F&& f) const {
        std::visit(
            [&](const auto& ls) {
                using T = std::decay_t<decltype(ls)>;
                if constexpr (std::is_same_v<T, std::monostate>) {
                    const uint64_t n = subcluster.n_samples;
                    f([cent, n](int p) -> uint64_t {
                        return ((cent[p >> 6] >> (p & 63)) & 1) ? n : 0;
                    });
                } else {
                    const auto* values = ls.data();
                    f([values](int p) -> uint64_t { return values[p]; });
                }
            },
            subcluster.linear_sum);
    }

    // Dense linear sum into out (uint64, internal order)
    void expand_linear_sum(const Subcluster& subcluster, const uint64_t* cent,
                           uint64_t* out) const {
        with_linear_sum(subcluster, cent, [&](auto get_ls) {
            for (int p = 0; p < n_bits_; ++p) {
                out[p] = get_ls(p);
            }
        });
    }

    // Centroid (with its popcount), sum_kq and sum_kqsq of a dense linear sum
    // of n_samples fingerprints
    void centroid_and_sums(const uint64_t* ls, uint64_t n_samples,
                           uint64_t* cent, uint32_t& pop, uint64_t& sum_kq,
                           uint64_t& sum_kqsq) const {
        std::fill(cent, cent + w64_, 0);
        sum_kq = sum_kqsq = 0;
        for (int p = 0; p < n_bits_; ++p) {
            sum_kq += ls[p];
            sum_kqsq += ls[p] * ls[p];
            if (centroid_value(ls[p], static_cast<int64_t>(n_samples)) != 0) {
                cent[p >> 6] |= uint64_t{1} << (p & 63);
            }
        }
        pop = popcount(bytes(cent), row_bytes());
    }

    // Store a dense linear sum with the smallest type for n_samples n
    void store_linear_sum(Subcluster& subcluster, const uint64_t* dense,
                          uint64_t n) const {
        subcluster.linear_sum = zero_linear_sum(n, n_bits_);
        with_stored_linear_sum(subcluster.linear_sum, [&](auto* ls) {
            using V = std::remove_reference_t<decltype(*ls)>;
            for (int p = 0; p < n_bits_; ++p) {
                ls[p] = static_cast<V>(dense[p]);
            }
        });
    }

    // Make sure the subcluster stores its linear sum, with a type that holds
    // new_n
    void widen_linear_sum(Subcluster& subcluster, const uint64_t* cent,
                          uint64_t new_n) const {
        if (subcluster.linear_sum.index() >= linear_sum_type_index(new_n)) {
            return;
        }
        LinearSum wider = zero_linear_sum(new_n, n_bits_);
        with_linear_sum(subcluster, cent, [&](auto get_ls) {
            with_stored_linear_sum(wider, [&](auto* ls) {
                using V = std::remove_reference_t<decltype(*ls)>;
                for (int p = 0; p < n_bits_; ++p) {
                    ls[p] = static_cast<V>(get_ls(p));
                }
            });
        });
        subcluster.linear_sum = std::move(wider);
    }

    // Index of the closest subcluster (first maximum of the Tanimoto
    // similarity)
    int closest_idx(int32_t node_id, const Nominee& nominee) {
        const Node& node = nodes_[node_id];
        const size_t m = node.subclusters.size();
        sims_a_.resize(m);
        jt_sims(bytes(node.centroids.data()), node.centroid_popcounts.data(), m,
                row_bytes(), bytes(nominee.centroid), sims_a_.data());
        return static_cast<int>(
            std::max_element(sims_a_.begin(), sims_a_.end()) - sims_a_.begin());
    }

    // New centroid of subcluster (centroid old_cent) after adding nominee; also
    // returns cent_sum = sum_{j in new centroid} ls'_j (ls' = merged linear
    // sum), new_sum_kq and new_sum_kqsq.
    void merged_centroid_and_sums(const Subcluster& subcluster,
                                  const uint64_t* old_cent,
                                  const Nominee& nominee, uint64_t* new_cent,
                                  uint32_t& new_pop, uint64_t& cent_sum,
                                  uint64_t& new_sum_kq,
                                  uint64_t& new_sum_kqsq) {
        const uint64_t new_n = subcluster.n_samples + nominee.n_samples;
        uint64_t cross = 0;
        cent_sum = 0;
        if (!nominee.dense) {
            // ls'_j = ls_j + nominee_n * fp_j; only bits in old_cent | fp can
            // be set in the new centroid
            with_linear_sum(subcluster, old_cent, [&](auto get_ls) {
                const uint64_t nominee_n = nominee.n_samples;
                for (int k = 0; k < w64_; ++k) {
                    const uint64_t f = nominee.centroid[k];
                    uint64_t out = 0;
                    for (uint64_t w = old_cent[k] | f; w; w &= w - 1) {
                        const int b = count_trailing_zeros(w);
                        const uint64_t old_value = get_ls(k * 64 + b);
                        const uint64_t in_fp = (f >> b) & 1;
                        cross += in_fp * old_value;
                        const uint64_t new_value =
                            old_value + in_fp * nominee_n;
                        if (centroid_value(new_value, new_n) != 0) {
                            out |= uint64_t{1} << b;
                            cent_sum += new_value;
                        }
                    }
                    new_cent[k] = out;
                }
            });
            cross *= nominee.n_samples;
        } else {
            uint64_t* ls = scratch_sum_a_.data();
            expand_linear_sum(subcluster, old_cent, ls);
            std::fill(new_cent, new_cent + w64_, 0);
            for (int p = 0; p < n_bits_; ++p) {
                cross += ls[p] * nominee.dense_ls[p];
                const uint64_t new_value = ls[p] + nominee.dense_ls[p];
                if (centroid_value(new_value, new_n) != 0) {
                    new_cent[p >> 6] |= uint64_t{1} << (p & 63);
                    cent_sum += new_value;
                }
            }
        }
        new_pop = popcount(bytes(new_cent), row_bytes());
        new_sum_kq = subcluster.sum_kq + nominee.sum_kq;
        new_sum_kqsq = subcluster.sum_kqsq + nominee.sum_kqsq + 2 * cross;
    }

    bool accepts_merge(const Subcluster& subcluster, const uint64_t* old_cent,
                       uint32_t old_pop, const Nominee& nominee,
                       uint64_t new_sum_kq, uint64_t new_sum_kqsq,
                       uint32_t new_pop, uint64_t cent_sum) const {
        const MergeSums sums{subcluster.n_samples,
                             nominee.n_samples,
                             subcluster.n_samples + nominee.n_samples,
                             subcluster.sum_kq,
                             subcluster.sum_kqsq,
                             new_sum_kq,
                             new_sum_kqsq};
        return check_merge(
            merge_, sums,
            [&] {
                return radius_complement(
                    new_sum_kq, new_sum_kqsq,
                    subcluster.n_samples + nominee.n_samples, new_pop,
                    cent_sum);
            },
            [&] {
                uint64_t old_cent_sum = 0;
                with_linear_sum(subcluster, old_cent, [&](auto get_ls) {
                    for_each_set_bit(bytes(old_cent), row_bytes(),
                                     [&](int p) { old_cent_sum += get_ls(p); });
                });
                return radius_complement(subcluster.sum_kq, subcluster.sum_kqsq,
                                         subcluster.n_samples, old_pop,
                                         old_cent_sum);
            });
    }

    // Add the nominee to the subcluster at (node_id, idx), with precomputed
    // stats
    void merge_subcluster(int32_t node_id, int idx, const Nominee& nominee,
                          const uint64_t* new_cent, uint32_t new_pop,
                          uint64_t new_sum_kq, uint64_t new_sum_kqsq,
                          bool with_mol_indices) {
        Subcluster& subcluster = subclusters_[nodes_[node_id].subclusters[idx]];
        const uint64_t new_n = subcluster.n_samples + nominee.n_samples;
        widen_linear_sum(subcluster, centroid_row(node_id, idx), new_n);
        std::visit(
            [&](auto& ls) {
                using T = std::decay_t<decltype(ls)>;
                if constexpr (!std::is_same_v<T, std::monostate>) {
                    using V = typename T::value_type;
                    if (!nominee.dense) {
                        const V add = static_cast<V>(nominee.n_samples);
                        for_each_set_bit(
                            bytes(nominee.centroid), row_bytes(), [&](int p) {
                                ls[p] = static_cast<V>(ls[p] + add);
                            });
                    } else {
                        for (int p = 0; p < n_bits_; ++p) {
                            ls[p] = static_cast<V>(ls[p] + nominee.dense_ls[p]);
                        }
                    }
                }
            },
            subcluster.linear_sum);
        subcluster.n_samples = new_n;
        subcluster.sum_kq = new_sum_kq;
        subcluster.sum_kqsq = new_sum_kqsq;
        if (with_mol_indices && nominee.mol_indices_head >= 0) {
            if (subcluster.mol_indices_head < 0) {
                subcluster.mol_indices_head = nominee.mol_indices_head;
            } else {
                mol_indices_next_[subcluster.mol_indices_tail] =
                    nominee.mol_indices_head;
            }
            subcluster.mol_indices_tail = nominee.mol_indices_tail;
        }
        set_centroid_row(node_id, idx, new_cent, new_pop);
    }

    void append_nominee(int32_t node_id, const Nominee& nominee) {
        const int32_t e = new_subcluster();
        Subcluster& subcluster = subclusters_[e];
        subcluster.n_samples = nominee.n_samples;
        subcluster.sum_kq = nominee.sum_kq;
        subcluster.sum_kqsq = nominee.sum_kqsq;
        subcluster.mol_indices_head = nominee.mol_indices_head;
        subcluster.mol_indices_tail = nominee.mol_indices_tail;
        if (nominee.dense) {
            store_linear_sum(subcluster, nominee.dense_ls,
                             subcluster.n_samples);
        }
        append_subcluster(node_id, e, nominee.centroid,
                          nominee.centroid_popcount);
    }

    struct SplitResult {
        int32_t subcluster1 = -1,
                subcluster2 = -1;  // tracking subclusters of the two nodes
        std::vector<uint64_t> centroid1, centroid2;
        uint32_t pop1 = 0, pop2 = 0;
    };

    SplitResult split(int32_t node_id) {
        const int m = static_cast<int>(nodes_[node_id].subclusters.size());
        const bool leaf = nodes_[node_id].is_leaf;
        const int branching_factor = nodes_[node_id].branching_factor;
        const std::vector<int32_t> subclusters = nodes_[node_id].subclusters;
        const std::vector<uint64_t> rows(
            nodes_[node_id].centroids.begin(),
            nodes_[node_id].centroids.begin() + static_cast<size_t>(m) * w64_);
        const std::vector<uint32_t> pops(
            nodes_[node_id].centroid_popcounts.begin(),
            nodes_[node_id].centroid_popcounts.begin() + m);
        auto row_of = [&](int i) {
            return rows.data() + static_cast<size_t>(i) * w64_;
        };

        sims_a_.resize(m);
        sims_b_.resize(m);
        const size_t fp1 =
            most_dissimilar(bytes(rows.data()), pops.data(), m, row_bytes(),
                            n_bits_, sims_a_.data(), sims_b_.data())
                .fp1;

        // node1 is new, node2 is the old node (reused)
        const int32_t node1_id = new_node(branching_factor, leaf);
        if (leaf) {
            Node& node2 = nodes_[node_id];
            Node& node1 = nodes_[node1_id];
            node1.prev_leaf = node2.prev_leaf;
            if (node2.prev_leaf >= 0) {
                nodes_[node2.prev_leaf].next_leaf = node1_id;
            } else {
                first_leaf_ = node1_id;
            }
            node1.next_leaf = node_id;
            node2.prev_leaf = node1_id;
        }
        nodes_[node_id].subclusters.clear();
        std::vector<uint64_t> acc1(n_bits_, 0), acc2(n_bits_, 0);
        uint64_t n_samples1 = 0, n_samples2 = 0;
        uint64_t* tmp = scratch_sum_a_.data();
        for (int i = 0; i < m; ++i) {
            const bool closer1 =
                static_cast<size_t>(i) == fp1 || sims_a_[i] > sims_b_[i];
            const Subcluster& subcluster = subclusters_[subclusters[i]];
            std::vector<uint64_t>& acc = closer1 ? acc1 : acc2;
            expand_linear_sum(subcluster, row_of(i), tmp);
            for (int p = 0; p < n_bits_; ++p) {
                acc[p] += tmp[p];
            }
            if (closer1) {
                n_samples1 += subcluster.n_samples;
                append_subcluster(node1_id, subclusters[i], row_of(i), pops[i]);
            } else {
                n_samples2 += subcluster.n_samples;
                append_subcluster(node_id, subclusters[i], row_of(i), pops[i]);
            }
        }
        SplitResult out;
        out.subcluster1 = new_tracking_subcluster(node1_id, n_samples1, acc1,
                                                  out.centroid1, out.pop1);
        out.subcluster2 = new_tracking_subcluster(node_id, n_samples2, acc2,
                                                  out.centroid2, out.pop2);
        return out;
    }

    int32_t new_tracking_subcluster(int32_t child, uint64_t n,
                                    const std::vector<uint64_t>& acc,
                                    std::vector<uint64_t>& c, uint32_t& pop) {
        const int32_t e = new_subcluster();
        Subcluster& subcluster = subclusters_[e];
        subcluster.child = child;
        subcluster.n_samples = n;
        c.resize(w64_);
        centroid_and_sums(acc.data(), n, c.data(), pop, subcluster.sum_kq,
                          subcluster.sum_kqsq);
        store_linear_sum(subcluster, acc.data(), n);
        return e;
    }

    // Insert the nominee below node node_id; returns whether it must be split
    bool insert_bf_subcluster(int32_t node_id, const Nominee& nominee) {
        if (nodes_[node_id].subclusters.empty()) {
            append_nominee(node_id, nominee);
            return false;
        }
        const int idx = closest_idx(node_id, nominee);
        const int32_t e = nodes_[node_id].subclusters[idx];
        uint64_t* new_cent = scratch_centroid_.data();
        uint32_t new_pop = 0;
        uint64_t cent_sum = 0, new_sum_kq = 0, new_sum_kqsq = 0;
        if (subclusters_[e].child < 0) {
            const uint64_t* old_cent = centroid_row(node_id, idx);
            merged_centroid_and_sums(subclusters_[e], old_cent, nominee,
                                     new_cent, new_pop, cent_sum, new_sum_kq,
                                     new_sum_kqsq);
            if (accepts_merge(subclusters_[e], old_cent,
                              nodes_[node_id].centroid_popcounts[idx], nominee,
                              new_sum_kq, new_sum_kqsq, new_pop, cent_sum)) {
                merge_subcluster(node_id, idx, nominee, new_cent, new_pop,
                                 new_sum_kq, new_sum_kqsq, true);
                return false;
            }
            append_nominee(node_id, nominee);
            return static_cast<int>(nodes_[node_id].subclusters.size()) >
                   nodes_[node_id].branching_factor;
        }
        const int32_t child = subclusters_[e].child;
        if (insert_bf_subcluster(child, nominee)) {
            SplitResult split_result = split(child);
            nodes_[node_id].subclusters[idx] = split_result.subcluster1;
            set_centroid_row(node_id, idx, split_result.centroid1.data(),
                             split_result.pop1);
            free_subcluster(e);
            append_subcluster(node_id, split_result.subcluster2,
                              split_result.centroid2.data(), split_result.pop2);
            return static_cast<int>(nodes_[node_id].subclusters.size()) >
                   nodes_[node_id].branching_factor;
        }
        // Update the tracking subcluster
        merged_centroid_and_sums(subclusters_[e], centroid_row(node_id, idx),
                                 nominee, new_cent, new_pop, cent_sum,
                                 new_sum_kq, new_sum_kqsq);
        merge_subcluster(node_id, idx, nominee, new_cent, new_pop, new_sum_kq,
                         new_sum_kqsq, false);
        return false;
    }

    void insert_root(const Nominee& nominee, int branching_factor) {
        if (insert_bf_subcluster(root_, nominee)) {
            SplitResult split_result = split(root_);
            const int32_t r = new_node(branching_factor, false);
            append_subcluster(r, split_result.subcluster1,
                              split_result.centroid1.data(), split_result.pop1);
            append_subcluster(r, split_result.subcluster2,
                              split_result.centroid2.data(), split_result.pop2);
            root_ = r;
        }
    }

    int n_features_ = 0, n_bytes_ = 0, w64_ = 0, n_bits_ = 0;
    MergeCriterion merge_{};
    std::vector<Node> nodes_;
    std::vector<Subcluster> subclusters_;
    std::vector<int32_t> free_subclusters_;
    std::vector<int64_t> mol_indices_, mol_indices_next_;
    int32_t root_ = -1, first_leaf_ = -1;
    // scratch
    std::vector<uint64_t> scratch_sum_a_, scratch_centroid_, scratch_fp_;
    std::vector<double> sims_a_, sims_b_;
};

// ---------------------------------------------------------------- pickling

struct Writer {
    std::string out;
    template <typename T>
    void put(const T& v) {
        out.append(reinterpret_cast<const char*>(&v), sizeof(T));
    }
    template <typename T>
    void vec(const std::vector<T>& v) {
        put<uint64_t>(v.size());
        out.append(reinterpret_cast<const char*>(v.data()),
                   sizeof(T) * v.size());
    }
};
struct Reader {
    const std::string& s;
    size_t pos = 0;
    template <typename T>
    T get() {
        if (pos + sizeof(T) > s.size()) {
            throw std::runtime_error("corrupt BitBirch tree state");
        }
        T v;
        std::memcpy(&v, s.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    template <typename T>
    std::vector<T> vec() {
        std::vector<T> v;
        vec(v);
        return v;
    }
    LinearSum linear_sum(uint8_t index) {
        switch (index) {
            case 0:
                return std::monostate{};
            case 1:
                return vec<uint8_t>();
            case 2:
                return vec<uint16_t>();
            case 3:
                return vec<uint32_t>();
            case 4:
                return vec<uint64_t>();
            default:
                throw std::runtime_error("corrupt BitBirch tree state");
        }
    }
    template <typename T>
    void vec(std::vector<T>& v) {
        const uint64_t n = get<uint64_t>();
        if (n > (s.size() - pos) / sizeof(T)) {
            throw std::runtime_error("corrupt BitBirch tree state");
        }
        v.resize(n);
        std::memcpy(v.data(), s.data() + pos, sizeof(T) * n);
        pos += sizeof(T) * n;
    }
};
constexpr uint64_t kMagic = 0x3165657274626262ull;  // "bbbtree1"

std::string Tree::serialize() const {
    Writer w;
    w.put(kMagic);
    w.put<int32_t>(n_features_);
    w.put<int32_t>(root_);
    w.put<int32_t>(first_leaf_);
    w.vec(mol_indices_);
    w.vec(mol_indices_next_);
    w.vec(free_subclusters_);
    w.put<uint64_t>(nodes_.size());
    for (const Node& node : nodes_) {
        w.put<int32_t>(node.branching_factor);
        w.put<uint8_t>(node.is_leaf);
        w.put<int32_t>(node.prev_leaf);
        w.put<int32_t>(node.next_leaf);
        w.vec(node.subclusters);
        w.vec(node.centroids);
        w.vec(node.centroid_popcounts);
    }
    w.put<uint64_t>(subclusters_.size());
    for (const Subcluster& subcluster : subclusters_) {
        w.put(subcluster.n_samples);
        w.put(subcluster.sum_kq);
        w.put(subcluster.sum_kqsq);
        w.put(subcluster.child);
        w.put<uint8_t>(static_cast<uint8_t>(subcluster.linear_sum.index()));
        w.put(subcluster.mol_indices_head);
        w.put(subcluster.mol_indices_tail);
        std::visit(
            [&](const auto& ls) {
                if constexpr (!std::is_same_v<std::decay_t<decltype(ls)>,
                                              std::monostate>) {
                    w.vec(ls);
                }
            },
            subcluster.linear_sum);
    }
    return std::move(w.out);
}

Tree Tree::deserialize(const std::string& s) {
    Reader r{s};
    if (r.get<uint64_t>() != kMagic) {
        throw std::runtime_error("not a BitBirch tree state");
    }
    Tree t(r.get<int32_t>());
    t.root_ = r.get<int32_t>();
    t.first_leaf_ = r.get<int32_t>();
    r.vec(t.mol_indices_);
    r.vec(t.mol_indices_next_);
    r.vec(t.free_subclusters_);
    t.nodes_.resize(r.get<uint64_t>());
    for (Node& node : t.nodes_) {
        node.branching_factor = r.get<int32_t>();
        node.is_leaf = r.get<uint8_t>() != 0;
        node.prev_leaf = r.get<int32_t>();
        node.next_leaf = r.get<int32_t>();
        r.vec(node.subclusters);
        r.vec(node.centroids);
        r.vec(node.centroid_popcounts);
    }
    t.subclusters_.resize(r.get<uint64_t>());
    for (Subcluster& subcluster : t.subclusters_) {
        subcluster.n_samples = r.get<uint64_t>();
        subcluster.sum_kq = r.get<uint64_t>();
        subcluster.sum_kqsq = r.get<uint64_t>();
        subcluster.child = r.get<int32_t>();
        const uint8_t linear_sum_index = r.get<uint8_t>();
        subcluster.mol_indices_head = r.get<int64_t>();
        subcluster.mol_indices_tail = r.get<int64_t>();
        subcluster.linear_sum = r.linear_sum(linear_sum_index);
    }
    return t;
}

// ------------------------------------------------------------- batched fit

void cpu_relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && defined(_M_X64)
    _mm_pause();
#endif
}

// Threads that wait for work by spinning. A batched fit has thousands of short
// parallel phases separated by serial work, and waking sleeping threads takes
// longer than many of the phases. A phase waits only for the threads that
// joined it, so a descheduled idle thread never holds up a phase; idle threads
// yield the CPU after spinning for a while. This is how OpenMP runtimes wait
// under OMP_WAIT_POLICY=active, but the threads exist only for one fit.
//
// parallel_for stores its loop body in job_, which refers to local variables
// of that call, then opens a phase and wakes the workers. A worker runs job_
// only if it finds the phase open after adding itself to active_, and
// parallel_for returns only after closing the phase and seeing active_ at 0.
// So job_ is set before any worker reads it, and the variables it refers to
// outlive every worker that runs it.
class SpinPool {
   public:
    explicit SpinPool(int num_threads)
        : num_threads_(std::max(1, num_threads)) {
        try {
            for (int id = 1; id < num_threads_; ++id) {
                workers_.emplace_back([this, id] { work(id); });
            }
        } catch (...) {
            // A thread could not be created: stop the ones that were
            stop_and_join();
            throw;
        }
    }
    SpinPool(const SpinPool&) = delete;
    SpinPool& operator=(const SpinPool&) = delete;
    ~SpinPool() { stop_and_join(); }
    int num_threads() const { return num_threads_; }

    // f(index, thread) for index in [0, count), handed out in chunks
    template <typename F>
    void parallel_for(int64_t count, int64_t chunk, F&& f) {
        if (count <= 0) {
            return;
        }
        if (num_threads_ == 1 || count <= chunk) {
            for (int64_t i = 0; i < count; ++i) {
                f(i, 0);
            }
            return;
        }
        std::atomic<int64_t> next{0};
        std::exception_ptr error;
        std::atomic<bool> failed{false};
        auto body = [&](int thread) {
            try {
                for (;;) {
                    const int64_t begin =
                        next.fetch_add(chunk, std::memory_order_relaxed);
                    if (begin >= count ||
                        failed.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const int64_t end = std::min(count, begin + chunk);
                    for (int64_t i = begin; i < end; ++i) {
                        f(i, thread);
                    }
                }
            } catch (...) {
                if (!failed.exchange(true)) {
                    error = std::current_exception();
                }
            }
        };
        job_ = body;
        open_.store(true);
        generation_.fetch_add(1);
        body(0);
        open_.store(false);
        while (active_.load() != 0) {
            cpu_relax();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }

   private:
    void stop_and_join() {
        stop_.store(true);
        generation_.fetch_add(1);
        for (auto& w : workers_) {
            w.join();
        }
    }

    void work(int id) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g;
            for (int spins = 0;
                 (g = generation_.load(std::memory_order_acquire)) == seen;
                 ++spins) {
                if (spins < kSpinsBeforeYield) {
                    cpu_relax();
                } else {
                    std::this_thread::yield();
                }
            }
            seen = g;
            if (stop_.load()) {
                return;
            }
            active_.fetch_add(1);
            if (open_.load()) {
                job_(id);
            }
            active_.fetch_sub(1);
        }
    }

    // An idle worker spins this many times before it starts to yield the CPU
    static constexpr int kSpinsBeforeYield = 20000;

    int num_threads_;
    std::vector<std::thread> workers_;
    std::function<void(int)> job_;
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> active_{0};
    std::atomic<bool> open_{false};
    std::atomic<bool> stop_{false};
};

// The first kWarmupRows rows are fitted one by one: several rows of a batch
// are not merged into a subcluster together, as in
// nvmolkit.clustering.bitbirch. Changing the value changes the clusters.
constexpr int kWarmupRows = 16384;
// How much work a thread takes at a time. Small chunks spread uneven work
// better, large chunks mean fewer trips to the shared counter.
// Rows, when counting their bits or copying them
constexpr int kScanChunkRows = 4096;
// Rows, when routing them to leaves
constexpr int kRouteChunkRows = 4;
// Positions of overflowing leaves (least_similar_after)
constexpr int kSeedChunkPositions = 2;
// Words of a linear sum
constexpr int kSumChunkWords = 4;
// A summary with at least this many new rows below it is refreshed in chunks
// of kSumChunkWords words, one task per chunk, instead of as one task
constexpr int kChunkedRefreshRows = 64;

// Similarity of batched fits as an exact fraction: Tanimoto, but 1 for two
// empty fingerprints. Fractions are compared by cross multiplication, which
// avoids a division per candidate.
struct Similarity {
    uint64_t num, den;
};

Similarity batched_sim(uint32_t intersection, uint32_t pop_a, uint32_t pop_b) {
    const uint32_t union_count = pop_a + pop_b - intersection;
    return union_count == 0 ? Similarity{1, 1}
                            : Similarity{intersection, union_count};
}

bool operator<(Similarity a, Similarity b) {
    return a.num * b.den < b.num * a.den;
}

bool operator>(Similarity a, Similarity b) { return b < a; }

bool operator==(Similarity a, Similarity b) {
    return a.num * b.den == b.num * a.den;
}

// No similarity is below kMinSimilarity, and all are below kMaxSimilarity
constexpr Similarity kMinSimilarity{0, 1};
constexpr Similarity kMaxSimilarity{2, 1};

// Batched, multithreaded fit into an empty Tree. A different algorithm from
// serial insertion:
//   - the rows of a batch are routed against the tree as it was at the start
//     of a round, and the batch takes as many rounds as it needs
//   - rows of a batch that chose the same subcluster can be merged into it
//     together
//   - nodes are split by their exact least similar pair of subclusters
//   - the merge test is common >= threshold * (common + mismatches)
//     (passes_diameter_test). This is the 'diameter' criterion, but not
//     always the same as the isim() >= threshold of serial insertion
//   - two empty fingerprints have similarity 1 (0 in serial insertion)
// It gives the same clusters as nvmolkit.clustering.bitbirch for the same
// input order, threshold, branching factor and batch size, for any number of
// threads. Like the serial tree it keeps the sums of a subcluster in 64 bits,
// which can overflow from about 10^8 fingerprints in one subcluster (inner
// summaries of very large fits): the equality with nvmolkit was not checked
// at that scale.
//
// Words used below: a row is an input fingerprint, and it is placed once it
// is in a subcluster of a leaf. pos is the position of a subcluster in its
// node. The summary of a node is the subcluster of its parent that holds the
// sums of the node.
//
// A round (run_round) places as many of the unplaced rows of the batch as it
// can. Its steps run one after the other, and each one is a parallel loop
// unless it says serial:
//   1. Route each unplaced row down the inner nodes to a leaf. The tree is
//      only read.
//   2. Per leaf with routed rows (fit_leaf): after the first kWarmupRows
//      rows, test every row against its closest subcluster of the leaf, then
//      merge the rows that chose the same subcluster as a group
//      (merge_group). Then place the other rows one by one in batch order,
//      until the leaf overflows. Rows left over wait for the next round.
//   3. Add the rows placed this round to the summaries above them, level by
//      level (refresh_summaries): one task per changed node, or one task per
//      range of words for a node with many rows.
//   4. Find the least similar pair (the seeds) and the two halves of every
//      overflowing leaf (find_leaf_splits).
//   5. Serial: split the overflowing leaves by ascending node id, and the
//      inner nodes that overflow in turn (split_leaves). The summaries of
//      the split nodes are recomputed in parallel (summarize).
// Ties: the closest subcluster is the first maximum in node order, the least
// similar pair the first minimum in (i, j) order.
//
// Threads only change the subclusters and the centroid rows of the leaf or
// summary they own (for a summary refreshed by several tasks, the bits of
// their range of words). Before each parallel loop, the serial code makes
// room for the subclusters the loop can create, which then only take ids from
// a counter, so the subclusters of the tree never move while threads use them.
class BatchedFit {
   public:
    // fps: num_rows packed rows of tree.n_bytes() bytes each
    BatchedFit(Tree& tree, const uint8_t* fps, int num_rows, double threshold,
               int branching_factor, int batch_size, SpinPool& pool)
        : tree_(tree),
          fps_(fps),
          num_rows_(num_rows),
          input_row_bytes_(static_cast<size_t>(tree.n_bytes())),
          row_bytes_(tree.row_bytes()),
          w64_(tree.w64_),
          n_bits_(tree.n_bits_),
          threshold_(threshold),
          branching_factor_(branching_factor),
          batch_size_(batch_size),
          pool_(pool) {
        fp_popcounts_.resize(num_rows);
        pool_.parallel_for(num_rows, kScanChunkRows, [&](int64_t i, int) {
            fp_popcounts_[i] =
                popcount(fps_ + static_cast<size_t>(i) * input_row_bytes_,
                         input_row_bytes_);
        });
        row_subcluster_.assign(num_rows, -1);
        thread_scratch_.resize(pool_.num_threads());
        for (ThreadScratch& scratch : thread_scratch_) {
            scratch.counts.count.assign(n_bits_, 0);
        }
        zero_row_.assign(w64_, 0);
        root_ = new_node(true, -1, -1);
    }

    // after_round() is called on the calling thread after every round
    template <typename AfterRound>
    void run(AfterRound&& after_round) {
        const int max_batch = std::min(batch_size_, num_rows_);
        round_.row_leaf.resize(max_batch);
        if (input_row_bytes_ != row_bytes_) {
            padded_batch_.assign(static_cast<size_t>(max_batch) * row_bytes_,
                                 0);
        }
        for (int begin = 0; begin < num_rows_;) {
            // The warm-up rows and the rest are never in the same batch
            const bool merge_groups = begin >= kWarmupRows;
            const int limit =
                merge_groups ? num_rows_ : std::min(kWarmupRows, num_rows_);
            const int count = std::min(max_batch, limit - begin);
            load_batch(begin, count);
            int unplaced = count;
            while (unplaced > 0) {
                run_round(begin, count, merge_groups);
                after_round();
                int still_unplaced = 0;
                for (int i = begin; i < begin + count; ++i) {
                    still_unplaced += row_subcluster_[i] < 0;
                }
                if (still_unplaced >= unplaced) {
                    throw std::runtime_error(
                        "batched BitBirch fit failed to make progress");
                }
                unplaced = still_unplaced;
            }
            begin += count;
        }
    }

    // Set the root, the leaf chain (depth first order) and the molecule
    // indices of the tree (ids[row], or start + row if ids is null; in row
    // order within each subcluster)
    void finish(const int64_t* ids, int64_t start) {
        std::vector<int32_t> leaves;
        std::vector<int32_t> stack{root_};
        while (!stack.empty()) {
            const int32_t node_id = stack.back();
            stack.pop_back();
            const Node& node = tree_.nodes_[node_id];
            if (node.is_leaf) {
                leaves.push_back(node_id);
                continue;
            }
            for (size_t i = node.subclusters.size(); i-- > 0;) {
                stack.push_back(tree_.subclusters_[node.subclusters[i]].child);
            }
        }
        for (size_t i = 0; i < leaves.size(); ++i) {
            Node& leaf = tree_.nodes_[leaves[i]];
            leaf.prev_leaf = i == 0 ? -1 : leaves[i - 1];
            leaf.next_leaf = i + 1 == leaves.size() ? -1 : leaves[i + 1];
        }
        tree_.mol_indices_.resize(num_rows_);
        tree_.mol_indices_next_.resize(num_rows_);
        for (int i = num_rows_ - 1; i >= 0; --i) {
            tree_.mol_indices_[i] = ids ? ids[i] : start + i;
            Subcluster& subcluster = tree_.subclusters_[row_subcluster_[i]];
            tree_.mol_indices_next_[i] = subcluster.mol_indices_head;
            if (subcluster.mol_indices_head < 0) {
                subcluster.mol_indices_tail = i;
            }
            subcluster.mol_indices_head = i;
        }
        tree_.subclusters_.resize(num_subclusters_.load());
        tree_.subclusters_.shrink_to_fit();
        tree_.first_leaf_ = leaves[0];
        tree_.root_ = root_;
    }

   private:
    // A routed row and its leaf
    struct LeafRow {
        int32_t leaf;
        int row;
    };
    // The rows of one leaf: leaf_rows[begin:end]
    struct LeafRowRange {
        int begin, end;
    };
    // A row that passes the merge test with the subcluster at position pos of
    // its leaf; ordered by pos, then row
    struct Proposal {
        int pos, row;
        bool operator<(const Proposal& other) const {
            return pos != other.pos ? pos < other.pos : row < other.row;
        }
    };
    // One call of least_similar_after: position pos of
    // overflowing_leaves[split]
    struct SeedTask {
        int split, pos;
    };
    // Refresh of words [w0, w1) of the summary of a node. whole: all the
    // words, as the only task of that summary
    struct SummaryTask {
        int32_t node_id;
        int w0, w1;
        bool whole;
    };
    // Counts per bit over some rows
    struct BitCounts {
        std::vector<uint32_t> count;  // all zero between uses
        std::vector<int> touched;     // the bits with a nonzero count
        void clear() {
            for (const int p : touched) {
                count[p] = 0;
            }
            touched.clear();
        }
    };

    // What the fit keeps for each node of the tree. The members after
    // parent_pos are only set during a round, for nodes with routed rows
    // below them, and refresh_summaries clears them again
    struct NodeInfo {
        int32_t parent;    // -1: the root
        int parent_pos;    // position of the summary of the node in its parent
        int num_rows = 0;  // rows routed to the node or below it
        int leaf_row_range = -1;  // leaves: index in leaf_row_ranges
        int placed_slot = -1;     // index in placed_rows
    };
    // Scratch of one thread
    struct ThreadScratch {
        BitCounts counts;
        std::vector<Proposal> proposals;
    };
    // Scratch of a round: the routed rows grouped by leaf (group_by_leaf) and
    // the refresh of the summaries above them
    struct RoundScratch {
        std::vector<int32_t> row_leaf;  // leaf each batch row is routed to
        std::vector<int32_t> routed_leaves;
        std::vector<LeafRow> leaf_rows;
        std::vector<LeafRowRange> leaf_row_ranges;
        std::vector<std::vector<int32_t>> levels;   // changed nodes per level
        std::vector<std::vector<int>> placed_rows;  // per changed node
        std::vector<int32_t> chunked_nodes;
        std::vector<SummaryTask> summary_tasks;
        std::vector<std::pair<uint64_t, uint64_t>> summary_task_sums;
    };
    // Scratch of the splits of a round
    struct SplitScratch {
        std::vector<int32_t> overflowing_leaves;
        std::vector<SeedTask> seed_tasks;
        std::vector<int> seed_task_offset;  // first seed task of each split
        std::vector<std::pair<Similarity, int>> seed_task_best;
        std::vector<std::vector<int>> halves1, halves2;
        std::vector<std::vector<uint64_t>> dense_sums;  // of linear sums
    };

    // Row of the current batch, as whole 64 bit words
    const uint8_t* fp(int row) const {
        return batch_fps_ +
               static_cast<size_t>(row - batch_begin_) * row_bytes_;
    }
    Node& node_at(int32_t node_id) { return tree_.nodes_[node_id]; }
    int size(int32_t node_id) const {
        return static_cast<int>(tree_.nodes_[node_id].subclusters.size());
    }
    Subcluster& subcluster_at(int32_t node_id, int pos) {
        return tree_.subclusters_[tree_.nodes_[node_id].subclusters[pos]];
    }
    // The summary of a node in its parent
    Subcluster& summary_of(int32_t node_id) {
        return subcluster_at(node_info_[node_id].parent,
                             node_info_[node_id].parent_pos);
    }
    uint64_t* centroid_row(int32_t node_id, int pos) {
        return tree_.centroid_row(node_id, pos);
    }
    uint32_t& centroid_popcount(int32_t node_id, int pos) {
        return tree_.nodes_[node_id].centroid_popcounts[pos];
    }

    // Make the rows of a batch readable as whole 64 bit words (fp): the
    // input rows, or zero padded copies of them if they are not whole words
    void load_batch(int begin, int count) {
        const uint8_t* rows =
            fps_ + static_cast<size_t>(begin) * input_row_bytes_;
        batch_begin_ = begin;
        batch_fps_ = rows;
        if (input_row_bytes_ == row_bytes_) {
            return;
        }
        // The padding after each row was zeroed in run() and is never written
        batch_fps_ = padded_batch_.data();
        pool_.parallel_for(count, kScanChunkRows, [&](int64_t i, int) {
            std::memcpy(padded_batch_.data() + i * row_bytes_,
                        rows + i * input_row_bytes_, input_row_bytes_);
        });
    }

    // Serial phases only (nodes_ may move)
    int32_t new_node(bool leaf, int32_t parent, int parent_pos) {
        const int32_t node_id = tree_.new_node(branching_factor_, leaf);
        node_info_.push_back({parent, parent_pos});
        return node_id;
    }

    // Serial: room for count more subclusters
    void make_room_for_subclusters(size_t count) {
        const size_t needed = num_subclusters_.load() + count;
        if (tree_.subclusters_.size() < needed) {
            check_id_space(needed);
            tree_.subclusters_.resize(needed);
        }
    }

    int32_t new_subcluster() {
        const int32_t e = num_subclusters_.fetch_add(1);
        if (static_cast<size_t>(e) >= tree_.subclusters_.size()) {
            throw std::logic_error("batched BitBirch: no room for subclusters");
        }
        return e;
    }

    // The merge test for a subcluster with these sums:
    // common >= threshold * (common + mismatches). Over all bits and all
    // pairs of its fingerprints, common counts the pairs where both have the
    // bit, and mismatches those where only one has it.
    bool passes_diameter_test(uint64_t sum_kq, uint64_t sum_kqsq,
                              uint64_t n_samples) const {
        if (n_samples <= 1) {
            return threshold_ <= 1.0;
        }
        const uint64_t common = (sum_kqsq - sum_kq) / 2;
        const double denominator =
            static_cast<double>(common + (n_samples * sum_kq - sum_kqsq));
        return denominator > 0.0
                   ? static_cast<double>(common) >= threshold_ * denominator
                   : threshold_ <= 1.0;
    }

    // Sum of the linear sum of the subcluster over the set bits of row
    uint64_t linear_sum_dot(int32_t node_id, int pos, int row) {
        const Subcluster& subcluster = subcluster_at(node_id, pos);
        if (std::holds_alternative<std::monostate>(subcluster.linear_sum)) {
            uint32_t intersection = 0;
            for_each_intersection_count(
                bytes(centroid_row(node_id, pos)), 1, row_bytes_, fp(row),
                [&](size_t, uint32_t count) { intersection = count; });
            return subcluster.n_samples * intersection;
        }
        uint64_t dot = 0;
        with_stored_linear_sum(subcluster.linear_sum, [&](const auto* ls) {
            for_each_set_bit(fp(row), row_bytes_, [&](int p) { dot += ls[p]; });
        });
        return dot;
    }

    bool row_passes_diameter_test(int32_t node_id, int pos, int row) {
        const Subcluster& subcluster = subcluster_at(node_id, pos);
        const uint64_t pop = fp_popcounts_[row];
        return passes_diameter_test(
            subcluster.sum_kq + pop,
            subcluster.sum_kqsq + 2 * linear_sum_dot(node_id, pos, row) + pop,
            subcluster.n_samples + 1);
    }

    // Update words [w0, w1) of the centroid of a subcluster after
    // fingerprints were added to it. for_changed(visit) must call visit(p)
    // for every bit p of those words whose sum grew. A bit is set if at
    // least half of the fingerprints have it. That number only grows, so a
    // clear bit whose sum did not grow stays clear: only the set bits and the
    // visited bits are checked. The caller updates the popcount afterwards
    // (update_centroid_popcount).
    template <typename ForChanged>
    void recheck_centroid_bits(int32_t node_id, int pos, int w0, int w1,
                               ForChanged&& for_changed) {
        const Subcluster& subcluster = subcluster_at(node_id, pos);
        const uint64_t majority =
            subcluster.n_samples / 2 + subcluster.n_samples % 2;
        uint64_t* c = centroid_row(node_id, pos);
        with_stored_linear_sum(subcluster.linear_sum, [&](const auto* ls) {
            for (int k = w0; k < w1; ++k) {
                uint64_t keep = c[k];
                for (uint64_t w = c[k]; w; w &= w - 1) {
                    const int b = count_trailing_zeros(w);
                    if (ls[k * 64 + b] < majority) {
                        keep &= ~(uint64_t{1} << b);
                    }
                }
                c[k] = keep;
            }
            for_changed([&](int p) {
                if (ls[p] >= majority) {
                    c[p >> 6] |= uint64_t{1} << (p & 63);
                }
            });
        });
    }

    // As recheck_centroid_bits, for a list of changed bits
    void recheck_listed_centroid_bits(int32_t node_id, int pos, int w0, int w1,
                                      const std::vector<int>& changed) {
        recheck_centroid_bits(node_id, pos, w0, w1, [&](auto&& visit) {
            for (const int p : changed) {
                visit(p);
            }
        });
    }

    void update_centroid_popcount(int32_t node_id, int pos) {
        centroid_popcount(node_id, pos) =
            popcount(bytes(centroid_row(node_id, pos)), row_bytes_);
    }

    // Add the set bits in words [w0, w1) of row to counts
    void count_row_bits(int row, int w0, int w1, BitCounts& counts) {
        for_each_set_bit(fp(row) + 8 * static_cast<size_t>(w0),
                         8 * static_cast<size_t>(w1 - w0), [&](int p) {
                             const int bit = 64 * w0 + p;
                             if (counts.count[bit]++ == 0) {
                                 counts.touched.push_back(bit);
                             }
                         });
    }

    // Add counts to the linear sum of a subcluster. Its storage must have
    // been widened for its new number of fingerprints (widen_linear_sum),
    // which no sum can exceed. Returns what this adds to sum_kq and sum_kqsq.
    std::pair<uint64_t, uint64_t> add_counts(Subcluster& subcluster,
                                             const BitCounts& counts) {
        uint64_t add_kq = 0, add_kqsq = 0;
        with_stored_linear_sum(subcluster.linear_sum, [&](auto* ls) {
            using V = std::remove_reference_t<decltype(*ls)>;
            for (const int p : counts.touched) {
                const uint64_t count = counts.count[p], sum = ls[p];
                add_kq += count;
                add_kqsq += 2 * sum * count + count * count;
                ls[p] = static_cast<V>(sum + count);
            }
        });
        return {add_kq, add_kqsq};
    }

    void add_fingerprint(int32_t node_id, int pos, int row) {
        Subcluster& subcluster = subcluster_at(node_id, pos);
        const uint64_t n_samples = subcluster.n_samples + 1;
        tree_.widen_linear_sum(subcluster, centroid_row(node_id, pos),
                               n_samples);
        uint64_t dot = 0;
        with_stored_linear_sum(subcluster.linear_sum, [&](auto* ls) {
            for_each_set_bit(fp(row), row_bytes_,
                             [&](int p) { dot += ls[p]++; });
        });
        const uint64_t pop = fp_popcounts_[row];
        subcluster.n_samples = n_samples;
        subcluster.sum_kq += pop;
        subcluster.sum_kqsq += 2 * dot + pop;
        recheck_centroid_bits(node_id, pos, 0, w64_, [&](auto&& visit) {
            for_each_set_bit(fp(row), row_bytes_, visit);
        });
        update_centroid_popcount(node_id, pos);
        row_subcluster_[row] = node_at(node_id).subclusters[pos];
    }

    void append_new_leaf_subcluster(int32_t leaf, int row) {
        const int32_t e = new_subcluster();
        Subcluster& subcluster = tree_.subclusters_[e];
        subcluster.n_samples = 1;
        subcluster.sum_kq = subcluster.sum_kqsq = fp_popcounts_[row];
        tree_.append_subcluster(leaf, e, fp(row), fp_popcounts_[row]);
        row_subcluster_[row] = e;
    }

    // Position of the closest subcluster (first maximum in node order)
    int closest_pos(int32_t node_id, int row) {
        const Node& node = tree_.nodes_[node_id];
        const uint32_t row_pop = fp_popcounts_[row];
        int best = -1;
        Similarity best_sim = kMinSimilarity;
        for_each_intersection_count(
            bytes(node.centroids.data()), node.subclusters.size(), row_bytes_,
            fp(row), [&](size_t i, uint32_t intersection) {
                const Similarity sim = batched_sim(
                    intersection, node.centroid_popcounts[i], row_pop);
                if (best < 0 || sim > best_sim) {
                    best_sim = sim;
                    best = static_cast<int>(i);
                }
            });
        return best;
    }

    // Set the summaries of the nodes to the sums of their subclusters, one
    // task per range of words of each node
    void summarize(const std::vector<int32_t>& nodes) {
        if (nodes.empty()) {
            return;
        }
        std::vector<std::vector<uint64_t>>& dense_sums = splits_.dense_sums;
        if (dense_sums.size() < nodes.size()) {
            dense_sums.resize(nodes.size(), std::vector<uint64_t>(n_bits_));
        }
        const int chunks = num_word_chunks();
        pool_.parallel_for(
            static_cast<int64_t>(nodes.size()) * chunks, 1,
            [&](int64_t task, int) {
                const int32_t node_id = nodes[task / chunks];
                std::vector<uint64_t>& dense = dense_sums[task / chunks];
                const int w0 = static_cast<int>(task % chunks) * kSumChunkWords;
                const int w1 = std::min(w64_, w0 + kSumChunkWords);
                std::fill(dense.begin() + w0 * 64, dense.begin() + w1 * 64, 0);
                for (int pos = 0; pos < size(node_id); ++pos) {
                    const Subcluster& child = subcluster_at(node_id, pos);
                    if (std::holds_alternative<std::monostate>(
                            child.linear_sum)) {
                        const uint64_t* c = centroid_row(node_id, pos);
                        for_each_set_bit(
                            bytes(c + w0), 8 * static_cast<size_t>(w1 - w0),
                            [&](int p) {
                                dense[w0 * 64 + p] += child.n_samples;
                            });
                        continue;
                    }
                    with_stored_linear_sum(
                        child.linear_sum, [&](const auto* ls) {
                            for (int p = w0 * 64; p < w1 * 64; ++p) {
                                dense[p] += ls[p];
                            }
                        });
                }
            });
        pool_.parallel_for(
            static_cast<int64_t>(nodes.size()), 1, [&](int64_t k, int) {
                const int32_t node_id = nodes[k];
                const int32_t parent = node_info_[node_id].parent;
                const int pos = node_info_[node_id].parent_pos;
                Subcluster& target = subcluster_at(parent, pos);
                uint64_t n_samples = 0;
                for (int i = 0; i < size(node_id); ++i) {
                    n_samples += subcluster_at(node_id, i).n_samples;
                }
                const uint64_t* dense = dense_sums[k].data();
                target.n_samples = n_samples;
                tree_.store_linear_sum(target, dense, n_samples);
                tree_.centroid_and_sums(dense, n_samples,
                                        centroid_row(parent, pos),
                                        centroid_popcount(parent, pos),
                                        target.sum_kq, target.sum_kqsq);
            });
    }

    // Number of ranges of kSumChunkWords words in a row
    int num_word_chunks() const {
        return (w64_ + kSumChunkWords - 1) / kSumChunkWords;
    }

    // The subcluster after position i that is least similar to the one at i
    // (first minimum over j > i), and that similarity
    std::pair<Similarity, int> least_similar_after(int32_t node_id, int i) {
        const Node& node = tree_.nodes_[node_id];
        const uint64_t* rows = node.centroids.data();
        const uint32_t* pops = node.centroid_popcounts.data();
        Similarity best = kMaxSimilarity;
        int best_j = -1;
        for_each_intersection_count(
            bytes(rows + static_cast<size_t>(i + 1) * w64_),
            node.subclusters.size() - i - 1, row_bytes_,
            bytes(rows + static_cast<size_t>(i) * w64_),
            [&](size_t k, uint32_t intersection) {
                const int j = i + 1 + static_cast<int>(k);
                const Similarity sim =
                    batched_sim(intersection, pops[i], pops[j]);
                if (sim < best) {
                    best = sim;
                    best_j = j;
                }
            });
        return {best, best_j};
    }

    // The least similar pair of positions (i, j) of a node, given
    // least_similar_after for its first count positions; ties to the smallest
    // (i, j)
    static std::pair<int, int> least_similar_pair(
        const std::pair<Similarity, int>* least_after, int count) {
        Similarity best = kMaxSimilarity;
        int pos1 = -1, pos2 = -1;
        for (int i = 0; i < count; ++i) {
            if (least_after[i].first < best) {
                best = least_after[i].first;
                pos1 = i;
                pos2 = least_after[i].second;
            }
        }
        return {pos1, pos2};
    }

    // The seeds of a split: the exact least similar pair (positions) of a
    // node
    std::pair<int, int> find_seeds(int32_t node_id) {
        std::vector<std::pair<Similarity, int>> least_after(size(node_id) - 1);
        for (int i = 0; i + 1 < size(node_id); ++i) {
            least_after[i] = least_similar_after(node_id, i);
        }
        return least_similar_pair(least_after.data(),
                                  static_cast<int>(least_after.size()));
    }

    // The positions of the two halves of a split with seeds pos1 and pos2: in
    // node order, each subcluster goes to the more similar seed (ties to the
    // smaller half, then the first one), and no half gets more than half
    // (rounded up) of the subclusters
    void split_halves(int32_t node_id, int pos1, int pos2,
                      std::vector<int>& half1, std::vector<int>& half2) {
        const Node& node = tree_.nodes_[node_id];
        const int num = static_cast<int>(node.subclusters.size());
        const int max_half = (num + 1) / 2;
        const uint8_t* rows = bytes(node.centroids.data());
        const uint32_t* pops = node.centroid_popcounts.data();
        std::vector<Similarity> sims1(num), sims2(num);
        for_each_intersection_count(
            rows, num, row_bytes_, rows + pos1 * row_bytes_,
            [&](size_t i, uint32_t intersection) {
                sims1[i] = batched_sim(intersection, pops[i], pops[pos1]);
            });
        for_each_intersection_count(
            rows, num, row_bytes_, rows + pos2 * row_bytes_,
            [&](size_t i, uint32_t intersection) {
                sims2[i] = batched_sim(intersection, pops[i], pops[pos2]);
            });
        half1.assign(1, pos1);
        half2.assign(1, pos2);
        for (int i = 0; i < num; ++i) {
            if (i == pos1 || i == pos2) {
                continue;
            }
            const int size1 = static_cast<int>(half1.size());
            const int size2 = static_cast<int>(half2.size());
            bool to_first =
                sims1[i] > sims2[i] || (sims1[i] == sims2[i] && size1 <= size2);
            if (size1 >= max_half) {
                to_first = false;
            } else if (size2 >= max_half) {
                to_first = true;
            }
            (to_first ? half1 : half2).push_back(i);
        }
    }

    // Keep half1 in node node_id and move half2 to the (empty) node sibling
    void apply_split(int32_t node_id, int32_t sibling,
                     const std::vector<int>& half1,
                     const std::vector<int>& half2) {
        const std::vector<int32_t> old_subclusters =
            node_at(node_id).subclusters;
        const std::vector<uint64_t> old_rows = node_at(node_id).centroids;
        const std::vector<uint32_t> old_pops =
            node_at(node_id).centroid_popcounts;
        node_at(node_id).subclusters.clear();
        for (const int pos : half1) {
            tree_.append_subcluster(node_id, old_subclusters[pos],
                                    old_rows.data() + pos * w64_,
                                    old_pops[pos]);
        }
        for (const int pos : half2) {
            tree_.append_subcluster(sibling, old_subclusters[pos],
                                    old_rows.data() + pos * w64_,
                                    old_pops[pos]);
        }
        if (!node_at(node_id).is_leaf) {
            for (const int32_t parent : {node_id, sibling}) {
                for (int pos = 0; pos < size(parent); ++pos) {
                    const int32_t child = subcluster_at(parent, pos).child;
                    node_info_[child].parent = parent;
                    node_info_[child].parent_pos = pos;
                }
            }
        }
    }

    // Add the summary of the new sibling of a split node to their parent (or
    // to a new root); returns the parent. Summaries are set by summarize().
    int32_t link_sibling(int32_t node_id, int32_t sibling) {
        make_room_for_subclusters(2);
        int32_t parent = node_info_[node_id].parent;
        if (parent < 0) {
            parent = new_node(false, -1, -1);
            const int32_t summary = new_subcluster();
            tree_.subclusters_[summary].child = node_id;
            tree_.append_subcluster(parent, summary, zero_row_.data(), 0);
            node_info_[node_id].parent = parent;
            node_info_[node_id].parent_pos = 0;
            root_ = parent;
        }
        const int32_t summary = new_subcluster();
        tree_.subclusters_[summary].child = sibling;
        node_info_[sibling].parent = parent;
        node_info_[sibling].parent_pos = size(parent);
        tree_.append_subcluster(parent, summary, zero_row_.data(), 0);
        return parent;
    }

    // Split an overflowing inner node, and its parents if they overflow
    void split_cascade(int32_t node_id) {
        std::vector<int> half1, half2;
        while (size(node_id) > branching_factor_) {
            const auto [pos1, pos2] = find_seeds(node_id);
            const int32_t old_parent = node_info_[node_id].parent;
            const int32_t sibling =
                new_node(node_at(node_id).is_leaf, old_parent, -1);
            split_halves(node_id, pos1, pos2, half1, half2);
            apply_split(node_id, sibling, half1, half2);
            const int32_t parent = link_sibling(node_id, sibling);
            summarize({node_id, sibling});
            if (old_parent < 0) {
                return;
            }
            node_id = parent;
        }
    }

    // proposals[begin:end] are the rows that chose one subcluster: add them
    // all if the merge test passes for them together, otherwise test and add
    // them one by one
    void merge_group(int32_t leaf, const std::vector<Proposal>& proposals,
                     int begin, int end, int thread) {
        BitCounts& counts = thread_scratch_[thread].counts;
        const int pos = proposals[begin].pos;
        Subcluster& subcluster = subcluster_at(leaf, pos);
        const uint64_t n_samples = subcluster.n_samples + (end - begin);
        uint64_t added = 0;
        for (int i = begin; i < end; ++i) {
            const int row = proposals[i].row;
            added += fp_popcounts_[row];
            count_row_bits(row, 0, w64_, counts);
        }
        // Sums of the merged subcluster: only counted bits change sum_kqsq
        const uint64_t sum_kq = subcluster.sum_kq + added;
        uint64_t sum_kqsq = subcluster.sum_kqsq;
        tree_.with_linear_sum(
            subcluster, centroid_row(leaf, pos), [&](auto get_ls) {
                for (const int p : counts.touched) {
                    const uint64_t count = counts.count[p];
                    sum_kqsq += 2 * get_ls(p) * count + count * count;
                }
            });
        if (passes_diameter_test(sum_kq, sum_kqsq, n_samples)) {
            tree_.widen_linear_sum(subcluster, centroid_row(leaf, pos),
                                   n_samples);
            add_counts(subcluster, counts);
            subcluster.n_samples = n_samples;
            subcluster.sum_kq = sum_kq;
            subcluster.sum_kqsq = sum_kqsq;
            recheck_listed_centroid_bits(leaf, pos, 0, w64_, counts.touched);
            update_centroid_popcount(leaf, pos);
            for (int i = begin; i < end; ++i) {
                row_subcluster_[proposals[i].row] =
                    node_at(leaf).subclusters[pos];
            }
        } else {
            for (int i = begin; i < end; ++i) {
                const int row = proposals[i].row;
                if (row_passes_diameter_test(leaf, pos, row)) {
                    add_fingerprint(leaf, pos, row);
                }
            }
        }
        counts.clear();
    }

    // The routed rows grouped by leaf (ascending leaf id, rows in batch
    // order), and the range of each leaf
    void group_by_leaf(int begin, int count) {
        round_.routed_leaves.clear();
        for (int i = 0; i < count; ++i) {
            const int32_t leaf = round_.row_leaf[i];
            if (leaf >= 0 && node_info_[leaf].num_rows++ == 0) {
                round_.routed_leaves.push_back(leaf);
            }
        }
        std::sort(round_.routed_leaves.begin(), round_.routed_leaves.end());
        // The ranges start empty, and grow as their rows are added
        round_.leaf_row_ranges.clear();
        int num_rows = 0;
        for (const int32_t leaf : round_.routed_leaves) {
            node_info_[leaf].leaf_row_range =
                static_cast<int>(round_.leaf_row_ranges.size());
            round_.leaf_row_ranges.push_back({num_rows, num_rows});
            num_rows += node_info_[leaf].num_rows;
        }
        round_.leaf_rows.resize(num_rows);
        for (int i = 0; i < count; ++i) {
            const int32_t leaf = round_.row_leaf[i];
            if (leaf >= 0) {
                LeafRowRange& range =
                    round_.leaf_row_ranges[node_info_[leaf].leaf_row_range];
                round_.leaf_rows[range.end++] = {leaf, begin + i};
            }
        }
    }

    // Place the rows routed to one leaf (leaf_row_ranges[r])
    void fit_leaf(int r, bool merge_groups, int thread) {
        const auto [begin, end] = round_.leaf_row_ranges[r];
        const std::vector<LeafRow>& leaf_rows = round_.leaf_rows;
        const int32_t leaf = leaf_rows[begin].leaf;
        if (merge_groups && size(leaf) > 0) {
            // Test every row against its closest subcluster before any row
            // is added, then merge the rows that chose the same subcluster
            std::vector<Proposal>& proposals =
                thread_scratch_[thread].proposals;
            proposals.clear();
            for (int i = begin; i < end; ++i) {
                const int row = leaf_rows[i].row;
                const int pos = closest_pos(leaf, row);
                if (row_passes_diameter_test(leaf, pos, row)) {
                    proposals.push_back({pos, row});
                }
            }
            std::sort(proposals.begin(), proposals.end());
            for (size_t g = 0; g < proposals.size();) {
                size_t g_end = g + 1;
                while (g_end < proposals.size() &&
                       proposals[g_end].pos == proposals[g].pos) {
                    ++g_end;
                }
                if (g_end - g == 1) {
                    // Already tested against this subcluster, which has not
                    // changed since
                    add_fingerprint(leaf, proposals[g].pos, proposals[g].row);
                } else {
                    merge_group(leaf, proposals, static_cast<int>(g),
                                static_cast<int>(g_end), thread);
                }
                g = g_end;
            }
        }
        // The rows not placed above, in batch order, until the leaf overflows.
        // The rest wait for the next round
        for (int i = begin; i < end; ++i) {
            const int row = leaf_rows[i].row;
            if (row_subcluster_[row] >= 0) {
                continue;
            }
            const int pos = size(leaf) == 0 ? -1 : closest_pos(leaf, row);
            if (pos >= 0 && row_passes_diameter_test(leaf, pos, row)) {
                add_fingerprint(leaf, pos, row);
            } else {
                append_new_leaf_subcluster(leaf, row);
            }
            if (size(leaf) > branching_factor_) {
                break;
            }
        }
    }

    // Add the rows placed this round to the summaries above them, level by
    // level. A summary with few rows is one task. One with many rows is
    // split in tasks per range of words, so that a node that got most of
    // the rows of the round does not hold up its level.
    void refresh_summaries() {
        if (round_.routed_leaves.empty()) {
            return;
        }
        int leaf_depth = 0;
        for (int32_t node_id = round_.routed_leaves[0];
             node_info_[node_id].parent >= 0;
             node_id = node_info_[node_id].parent) {
            ++leaf_depth;
        }
        // The nodes with routed rows below them (the root has no summary)
        std::vector<std::vector<int32_t>>& levels = round_.levels;
        levels.assign(leaf_depth + 1, {});
        size_t num_changed = 0;
        for (const int32_t leaf : round_.routed_leaves) {
            const int num_rows = node_info_[leaf].num_rows;
            int level = leaf_depth;
            for (int32_t node_id = leaf; node_info_[node_id].parent >= 0;
                 node_id = node_info_[node_id].parent, --level) {
                NodeInfo& info = node_info_[node_id];
                if (info.placed_slot < 0) {
                    info.placed_slot = static_cast<int>(num_changed++);
                    levels[level].push_back(node_id);
                }
                if (node_id != leaf) {
                    info.num_rows += num_rows;
                }
            }
        }
        if (round_.placed_rows.size() < num_changed) {
            round_.placed_rows.resize(num_changed);
        }
        for (int level = leaf_depth; level > 0; --level) {
            refresh_level(levels[level]);
        }
        for (int level = leaf_depth; level > 0; --level) {
            for (const int32_t node_id : levels[level]) {
                node_info_[node_id].num_rows = 0;
                node_info_[node_id].leaf_row_range = -1;
                node_info_[node_id].placed_slot = -1;
            }
        }
        if (leaf_depth == 0) {
            // The root is the only leaf
            node_info_[root_].num_rows = 0;
            node_info_[root_].leaf_row_range = -1;
        }
    }

    // Refresh the summaries of the changed nodes of one level
    void refresh_level(const std::vector<int32_t>& nodes) {
        const int chunks = num_word_chunks();
        std::vector<int32_t>& chunked_nodes = round_.chunked_nodes;
        std::vector<SummaryTask>& tasks = round_.summary_tasks;
        chunked_nodes.clear();
        tasks.clear();
        const auto is_chunked = [&](int32_t node_id) {
            return chunks > 1 &&
                   node_info_[node_id].num_rows >= kChunkedRefreshRows;
        };
        for (const int32_t node_id : nodes) {
            if (is_chunked(node_id)) {
                chunked_nodes.push_back(node_id);
                for (int w0 = 0; w0 < w64_; w0 += kSumChunkWords) {
                    tasks.push_back({node_id, w0,
                                     std::min(w64_, w0 + kSumChunkWords),
                                     false});
                }
            }
        }
        const size_t num_chunk_tasks = tasks.size();
        for (const int32_t node_id : nodes) {
            if (!is_chunked(node_id)) {
                tasks.push_back({node_id, 0, w64_, true});
            }
        }
        if (!chunked_nodes.empty()) {
            pool_.parallel_for(static_cast<int64_t>(chunked_nodes.size()), 1,
                               [&](int64_t k, int) {
                                   prepare_summary_refresh(chunked_nodes[k]);
                               });
        }
        std::vector<std::pair<uint64_t, uint64_t>>& sums =
            round_.summary_task_sums;
        sums.resize(tasks.size());
        pool_.parallel_for(static_cast<int64_t>(tasks.size()), 1,
                           [&](int64_t t, int thread) {
                               const SummaryTask& task = tasks[t];
                               if (task.whole) {
                                   prepare_summary_refresh(task.node_id);
                               }
                               sums[t] = refresh_summary_words(task, thread);
                               if (task.whole) {
                                   add_summary_sums(task.node_id, sums[t]);
                                   update_summary_popcount(task.node_id);
                               }
                           });
        for (size_t t = 0; t < num_chunk_tasks; ++t) {
            add_summary_sums(tasks[t].node_id, sums[t]);
        }
        for (const int32_t node_id : chunked_nodes) {
            update_summary_popcount(node_id);
        }
    }

    // The part of a refresh that is done once per summary: collect the rows
    // placed this round below a changed node (its own rows for a leaf, those
    // of its changed children otherwise), widen the linear sum of its summary
    // for them and set its number of fingerprints
    void prepare_summary_refresh(int32_t node_id) {
        const NodeInfo& info = node_info_[node_id];
        std::vector<int>& placed = round_.placed_rows[info.placed_slot];
        placed.clear();
        if (node_at(node_id).is_leaf) {
            const auto [begin, end] =
                round_.leaf_row_ranges[info.leaf_row_range];
            for (int i = begin; i < end; ++i) {
                const int row = round_.leaf_rows[i].row;
                if (row_subcluster_[row] >= 0) {
                    placed.push_back(row);
                }
            }
        } else {
            for (int pos = 0; pos < size(node_id); ++pos) {
                const int slot =
                    node_info_[subcluster_at(node_id, pos).child].placed_slot;
                if (slot >= 0) {
                    placed.insert(placed.end(),
                                  round_.placed_rows[slot].begin(),
                                  round_.placed_rows[slot].end());
                }
            }
        }
        Subcluster& summary = summary_of(node_id);
        const uint64_t n_samples = summary.n_samples + placed.size();
        tree_.widen_linear_sum(
            summary, centroid_row(info.parent, info.parent_pos), n_samples);
        summary.n_samples = n_samples;
    }

    // Add the rows placed below the node of the task to its summary, for the
    // bits in the words of the task; returns what that adds to sum_kq and
    // sum_kqsq
    std::pair<uint64_t, uint64_t> refresh_summary_words(const SummaryTask& task,
                                                        int thread) {
        const NodeInfo& info = node_info_[task.node_id];
        BitCounts& counts = thread_scratch_[thread].counts;
        for (const int row : round_.placed_rows[info.placed_slot]) {
            count_row_bits(row, task.w0, task.w1, counts);
        }
        const std::pair<uint64_t, uint64_t> sums =
            add_counts(summary_of(task.node_id), counts);
        recheck_listed_centroid_bits(info.parent, info.parent_pos, task.w0,
                                     task.w1, counts.touched);
        counts.clear();
        return sums;
    }

    void add_summary_sums(int32_t node_id, std::pair<uint64_t, uint64_t> sums) {
        Subcluster& summary = summary_of(node_id);
        summary.sum_kq += sums.first;
        summary.sum_kqsq += sums.second;
    }

    void update_summary_popcount(int32_t node_id) {
        update_centroid_popcount(node_info_[node_id].parent,
                                 node_info_[node_id].parent_pos);
    }

    // The seeds and the two halves of every overflowing leaf.
    // least_similar_after runs in parallel over the positions of all those
    // leaves
    void find_leaf_splits() {
        std::vector<int32_t>& overflowing = splits_.overflowing_leaves;
        overflowing.clear();
        for (const int32_t leaf : round_.routed_leaves) {
            if (size(leaf) > branching_factor_) {
                overflowing.push_back(leaf);  // ascending node id
            }
        }
        const int num_splits = static_cast<int>(overflowing.size());
        splits_.halves1.resize(num_splits);
        splits_.halves2.resize(num_splits);
        if (num_splits == 0) {
            return;
        }
        std::vector<SeedTask>& tasks = splits_.seed_tasks;
        std::vector<int>& offset = splits_.seed_task_offset;
        std::vector<std::pair<Similarity, int>>& best = splits_.seed_task_best;
        tasks.clear();
        offset.assign(num_splits + 1, 0);
        for (int s = 0; s < num_splits; ++s) {
            const int num = size(overflowing[s]);
            offset[s + 1] = offset[s] + num - 1;
            for (int i = 0; i + 1 < num; ++i) {
                tasks.push_back({s, i});
            }
        }
        best.resize(tasks.size());
        pool_.parallel_for(static_cast<int64_t>(tasks.size()),
                           kSeedChunkPositions, [&](int64_t t, int) {
                               best[t] = least_similar_after(
                                   overflowing[tasks[t].split], tasks[t].pos);
                           });
        pool_.parallel_for(num_splits, 1, [&](int64_t s, int) {
            const auto [pos1, pos2] = least_similar_pair(
                best.data() + offset[s], offset[s + 1] - offset[s]);
            split_halves(overflowing[s], pos1, pos2, splits_.halves1[s],
                         splits_.halves2[s]);
        });
    }

    // Serial: split the overflowing leaves by ascending node id, and the
    // inner nodes that overflow in turn
    void split_leaves() {
        std::vector<int32_t> pending;
        for (size_t s = 0; s < splits_.overflowing_leaves.size(); ++s) {
            const int32_t leaf = splits_.overflowing_leaves[s];
            const int32_t sibling = new_node(true, node_info_[leaf].parent, -1);
            apply_split(leaf, sibling, splits_.halves1[s], splits_.halves2[s]);
            const int32_t parent = link_sibling(leaf, sibling);
            pending.push_back(leaf);
            pending.push_back(sibling);
            if (size(parent) > branching_factor_) {
                summarize(pending);
                pending.clear();
                split_cascade(parent);
            }
        }
        summarize(pending);
    }

    void run_round(int begin, int count, bool merge_groups) {
        // Route the unplaced rows to leaves. The tree is only read
        pool_.parallel_for(count, kRouteChunkRows, [&](int64_t i, int) {
            const int row = begin + static_cast<int>(i);
            round_.row_leaf[i] = -1;
            if (row_subcluster_[row] >= 0) {
                return;
            }
            int32_t node_id = root_;
            while (!node_at(node_id).is_leaf) {
                node_id =
                    subcluster_at(node_id, closest_pos(node_id, row)).child;
            }
            round_.row_leaf[i] = node_id;
        });
        group_by_leaf(begin, count);
        // A leaf stops taking rows once it overflows, which bounds the
        // subclusters this round can create
        size_t max_new_subclusters = 0;
        for (const int32_t leaf : round_.routed_leaves) {
            max_new_subclusters += std::min(node_info_[leaf].num_rows,
                                            branching_factor_ + 1 - size(leaf));
        }
        make_room_for_subclusters(max_new_subclusters);
        pool_.parallel_for(static_cast<int64_t>(round_.leaf_row_ranges.size()),
                           1, [&](int64_t r, int thread) {
                               fit_leaf(static_cast<int>(r), merge_groups,
                                        thread);
                           });
        refresh_summaries();
        find_leaf_splits();
        split_leaves();
    }

    Tree& tree_;
    const uint8_t* fps_;  // the input rows, input_row_bytes_ each
    int num_rows_;
    size_t input_row_bytes_, row_bytes_;
    int w64_, n_bits_;
    double threshold_;
    int branching_factor_, batch_size_;
    SpinPool& pool_;
    std::atomic<int32_t> num_subclusters_{0};
    int32_t root_ = -1;
    std::vector<uint32_t> fp_popcounts_;
    std::vector<int32_t> row_subcluster_;  // -1: unplaced
    std::vector<uint64_t> zero_row_;
    std::vector<NodeInfo> node_info_;            // per node of the tree
    std::vector<ThreadScratch> thread_scratch_;  // per thread
    RoundScratch round_;
    SplitScratch splits_;
    // The rows of the current batch as whole words (see load_batch)
    const uint8_t* batch_fps_ = nullptr;
    int batch_begin_ = 0;
    std::vector<uint8_t> padded_batch_;
};

// ----------------------------------------------------------------- bindings

using Int64Array =
    py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using UInt64Array =
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast>;

// merge: (name, threshold, tolerance, decay, offset) of a builtin criterion of
// bblean.merges (bblean.merges._cpp_merge_params)
MergeCriterion to_criterion(const py::tuple& t) {
    if (t.size() != 5) {
        throw std::invalid_argument("invalid merge parameters");
    }
    static const std::unordered_map<std::string, MergeKind> kinds{
        {"diameter", MergeKind::kDiameter},
        {"radius", MergeKind::kRadius},
        {"tolerance-diameter", MergeKind::kToleranceDiameter},
        {"flexible-tolerance-diameter", MergeKind::kFlexibleToleranceDiameter},
        {"tolerance-radius", MergeKind::kToleranceRadius},
        {"tolerance-legacy", MergeKind::kToleranceLegacy},
        {"never", MergeKind::kNever},
    };
    const auto name = t[0].cast<std::string>();
    const auto kind = kinds.find(name);
    if (kind == kinds.end()) {
        throw std::invalid_argument("unknown merge criterion " + name);
    }
    MergeCriterion c{};
    c.kind = kind->second;
    c.threshold = t[1].cast<double>();
    c.tolerance = t[2].cast<double>();
    c.decay = t[3].cast<double>();
    c.offset = t[4].cast<double>();
    return c;
}

using PackedArray = py::array_t<uint8_t, py::array::c_style>;

// Packed fingerprints of the tree's width, one per row
void check_packed_rows(const Tree& tree, const PackedArray& X) {
    if (X.ndim() != 2) {
        throw std::invalid_argument("fingerprints must be a 2D array");
    }
    if (X.shape(1) != tree.n_bytes()) {
        throw std::invalid_argument(
            "fingerprints have " + std::to_string(X.shape(1)) +
            " bytes, expected " + std::to_string(tree.n_bytes()));
    }
}

// The molecule indices of rows fingerprints (null if ids is None); id_arr keeps
// them alive
const int64_t* checked_ids(const py::object& ids, int64_t rows,
                           Int64Array& id_arr) {
    if (ids.is_none()) {
        return nullptr;
    }
    id_arr = ids.cast<Int64Array>();
    if (id_arr.ndim() != 1 || id_arr.shape(0) < rows) {
        throw std::invalid_argument("not enough indices");
    }
    return id_arr.data();
}

void fit(Tree& tree, const PackedArray& X, const py::object& ids, int64_t start,
         const py::object& weights, const py::tuple& merge,
         int branching_factor) {
    check_packed_rows(tree, X);
    const int64_t rows = X.shape(0);
    Int64Array id_arr;
    UInt64Array w_arr;
    const int64_t* id_ptr = checked_ids(ids, rows, id_arr);
    const uint64_t* w_ptr = nullptr;
    if (!weights.is_none()) {
        w_arr = weights.cast<UInt64Array>();
        if (w_arr.ndim() != 1 || w_arr.shape(0) < rows) {
            throw std::invalid_argument("not enough weights");
        }
        w_ptr = w_arr.data();
    }
    const MergeCriterion m = to_criterion(merge);
    tree.fit(X.data(), rows, id_ptr, start, w_ptr, m, branching_factor);
}

void fit_buffers(Tree& tree, const py::array& X, const py::object& idx,
                 const py::object& offs, const py::tuple& merge,
                 int branching_factor) {
    if (X.ndim() != 2 || X.shape(1) != tree.n_features() + 1) {
        throw std::invalid_argument(
            "buffers must have shape (N, n_features + 1)");
    }
    const auto kind = X.dtype().kind();
    if (kind != 'u' && kind != 'i') {
        throw std::invalid_argument("buffers must have an integer dtype");
    }
    const int64_t rows = X.shape(0);
    Int64Array id_arr, off_arr;
    const int64_t* id_ptr = nullptr;
    const int64_t* off_ptr = nullptr;
    if (!offs.is_none()) {
        id_arr = idx.cast<Int64Array>();
        off_arr = offs.cast<Int64Array>();
        if (off_arr.ndim() != 1 || off_arr.shape(0) < rows + 1) {
            throw std::invalid_argument("not enough offsets");
        }
        id_ptr = id_arr.data();
        off_ptr = off_arr.data();
        if (off_ptr[0] < 0 || off_ptr[rows] > id_arr.size()) {
            throw std::invalid_argument("offsets out of bounds");
        }
        for (int64_t i = 0; i < rows; ++i) {
            if (off_ptr[i] > off_ptr[i + 1]) {
                throw std::invalid_argument("offsets must be non-decreasing");
            }
        }
    }
    const MergeCriterion m = to_criterion(merge);
    auto contiguous = py::array::ensure(X, py::array::c_style);
    const void* data = contiguous.data();
    const auto size = X.dtype().itemsize();
    if (size != 1 && size != 2 && size != 4 && size != 8) {
        throw std::invalid_argument("unsupported buffer dtype");
    }
    switch (size) {
        case 1:
            return tree.fit_buffers(static_cast<const uint8_t*>(data), rows,
                                    id_ptr, off_ptr, m, branching_factor);
        case 2:
            return tree.fit_buffers(static_cast<const uint16_t*>(data), rows,
                                    id_ptr, off_ptr, m, branching_factor);
        case 4:
            return tree.fit_buffers(static_cast<const uint32_t*>(data), rows,
                                    id_ptr, off_ptr, m, branching_factor);
        default:
            return tree.fit_buffers(static_cast<const uint64_t*>(data), rows,
                                    id_ptr, off_ptr, m, branching_factor);
    }
}

// Batched fit (BatchedFit) of packed fingerprints into an empty tree, with the
// 'diameter' criterion. The GIL is released during the fit, so the caller must
// not use the tree or change X until it returns.
void fit_batched(Tree& tree, const PackedArray& X, const py::object& ids,
                 int64_t start, double threshold, int branching_factor,
                 int batch_size, int num_threads) {
    check_packed_rows(tree, X);
    if (!tree.is_empty()) {
        throw std::invalid_argument("a batched fit requires an empty tree");
    }
    if (!(threshold >= 0 && threshold <= 1)) {
        throw std::invalid_argument("threshold must be in [0, 1]");
    }
    if (branching_factor < 3) {
        throw std::invalid_argument(
            "a batched fit requires branching_factor >= 3");
    }
    if (batch_size < 1) {
        throw std::invalid_argument("batch_size must be >= 1");
    }
    const int64_t rows = X.shape(0);
    if (rows < 1) {
        throw std::invalid_argument("there must be at least 1 fingerprint");
    }
    if (rows > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("too many fingerprints for a batched fit");
    }
    Int64Array id_arr;
    const int64_t* id_ptr = checked_ids(ids, rows, id_arr);
    const int num_rows = static_cast<int>(rows);
    const uint8_t* fps = X.data();
    // Lets python handle signals (Ctrl-C) during the fit: checked on the
    // calling thread, and not more often than every 100 ms because taking the
    // GIL can wait for other python threads
    auto last_check = std::chrono::steady_clock::now();
    auto check_signals = [&last_check] {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_check < std::chrono::milliseconds(100)) {
            return;
        }
        last_check = now;
        py::gil_scoped_acquire gil;
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    };
    try {
        py::gil_scoped_release release;
        SpinPool pool(num_threads);
        BatchedFit batched(tree, fps, num_rows, threshold, branching_factor,
                           batch_size, pool);
        batched.run(check_signals);
        batched.finish(id_ptr, start);
    } catch (...) {
        tree = Tree(tree.n_features());
        throw;
    }
}

}  // namespace
}  // namespace bblean

PYBIND11_MODULE(_cpp_bitbirch, m) {
    using bblean::Tree;
    m.doc() = "BitBirch tree (C++ extension)";
    py::class_<Tree>(m, "Tree")
        .def(py::init<int>(), py::arg("n_features"))
        .def_property_readonly("n_features", &Tree::n_features)
        .def_property_readonly("only_has_leaves", &Tree::only_has_leaves)
        .def("fit", &bblean::fit, py::arg("X"), py::arg("ids"),
             py::arg("start"), py::arg("weights"), py::arg("merge"),
             py::arg("branching_factor"))
        .def("fit_buffers", &bblean::fit_buffers, py::arg("X"), py::arg("idx"),
             py::arg("offsets"), py::arg("merge"), py::arg("branching_factor"))
        .def("fit_batched", &bblean::fit_batched, py::arg("X"), py::arg("ids"),
             py::arg("start"), py::arg("threshold"),
             py::arg("branching_factor"), py::arg("batch_size"),
             py::arg("num_threads"))
        .def("delete_internal_nodes", &Tree::delete_internal_nodes)
        .def("get_cluster_mol_ids", &Tree::get_cluster_mol_ids,
             py::arg("sort") = true)
        .def("get_assignments", &Tree::get_assignments, py::arg("n_mols"),
             py::arg("sort") = true)
        .def("get_centroids", &Tree::get_centroids, py::arg("sort") = true)
        .def("get_leaf_buffers", &Tree::get_leaf_buffers,
             py::arg("sort") = true)
        .def(py::pickle([](const Tree& t) { return py::bytes(t.serialize()); },
                        [](const py::bytes& b) {
                            return Tree::deserialize(std::string(b));
                        }));
}
