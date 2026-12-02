#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <omp.h>

namespace py = pybind11;

// Constants
const uint32_t MERSENNE_PRIME = 2147483647;  // 2^31 - 1
const uint32_t MAX_HASH = 4294967295;  // 2^32 - 1

uint32_t simple_hash(const std::string& token) {
    uint32_t hash = 5381;
    for (const uint8_t c : token) {
        hash = ((hash << 5) + hash) + c;
    }
    return hash;
}

std::vector<std::tuple<uint32_t, py::bytes, uint64_t>> calc_minhash_c(
    const std::vector<std::string>& tokens,
    const py::array_t<uint32_t>& perm_a,
    const py::array_t<uint32_t>& perm_b,
    const py::bytes& empty_hash_value,
    const std::vector<std::pair<size_t, size_t>>& hash_ranges,
    uint32_t union_find_parallel_num,
    uint64_t uid)
{
    std::vector<std::tuple<uint32_t, py::bytes, uint64_t>> pairs;

    if (tokens.empty()) {
        pairs.emplace_back(MAX_HASH % union_find_parallel_num, empty_hash_value, uid);
        return pairs;
    }

    std::vector<uint32_t> hv;
    hv.reserve(tokens.size());
    for (const std::string& token : tokens) {
        hv.push_back(simple_hash(token));
    }

    auto perm_a_data = perm_a.unchecked<1>();
    auto perm_b_data = perm_b.unchecked<1>();
    size_t num_permutation = perm_a.shape(0);

    std::vector<uint32_t> hash_values(num_permutation, MAX_HASH);
    for (size_t i = 0; i < num_permutation; ++i) {
        for (uint32_t h : hv) {
            uint32_t phv = ((static_cast<uint64_t>(h) * perm_a_data(i) + perm_b_data(i)) % MERSENNE_PRIME) & MAX_HASH;
            hash_values[i] = std::min(hash_values[i], phv);
        }
    }


    for (size_t i = 0; i < hash_ranges.size(); ++i) {
        const auto& [start, end] = hash_ranges[i];
        std::vector<uint32_t> band_hash_values(hash_values.begin() + start, hash_values.begin() + end);

        py::bytes hash_value = py::bytes(
            std::string(reinterpret_cast<char*>(&i), sizeof(uint32_t)) +
            std::string(reinterpret_cast<char*>(band_hash_values.data()), band_hash_values.size() * sizeof(uint32_t))
        );

        uint32_t hash_table_id = hash_values[start] % union_find_parallel_num;
        pairs.emplace_back(hash_table_id, hash_value, uid);
    }

    return pairs;
}

using NativeBand = std::tuple<uint32_t, std::string, uint64_t>;

static void append_bands(
    std::vector<NativeBand>& pairs,
    const std::vector<uint32_t>& minima,
    const std::vector<std::pair<size_t, size_t>>& ranges,
    uint32_t partitions,
    uint64_t uid)
{
    for (size_t band = 0; band < ranges.size(); ++band) {
        const auto& [start, end] = ranges[band];
        std::string key(reinterpret_cast<const char*>(&band), sizeof(uint32_t));
        key.append(reinterpret_cast<const char*>(&minima[start]), (end - start) * sizeof(uint32_t));
        pairs.emplace_back(minima[start] % partitions, std::move(key), uid);
    }
}

static void update_minima(
    uint32_t hash,
    const std::vector<uint64_t>& perm_a,
    const std::vector<uint64_t>& perm_b,
    std::vector<uint32_t>& minima)
{
    for (size_t i = 0; i < minima.size(); ++i) {
        uint32_t permuted = (static_cast<uint64_t>(hash) * perm_a[i] + perm_b[i]) >> 32;
        minima[i] = std::min(minima[i], permuted);
    }
}

static py::list encode_bands(const std::vector<NativeBand>& pairs)
{
    py::list result;
    for (const auto& [partition, key, uid] : pairs) {
        result.append(py::make_tuple(partition, py::bytes(key), uid));
    }
    return result;
}

py::list calc_minhash_batch_c(
    const std::vector<std::vector<std::string>>& tokens_list,
    const uint64_t uid_begin,
    const std::vector<uint64_t>& perm_a,
    const std::vector<uint64_t>& perm_b,
    const std::string& empty_hash_value,
    const std::vector<std::pair<size_t, size_t>>& hash_ranges,
    uint32_t union_find_parallel_num,
    uint32_t num_threads)
{
    omp_set_num_threads(num_threads);
    size_t total_docs = tokens_list.size();
    std::vector<std::tuple<uint32_t, std::string, uint64_t>> intermediate_pairs;
    intermediate_pairs.reserve(total_docs * hash_ranges.size());

    size_t num_permutation = perm_a.size();

    #pragma omp parallel
    {
        std::vector<std::tuple<uint32_t, std::string, uint64_t>> local_pairs;
        local_pairs.reserve(total_docs * hash_ranges.size() / num_threads);
        std::vector<uint32_t> hash_values(num_permutation);

        #pragma omp for nowait
        for (std::int64_t doc_idx = 0; doc_idx < static_cast<std::int64_t>(total_docs); ++doc_idx) {
            const auto& tokens = tokens_list[static_cast<size_t>(doc_idx)];
            uint64_t uid = uid_begin + static_cast<uint64_t>(doc_idx);

            if (tokens.empty()) {
                local_pairs.emplace_back(MAX_HASH % union_find_parallel_num, empty_hash_value, uid);
                continue;
            }

            std::fill(hash_values.begin(), hash_values.end(), MAX_HASH);
            for (const auto& token : tokens) {
                update_minima(simple_hash(token), perm_a, perm_b, hash_values);
            }
            append_bands(local_pairs, hash_values, hash_ranges, union_find_parallel_num, uid);
        }

        #pragma omp critical
        {
            intermediate_pairs.insert(intermediate_pairs.end(), local_pairs.begin(), local_pairs.end());
        }
    }
    return encode_bands(intermediate_pairs);
}

py::list calc_character_minhash_c(
    const std::string& utf8,
    size_t window_size,
    uint64_t uid,
    const std::vector<uint64_t>& perm_a,
    const std::vector<uint64_t>& perm_b,
    const std::string& empty_hash_value,
    const std::vector<std::pair<size_t, size_t>>& hash_ranges,
    uint32_t partitions)
{
    if (window_size == 0) {
        throw py::value_error("window_size must be positive");
    }

    size_t begin = 0;
    size_t end = 0;
    uint32_t polynomial = 0;
    uint32_t factor = 1;
    // Unsigned arithmetic implements the same modulo-2^32 DJB2 hash as simple_hash.
    constexpr uint32_t inverse_33 = 1041204193;
    const auto byte = [&](size_t offset) { return static_cast<uint8_t>(utf8[offset]); };
    const auto continuation = [&](size_t offset) {
        return offset < utf8.size() && (byte(offset) & 0xC0) == 0x80;
    };
    const auto append_character = [&]() {
        do {
            polynomial = 33 * polynomial + byte(end++);
            factor *= 33;
        } while (continuation(end));
    };
    for (size_t n = 0; n < window_size && end < utf8.size(); ++n) {
        append_character();
    }
    if (end == utf8.size()) {
        return encode_bands({{MAX_HASH % partitions, empty_hash_value, uid}});
    }

    std::vector<uint32_t> minima(perm_a.size(), MAX_HASH);
    // Cache only hashes that have already contributed to these minima. Slot
    // collisions can repeat a computation but cannot skip a new hash.
    constexpr size_t cache_size = 1 << 16;
    std::vector<uint64_t> seen(cache_size);
    // Match tokenize.n_grams: its last complete window is excluded.
    while (end < utf8.size()) {
        const uint32_t hash = 5381 * factor + polynomial;
        const size_t slot = (hash ^ (hash >> 16)) & (cache_size - 1);
        const uint64_t marker = static_cast<uint64_t>(hash) + 1;
        if (seen[slot] != marker) {
            update_minima(hash, perm_a, perm_b, minima);
            seen[slot] = marker;
        }
        do {
            factor *= inverse_33;
            polynomial -= static_cast<uint32_t>(byte(begin++)) * factor;
        } while (continuation(begin));
        append_character();
    }

    std::vector<NativeBand> pairs;
    append_bands(pairs, minima, hash_ranges, partitions, uid);
    return encode_bands(pairs);
}

std::vector<std::tuple<uint32_t, py::bytes>> calc_simple_minhash_c(
    const std::vector<std::string>& tokens,
    const py::array_t<uint32_t>& perm_a,
    const py::array_t<uint32_t>& perm_b,
    const std::vector<std::pair<size_t, size_t>>& hash_ranges,
    uint32_t bucket_per_band,
    uint64_t uid)
{
    std::vector<std::tuple<uint32_t, py::bytes>> pairs;

    if (tokens.empty()) {
        pairs.emplace_back(0, py::bytes(""));
        return pairs;
    }

    std::vector<uint32_t> hv;
    hv.reserve(tokens.size());
    for (const std::string& token : tokens) {
        hv.push_back(simple_hash(token));
    }

    auto perm_a_data = perm_a.unchecked<1>();
    auto perm_b_data = perm_b.unchecked<1>();
    size_t num_permutation = perm_a.shape(0);

    std::vector<uint32_t> hash_values(num_permutation, MAX_HASH);
    for (size_t i = 0; i < num_permutation; ++i) {
        for (uint32_t h : hv) {
            uint32_t phv = ((static_cast<uint64_t>(h) * perm_a_data(i) + perm_b_data(i)) % MERSENNE_PRIME) & MAX_HASH;
            hash_values[i] = std::min(hash_values[i], phv);
        }
    }


    for (size_t i = 0; i < hash_ranges.size(); ++i) {
        const auto& [start, end] = hash_ranges[i];
        std::vector<uint32_t> band_hash_values(hash_values.begin() + start, hash_values.begin() + end);

        py::bytes hash_value = py::bytes(
            std::string(reinterpret_cast<char*>(band_hash_values.data()), band_hash_values.size() * sizeof(uint32_t))
        );

        uint32_t hash_table_id = bucket_per_band * i + (hash_values[start] % bucket_per_band);
        pairs.emplace_back(hash_table_id, hash_value);
    }

    return pairs;
}


PYBIND11_MODULE(minhash, m) {
    m.def("calc_minhash_c", &calc_minhash_c, "C++ implementation of calc_minhash");
    m.def("calc_simple_minhash_c", &calc_simple_minhash_c, "C++ implementation of calc_simple_minhash");
    m.def("calc_minhash_batch_c", &calc_minhash_batch_c, "C++ implementation of calc_minhash (batch version)");
    m.def("calc_character_minhash_c", &calc_character_minhash_c, "Streaming UTF-8 character MinHash");
}
