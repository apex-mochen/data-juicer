// Exact Jaccard join over word five-shingle sets using length and prefix filters.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Id = std::uint32_t;
using Set = std::vector<Id>;
using Shingle = std::array<Id, 5>;

struct ShingleHash {
    std::size_t operator()(const Shingle& shingle) const noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ULL;
        for (const auto id : shingle) {
            hash ^= id;
            hash *= 0x100000001b3ULL;
        }
        return hash;
    }
};

struct Corpus {
    std::vector<Set> documents;
    std::vector<Id> document_frequency;
};

Corpus read_documents(std::istream& input) {
    std::unordered_map<std::string, Id> word_ids;
    std::unordered_map<Shingle, Id, ShingleHash> shingle_ids;
    Corpus corpus;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        Set tokens;
        Set shingles;
        for (std::size_t start = 0; start < line.size();) {
            auto end = line.find(' ', start);
            if (end == std::string::npos) end = line.size();
            if (end != start) {
                const auto [word, added] = word_ids.try_emplace(line.substr(start, end - start), word_ids.size());
                tokens.push_back(word->second);
                if (tokens.size() >= 5) {
                    Shingle shingle;
                    std::copy_n(tokens.end() - 5, 5, shingle.begin());
                    const auto [found, inserted] = shingle_ids.try_emplace(shingle, shingle_ids.size());
                    if (inserted) corpus.document_frequency.push_back(0);
                    shingles.push_back(found->second);
                }
            }
            start = end + 1;
        }
        std::sort(shingles.begin(), shingles.end());
        shingles.erase(std::unique(shingles.begin(), shingles.end()), shingles.end());
        for (Id id : shingles) ++corpus.document_frequency[id];
        corpus.documents.push_back(std::move(shingles));
    }
    return corpus;
}

std::size_t intersection_size(const Set& x, const Set& y, std::size_t minimum) {
    std::size_t i = 0, j = 0, common = 0;
    while (i < x.size() && j < y.size()) {
        if (common + std::min(x.size() - i, y.size() - j) < minimum) return 0;
        if (x[i] < y[j]) {
            ++i;
        } else if (y[j] < x[i]) {
            ++j;
        } else {
            ++common;
            ++i;
            ++j;
        }
    }
    return common;
}

struct Counts {
    std::uint64_t candidates = 0;
    std::uint64_t matches = 0;
    std::uint64_t postings = 0;
};

Counts join(const Corpus& corpus, std::size_t p, std::size_t q, std::ostream& output) {
    const auto& docs = corpus.documents;
    const auto& df = corpus.document_frequency;
    const auto size = [&](Id doc) { return docs[doc].size(); };
    std::vector<Id> length_order(docs.size());
    std::iota(length_order.begin(), length_order.end(), 0);
    std::stable_sort(length_order.begin(), length_order.end(), [&](Id a, Id b) { return size(a) < size(b); });

    const auto by_frequency = [&](Id a, Id b) {
        return df[a] == df[b] ? a < b : df[a] < df[b];
    };
    Counts counts;
    std::unordered_map<Id, std::vector<Id>> index;
    std::vector<Id> seen(docs.size(), static_cast<Id>(docs.size()));
    std::vector<Id> empty;
    for (Id doc : length_order) {
        const auto n = size(doc);
        if (n == 0) {
            for (Id candidate : empty) {
                output << candidate << '\t' << doc << "\t0\t0\t0\n";
                ++counts.matches;
            }
            empty.push_back(doc);
            continue;
        }
        const auto min_length = (p * n + q - 1) / q;
        Set prefix = docs[doc];
        const auto length = n - min_length + 1;
        if (length < n) {
            std::nth_element(prefix.begin(), prefix.begin() + length, prefix.end(), by_frequency);
            prefix.resize(length);
        }
        for (Id shingle : prefix) {
            if (df[shingle] < 2) continue;
            auto& postings = index[shingle];
            auto first = std::lower_bound(
                postings.begin(), postings.end(), min_length,
                [&](Id old, std::size_t cutoff) { return size(old) < cutoff; }
            );
            for (; first != postings.end(); ++first) {
                const Id candidate = *first;
                if (seen[candidate] == doc) continue;
                seen[candidate] = doc;
                ++counts.candidates;
                const auto m = size(candidate);
                const auto minimum = (p * (m + n) + p + q - 1) / (p + q);
                const auto common = intersection_size(docs[doc], docs[candidate], minimum);
                if (common >= minimum) {
                    output << candidate << '\t' << doc << '\t' << common << '\t' << m << '\t' << n << '\n';
                    ++counts.matches;
                }
            }
            postings.push_back(doc);
            ++counts.postings;
        }
    }
    return counts;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: exact-join TOKENS.txt PAIRS.tsv NUMERATOR DENOMINATOR\n";
        return 2;
    }
    try {
        const auto p = std::stoul(argv[3]), q = std::stoul(argv[4]);
        if (!p || p > q || q > 1000000) throw std::invalid_argument("threshold must be in (0, 1]");
        std::ifstream input(argv[1], std::ios::binary);
        std::ofstream pairs(argv[2], std::ios::binary);
        if (!input || !pairs) throw std::runtime_error("cannot open input or output");
        using Clock = std::chrono::steady_clock;
        const auto started = Clock::now();
        const auto corpus = read_documents(input);
        const auto loaded = Clock::now();
        const auto counters = join(corpus, p, q, pairs);
        pairs.close();
        if (!pairs) throw std::runtime_error("cannot write pair output");
        const auto done = Clock::now();
        std::cout << "{\"documents\":" << corpus.documents.size()
                  << ",\"distinct_shingles\":" << corpus.document_frequency.size()
                  << ",\"candidates\":" << counters.candidates
                  << ",\"postings\":" << counters.postings
                  << ",\"matches\":" << counters.matches
                  << ",\"load_seconds\":" << std::chrono::duration<double>(loaded - started).count()
                  << ",\"join_seconds\":" << std::chrono::duration<double>(done - loaded).count()
                  << "}\n";
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
