// C++17 implementation of Polyglot BM25 Specification v1.
// Also compilable to WebAssembly (see Makefile `wasm` target), which exports
// bm25_term_score for the browser/Node loader in wasm_test.mjs.
#ifdef POLYGLOT_WASM
// Freestanding WASM build: no libc/libstdc++ headers, just the scorer.
extern "C" double bm25_term_score(double idf, int tf, int doc_len, double avg_len) {
    constexpr double kK1 = 1.5;
    constexpr double kB = 0.75;
    return idf * tf * (kK1 + 1) / (tf + kK1 * (1 - kB + kB * doc_len / avg_len));
}
#else
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr double kK1 = 1.5;
constexpr double kB = 0.75;

bool isHan(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF);
}

// Decode UTF-8 into code points, keeping the original byte span of each.
struct CodePoint { uint32_t cp; size_t begin; size_t end; };
std::vector<CodePoint> decodeUtf8(const std::string& s) {
    std::vector<CodePoint> out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = len == 1 ? c : c & (0x7F >> len);
        for (size_t j = 1; j < len; ++j)
            cp = (cp << 6) | (static_cast<unsigned char>(s[i + j]) & 0x3F);
        out.push_back({cp, i, i + len});
        i += len;
    }
    return out;
}

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    auto cps = decodeUtf8(text);
    for (size_t i = 0; i < cps.size();) {
        uint32_t cp = cps[i].cp;
        bool asciiWord = (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
                         (cp >= '0' && cp <= '9');
        if (asciiWord) {
            std::string token;
            while (i < cps.size()) {
                uint32_t c = cps[i].cp;
                bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9');
                if (!ok) break;
                token.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c));
                ++i;
            }
            tokens.push_back(token);
        } else if (isHan(cp)) {
            size_t start = i;
            while (i < cps.size() && isHan(cps[i].cp)) ++i;
            for (size_t j = start; j < i; ++j)
                tokens.push_back(text.substr(cps[j].begin, cps[j].end - cps[j].begin));
            for (size_t j = start; j + 1 < i; ++j)
                tokens.push_back(text.substr(cps[j].begin, cps[j + 1].end - cps[j].begin));
        } else {
            ++i;
        }
    }
    return tokens;
}

struct Document {
    std::string id;
    std::unordered_map<std::string, int> counts;
    int length = 0;
};
}  // namespace

extern "C" double bm25_term_score(double idf, int tf, int doc_len, double avg_len) {
    return idf * tf * (kK1 + 1) / (tf + kK1 * (1 - kB + kB * doc_len / avg_len));
}

#ifndef POLYGLOT_WASM
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: engine <corpus.tsv> <query> [top_k]\n";
        return 2;
    }
    // Spec: missing or non-numeric top_k keeps the default of 5; only
    // an optional sign followed by ASCII digits is numeric (so "3.5",
    // "3abc", " 3", "1_0" and "" are non-numeric, matching the Rust
    // engine's historical parse_top_k -- strtoll alone would parse a
    // numeric prefix or return 0). top_k <= 0 means no results; a
    // value too large for int clamps to INT_MAX (all matches) instead
    // of throwing std::out_of_range. strtoll already clamps on
    // overflow; clamp again to int range.
    long long parsed = 5;
    if (argc > 3) {
        const char* s = argv[3];
        const char* p = (*s == '+' || *s == '-') ? s + 1 : s;
        bool numeric = *p != '\0';
        for (; *p; ++p)
            if (*p < '0' || *p > '9') numeric = false;
        if (numeric) parsed = std::strtoll(s, nullptr, 10);
    }
    int topK = static_cast<int>(
        parsed > INT_MAX ? INT_MAX : (parsed < INT_MIN ? INT_MIN : parsed));
    std::ifstream in(argv[1]);
    if (!in) {
        std::cerr << "cannot open corpus: " << argv[1] << "\n";
        return 2;
    }
    std::vector<Document> docs;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t t1 = line.find('\t');
        size_t t2 = line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) continue;
        Document doc;
        doc.id = line.substr(0, t1);
        auto title = tokenize(line.substr(t1 + 1, t2 - t1 - 1));
        auto body = tokenize(line.substr(t2 + 1));
        std::vector<std::string> tokens;
        tokens.insert(tokens.end(), title.begin(), title.end());
        tokens.insert(tokens.end(), title.begin(), title.end());
        tokens.insert(tokens.end(), body.begin(), body.end());
        doc.length = static_cast<int>(tokens.size());
        for (auto& token : tokens) doc.counts[token]++;
        docs.push_back(std::move(doc));
    }
    if (docs.empty()) return 0;
    double avgLen = 0;
    for (auto& doc : docs) avgLen += doc.length;
    avgLen /= docs.size();
    std::unordered_map<std::string, int> df;
    for (auto& doc : docs)
        for (auto& [term, _] : doc.counts) df[term]++;

    auto queryTokens = tokenize(argv[2]);
    std::sort(queryTokens.begin(), queryTokens.end());
    queryTokens.erase(std::unique(queryTokens.begin(), queryTokens.end()), queryTokens.end());

    std::vector<std::pair<std::string, double>> results;
    for (auto& doc : docs) {
        double score = 0;
        for (auto& term : queryTokens) {
            auto it = doc.counts.find(term);
            if (it == doc.counts.end()) continue;
            double docFreq = df[term];
            double idf = std::log(1 + (docs.size() - docFreq + 0.5) / (docFreq + 0.5));
            score += bm25_term_score(idf, it->second, doc.length, avgLen);
        }
        if (score > 0) results.push_back({doc.id, score});
    }
    std::sort(results.begin(), results.end(), [](auto& a, auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    for (int i = 0; i < static_cast<int>(results.size()) && i < topK; ++i)
        std::printf("%s\t%.6f\n", results[i].first.c_str(), results[i].second);
    return 0;
}
#endif
#endif  // POLYGLOT_WASM
