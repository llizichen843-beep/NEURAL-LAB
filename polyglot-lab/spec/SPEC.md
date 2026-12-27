# Polyglot BM25 Specification v1

One specification, five implementations: Python, TypeScript, C++ (+WebAssembly),
Go and Rust. Every implementation must produce the same ranking and, within
floating-point tolerance, the same scores for the shared corpus.

## Corpus format

UTF-8 TSV, one document per line, no tabs or newlines inside fields:

```
id<TAB>title<TAB>text
```

## Tokenisation

1. ASCII letters are lower-cased. A maximal run of `[a-z0-9]` is one token.
2. A maximal run of Han characters (U+3400–U+4DBF, U+4E00–U+9FFF) contributes
   every unigram and every adjacent bigram.
3. Everything else is a separator. No stop-word removal (determinism first).
4. A document's token stream is `title tokens × 2 + text tokens`
   (title weighting by repetition).

## Scoring (BM25)

For unique query terms `t`, document `d`:

```
idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(d) = Σ idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))
k1 = 1.5, b = 0.75
```

Only documents with `score > 0` are returned, sorted by score descending,
ties broken by document id ascending. Output is one `id<TAB>score` line per
result, score printed with 6 decimal places. The CLI contract for every
implementation is:

```
engine <corpus.tsv> <query> [top_k]
```

`top_k` semantics are part of the spec and identical in every
implementation: the default is 5; `top_k <= 0` returns no results (it
never slices from the end, panics, or falls back to the default); a
`top_k` larger than the number of matches returns every match, and a
numeric value too large for the implementation's integer type clamps
instead of erroring (positive overflow behaves as "all matches",
negative overflow as "no results"). A missing or non-numeric
`top_k` keeps the default of 5: only an optional sign followed by
ASCII digits is numeric, so `3.5`, `3abc`, ` 3`, `1_0` and the empty
string are non-numeric (they never error, parse a numeric prefix, or
return no results).

## Conformance

`tools/conformance.py` runs every available engine over `data/queries.tsv`,
checks the expected top-1 document, and cross-checks full rankings and scores
between implementations (tolerance 1e-4). A missing toolchain is reported as
SKIP locally and is a failure in CI, where all toolchains are installed.
