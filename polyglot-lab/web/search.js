// Browser/Node search for Polyglot BM25 Specification v1.
//
// Tokenisation, indexing and ranking follow spec/SPEC.md exactly (same rules
// as python/engine.py). The per-term BM25 score can come from the C++
// WebAssembly export `bm25_term_score` (cpp/engine.wasm) or from the
// identical JavaScript formula below; tests/test_wasm_demo.py verifies both
// paths produce the same rankings and scores as the Python reference.

const TOKEN_RE = /[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+/g;
const K1 = 1.5;
const B = 0.75;

export function tokenize(text) {
  const tokens = [];
  for (const match of text.toLowerCase().matchAll(TOKEN_RE)) {
    const raw = match[0];
    if (/^[\x00-\x7f]*$/.test(raw)) {
      tokens.push(raw);
    } else {
      const chars = [...raw];
      tokens.push(...chars);
      for (let i = 0; i + 1 < chars.length; i++) tokens.push(chars[i] + chars[i + 1]);
    }
  }
  return tokens;
}

// Identical formula to the WASM export; used only as a labelled fallback
// when engine.wasm cannot be loaded.
export function jsTermScore(idf, tf, docLen, avgLen) {
  return (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * docLen) / avgLen));
}

export function parseCorpus(corpusText) {
  const documents = [];
  for (const line of corpusText.split(/\r?\n/)) {
    if (!line.trim()) continue;
    const [id, title, ...rest] = line.split("\t");
    const text = rest.join("\t");
    const titleTokens = tokenize(title ?? "");
    const tokens = [...titleTokens, ...titleTokens, ...tokenize(text)];
    const counts = new Map();
    for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
    documents.push({ id, title: title ?? "", text, counts, length: tokens.length });
  }
  return documents;
}

export function search(corpusText, query, topK = 5, termScore = jsTermScore) {
  const documents = parseCorpus(corpusText);
  if (documents.length === 0) return [];
  const avgLen = documents.reduce((sum, d) => sum + d.length, 0) / documents.length;
  const df = new Map();
  for (const doc of documents) {
    for (const term of doc.counts.keys()) df.set(term, (df.get(term) ?? 0) + 1);
  }
  const total = documents.length;
  const queryTerms = [...new Set(tokenize(query))].sort();
  const results = [];
  for (const doc of documents) {
    let score = 0;
    for (const term of queryTerms) {
      const tf = doc.counts.get(term) ?? 0;
      if (!tf) continue;
      const idf = Math.log(1 + (total - df.get(term) + 0.5) / (df.get(term) + 0.5));
      score += termScore(idf, tf, doc.length, avgLen);
    }
    if (score > 0) results.push({ id: doc.id, title: doc.title, text: doc.text, score });
  }
  results.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  // Spec: topK <= 0 means no results; slice(0, -1) would drop from the end.
  return results.slice(0, Math.max(topK, 0));
}
