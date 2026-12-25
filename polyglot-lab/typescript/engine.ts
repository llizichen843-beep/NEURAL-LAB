// TypeScript implementation of Polyglot BM25 Specification v1.
// Runs with Bun or Node >= 22 (native type stripping), no dependencies.
import { readFileSync } from "node:fs";

const K1 = 1.5;
const B = 0.75;
const TOKEN_RE = /[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+/g;

export function tokenize(text: string): string[] {
  const tokens: string[] = [];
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

interface Document {
  id: string;
  counts: Map<string, number>;
  length: number;
}

export function search(corpusPath: string, query: string, topK = 5): Array<[string, number]> {
  const documents: Document[] = [];
  for (const line of readFileSync(corpusPath, "utf-8").split("\n")) {
    if (!line.trim()) continue;
    const [id, title, ...rest] = line.split("\t");
    const tokens = [...tokenize(title), ...tokenize(title), ...tokenize(rest.join("\t"))];
    const counts = new Map<string, number>();
    for (const token of tokens) counts.set(token, (counts.get(token) ?? 0) + 1);
    documents.push({ id, counts, length: tokens.length });
  }
  if (documents.length === 0) return [];
  const avgLen = documents.reduce((sum, d) => sum + d.length, 0) / documents.length;
  const df = new Map<string, number>();
  for (const doc of documents)
    for (const term of doc.counts.keys()) df.set(term, (df.get(term) ?? 0) + 1);

  const queryTerms = [...new Set(tokenize(query))].sort();
  const results: Array<[string, number]> = [];
  for (const doc of documents) {
    let score = 0;
    for (const term of queryTerms) {
      const tf = doc.counts.get(term) ?? 0;
      if (!tf) continue;
      const docFreq = df.get(term) ?? 0;
      const idf = Math.log(1 + (documents.length - docFreq + 0.5) / (docFreq + 0.5));
      score += (idf * tf * (K1 + 1)) / (tf + K1 * (1 - B + (B * doc.length) / avgLen));
    }
    if (score > 0) results.push([doc.id, score]);
  }
  results.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  // Spec: topK <= 0 means no results; slice(0, -1) would drop from the end.
  return results.slice(0, Math.max(topK, 0));
}

const args = process.argv.slice(2);
if (args.length < 2) {
  console.error("usage: engine.ts <corpus.tsv> <query> [top_k]");
  process.exit(2);
}
for (const [id, score] of search(args[0], args[1], args[2] ? Number(args[2]) : 5)) {
  console.log(`${id}\t${score.toFixed(6)}`);
}
