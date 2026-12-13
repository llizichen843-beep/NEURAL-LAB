//! Rust implementation of Polyglot BM25 Specification v1 (std only).
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::process::exit;

const K1: f64 = 1.5;
const B: f64 = 0.75;

fn is_han(c: char) -> bool {
    ('\u{3400}'..='\u{4dbf}').contains(&c) || ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn tokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphanumeric() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
        } else if is_han(c) {
            let start = i;
            while i < chars.len() && is_han(chars[i]) {
                i += 1;
            }
            for j in start..i {
                tokens.push(chars[j].to_string());
            }
            for j in start..i.saturating_sub(1) {
                tokens.push(chars[j..j + 2].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    tokens
}

struct Document {
    id: String,
    counts: HashMap<String, usize>,
    length: usize,
}

fn search(corpus_path: &str, query: &str, top_k: usize) -> Vec<(String, f64)> {
    let content = fs::read_to_string(corpus_path).unwrap_or_else(|err| {
        eprintln!("cannot read corpus: {err}");
        exit(2);
    });
    let mut docs: Vec<Document> = Vec::new();
    for line in content.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let (Some(id), Some(title), Some(text)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let title_tokens = tokenize(title);
        let mut tokens = title_tokens.clone();
        tokens.extend(title_tokens);
        tokens.extend(tokenize(text));
        let length = tokens.len();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for token in tokens {
            *counts.entry(token).or_insert(0) += 1;
        }
        docs.push(Document {
            id: id.to_string(),
            counts,
            length,
        });
    }
    if docs.is_empty() {
        return Vec::new();
    }
    let avg_len = docs.iter().map(|d| d.length).sum::<usize>() as f64 / docs.len() as f64;
    let mut df: HashMap<&str, usize> = HashMap::new();
    for doc in &docs {
        for term in doc.counts.keys() {
            *df.entry(term.as_str()).or_insert(0) += 1;
        }
    }
    let mut query_terms: Vec<String> = tokenize(query)
        .into_iter()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    query_terms.sort();

    let mut results: Vec<(String, f64)> = Vec::new();
    for doc in &docs {
        let mut score = 0.0;
        for term in &query_terms {
            let Some(&tf) = doc.counts.get(term) else {
                continue;
            };
            let doc_freq = df[term.as_str()] as f64;
            let idf = (1.0 + (docs.len() as f64 - doc_freq + 0.5) / (doc_freq + 0.5)).ln();
            let tf = tf as f64;
            score += idf * tf * (K1 + 1.0)
                / (tf + K1 * (1.0 - B + B * doc.length as f64 / avg_len));
        }
        if score > 0.0 {
            results.push((doc.id.clone(), score));
        }
    }
    results.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    results.truncate(top_k);
    results
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: engine <corpus.tsv> <query> [top_k]");
        exit(2);
    }
    let top_k = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    for (id, score) in search(&args[1], &args[2], top_k) {
        println!("{id}\t{score:.6}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_chinese_bigrams() {
        assert!(tokenize("知识库 RAG").contains(&"知识".to_string()));
    }

    #[test]
    fn top_hit() {
        let results = search("../data/corpus.tsv", "Rust 内存安全", 5);
        assert_eq!(results[0].0, "rust");
    }
}
