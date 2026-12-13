package main

import "testing"

func TestTokenize(t *testing.T) {
	found := false
	for _, token := range tokenize("知识库 RAG") {
		if token == "知识" {
			found = true
		}
	}
	if !found {
		t.Fatal("expected bigram 知识")
	}
}

func TestTopHit(t *testing.T) {
	results, err := search("../data/corpus.tsv", "Rust 内存安全", 5)
	if err != nil || len(results) == 0 || results[0].id != "rust" {
		t.Fatalf("unexpected results: %+v err=%v", results, err)
	}
}
