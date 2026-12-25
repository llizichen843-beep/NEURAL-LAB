package main

import (
	"reflect"
	"testing"
	"time"
)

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

// Regression: non-ASCII decimal digits (fullwidth '５' U+FF15, Arabic-Indic
// '٣' U+0663, Devanagari '५' U+096B) satisfy unicode.IsDigit but are not in
// [a-z0-9], so the old case predicate entered the ASCII-run branch while
// the inner loop consumed nothing: i never advanced and tokenize looped
// forever appending empty tokens. Per spec they are separators. The
// goroutine+timeout makes a recurrence fail fast instead of hanging the
// whole test binary.
func TestTokenizeNonASCIIDigitsAreSeparators(t *testing.T) {
	done := make(chan []string, 1)
	go func() { done <- tokenize("a５b ٣٤٥ c५d ５") }()
	select {
	case got := <-done:
		want := []string{"a", "b", "c", "d"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("tokenize non-ASCII digits: got %q, want %q", got, want)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("tokenize did not terminate on non-ASCII digits (infinite loop)")
	}
}

// Spec: topK <= 0 means no results (previously searchIndex panicked
// slicing results[:negative]); a huge topK returns every match.
func TestSearchTopKBoundaries(t *testing.T) {
	for _, topK := range []int{0, -1, -100} {
		results, err := search("../data/corpus.tsv", "检索", topK)
		if err != nil || len(results) != 0 {
			t.Fatalf("topK=%d: got %+v err=%v, want no results", topK, results, err)
		}
	}
	all, err := search("../data/corpus.tsv", "检索", 100000)
	if err != nil || len(all) == 0 {
		t.Fatalf("huge topK: got %+v err=%v", all, err)
	}
	huge, err := search("../data/corpus.tsv", "检索", int(^uint(0)>>1))
	if err != nil || !reflect.DeepEqual(huge, all) {
		t.Fatalf("max-int topK: got %+v err=%v, want %+v", huge, err, all)
	}
}

func TestTopHit(t *testing.T) {
	results, err := search("../data/corpus.tsv", "Rust 内存安全", 5)
	if err != nil || len(results) == 0 || results[0].id != "rust" {
		t.Fatalf("unexpected results: %+v err=%v", results, err)
	}
}
